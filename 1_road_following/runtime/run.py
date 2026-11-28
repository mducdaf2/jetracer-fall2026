"""Run the exported ONNX model on the Jetson: camera -> ONNX -> steering.

Safe check first (no servo/ESC commands):
    python runtime/run.py --dry-run --camera cv2

On the car:
    python runtime/run.py
    python runtime/run.py --throttle 0.12 --steering-gain 0.6 --bias -0.03
"""
import argparse
import os
import sys
import time

import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path, get  # noqa: E402
from common.dataset import xy_to_pixels  # noqa: E402
from camera import Camera  # noqa: E402
from onnx_runner import OnnxRunner  # noqa: E402
from vehicle import Vehicle  # noqa: E402

WINDOW = "road following (q to quit)"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--camera", default=None, choices=["csi", "usb", "cv2"])
    parser.add_argument("--dry-run", action="store_true", help="do not command servos")
    parser.add_argument("--no-preview", action="store_true")
    parser.add_argument("--throttle", type=float, default=None)
    parser.add_argument("--steering-gain", type=float, default=None)
    parser.add_argument("--bias", type=float, default=None)
    parser.add_argument("--smoothing", type=float, default=None,
                        help="EMA alpha in [0,1]; 1 disables smoothing")
    parser.add_argument("--fps", type=float, default=None, help="cap loop rate")
    parser.add_argument("--max-frames", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    rcfg = cfg.get("runtime", {})
    ccfg = cfg.get("camera", {})

    onnx_path = resolve_path(args.onnx or get(cfg, "runtime", "onnx_path",
                                              default="runs/models/road_following.onnx"))
    if not os.path.isfile(str(onnx_path)):
        raise RuntimeError("ONNX model not found: %s (run tools/export_onnx.py first)" % onnx_path)

    providers = get(cfg, "runtime", "providers", default=None)
    image_size = int(get(cfg, "image_size", default=224))
    runner = OnnxRunner(onnx_path, providers=providers, image_size=image_size,
                        bgr_to_rgb=bool(get(cfg, "bgr_to_rgb", default=False)))
    camera = Camera(kind=args.camera or get(cfg, "camera", "kind", default="csi"),
                    width=get(cfg, "camera", "width", default=224),
                    height=get(cfg, "camera", "height", default=224),
                    fps=get(cfg, "camera", "fps", default=30),
                    index=get(cfg, "camera", "index", default=0))

    vehicle = Vehicle(dry_run=args.dry_run)
    gain = args.steering_gain if args.steering_gain is not None else float(get(cfg, "runtime", "steering_gain", default=0.75))
    bias = args.bias if args.bias is not None else float(get(cfg, "runtime", "steering_bias", default=0.0))
    throttle = args.throttle if args.throttle is not None else float(get(cfg, "runtime", "throttle", default=0.15))
    alpha = args.smoothing if args.smoothing is not None else float(get(cfg, "runtime", "steering_smoothing", default=0.2))
    alpha = max(0.0, min(1.0, alpha))
    max_fps = args.fps if args.fps is not None else float(get(cfg, "runtime", "max_fps", default=30))
    period = 1.0 / max_fps if max_fps > 0 else 0.0
    show_preview = not args.no_preview and bool(get(cfg, "runtime", "show_preview", default=True))
    print_every = int(get(cfg, "runtime", "print_every", default=30))

    print("[run] model=%s providers=%s" % (onnx_path, runner.providers))
    print("[run] camera=%s | %s" % (camera.describe(), vehicle.describe()))
    print("[run] gain=%.3f bias=%.3f smoothing=%.2f throttle=%.3f" % (gain, bias, alpha, throttle))
    if not args.dry_run and throttle > 0:
        print("[warn] car is armed! press q to stop")

    if show_preview:
        cv2.namedWindow(WINDOW)

    smoothed = None
    frame_index = 0
    started = time.time()
    try:
        while args.max_frames is None or frame_index < args.max_frames:
            loop_start = time.time()
            frame = camera.read()
            if frame is None:
                print("[warn] no frame from camera")
                time.sleep(0.05)
                continue

            x, y = runner.predict(frame)
            target = x * gain + bias
            smoothed = target if smoothed is None else (1.0 - alpha) * smoothed + alpha * target
            vehicle.set_control(smoothed, throttle)

            if show_preview:
                shown = frame.copy()
                px, py = xy_to_pixels(x, y, frame.shape[1], frame.shape[0])
                cv2.circle(shown, (px, py), 8, (255, 0, 0), 2)
                cv2.putText(shown, "x=%+.2f steer=%+.2f thr=%.2f" % (x, smoothed, throttle),
                            (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW, shown)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break

            frame_index += 1
            if print_every and frame_index % print_every == 0:
                elapsed = time.time() - started
                print("[run] frames=%d fps=%.1f x=%+.3f steer=%+.3f"
                      % (frame_index, frame_index / elapsed, x, smoothed))

            if period > 0:
                time.sleep(max(0.0, period - (time.time() - loop_start)))
    except KeyboardInterrupt:
        print("\n[run] interrupted")
    finally:
        vehicle.stop()
        camera.release()
        if show_preview:
            cv2.destroyAllWindows()
        print("[run] stopped after %d frames" % frame_index)


if __name__ == "__main__":
    main()
