"""Quick latency/FPS benchmark for the ONNX model on the target hardware.

Example:
    python tools/benchmark_onnx.py --iters 100
"""
import argparse
import os
import sys
import time

import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "runtime"))

from common.config import load_config, resolve_path, get  # noqa: E402
from onnx_runner import OnnxRunner  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--onnx", default=None)
    parser.add_argument("--providers", nargs="*", default=None,
                        help="override execution providers, e.g. CUDAExecutionProvider CPUExecutionProvider")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    onnx_path = resolve_path(args.onnx or get(cfg, "runtime", "onnx_path",
                                              default="runs/models/road_following.onnx"))
    providers = args.providers or get(cfg, "runtime", "providers", default=None)
    runner = OnnxRunner(onnx_path, providers=providers,
                        image_size=int(get(cfg, "image_size", default=224)),
                        bgr_to_rgb=bool(get(cfg, "bgr_to_rgb", default=False)))
    print("[benchmark] providers: %s" % runner.providers)

    size = int(get(cfg, "image_size", default=224))
    frame = np.random.randint(0, 255, (size, size, 3), dtype="uint8")
    for _ in range(args.warmup):
        runner.predict(frame)

    start = time.time()
    for _ in range(args.iters):
        runner.predict(frame)
    elapsed = time.time() - start
    per_frame = elapsed / max(args.iters, 1)
    print("[benchmark] %d iters in %.2fs -> %.2f ms/frame (~%.1f FPS)"
          % (args.iters, elapsed, per_frame * 1000.0, 1.0 / max(per_frame, 1e-9)))


if __name__ == "__main__":
    main()
