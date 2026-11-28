"""Export a trained checkpoint to ONNX and sanity-check the result.

Example:
    python tools/export_onnx.py
    python tools/export_onnx.py --checkpoint runs/checkpoints/best.pth --opset 11
"""
import argparse
import os
import sys

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path, get  # noqa: E402
from common.model import build_model  # noqa: E402
from common.utils import ensure_dir, load_checkpoint  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--opset", type=int, default=None)
    parser.add_argument("--simplify", action="store_true", help="run onnxsim if installed")
    parser.add_argument("--no-verify", action="store_true", help="skip ONNX Runtime check")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    checkpoint = resolve_path(args.checkpoint or get(cfg, "export", "checkpoint",
                                                     default="runs/checkpoints/best.pth"))
    output = resolve_path(args.output or get(cfg, "export", "output",
                                            default="runs/models/road_following.onnx"))
    opset = args.opset or int(get(cfg, "export", "opset", default=11))
    image_size = int(get(cfg, "image_size", default=224))
    ensure_dir(os.path.dirname(str(output)))

    raw = torch.load(str(checkpoint), map_location="cpu")
    categories = (raw.get("categories") if isinstance(raw, dict) else None) or cfg.get("categories", ["apex"])
    print("[export] categories=%s opset=%d input=(1,3,%d,%d)"
          % (categories, opset, image_size, image_size))

    model = build_model(2 * len(categories),
                        backbone=get(cfg, "model", "backbone", default="resnet18"),
                        pretrained=False)
    meta = load_checkpoint(model, checkpoint, map_location="cpu")
    model.eval()
    print("[export] checkpoint epoch=%s val_loss=%s" % (meta.get("epoch", "?"), meta.get("val_loss", "?")))

    dummy = torch.zeros(1, 3, image_size, image_size)
    with torch.no_grad():
        torch.onnx.export(
            model, dummy, str(output),
            input_names=["images"], output_names=["output"],
            dynamic_axes={"images": {0: "batch"}, "output": {0: "batch"}},
            opset_version=opset, do_constant_folding=True,
            export_params=True,
        )
    print("[export] wrote %s" % output)

    try:
        import onnx
        onnx.checker.check_model(str(output))
        print("[check] ONNX structure OK")
    except ImportError:
        print("[check] onnx package not installed; skipped structure check")

    if args.simplify:
        try:
            import onnxsim
            import onnx
            model_onnx = onnx.load(str(output))
            simplified, ok = onnxsim.simplify(model_onnx)
            if ok:
                onnx.save(simplified, str(output))
                print("[check] simplified with onnxsim")
            else:
                print("[warn] onnxsim reported failure; kept original graph")
        except ImportError:
            print("[warn] onnxsim not installed; skipped simplification")

    if not args.no_verify:
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
            sample = torch.randn(1, 3, image_size, image_size)
            with torch.no_grad():
                reference = model(sample).cpu().numpy()
            produced = session.run([session.get_outputs()[0].name],
                                   {session.get_inputs()[0].name: sample.numpy()})[0]
            diff = float(np.abs(reference - produced).max())
            print("[check] max abs diff PyTorch vs ONNX = %.6f" % diff)
            if diff > 1e-3:
                print("[warn] large mismatch - verify preprocessing/ops before deploying")
        except ImportError:
            print("[check] onnxruntime not installed; skipped numeric check")


if __name__ == "__main__":
    main()
