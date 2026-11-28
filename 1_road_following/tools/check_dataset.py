"""Print dataset statistics and save an annotated contact sheet.

Example:
    python tools/check_dataset.py --output runs/dataset_preview.jpg
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path  # noqa: E402
from common.dataset import parse_filename  # noqa: E402
from common.utils import ensure_dir  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--limit", type=int, default=40, help="max images per category")
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--thumb", type=int, default=160)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    dataset_dir = resolve_path(args.dataset_dir or cfg.get("dataset_dir", "data"))
    output = resolve_path(args.output or "runs/dataset_preview.jpg")
    ensure_dir(os.path.dirname(str(output)))
    categories = cfg.get("categories", ["apex"])

    tiles = []
    for category in categories:
        paths = sorted(glob.glob(os.path.join(str(dataset_dir), category, "*.jpg")))
        valid, bad = 0, 0
        for path in paths[:args.limit]:
            try:
                x, y, _ = parse_filename(path)
            except ValueError:
                bad += 1
                continue
            image = cv2.imread(path, cv2.IMREAD_COLOR)
            if image is None:
                bad += 1
                continue
            valid += 1
            thumb = cv2.resize(image, (args.thumb, args.thumb))
            height, width = image.shape[:2]
            cx = int(x * args.thumb / width)
            cy = int(y * args.thumb / height)
            cv2.circle(thumb, (cx, cy), 6, (0, 0, 255), 2)
            cv2.putText(thumb, "%s %d,%d" % (category, x, y), (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1, cv2.LINE_AA)
            tiles.append(thumb)
        print("[dataset] %-12s %4d images (%d unreadable/bad name), showing %d"
              % (category, len(paths), bad, valid))

    if not tiles:
        print("[warn] no images to preview")
        return

    cols = max(1, args.cols)
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * args.thumb, cols * args.thumb, 3), dtype="uint8")
    for i, tile in enumerate(tiles):
        row, col = divmod(i, cols)
        sheet[row * args.thumb:(row + 1) * args.thumb,
              col * args.thumb:(col + 1) * args.thumb] = tile
    if not cv2.imwrite(str(output), sheet):
        raise IOError("failed to write %s" % output)
    print("[done] contact sheet: %s (%dx%d tiles)" % (output, cols, rows))


if __name__ == "__main__":
    main()
