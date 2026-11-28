"""Collect labelled frames live on the Jetson using a mouse click.

Controls:
    left click  save frame with apex at the clicked pixel
    q / ESC     quit
    c           clear the green confirmation marker
    +/-         switch category (when several categories exist)

Requires a display for the OpenCV window (use ``ssh -X`` when remote), or run the
widget-based notebook instead (see README).
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path, get  # noqa: E402
from common.dataset import XYDataset  # noqa: E402

WINDOW = "collect (click apex, q to quit)"


class LiveCollector(object):
    def __init__(self, dataset, categories):
        self.dataset = dataset
        self.categories = list(categories)
        self.category_index = 0
        self.frame = None
        self.mark = None
        self.mark_until = 0.0

    @property
    def category(self):
        return self.categories[self.category_index]

    def cycle_category(self, step):
        self.category_index = (self.category_index + step) % len(self.categories)
        self.mark = None

    def on_click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or self.frame is None:
            return
        height, width = self.frame.shape[:2]
        px = int(np.clip(x, 0, width - 1))
        py = int(np.clip(y, 0, height - 1))
        path = self.dataset.save_entry(self.category, self.frame.copy(), px, py)
        self.mark = (px, py)
        self.mark_until = time.time() + 0.4
        print("[saved] %s (%d, %d) total=%d" % (
            os.path.basename(path), px, py, self.dataset.get_count(self.category)))

    def draw(self, frame):
        if self.mark is not None and time.time() < self.mark_until:
            frame = cv2.circle(frame.copy(), self.mark, 8, (0, 255, 0), 2)
        hud = [
            "category: %s   count: %d" % (self.category, self.dataset.get_count(self.category)),
            "click=save  +/-=category  c=clear  q=quit",
        ]
        for i, text in enumerate(hud):
            cv2.putText(frame, text, (8, 18 + i * 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 255), 1, cv2.LINE_AA)
        return frame


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--category", default=None)
    parser.add_argument("--camera", default=None, choices=["csi", "usb", "cv2"])
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    categories = list(cfg.get("categories", ["apex"]))
    dataset_dir = resolve_path(args.dataset_dir or cfg.get("dataset_dir", "data"))
    ccfg = cfg.get("camera", {})
    kind = args.camera or get(cfg, "camera", "kind", default="csi")
    width = args.width or int(get(cfg, "camera", "width", default=224))
    height = args.height or int(get(cfg, "camera", "height", default=224))
    fps = args.fps or int(get(cfg, "camera", "fps", default=30))

    dataset = XYDataset(dataset_dir, categories, transform=None, random_hflip=False)
    collector = LiveCollector(dataset, categories)
    if args.category:
        if args.category not in categories:
            raise ValueError("category %s not in config %s" % (args.category, categories))
        collector.category_index = categories.index(args.category)

    sys.path.insert(0, os.path.join(PROJECT_ROOT, "runtime"))
    from camera import Camera  # noqa: E402

    camera = Camera(kind=kind, width=width, height=height, fps=fps,
                    index=int(get(cfg, "camera", "index", default=0)))
    print("[camera] %s %dx%d -> %s" % (kind, width, height, dataset_dir))
    cv2.namedWindow(WINDOW)
    cv2.setMouseCallback(WINDOW, collector.on_click)

    try:
        while True:
            frame = camera.read()
            if frame is None:
                print("[warn] empty frame")
                continue
            collector.frame = frame
            cv2.imshow(WINDOW, collector.draw(frame.copy()))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("+"):
                collector.cycle_category(1)
            elif key == ord("-"):
                collector.cycle_category(-1)
            elif key == ord("c"):
                collector.mark = None
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print("[done] total images: %s" % {c: dataset.get_count(c) for c in categories})


if __name__ == "__main__":
    main()
