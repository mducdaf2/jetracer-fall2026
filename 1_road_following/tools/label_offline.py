"""Review / fix apex labels on images already saved on disk.

Controls:
    left click   move the apex and rename ``x_y_id.jpg`` accordingly
    n / space    next image        p  previous image
    d            delete current image (press twice to confirm)
    r            reload directory  q  save & quit
"""
import argparse
import glob
import os
import sys
import uuid

import cv2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config, resolve_path  # noqa: E402
from common.dataset import parse_filename  # noqa: E402

WINDOW = "label offline (click=move, n/p=navigate, d=delete, q=quit)"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--dataset-dir", default=None)
    parser.add_argument("--category", default="apex")
    parser.add_argument("--max-width", type=int, default=960)
    return parser.parse_args()


def load_entries(directory):
    entries = []
    for path in sorted(glob.glob(os.path.join(directory, "*.jpg"))):
        try:
            x, y, suffix = parse_filename(path)
        except ValueError as exc:
            print("[skip] %s" % exc)
            continue
        entries.append({"path": path, "x": x, "y": y, "suffix": suffix})
    return entries


def rename_entry(entry, x, y):
    if entry["x"] == x and entry["y"] == y:
        return
    new_name = "%d_%d_%s.jpg" % (x, y, entry["suffix"] or uuid.uuid1())
    new_path = os.path.join(os.path.dirname(entry["path"]), new_name)
    if new_path == entry["path"]:
        return
    os.replace(entry["path"], new_path)
    entry["path"] = new_path
    entry["x"], entry["y"] = x, y
    print("[moved] -> %s" % new_name)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    directory = resolve_path(args.dataset_dir or cfg.get("dataset_dir", "data"))
    category_dir = os.path.join(str(directory), args.category)
    if not os.path.isdir(category_dir):
        raise RuntimeError("folder not found: %s" % category_dir)

    entries = load_entries(category_dir)
    if not entries:
        raise RuntimeError("no valid images in %s" % category_dir)

    cv2.namedWindow(WINDOW)
    index = 0
    pending_delete = None
    state = {"index": index, "entries": entries, "scale_x": 1.0, "scale_y": 1.0}

    def on_click(event, cx, cy, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        entry = state["entries"][state["index"]]
        x = int(round(cx * state["scale_x"]))
        y = int(round(cy * state["scale_y"]))
        image = cv2.imread(entry["path"], cv2.IMREAD_COLOR)
        if image is None:
            return
        height, width = image.shape[:2]
        x = int(max(0, min(width - 1, x)))
        y = int(max(0, min(height - 1, y)))
        rename_entry(entry, x, y)

    cv2.setMouseCallback(WINDOW, on_click)
    print("[label] %d images in %s" % (len(entries), category_dir))

    while True:
        state["index"] = index % len(entries)
        entry = entries[state["index"]]
        image = cv2.imread(entry["path"], cv2.IMREAD_COLOR)
        if image is None:
            print("[warn] unreadable, skipping: %s" % entry["path"])
            entries.pop(state["index"])
            if not entries:
                break
            index = min(index, len(entries) - 1)
            continue

        height, width = image.shape[:2]
        scale = min(1.0, float(args.max_width) / width)
        state["scale_x"] = state["scale_y"] = 1.0 / scale if scale > 0 else 1.0
        shown = cv2.resize(image, (int(width * scale), int(height * scale))) if scale < 1.0 else image.copy()
        point = (int(entry["x"] * scale), int(entry["y"] * scale))
        cv2.circle(shown, point, 8, (0, 0, 255), 2)
        cv2.line(shown, (point[0] - 12, point[1]), (point[0] + 12, point[1]), (0, 0, 255), 1)
        cv2.line(shown, (point[0], point[1] - 12), (point[0], point[1] + 12), (0, 0, 255), 1)
        cv2.putText(shown, "%d/%d  (%d,%d)  %s" % (index + 1, len(entries), entry["x"],
                                                   entry["y"], os.path.basename(entry["path"])),
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        hint = "click=move  n=next  p=prev  d=delete  q=quit"
        cv2.putText(shown, hint, (8, shown.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (0, 255, 255), 1, cv2.LINE_AA)
        if pending_delete == index:
            cv2.putText(shown, "press d again to DELETE", (8, 42),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.imshow(WINDOW, shown)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key in (ord("n"), 32):
            index += 1
            pending_delete = None
        elif key == ord("p"):
            index = max(0, index - 1)
            pending_delete = None
        elif key == ord("d"):
            if pending_delete == index:
                os.remove(entry["path"])
                print("[deleted] %s" % entry["path"])
                entries.pop(state["index"])
                if not entries:
                    break
                index = min(index, len(entries) - 1)
                pending_delete = None
            else:
                pending_delete = index
        elif key == ord("r"):
            entries = load_entries(category_dir)
            state["entries"] = entries
            index = 0
            if not entries:
                break
            pending_delete = None

    cv2.destroyAllWindows()
    print("[done] %d images remain in %s" % (len(entries), category_dir))


if __name__ == "__main__":
    main()
