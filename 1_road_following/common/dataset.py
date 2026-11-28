"""Dataset compatible with the NVIDIA ``XYDataset`` filename convention.

Images are stored as ``<data_dir>/<category>/<x>_<y>_<uuid>.jpg`` where x is the
horizontal pixel coordinate and y the vertical one. Targets are normalised to
[-1, 1] (x: -1 left / +1 right, y: -1 top / +1 bottom) exactly like the sample.
"""
import glob
import os
import uuid

import cv2
import numpy as np
import PIL.Image
import torch
import torch.utils.data


def xy_to_pixels(x, y, width, height):
    """Normalised [-1, 1] -> pixel coordinates."""
    return int(width * (float(x) / 2.0 + 0.5)), int(height * (float(y) / 2.0 + 0.5))


def pixels_to_xy(px, py, width, height):
    """Pixel coordinates -> normalised [-1, 1]."""
    return 2.0 * (float(px) / width - 0.5), 2.0 * (float(py) / height - 0.5)


def parse_filename(path):
    """Return ``(x, y, suffix)`` from a ``x_y_suffix.jpg`` filename."""
    parts = os.path.basename(path).rsplit(".", 1)[0].split("_")
    if len(parts) < 3:
        raise ValueError("expected <x>_<y>_<id>.jpg, got %s" % os.path.basename(path))
    return int(parts[0]), int(parts[1]), "_".join(parts[2:])


class XYDataset(torch.utils.data.Dataset):
    def __init__(self, directory, categories, transform=None, random_hflip=False):
        super(XYDataset, self).__init__()
        self.directory = str(directory)
        self.categories = list(categories)
        self.transform = transform
        self.random_hflip = random_hflip
        self.refresh()

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, idx):
        ann = self.annotations[idx]
        image = cv2.imread(ann["image_path"], cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("cannot read image: %s" % ann["image_path"])
        image = PIL.Image.fromarray(image)
        width, height = image.width, image.height
        if self.transform is not None:
            image = self.transform(image)

        x, y = pixels_to_xy(ann["x"], ann["y"], width, height)
        if self.random_hflip and float(np.random.random()) > 0.5:
            image = torch.from_numpy(image.numpy()[..., ::-1].copy())
            x = -x

        return image, ann["category_index"], torch.Tensor([x, y])

    def refresh(self):
        """Re-scan the dataset directory (sorted for reproducible splits)."""
        self.annotations = []
        for category_index, category in enumerate(self.categories):
            pattern = os.path.join(self.directory, category, "*.jpg")
            for image_path in sorted(glob.glob(pattern)):
                try:
                    x, y, _ = parse_filename(image_path)
                except ValueError as exc:
                    print("[dataset] skipping: %s" % exc)
                    continue
                self.annotations.append({
                    "image_path": image_path,
                    "category_index": category_index,
                    "category": category,
                    "x": x,
                    "y": y,
                })

    def save_entry(self, category, image, x, y):
        """Save a BGR frame with its click point; returns the written path."""
        category_dir = os.path.join(self.directory, category)
        os.makedirs(category_dir, exist_ok=True)
        height, width = image.shape[:2]
        px = int(np.clip(int(x), 0, width - 1))
        py = int(np.clip(int(y), 0, height - 1))
        filename = "%d_%d_%s.jpg" % (px, py, uuid.uuid1())
        image_path = os.path.join(category_dir, filename)
        if not cv2.imwrite(image_path, image):
            raise IOError("failed to write %s" % image_path)
        self.refresh()
        return image_path

    def delete_entry(self, image_path):
        os.remove(image_path)
        self.refresh()

    def get_count(self, category):
        return sum(1 for ann in self.annotations if ann["category"] == category)
