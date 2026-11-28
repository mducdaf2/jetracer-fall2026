"""Preprocessing shared by training and inference.

Important convention (inherited from the NVIDIA sample): camera images are BGR
numpy arrays, but PIL.fromarray() treats them as RGB. We keep that behaviour by
default so that training data and runtime frames are encoded *identically* to
``notebooks/utils.py`` in the original repo. Set ``bgr_to_rgb: true`` in the
config only if you also retrain with that flag enabled.
"""
import cv2
import numpy as np
import PIL.Image
import torchvision.transforms as transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class BgrToRgb(object):
    """Optional PIL transform that actually converts OpenCV BGR to RGB."""

    def __call__(self, image):
        array = np.array(image)
        if array.ndim < 3:
            return image
        return PIL.Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))


def build_transform(image_size=224, augment=False, color_jitter=0.0,
                    bgr_to_rgb=False):
    """Build the torchvision transform used for training/validation."""
    ops = []
    if bgr_to_rgb:
        ops.append(BgrToRgb())
    if augment and color_jitter > 0:
        hue = min(0.5, float(color_jitter) / 2.0)
        ops.append(transforms.ColorJitter(
            brightness=color_jitter, contrast=color_jitter,
            saturation=color_jitter, hue=hue))
    ops.extend([
        transforms.Resize((int(image_size), int(image_size))),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return transforms.Compose(ops)


def preprocess_for_inference(image, image_size=224, bgr_to_rgb=False, device=None):
    """BGR uint8 frame (H, W, 3) -> float tensor (1, 3, image_size, image_size)."""
    pil_image = PIL.Image.fromarray(image)
    tensor = build_transform(image_size, augment=False,
                             bgr_to_rgb=bgr_to_rgb)(pil_image)
    if device is not None:
        tensor = tensor.to(device)
    return tensor.unsqueeze(0)
