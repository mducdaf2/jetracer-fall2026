"""Small utilities shared by training, export and runtime."""
import os
import random

import numpy as np
import torch


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device(name="auto"):
    """Resolve a torch device; 'auto' picks CUDA when available."""
    if name in (None, "", "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def ensure_dir(path):
    os.makedirs(str(path), exist_ok=True)
    return path


def load_checkpoint(model, path, map_location="cpu"):
    """Load a state_dict from either a raw dict or our checkpoint wrapper.

    Also strips 'module.' (DataParallel) and 'model.' prefixes if present.
    Returns the checkpoint metadata dict (without weights).
    """
    obj = torch.load(str(path), map_location=map_location)
    if isinstance(obj, dict) and "model_state_dict" in obj:
        state = obj["model_state_dict"]
        meta = dict(obj)
        meta.pop("model_state_dict")
    else:
        state = obj
        meta = {}

    cleaned = {}
    for key, value in state.items():
        new_key = key
        if new_key.startswith("module."):
            new_key = new_key[len("module."):]
        if new_key.startswith("model."):
            new_key = new_key[len("model."):]
        cleaned[new_key] = value

    model.load_state_dict(cleaned)
    return meta
