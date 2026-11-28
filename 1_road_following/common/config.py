"""Config loading helpers.

Every path inside ``configs/*.json`` is resolved relative to this project root,
so the same config works on the PC (train/export) and on the Jetson (runtime).
"""
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.json"


def load_config(path=None):
    """Load a JSON config. ``path=None`` loads configs/default.json."""
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path
    with cfg_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(value):
    """Turn a config path into an absolute path (relative to project root)."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def get(cfg, *keys, default=None):
    """Safe nested lookup: get(cfg, 'train', 'epochs', default=20)."""
    current = cfg
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current
