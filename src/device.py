"""Single source of truth for the compute device. Auto-detects CUDA, with an
env override (V2_DEVICE=cpu|cuda)."""

import os


def get_device() -> str:
    override = os.environ.get("V2_DEVICE")
    if override:
        return override
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"
