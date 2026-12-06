"""Single place that loads checkpoints, so the unsafe pickle path is not scattered."""
import pickle
from pathlib import Path
import warnings

import torch


def load_checkpoint(path, map_location="cpu"):
    """Load a checkpoint, preferring the non-executing ``weights_only`` path."""
    path = Path(path)
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except (RuntimeError, pickle.UnpicklingError, ValueError, EOFError) as exc:
        msg = f"weights_only=True failed for {path.name} ({exc}); retrying in compatibility mode (weights_only=False)"
        warnings.warn(msg, RuntimeWarning, stacklevel=2)
        print(f"  {msg}", flush=True)
        return torch.load(path, map_location=map_location, weights_only=False)
