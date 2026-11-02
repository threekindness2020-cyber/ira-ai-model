"""Safe, crash-resistant persistence for PyTorch checkpoints.

Checkpoints are data, not executable Python.  Loading with ``weights_only=True`` prevents
arbitrary pickle globals from being evaluated, and atomic replacement ensures an interrupted
write never destroys the last known-good checkpoint.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import torch


def atomic_torch_save(payload: Any, path: str | os.PathLike[str]) -> None:
    """Save a checkpoint atomically in the destination directory.

    Writing the temporary file beside the destination keeps ``os.replace`` on one filesystem,
    where replacement is atomic.  The temporary is cleaned up if serialization fails.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(fd)
    try:
        torch.save(payload, temporary)
        # Flush file contents before publishing the new checkpoint name.
        with open(temporary, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass


def safe_torch_load(
    path: str | os.PathLike[str], *, map_location: str | torch.device = "cpu"
) -> Any:
    """Load tensor/primitive checkpoints without enabling pickle code execution."""
    return torch.load(path, map_location=map_location, weights_only=True)
