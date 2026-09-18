"""Versioned, atomic checkpoints. Load only trusted checkpoints (pickle)."""

import random
from pathlib import Path

import numpy as np
import torch

from . import GSPLAT_REVISION


def save(
    path,
    *,
    params,
    optimizers,
    strategy_state,
    step,
    cfg,
    scene_scale,
    sampler,
    sky=None,
    sky_optimizers=None,
    initialization=None,
    appearance=None,
):
    payload = {
        "format_version": 3,
        "gsplat_revision": GSPLAT_REVISION,
        "step": step,
        "config": cfg.to_dict(),
        "scene_scale": scene_scale,
        "params": params.state_dict(),
        "optimizers": {k: v.state_dict() for k, v in optimizers.items()},
        "sky": None if sky is None else sky.state_dict(),
        "sky_optimizers": {k: v.state_dict() for k, v in (sky_optimizers or {}).items()},
        "initialization": initialization,
        "appearance": None if appearance is None else appearance.snapshot(),
        "strategy_state": strategy_state,
        "sampler": sampler.get_state(),
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("format_version") not in (1, 2, 3)
        or payload.get("gsplat_revision") != GSPLAT_REVISION
    ):
        raise ValueError("Checkpoint format or gsplat revision does not match this framework")
    return payload


def restore_rng(payload, sampler):
    rng = payload["rng"]
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    torch.cuda.set_rng_state_all(rng["cuda"])
    sampler.set_state(payload["sampler"])
