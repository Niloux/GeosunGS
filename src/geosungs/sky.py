"""Separate, fixed Gaussian hemisphere. Only SH colors are optimized."""

import math

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .optim import make_adam

SH_C0 = 0.28209479177387814
SKY_COLOR_MIN = 1.0 / 255.0


@torch.no_grad()
def clamp_sky_colors(params):
    """Project SH0 sky RGB to [1/255, 1] in-place, retaining Adam state.

    RGB = SH_C0 * DC + 0.5. Clamping directly in coefficient space avoids
    round-trip changes to colors already inside the permitted range.
    """
    if params["shN"].shape[1] != 0:
        raise ValueError("Sky color projection requires SH degree 0")
    params["sh0"].clamp_(min=(SKY_COLOR_MIN - 0.5) / SH_C0, max=0.5 / SH_C0)


def make_sky(scene, cfg, device, state=None):
    if not cfg.sky.enabled:
        return None, {}
    if cfg.model.sh_degree != 0:
        raise ValueError("Sky training requires model.sh_degree=0 for DC color projection")
    if state is None:
        n, radius = cfg.sky.points, cfg.sky.radius
        i = np.arange(n, dtype=np.float64)
        z = (i + 0.5) / n
        phi = i * math.pi * (3 - math.sqrt(5)) + np.random.default_rng(cfg.train.seed).uniform(
            0, 2 * math.pi
        )
        xy = np.sqrt(1 - z * z)
        directions = np.column_stack((xy * np.cos(phi), xy * np.sin(phi), z))
        axis = "xyz".index(cfg.sky.up_axis[1])
        directions[:, [axis, 2]] = directions[:, [2, axis]]
        if cfg.sky.up_axis[0] == "-":
            directions[:, axis] *= -1
        means = (directions * radius + scene.center).astype(np.float32)
        distances, _ = cKDTree(means).query(means, k=2, workers=-1)
        scales = distances[:, 1].clip(1e-6).astype(np.float32)
        state = {
            "means": torch.from_numpy(means),
            "scales": torch.from_numpy(np.log(scales))[:, None].repeat(1, 3),
            "quats": torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1),
            "opacities": torch.full(
                (n,), math.log(cfg.sky.initial_opacity / (1 - cfg.sky.initial_opacity))
            ),
            "sh0": torch.full((n, 1, 3), 0.5 / SH_C0),
            "shN": torch.zeros(n, (cfg.model.sh_degree + 1) ** 2 - 1, 3),
        }
    params = nn.ParameterDict(
        {k: nn.Parameter(v.to(device), requires_grad=k in ("sh0", "shN")) for k, v in state.items()}
    )
    clamp_sky_colors(params)
    optimizers = {
        k: make_adam([params[k]], lr=lr)
        for k, lr in (("sh0", cfg.sky.sh0_lr), ("shN", cfg.sky.shN_lr))
        if params[k].numel()
    }
    return params, optimizers
