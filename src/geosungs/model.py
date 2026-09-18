"""Gaussian parameters follow gsplat's log-scale/logit-opacity conventions."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from .config import ModelConfig, TrainConfig
from .optim import make_adam
from .progress import stage


def initialize(points: np.ndarray, colors: np.ndarray, cfg: ModelConfig, device, init_cfg=None):
    with stage(f"计算初始 KNN 尺度（{len(points):,} 点）"):
        distances, _ = cKDTree(points).query(points, k=4, workers=-1)
    scales = np.sqrt(np.mean(distances[:, 1:] ** 2, axis=1)).clip(1e-7)
    n = len(points)
    quats = torch.zeros(n, 4, device=device)
    quats[:, 0] = 1
    values = {
        "means": torch.tensor(points, device=device),
        "scales": torch.tensor(np.log(scales), dtype=torch.float32, device=device)[:, None].repeat(
            1, 3
        ),
        "quats": quats,
        "opacities": torch.full(
            (n,), float(np.log(cfg.initial_opacity / (1 - cfg.initial_opacity))), device=device
        ),
        "sh0": (torch.tensor(colors, device=device)[:, None] - 0.5) / 0.28209479177387814,
        "shN": torch.zeros(n, (cfg.sh_degree + 1) ** 2 - 1, 3, device=device),
    }
    priors = None
    if init_cfg is not None:
        if init_cfg.pca:
            from .initialization import surface_initialization

            actual_scales, rotations, priors = surface_initialization(points, init_cfg)
            values["scales"] = torch.tensor(np.log(actual_scales), device=device)
            values["quats"] = torch.tensor(rotations, device=device)
        else:
            values["scales"] += np.log(init_cfg.scale)
    params = nn.ParameterDict({k: nn.Parameter(v) for k, v in values.items()})
    return (params, priors) if init_cfg is not None else params


def make_optimizers(params, cfg: TrainConfig, scene_scale: float):
    rates = {
        "means": cfg.means_lr * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    return {k: make_adam([v], lr=rates[k]) for k, v in params.items()}
