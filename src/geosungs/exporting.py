"""SH0 Gaussian PLY export, without modifying checkpoint geometry or colors."""

import json
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData, PlyElement

from . import checkpoint


@torch.no_grad()
def export_params(params, path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    if params["shN"].shape[1] != 0:
        raise ValueError(
            "SH0 export requires an SH0 checkpoint; higher-order colors are not dropped"
        )
    count = len(params["means"])
    if count == 0:
        raise ValueError("No Gaussians selected for export")
    quats = params["quats"].detach().cpu()
    if (quats.norm(dim=-1) <= 1e-12).any():
        raise ValueError("Cannot export zero-length rotations")
    quats = torch.nn.functional.normalize(quats, dim=-1)
    columns = [
        params["means"].detach().cpu().numpy(),
        np.zeros((count, 3), np.float32),
        params["sh0"].detach().cpu().numpy()[:, 0],
        params["opacities"].detach().cpu().numpy().reshape(count, 1),
        params["scales"].detach().cpu().numpy(),
        quats.numpy(),
    ]
    data = np.concatenate(columns, axis=1)
    if not np.isfinite(data).all():
        raise ValueError("Cannot export nonfinite Gaussian parameters")
    names = ["x", "y", "z", "nx", "ny", "nz"] + [f"f_dc_{i}" for i in range(3)]
    names += ["opacity"] + [f"scale_{i}" for i in range(3)] + [f"rot_{i}" for i in range(4)]
    vertices = np.empty(count, dtype=[(name, "<f4") for name in names])
    for i, name in enumerate(names):
        vertices[name] = data[:, i]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        PlyData([PlyElement.describe(vertices, "vertex")], text=False, byte_order="<").write(
            temporary
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def export_checkpoint(source, destination, component="foreground", bounds=None):
    path = Path(destination)
    manifest = path.with_suffix(path.suffix + ".json")
    if path.exists() or manifest.exists():
        raise FileExistsError(path)
    saved = checkpoint.load(source)
    if component not in ("foreground", "sky", "combined"):
        raise ValueError("Unknown export component")
    models = []
    if component in ("foreground", "combined"):
        models.append(saved["params"])
    if component in ("sky", "combined"):
        if saved.get("sky") is None:
            raise ValueError("Checkpoint has no sky model")
        models.append(saved["sky"])
    values = {k: torch.cat([m[k] for m in models]) for k in models[0]}
    original_count = len(values["means"])
    if bounds is not None:
        box = torch.tensor(bounds, dtype=values["means"].dtype)
        if box.shape != (6,) or not torch.isfinite(box).all() or not (box[:3] < box[3:]).all():
            raise ValueError("bounds require finite min XYZ < max XYZ")
        selected = ((values["means"] >= box[:3]) & (values["means"] <= box[3:])).all(-1)
        values = {k: v[selected] for k, v in values.items()}
    export_params(values, path)
    manifest.write_text(
        json.dumps(
            {
                "checkpoint": str(Path(source).resolve()),
                "step": saved["step"],
                "component": component,
                "sh_degree": 0,
                "bounds": bounds,
                "original_count": original_count,
                "count": len(values["means"]),
                "appearance_baked": False,
            },
            indent=2,
        )
    )
