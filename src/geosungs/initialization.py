"""LiDAR input and chunked surface initialization, with no coordinate normalization."""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .progress import logger, progress, stage


def read_lidar(path):
    from plyfile import PlyData

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    ply = PlyData.read(path)
    if "vertex" not in ply:
        raise ValueError(f"No vertex element in {path}")
    v = ply["vertex"].data
    names = v.dtype.names
    if not all(k in names for k in ("x", "y", "z", "red", "green", "blue")):
        raise ValueError("LiDAR PLY requires x/y/z and red/green/blue; colorize it before training")
    # Require standard uint8 RGB: don't guess whether floating colors mean [0,1] or [0,255].
    if any(v[k].dtype != np.uint8 for k in ("red", "green", "blue")):
        raise ValueError("LiDAR RGB properties must be uchar/uint8 in [0,255]")
    points = np.column_stack([v[k] for k in ("x", "y", "z")]).astype(np.float32)
    colors = np.column_stack([v[k] for k in ("red", "green", "blue")]).astype(np.float32) / 255
    if len(points) < 4 or not np.isfinite(points).all():
        raise ValueError("LiDAR needs at least four finite XYZ points")
    return points, colors


def prepare_points(scene, cfg):
    if cfg.init.source == "lidar":
        path = (scene.root / Path(cfg.init.lidar_path).expanduser()).resolve()
        scene.points, scene.colors = read_lidar(path)
        source = str(path)
    else:
        source = str(scene.root / cfg.data.sparse)
    if len(scene.points) < 4:
        raise ValueError(
            "SfM initialization requires at least four COLMAP points; use LiDAR if absent"
        )
    scene.initialization = {
        "source": cfg.init.source,
        "path": source,
        "points": len(scene.points),
        "pca": cfg.init.pca,
    }
    return scene.initialization


def surface_initialization(points, cfg):
    """Return actual scales, wxyz rotations and static LiDAR surface attributes.

    Neighbor queries and covariance matrices are chunked; memory is O(N + chunk*k).
    Degenerate/nonplanar neighborhoods retain isotropic scales and identity rotation.
    """
    n = len(points)
    with stage(f"PCA 构建 KDTree（{n:,} 点）"):
        tree = cKDTree(points)
    scales = np.empty((n, 3), np.float32)
    quats = np.zeros((n, 4), np.float32)
    quats[:, 0] = 1
    priors = {
        k: np.empty((n, 3) if k in ("centroids", "normals") else n, np.float32)
        for k in ("centroids", "normals", "confidence", "radius")
    }
    accepted = np.zeros(n, bool)
    eps = np.finfo(np.float32).eps
    for start in progress(range(0, n, cfg.chunk_size), desc="LiDAR KNN-PCA", unit="块"):
        end = min(n, start + cfg.chunk_size)
        distances, indices = tree.query(points[start:end], k=min(cfg.neighbors, n), workers=-1)
        neighbors = points[indices].astype(np.float64)
        centers = neighbors.mean(1)
        delta = neighbors - centers[:, None]
        eigenvalues, vectors = np.linalg.eigh(
            delta.transpose(0, 2, 1) @ delta / (neighbors.shape[1] - 1)
        )
        eigenvalues = eigenvalues.clip(0)
        a, b, c = eigenvalues.T
        planarity = (b - a) / c.clip(eps)
        curvature = a / eigenvalues.sum(1).clip(eps)
        valid = (planarity >= cfg.planarity) & (curvature <= cfg.curvature) & (b > eps)
        rotation = vectors[:, :, ::-1].copy()
        rotation[np.linalg.det(rotation) < 0, :, 0] *= -1
        q = Rotation.from_matrix(rotation).as_quat()[:, [3, 0, 1, 2]]
        base = (np.sqrt(np.mean(distances[:, 1:4] ** 2, axis=1)) * cfg.scale).clip(1e-6)
        geometric = np.sqrt(np.sqrt(b.clip(eps) * c.clip(eps)))
        surface_scales = np.stack(
            (
                base * (np.sqrt(c.clip(eps)) / geometric).clip(0.5, 2),
                base * (np.sqrt(b.clip(eps)) / geometric).clip(0.5, 2),
                base * cfg.normal_scale,
            ),
            -1,
        ).clip(1e-6)
        scales[start:end] = np.where(valid[:, None], surface_scales, base[:, None])
        quats[start:end][valid] = q[valid]
        accepted[start:end] = valid
        priors["centroids"][start:end] = centers
        priors["normals"][start:end] = rotation[:, :, 2]
        priors["radius"][start:end] = distances[:, -1].clip(1e-6)
        score = ((planarity - cfg.planarity) / max(1 - cfg.planarity, eps)).clip(0, 1)
        curve_score = (
            (1 - curvature / cfg.curvature).clip(0, 1) if cfg.curvature else (curvature == 0)
        )
        priors["confidence"][start:end] = np.where(valid, score * curve_score, 0)
    logger.info(
        "PCA 完成 | 接受=%s / %s | 其余保留各向同性初始化", f"{int(accepted.sum()):,}", f"{n:,}"
    )
    priors["accepted"] = accepted
    return scales, quats, priors
