"""COLMAP ingestion; preserve world coordinates and native camera distortion."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .config import DataConfig
from .progress import logger, progress, stage


@dataclass
class Camera:
    K: np.ndarray
    width: int
    height: int
    model: str
    radial: np.ndarray | None = None
    tangential: np.ndarray | None = None


def camera_from_colmap(camera, factor: int) -> Camera:
    name = camera.model.name
    p = np.asarray(camera.params)
    if name in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx, cx, cy = p[:3]
        fy = fx
        distortion = p[3:]
    elif name in ("PINHOLE", "OPENCV", "OPENCV_FISHEYE"):
        fx, fy, cx, cy = p[:4]
        distortion = p[4:]
    else:
        raise ValueError(f"Unsupported COLMAP camera {name}; convert explicitly before training")
    w, h = max(1, camera.width // factor), max(1, camera.height // factor)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)
    K[0] *= w / camera.width
    K[1] *= h / camera.height
    radial = tangential = None
    if name == "OPENCV_FISHEYE":
        radial = distortion.astype(np.float32)
    elif len(distortion):
        radial = np.zeros(6, dtype=np.float32)
        radial[: min(2, len(distortion))] = distortion[:2]
        if name == "OPENCV":
            tangential = distortion[2:4].astype(np.float32)
    return Camera(K, w, h, "fisheye" if name == "OPENCV_FISHEYE" else "pinhole", radial, tangential)


def fov_mask(camera: Camera, fov: float) -> np.ndarray:
    if camera.model != "fisheye":
        return np.ones((camera.height, camera.width), dtype=bool)
    yy, xx = np.mgrid[: camera.height, : camera.width]
    # Rasterizer rays pass through pixel centers.
    pixels = np.stack((xx + 0.5, yy + 0.5), -1).astype(np.float64).reshape(-1, 1, 2)
    rays = cv2.fisheye.undistortPoints(
        pixels, camera.K.astype(np.float64), camera.radial.astype(np.float64)
    ).reshape(-1, 2)
    theta = np.arctan(np.linalg.norm(rays, axis=-1))
    valid = np.isfinite(rays).all(-1) & (theta <= np.deg2rad(fov / 2))
    # OpenCV returns a large sentinel for inverse-projection failures.
    valid &= (np.abs(rays) < 1e5).all(-1)
    return valid.reshape(camera.height, camera.width)


def resolve_mask_path(root: Path, image_name: str) -> Path:
    """Accept both stem.png and original-extension.png, preserving subdirectories."""
    base = root / image_name
    candidates = list(dict.fromkeys((base.with_suffix(".png"), Path(str(base) + ".png"))))
    matches = [path for path in candidates if path.is_file()]
    if len(matches) > 1:
        raise ValueError(
            f"Ambiguous mask for {image_name}; both naming variants exist: "
            + ", ".join(map(str, matches))
        )
    if not matches:
        raise FileNotFoundError(
            f"Mask missing for {image_name}; tried: " + ", ".join(map(str, candidates))
        )
    return matches[0]


class Scene:
    def __init__(self, cfg: DataConfig):
        import pycolmap

        self.cfg = cfg
        self.root = Path(cfg.path)
        model = self.root / cfg.sparse
        if not model.is_dir():
            raise FileNotFoundError(f"COLMAP model directory missing: {model}")
        with stage(f"读取 COLMAP 模型 {model}"):
            reconstruction = pycolmap.Reconstruction(str(model))
        self.cameras = {
            key: camera_from_colmap(cam, cfg.downsample)
            for key, cam in reconstruction.cameras.items()
        }
        self.records = []
        self.sky_paths = {}
        for img in progress(
            sorted(reconstruction.images.values(), key=lambda x: x.name),
            desc="索引图像与掩码",
            unit="张",
        ):
            path = self.root / cfg.images / img.name
            if not path.is_file():
                raise FileNotFoundError(path)
            mask = None
            if cfg.masks:
                mask = resolve_mask_path(self.root / cfg.masks, img.name)
            if cfg.sky_masks:
                sky_path = resolve_mask_path(self.root / cfg.sky_masks, img.name)
                self.sky_paths[img.name] = sky_path
            view = np.eye(4, dtype=np.float32)
            view[:3] = img.cam_from_world().matrix()
            self.records.append((img.name, img.camera_id, path, mask, view))
        if not self.records:
            raise ValueError("COLMAP reconstruction has no registered images")
        points = list(reconstruction.points3D.values())
        self.points = np.array([p.xyz for p in points], dtype=np.float32).reshape(-1, 3)
        self.colors = np.array([p.color for p in points], dtype=np.float32).reshape(-1, 3) / 255
        if not np.isfinite(self.points).all():
            raise ValueError("Non-finite COLMAP points")
        self.train_ids = [
            i
            for i in range(len(self.records))
            if not cfg.use_test_split or cfg.test_every == 0 or i % cfg.test_every != 0
        ]
        self.eval_ids = [
            i for i in range(len(self.records)) if cfg.test_every == 0 or i % cfg.test_every == 0
        ]
        if not self.train_ids:
            raise ValueError("Split leaves no training views; set data.test_every=0 or add views")
        self.eval_split = "val" if cfg.use_test_split and cfg.test_every else "train"
        centers = np.array([-r[4][:3, :3].T @ r[4][:3, 3] for r in self.records])
        self.center = centers.mean(0).astype(np.float32)
        self.camera_centers = centers
        self.scale = max(float(np.linalg.norm(centers - centers.mean(0), axis=1).max()), 1e-3)
        with stage(f"计算相机有效视域（鱼眼 FOV={cfg.fisheye_fov}°）"):
            self.masks = {key: fov_mask(cam, cfg.fisheye_fov) for key, cam in self.cameras.items()}
        logger.info("图像索引完成 | 共 %s 张", len(self.records))

    def load_masks(self, index: int, *, include_sky=True):
        """Read only resized masks, sharing exactly the training validity rules."""
        name, camera_id, _, mask_path, _ = self.records[index]
        cam = self.cameras[camera_id]
        valid = self.masks[camera_id].copy()
        if mask_path:
            with Image.open(mask_path) as image:
                valid &= (
                    np.array(
                        image.convert("L").resize((cam.width, cam.height), Image.Resampling.NEAREST)
                    )
                    > 0
                )
        if not valid.any():
            raise ValueError(f"No valid pixels: {name}")
        sky = None
        if include_sky and name in self.sky_paths:
            with Image.open(self.sky_paths[name]) as image:
                sky = (
                    np.array(
                        image.convert("L").resize((cam.width, cam.height), Image.Resampling.NEAREST)
                    )
                    > 0
                )
            sky &= valid
        return valid, sky

    def load(self, index: int, device="cpu", compact=False) -> dict:
        name, camera_id, path, _, view = self.records[index]
        cam = self.cameras[camera_id]
        with Image.open(path) as image:
            pixels = np.array(
                image.convert("RGB").resize((cam.width, cam.height), Image.Resampling.LANCZOS)
            )
        valid, sky = self.load_masks(index)
        return {
            "sky_mask": None if sky is None else torch.tensor(sky, device=device),
            "name": name,
            "camera": cam,
            "viewmat": torch.tensor(view, device=device)[None],
            "camera_center": torch.tensor(self.camera_centers[index], device=device),
            "K": torch.tensor(cam.K, device=device)[None],
            "pixels": (
                torch.from_numpy(pixels)
                if compact
                else torch.tensor(pixels, device=device, dtype=torch.float32) / 255
            ),
            "mask": torch.tensor(valid, device=device),
        }

    def manifest(self):
        return {
            "train": [self.records[i][0] for i in self.train_ids],
            self.eval_split + "_eval": [self.records[i][0] for i in self.eval_ids],
            "initialization": getattr(self, "initialization", None),
            "appearance": getattr(self, "appearance_mapping", None),
            "points": len(self.points),
            "scene_scale": self.scale,
            "cameras": {
                str(k): {
                    "model": c.model,
                    "width": c.width,
                    "height": c.height,
                    "K": c.K.tolist(),
                    "radial": None if c.radial is None else c.radial.tolist(),
                }
                for k, c in self.cameras.items()
            },
        }
