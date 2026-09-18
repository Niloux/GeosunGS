"""Strict, serializable configuration. Relative paths use the YAML's directory."""

import logging
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml


@dataclass
class DataConfig:
    path: str = ""
    images: str = "images"
    sparse: str = "sparse/0"
    sky_masks: str | None = None
    masks: str | None = None  # Same relative name: stem.png or original-extension.png.
    downsample: int = 1
    test_every: int = 8  # 0: all-view training, evaluation is explicitly train-split.
    use_test_split: bool = True  # False: train on all views, evaluate every test_every views.
    fisheye_fov: float = 160.0
    workers: int = 2  # CPU decode threads; 0 keeps synchronous loading.
    prefetch: int = 4  # Bounded number of queued images.
    gpu_prefetch: int = 2  # GPU-ready queue; one additional slot for the active image.


@dataclass
class ModelConfig:
    sh_degree: int = 0  # Project default: DC color only for foreground and sky.
    sh_interval: int = 1000
    initial_opacity: float = 0.1


@dataclass
class InitConfig:
    source: str = "sfm"
    lidar_path: str = "lidar.ply"  # Relative to data.path, or absolute.
    pca: bool = False
    neighbors: int = 24
    normal_scale: float = 0.25
    planarity: float = 0.30
    curvature: float = 0.10
    scale: float = 1.0
    chunk_size: int = 65536


@dataclass
class SkyConfig:
    enabled: bool = False
    points: int = 100000
    radius: float = 10000.0  # World units, centered on the mean camera center.
    up_axis: str = "+z"
    initial_opacity: float = 0.7
    sh0_lr: float = 2.5e-3
    shN_lr: float = 1.25e-4
    alpha_weight: float = 0.1


@dataclass
class AppearanceConfig:
    mode: str = "off"  # off / global / global_local
    lr: float = 0.002
    grid_lr: float = 0.002
    grid_shape: list[int] = field(default_factory=lambda: [16, 16, 8])
    grid_start: int = 1000  # Zero-based training step.
    warmup: int = 500
    tv_weight: float = 10.0
    camera_groups: dict[str, str] = field(default_factory=dict)  # Optional full camera_id map.
    eval_train_views: int = 8  # Additional fixed training-view sample when holding out validation.


@dataclass
class EvalConfig:
    lpips: bool = True
    artifacts: bool = True
    artifact_views: int = 0  # 0: all evaluated views; positive: evenly spaced preview limit.
    artifact_queue: int = 2
    artifact_workers: int = 2
    png_compress_level: int = 1  # Lossless; lower compression trades disk space for CPU time.
    depth_max: float = 100.0


@dataclass
class TrainConfig:
    steps: int = 30000
    seed: int = 42
    strategy: str = "default"
    eval3d: bool = False
    means_lr: float = 1.6e-4
    means_lr_final: float = 1.6e-6
    ssim_weight: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    refine_start: int = 500
    refine_stop: int = 15000
    refine_every: int = 100
    max_gaussians: int = 1000000  # MCMC and ADC; DefaultStrategy has no hard cap.
    # ADC only (train.strategy=adc), defaults from 3dgrut's GSStrategy.
    clone_grad_threshold: float = 2e-4
    split_grad_threshold: float = 2e-4
    relative_size_threshold: float = 0.01  # Larger than this * scene scale: split, else clone.
    prune_opacity: float = 0.005
    reset_every: int = 3000
    reset_opacity: float = 0.01
    distance_weighted_grad: bool = True  # Weight the densify gradient by camera distance.
    # ADC screen-size branch, following gsplat's DefaultStrategy; 0 disables it.
    grow_scale2d: float = 0.05
    prune_scale2d: float = 0.15
    refine_scale2d_stop_iter: int = 0
    eval_steps: list[int] = field(default_factory=lambda: [7000, 30000])
    save_steps: list[int] = field(default_factory=lambda: [7000, 30000])  # .pt + foreground PLY
    log_every: int = 100


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    init: InitConfig = field(default_factory=InitConfig)
    sky: SkyConfig = field(default_factory=SkyConfig)
    appearance: AppearanceConfig = field(default_factory=AppearanceConfig)
    evaluation: EvalConfig = field(default_factory=EvalConfig)
    output: str = "runs/baseline"

    def to_dict(self):
        return asdict(self)

    def validate(self):
        # Reject bool-as-int and quoted numeric values before constructing tensors.
        for section in (
            self.data,
            self.model,
            self.train,
            self.init,
            self.sky,
            self.appearance,
            self.evaluation,
        ):
            for f in fields(section):
                value = getattr(section, f.name)
                if f.type is int and type(value) is not int:
                    raise ValueError(f"{f.name} must be an integer")
                if f.type is bool and type(value) is not bool:
                    raise ValueError(f"{f.name} must be a boolean")
                if f.type is float and (
                    type(value) not in (int, float) or not math.isfinite(value)
                ):
                    raise ValueError(f"{f.name} must be a finite number")
        if not isinstance(self.data.path, str) or not self.data.path:
            raise ValueError("data.path is required")
        for key in ("images", "sparse"):
            value = getattr(self.data, key)
            if not isinstance(value, str) or not value:
                raise ValueError(f"data.{key} must be a nonempty path string")
        if self.data.masks is not None and (
            not isinstance(self.data.masks, str) or not self.data.masks
        ):
            raise ValueError("data.masks must be a nonempty path string or null")
        if not isinstance(self.output, str) or not self.output:
            raise ValueError("output is required")
        if self.data.downsample < 1 or self.data.test_every < 0:
            raise ValueError("downsample >= 1; test_every must be nonnegative")
        if self.data.use_test_split and self.data.test_every == 1:
            raise ValueError("test_every=1 requires data.use_test_split=false")
        if self.data.gpu_prefetch < 1:
            raise ValueError("data.gpu_prefetch must be >=1")
        if self.data.workers < 0 or self.data.prefetch < 1:
            raise ValueError("data.workers must be >=0; data.prefetch must be >=1")
        if not 0 < self.data.fisheye_fov <= 180:
            raise ValueError("fisheye_fov must be in (0, 180]")
        if not 0 <= self.model.sh_degree <= 3 or self.model.sh_interval < 1:
            raise ValueError("sh_degree must be 0..3; sh_interval must be positive")
        if not 0 < self.model.initial_opacity < 1:
            raise ValueError("initial_opacity must be in (0, 1)")
        if self.evaluation.artifact_queue < 1 or self.evaluation.depth_max <= 0:
            raise ValueError("evaluation queue and depth_max must be positive")
        if self.evaluation.artifact_workers < 1:
            raise ValueError("evaluation.artifact_workers must be positive")
        if not 0 <= self.evaluation.png_compress_level <= 9:
            raise ValueError("evaluation.png_compress_level must be in 0..9")
        if self.evaluation.artifact_views < 0:
            raise ValueError("evaluation.artifact_views must be nonnegative")
        t = self.train
        for name in ("eval_steps", "save_steps"):
            schedule = getattr(t, name)
            if not isinstance(schedule, list) or any(
                type(step) is not int or step < 1 or step > t.steps for step in schedule
            ):
                raise ValueError(f"train.{name} must be a list of steps in 1..train.steps")
            setattr(t, name, sorted(set(schedule)))
        if t.strategy not in ("default", "mcmc", "adc"):
            raise ValueError("strategy must be default, mcmc or adc")
        if t.eval3d and t.strategy == "default":
            raise ValueError(
                "Eval3D requires MCMC or ADC; upstream DefaultStrategy is incompatible"
            )
        if (
            min(t.clone_grad_threshold, t.split_grad_threshold) <= 0
            or not 0 < t.relative_size_threshold <= 1
            or not 0 < t.prune_opacity < 1
            or not 0 < t.reset_opacity < 1
            or t.reset_every < 1
            or not 0 < t.grow_scale2d <= 1
            or not 0 < t.prune_scale2d <= 1
            or t.refine_scale2d_stop_iter < 0
        ):
            raise ValueError("ADC thresholds must be positive and within (0, 1) where applicable")
        if min(t.steps, t.log_every, t.refine_every, t.max_gaussians) < 1:
            raise ValueError("steps, intervals and max_gaussians must be positive")
        if not 0 <= t.refine_start <= t.refine_stop:
            raise ValueError("require 0 <= refine_start <= refine_stop")
        if not 0 <= t.ssim_weight <= 1 or min(t.opacity_reg, t.scale_reg) < 0:
            raise ValueError("invalid loss weights")
        if min(t.means_lr, t.means_lr_final) <= 0 or t.seed < 0:
            raise ValueError("learning rates must be positive; seed must be nonnegative")
        i, sky = self.init, self.sky
        if i.source not in ("sfm", "lidar") or (i.pca and i.source != "lidar"):
            raise ValueError("init.source must be sfm/lidar; PCA requires lidar")
        if not isinstance(i.lidar_path, str) or not i.lidar_path:
            raise ValueError("init.lidar_path must be a nonempty path")
        if i.neighbors < 4 or i.chunk_size < 1 or min(i.scale, i.normal_scale) <= 0:
            raise ValueError("PCA needs >=4 neighbors, positive chunk size and scales")
        if not 0 <= i.planarity <= 1 or not 0 <= i.curvature <= 1:
            raise ValueError("PCA thresholds must be in [0, 1]")
        if sky.points < 4 or sky.radius <= 0 or not 0 < sky.initial_opacity < 1:
            raise ValueError("Sky needs >=4 points, positive radius and opacity in (0,1)")
        if sky.up_axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            raise ValueError("sky.up_axis must be one of +x/-x/+y/-y/+z/-z")
        if min(sky.sh0_lr, sky.shN_lr, sky.alpha_weight) < 0:
            raise ValueError("Sky learning rates and loss weight must be nonnegative")
        if self.data.sky_masks is not None and (
            not isinstance(self.data.sky_masks, str) or not self.data.sky_masks
        ):
            raise ValueError("data.sky_masks must be a nonempty path or null")
        if sky.enabled and not self.data.sky_masks:
            raise ValueError("sky.enabled requires data.sky_masks (nonzero means sky)")
        a = self.appearance
        if a.mode not in ("off", "global", "global_local"):
            raise ValueError(
                "appearance.mode must be off/global/global_local (quote 'off' in YAML)"
            )
        if min(a.lr, a.grid_lr, a.tv_weight) < 0 or min(a.grid_start, a.warmup) < 0:
            raise ValueError("Appearance learning rates, weights and steps must be nonnegative")
        if a.eval_train_views < 1:
            raise ValueError("appearance.eval_train_views must be positive")
        if (
            not isinstance(a.grid_shape, list)
            or len(a.grid_shape) != 3
            or any(type(v) is not int or v < 2 for v in a.grid_shape)
        ):
            raise ValueError("appearance.grid_shape must be [width, height, guidance], each >= 2")
        if not isinstance(a.camera_groups, dict) or any(
            type(k) not in (str, int) or type(v) is not str or not v
            for k, v in a.camera_groups.items()
        ):
            raise ValueError("appearance.camera_groups must map COLMAP IDs to nonempty group names")
        normalized = {str(k): v for k, v in a.camera_groups.items()}
        if len(normalized) != len(a.camera_groups):
            raise ValueError("Duplicate camera IDs in appearance.camera_groups")
        a.camera_groups = normalized
        return self


def from_dict(raw: dict) -> Config:
    raw = dict(raw)
    for name, cls in (
        ("data", DataConfig),
        ("model", ModelConfig),
        ("train", TrainConfig),
        ("init", InitConfig),
        ("sky", SkyConfig),
        ("appearance", AppearanceConfig),
        ("evaluation", EvalConfig),
    ):
        values = raw.get(name, {})
        if not isinstance(values, dict):
            raise ValueError(f"{name} must be a mapping")
        # Retired implementation switches remain readable in old configs/checkpoints.
        retired = {
            "data": ("async_upload",),
            "train": ("fused_adam", "ssim_backend"),
            "appearance": ("local_backend",),
        }
        values = dict(values)
        for key in retired.get(name, ()):
            if key in values:
                values.pop(key)
                logging.getLogger(__name__).warning(
                    "忽略已退役配置 %s.%s；使用当前固定优化实现", name, key
                )
        # PyYAML's YAML 1.1 resolver treats an unquoted `off` as False.
        if name == "appearance" and values.get("mode") is False:
            values = {**values, "mode": "off"}
        try:
            raw[name] = cls(**values)
        except TypeError as e:
            raise ValueError(f"Invalid {name} config: {e}") from e
    try:
        return Config(**raw).validate()
    except TypeError as e:
        raise ValueError(f"Invalid config: {e}") from e


def load_config(path: str, overrides: list[str] = ()) -> Config:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text())
    if not isinstance(raw, dict):
        raise ValueError("Configuration must be a YAML mapping")
    for override in overrides:
        key, sep, value = override.partition("=")
        parts = key.split(".")
        if not sep or len(parts) > 2:
            raise ValueError(f"Expected section.key=value: {override}")
        target = raw if len(parts) == 1 else raw.setdefault(parts[0], {})
        target[parts[-1]] = yaml.safe_load(value)
    cfg = from_dict(raw)
    for obj, key in ((cfg.data, "path"), (cfg, "output")):
        value = Path(getattr(obj, key)).expanduser()
        setattr(obj, key, str((source.parent / value).resolve()))
    return cfg
