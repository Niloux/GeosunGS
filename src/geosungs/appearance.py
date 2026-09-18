"""Global PPISP-style appearance plus per-training-image exposure/chroma grids."""

import warnings

import torch

from ._exposure_math import ExposureChromaGrid, PPISPExposure, photometric_scheduler
from .optim import make_adam, restore_adam


def build_mapping(scene, cfg):
    camera_ids = sorted({str(r[1]) for r in scene.records})
    configured = cfg.appearance.camera_groups
    if configured and set(configured) != set(camera_ids):
        raise ValueError(
            "appearance.camera_groups must cover exactly the registered COLMAP camera IDs"
        )
    camera_groups = configured or {key: key for key in camera_ids}
    groups = sorted(set(camera_groups.values()))
    group_ids = {name: i for i, name in enumerate(groups)}
    trained_groups = {camera_groups[str(scene.records[i][1])] for i in scene.train_ids}
    if trained_groups != set(groups):
        raise ValueError(
            "Appearance camera groups without training images: " + str(set(groups) - trained_groups)
        )
    return {
        "groups": groups,
        "camera_groups": camera_groups,
        "views": [
            {"name": r[0], "camera_id": str(r[1]), "group": group_ids[camera_groups[str(r[1])]]}
            for r in scene.records
        ],
        "train_names": [scene.records[i][0] for i in scene.train_ids],
    }


class Appearance:
    def __init__(self, scene, cfg, device, saved=None, completed=0):
        self.cfg = cfg.appearance
        self.mapping = build_mapping(scene, cfg)
        self.frame_ids = {i: frame for frame, i in enumerate(scene.train_ids)}
        self.global_model = PPISPExposure(
            len(self.mapping["groups"]), len(scene.train_ids), lr=self.cfg.lr
        ).to(device)
        self.grid = (
            ExposureChromaGrid(len(scene.train_ids), self.cfg.grid_shape).to(device)
            if self.cfg.mode == "global_local"
            else None
        )
        if len(scene.train_ids) == 1:
            warnings.warn(
                "One training image: zero-mean projection fixes global exposure/chroma to zero",
                stacklevel=2,
            )
        self.optimizers = {"global": make_adam(self.global_model.parameters(), lr=self.cfg.lr)}
        self.schedulers = {
            "global": photometric_scheduler(
                self.optimizers["global"], cfg.train.steps, self.cfg.warmup
            )
        }
        if self.grid is not None:
            self.optimizers["grid"] = make_adam(self.grid.parameters(), lr=self.cfg.grid_lr)
            self.schedulers["grid"] = photometric_scheduler(
                self.optimizers["grid"], cfg.train.steps - self.cfg.grid_start, self.cfg.warmup
            )
        self.updates = 0
        self.grid_updates = 0
        if saved is not None:
            if (
                saved.get("version") != 1
                or saved.get("mode") != self.cfg.mode
                or saved.get("mapping") != self.mapping
            ):
                raise ValueError("Appearance checkpoint version/mode/camera-image mapping mismatch")
            self.global_model.load_state_dict(saved["global"])
            if self.grid is not None:
                self.grid.load_state_dict(saved["grid"])
            for key, optimizer in self.optimizers.items():
                restore_adam(optimizer, saved["optimizers"][key])
                self.schedulers[key].load_state_dict(saved["schedulers"][key])
            self.updates, self.grid_updates = saved["updates"], saved["grid_updates"]
            expected_grid = max(0, completed - self.cfg.grid_start) if self.grid is not None else 0
            if self.updates != completed or self.grid_updates != expected_grid:
                raise ValueError("Appearance update counters disagree with checkpoint step")
            for key, scheduler in self.schedulers.items():
                expected = self.updates if key == "global" else self.grid_updates
                if scheduler.last_epoch != expected:
                    raise ValueError("Appearance scheduler step disagrees with checkpoint")
        self.check_finite()

    def grid_active(self, step):
        return self.grid is not None and step >= self.cfg.grid_start

    def apply(self, rgb, index, step):
        frame = self.frame_ids.get(index, -1)
        group = self.mapping["views"][index]["group"]
        global_rgb = self.global_model(rgb, group, frame)
        label = "global" if frame >= 0 else "shared_vignetting"
        branches = {label: global_rgb}
        final = global_rgb
        if self.grid is not None and frame >= 0:
            if self.grid_active(step):
                ids = torch.tensor([frame], device=rgb.device, dtype=torch.long)
                final = self.grid(global_rgb[None], ids)[0].clamp(0, 1)
            branches["global_local"] = final
        return final, branches

    def regularization(self, step):
        global_reg = self.global_model.get_regularization_loss()
        tv = (
            self.cfg.tv_weight * self.grid.tv_loss()
            if self.grid_active(step)
            else global_reg.new_zeros(())
        )
        return global_reg, tv

    def parameters(self):
        yield from self.global_model.parameters()
        if self.grid is not None:
            yield from self.grid.parameters()

    @torch.no_grad()
    def check_finite(self, gradients=False):
        checks = []
        for p in self.parameters():
            value = p.grad if gradients else p
            if value is not None:
                checks.append(torch.isfinite(value).all())
        # Aggregate on the GPU before one host decision, rather than synchronize per tensor.
        if checks and not torch.stack(checks).all():
            raise FloatingPointError(
                "Non-finite appearance " + ("gradient" if gradients else "parameter")
            )

    def step(self, step):
        if step != self.updates:
            raise ValueError("Appearance updates must follow absolute training steps")
        self.check_finite(gradients=True)
        self.optimizers["global"].step()
        self.global_model.project_mean()
        self.schedulers["global"].step()
        if self.grid_active(step):
            self.optimizers["grid"].step()
            self.grid.project_mean()
            self.schedulers["grid"].step()
            self.grid_updates += 1
        for optimizer in self.optimizers.values():
            optimizer.zero_grad(set_to_none=True)
        self.updates += 1
        self.check_finite()

    def snapshot(self):
        return {
            "version": 1,
            "mode": self.cfg.mode,
            "mapping": self.mapping,
            "global": self.global_model.state_dict(),
            "grid": None if self.grid is None else self.grid.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in self.optimizers.items()},
            "schedulers": {k: v.state_dict() for k, v in self.schedulers.items()},
            "updates": self.updates,
            "grid_updates": self.grid_updates,
        }
