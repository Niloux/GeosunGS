"""Single GPU, one full image per step. Backend strategies own structural updates."""

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from . import GSPLAT_REVISION, checkpoint
from .appearance import Appearance, build_mapping
from .config import from_dict
from .data import Scene
from .evaluation import evaluate
from .initialization import prepare_points
from .losses import photometric
from .model import initialize, make_optimizers
from .render import render_scene
from .sky import clamp_sky_colors, make_sky
from .stats import write_stats


def make_strategy(cfg, scale):
    from gsplat.strategy import DefaultStrategy, MCMCStrategy

    kwargs = dict(
        refine_start_iter=cfg.refine_start,
        refine_stop_iter=cfg.refine_stop,
        refine_every=cfg.refine_every,
    )
    if cfg.strategy == "mcmc":
        strategy = MCMCStrategy(cap_max=cfg.max_gaussians, **kwargs)
        return strategy, strategy.initialize_state()
    strategy = DefaultStrategy(**kwargs)
    return strategy, strategy.initialize_state(scene_scale=scale)


def validate_scene(scene, cfg):
    if cfg.model.sh_degree != 0:
        raise ValueError("Training requires model.sh_degree=0")
    prepare_points(scene, cfg)
    if cfg.appearance.mode != "off":
        scene.appearance_mapping = build_mapping(scene, cfg)
    if cfg.sky.enabled:
        if cfg.model.sh_degree != 0:
            raise ValueError("Sky training requires model.sh_degree=0 for DC color projection")
        extent = max(float(np.linalg.norm(scene.points - scene.center, axis=1).max()), scene.scale)
        if cfg.sky.radius <= extent:
            raise ValueError(
                f"sky.radius must exceed foreground/camera extent {extent:.3f} in world units"
            )
    sky_pixels = 0
    if cfg.train.strategy == "mcmc" and len(scene.points) > cfg.train.max_gaussians:
        raise ValueError("Initial foreground points exceed MCMC max_gaussians")
    for camera in scene.cameras.values():
        if cfg.evaluation.lpips and min(camera.width, camera.height) < 64:
            raise ValueError("LPIPS needs images >=64x64; set evaluation.lpips=false")
        if min(camera.width, camera.height) < 11:
            raise ValueError("Downsampled images must be at least 11x11 for SSIM")
    # Validate masks/SSIM support on every view before creating a run.
    for index in range(len(scene.records)):
        sample = scene.load(index)
        if cfg.sky.enabled and index in scene.train_ids:
            sky_pixels += int(sample["sky_mask"].sum())
        mask = sample["mask"][None, None].float()
        if not (torch.nn.functional.avg_pool2d(mask, 11, stride=1) >= 1).any():
            raise ValueError(f"No valid SSIM window: {sample['name']}")

    if cfg.sky.enabled and sky_pixels == 0:
        raise ValueError("No valid sky pixels in training views; check masks/FOV/split")


def train(cfg, resume=None, stop_after=None):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; use geosungs inspect to validate data on CPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    torch.cuda.manual_seed_all(cfg.train.seed)
    scene = Scene(cfg.data)
    validate_scene(scene, cfg)
    saved = checkpoint.load(resume) if resume else None
    if saved:
        old = from_dict(saved["config"]).to_dict()
        current = cfg.to_dict()
        old.pop("output")
        current.pop("output")
        if old != current:
            raise ValueError(
                "Resume requires identical data/model/train config; only output may change"
            )
    if saved and (saved.get("appearance") is not None) != (cfg.appearance.mode != "off"):
        raise ValueError("Checkpoint appearance state does not match configured mode")
    if saved and cfg.sky.enabled and saved.get("sky") is None:
        raise ValueError("Checkpoint is missing enabled sky state")
    if saved and saved.get("initialization") is not None:
        scene.initialization = dict(saved["initialization"])
    output = Path(cfg.output)
    # Resume writes to a new run directory: interrupted logs and artifacts remain intact.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}; choose a new output directory")
    start = saved["step"] if saved else 0
    end = cfg.train.steps if stop_after is None else min(cfg.train.steps, stop_after)
    if end <= start:
        raise ValueError("stop_after/steps must exceed checkpoint step")
    output.mkdir(parents=True, exist_ok=True)
    (output / "checkpoints").mkdir()
    (output / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    (output / "dataset.json").write_text(json.dumps(scene.manifest(), indent=2))
    (output / "environment.json").write_text(
        json.dumps(
            {
                "gsplat_revision": GSPLAT_REVISION,
                "gsplat_patches": ["cuda-event-create-with-flags"],
                "torch": torch.__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(device),
                "resume": str(Path(resume).resolve()) if resume else None,
            },
            indent=2,
        )
    )
    if saved:
        params = nn.ParameterDict(
            {k: nn.Parameter(v.to(device)) for k, v in saved["params"].items()}
        )
    else:
        params, priors = initialize(scene.points, scene.colors, cfg.model, device, cfg.init)
        if priors is not None:
            np.savez(output / "lidar_surface_priors.npz", **priors)
            scene.initialization["pca_accepted"] = int(priors["accepted"].sum())
    sky, sky_optimizers = make_sky(scene, cfg, device, state=saved.get("sky") if saved else None)
    appearance = None
    if cfg.appearance.mode != "off":
        appearance = Appearance(
            scene, cfg, device, saved=saved.get("appearance") if saved else None, completed=start
        )
        (output / "appearance.json").write_text(json.dumps(appearance.mapping, indent=2))
    (output / "initialization.json").write_text(json.dumps(scene.initialization, indent=2))
    optimizers = make_optimizers(params, cfg.train, scene.scale)
    strategy, state = make_strategy(cfg.train, scene.scale)
    sampler = torch.Generator().manual_seed(cfg.train.seed)
    if saved:
        for key, optimizer in optimizers.items():
            optimizer.load_state_dict(saved["optimizers"][key])
        state = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in saved["strategy_state"].items()
        }
        for key, optimizer in sky_optimizers.items():
            optimizer.load_state_dict(saved["sky_optimizers"][key])
        checkpoint.restore_rng(saved, sampler)
    strategy.check_sanity(params, optimizers)
    started = time.monotonic()
    with (output / "train.jsonl").open("w") as log, (output / "eval.jsonl").open("w") as eval_log:
        for step in range(start, end):
            index = scene.train_ids[
                torch.randint(len(scene.train_ids), (), generator=sampler).item()
            ]
            sample = scene.load(index, device)
            degree = min(cfg.model.sh_degree, step // cfg.model.sh_interval)
            # Absolute-step schedule permits exact continuation without extending/re-scaling it.
            lr = (
                cfg.train.means_lr
                * scene.scale
                * (cfg.train.means_lr_final / cfg.train.means_lr) ** (step / cfg.train.steps)
            )
            optimizers["means"].param_groups[0]["lr"] = lr
            pixels, alpha, info = render_scene(params, sample, degree, cfg.train.eval3d, sky)
            strategy.step_pre_backward(params, optimizers, state, step, info)
            loss_pixels = pixels[0]
            global_reg = tv_loss = pixels.new_zeros(())
            if appearance is not None:
                loss_pixels, _ = appearance.apply(loss_pixels, index, step)
                global_reg, tv_loss = appearance.regularization(step)
            l1, ssim, psnr = photometric(loss_pixels, sample["pixels"], sample["mask"])
            loss = (1 - cfg.train.ssim_weight) * l1 + cfg.train.ssim_weight * (1 - ssim)
            loss = loss + global_reg + tv_loss
            loss = loss + cfg.train.opacity_reg * params["opacities"].sigmoid().mean()
            loss = loss + cfg.train.scale_reg * params["scales"].exp().mean()
            sky_alpha = torch.zeros((), device=device)
            if sky is not None:
                sky_valid = sample["sky_mask"]
                sky_alpha = (alpha[0, ..., 0] * sky_valid).sum() / sky_valid.sum().clamp_min(1)
                loss = loss + cfg.sky.alpha_weight * sky_alpha
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            appearance_lrs = (
                None
                if appearance is None
                else {key: opt.param_groups[0]["lr"] for key, opt in appearance.optimizers.items()}
            )
            loss.backward()
            if appearance is not None:
                appearance.step(step)
            for optimizer in (*optimizers.values(), *sky_optimizers.values()):
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if sky is not None:
                clamp_sky_colors(sky)
            kwargs = {"lr": lr} if cfg.train.strategy == "mcmc" else {"packed": False}
            strategy.step_post_backward(params, optimizers, state, step, info, **kwargs)
            done = step + 1
            if done % cfg.train.log_every == 0 or done == end or done == 1:
                row = {
                    "step": done,
                    "loss": loss.item(),
                    "psnr": psnr.item(),
                    "gaussians": len(params["means"]),
                    "sky_gaussians": 0 if sky is None else len(sky["means"]),
                    "sky_alpha_loss": sky_alpha.item(),
                    "seconds": time.monotonic() - started,
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                }
                if appearance is not None:
                    with torch.no_grad():
                        _, _, raw_psnr = photometric(
                            pixels[0].detach().clamp(0, 1), sample["pixels"], sample["mask"]
                        )
                    row.update(
                        psnr=raw_psnr.item(),
                        appearance_psnr=psnr.item(),
                        appearance_mode=cfg.appearance.mode,
                        appearance_global_reg=global_reg.item(),
                        appearance_grid_tv=tv_loss.item(),
                        appearance_grid_active=appearance.grid_active(step),
                        appearance_global_lr=appearance_lrs["global"],
                        appearance_grid_lr=appearance_lrs.get("grid", 0.0)
                        if appearance.grid_active(step)
                        else 0.0,
                        appearance_saturated_fraction=float(
                            ((loss_pixels.detach() <= 0) | (loss_pixels.detach() >= 1))[
                                sample["mask"]
                            ]
                            .float()
                            .mean()
                            .item()
                        ),
                    )
                row.update(region="mask_valid", split="train")
                write_stats(output, "train", row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                print(json.dumps(row), flush=True)
            # Save before evaluation; a failed image export still leaves a resumable model.
            if done % cfg.train.save_every == 0 or done == end:
                checkpoint.save(
                    output / "checkpoints" / f"step_{done:06d}.pt",
                    params=params,
                    optimizers=optimizers,
                    strategy_state=state,
                    step=done,
                    cfg=cfg,
                    scene_scale=scene.scale,
                    sampler=sampler,
                    sky=sky,
                    sky_optimizers=sky_optimizers,
                    initialization=scene.initialization,
                    appearance=appearance,
                )
                saved_path = output / "checkpoints" / f"step_{done:06d}.pt"
                write_stats(
                    output,
                    "checkpoint",
                    {
                        "step": done,
                        "checkpoint": str(saved_path.relative_to(output)),
                        "checkpoint_bytes": saved_path.stat().st_size,
                        "gaussians": len(params["means"]),
                        "sky_gaussians": 0 if sky is None else len(sky["means"]),
                        "seconds": time.monotonic() - started,
                        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    },
                )
            if done % cfg.train.eval_every == 0 or done == end:
                metrics = evaluate(params, scene, cfg, done, output, sky, appearance)
                eval_log.write(json.dumps(metrics) + "\n")
                eval_log.flush()
    export_params(params, output / "model.ply")
    if sky is not None:
        export_params(sky, output / "sky.ply")


def export_params(params, path):
    from .exporting import export_params as write_ply

    write_ply(params, path)


def export_checkpoint(source, destination, component="foreground", bounds=None):
    from .exporting import export_checkpoint as write_checkpoint

    write_checkpoint(source, destination, component, bounds)
