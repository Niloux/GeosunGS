"""Single GPU, one full image per step. Backend strategies own structural updates."""

import json
import random
import time
from contextlib import nullcontext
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
from .input_pipeline import InputPipeline
from .losses import TrainingPhotometric, masked_psnr
from .model import initialize, make_optimizers
from .optim import GaussianAdam, restore_adam
from .profiling import TrainingProfile
from .progress import logger, progress, reporting, stage
from .readback import MetricReadback
from .render import render_scene
from .sky import clamp_sky_colors, make_sky
from .stats import write_stats


def make_strategy(cfg, scale):
    if cfg.strategy == "adc":
        from .strategy import GSStrategy

        strategy = GSStrategy(cfg, scene_scale=scale)
        return strategy, strategy.initialize_state()
    from gsplat.strategy import DefaultStrategy

    kwargs = dict(
        refine_start_iter=cfg.refine_start,
        refine_stop_iter=cfg.refine_stop,
        refine_every=cfg.refine_every,
    )
    strategy = DefaultStrategy(**kwargs)
    return strategy, strategy.initialize_state(scene_scale=scale)


def validate_scene(scene, cfg):
    if cfg.model.sh_degree != 0:
        raise ValueError("Training requires model.sh_degree=0")
    with stage("读取初始化点云"):
        prepare_points(scene, cfg)
    logger.info("初始化来源=%s | 点数=%s", cfg.init.source, f"{len(scene.points):,}")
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
    if cfg.train.strategy == "adc" and len(scene.points) > cfg.train.max_gaussians:
        raise ValueError("Initial foreground points exceed ADC max_gaussians")
    for camera in scene.cameras.values():
        if cfg.evaluation.lpips and min(camera.width, camera.height) < 64:
            raise ValueError("LPIPS needs images >=64x64; set evaluation.lpips=false")
        if min(camera.width, camera.height) < 11:
            raise ValueError("Downsampled images must be at least 11x11 for SSIM")


def train(cfg, resume=None, stop_after=None, profile_start=1100, profile_steps=0):
    if profile_start < 0 or profile_steps < 0:
        raise ValueError("profile-start and profile-steps must be nonnegative")
    output = Path(cfg.output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty: {output}; choose a new output directory")
    output.mkdir(parents=True, exist_ok=True)
    with reporting(output / "runtime.log"):
        logger.info("GeosunGS | 数据=%s | 输出=%s", cfg.data.path, output)
        logger.info(
            "策略=%s | Eval3D=%s | SH=%s | 外观=%s | 天空=%s",
            cfg.train.strategy,
            cfg.train.eval3d,
            cfg.model.sh_degree,
            cfg.appearance.mode,
            cfg.sky.enabled,
        )
        _train(cfg, resume, stop_after, profile_start, profile_steps)


def _train(cfg, resume=None, stop_after=None, profile_start=1100, profile_steps=0):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required; use geosungs inspect to validate data on CPU")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    torch.cuda.manual_seed_all(cfg.train.seed)
    photometric_loss = TrainingPhotometric()
    gaussian_adam = GaussianAdam()
    logger.info(
        "GPU=%s | 下采样=%s | 预取线程=%s | 队列=%s",
        torch.cuda.get_device_name(device),
        cfg.data.downsample,
        cfg.data.workers,
        cfg.data.prefetch,
    )
    with stage("读取 COLMAP、相机、图像和掩码索引"):
        scene = Scene(cfg.data)
    logger.info(
        "数据就绪 | 相机=%s | 训练图=%s | %s评估图=%s | 分辨率=%s",
        len(scene.cameras),
        len(scene.train_ids),
        scene.eval_split,
        len(scene.eval_ids),
        sorted({f"{c.width}x{c.height}" for c in scene.cameras.values()}),
    )
    with stage("准备初始化点云与训练配置"):
        validate_scene(scene, cfg)
    saved = None
    if resume:
        with stage(f"加载检查点 {resume}"):
            saved = checkpoint.load(resume)
    if saved:
        old = from_dict(saved["config"]).to_dict()
        current = cfg.to_dict()
        old.pop("output")
        current.pop("output")
        # Input scheduling does not alter image contents or the main sampler sequence.
        for key in ("workers", "prefetch", "gpu_prefetch"):
            old["data"].pop(key, None)
            current["data"].pop(key, None)
        # Evaluation controls may change, but never the training members/order.
        previous_data = old["data"]
        previous_train_ids = [
            i
            for i in range(len(scene.records))
            if not previous_data["use_test_split"]
            or previous_data["test_every"] == 0
            or i % previous_data["test_every"] != 0
        ]
        if previous_train_ids == scene.train_ids:
            for key in ("test_every", "use_test_split"):
                old["data"].pop(key)
                current["data"].pop(key)
        for key in ("eval_steps", "save_steps"):
            old["train"].pop(key)
            current["train"].pop(key)
        old.pop("evaluation")
        current.pop("evaluation")
        if old != current:
            raise ValueError(
                "Resume requires identical training data/model/config; only output, input scheduling "
                "and evaluation/checkpoint schedules (preserving training membership) may change"
            )
    if saved and (saved.get("appearance") is not None) != (cfg.appearance.mode != "off"):
        raise ValueError("Checkpoint appearance state does not match configured mode")
    if saved and cfg.sky.enabled and saved.get("sky") is None:
        raise ValueError("Checkpoint is missing enabled sky state")
    if saved and saved.get("initialization") is not None:
        scene.initialization = dict(saved["initialization"])
    output = Path(cfg.output)
    start = saved["step"] if saved else 0
    end = cfg.train.steps if stop_after is None else min(cfg.train.steps, stop_after)
    if profile_steps and not (
        start <= profile_start < end and profile_start + profile_steps <= end
    ):
        raise ValueError("Profiling window must lie within this run's training steps")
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
                "photometric_backend": photometric_loss.backend,
                "gaussian_adam_backend": gaussian_adam.backend,
            },
            indent=2,
        )
    )
    if saved:
        params = nn.ParameterDict(
            {k: nn.Parameter(v.to(device)) for k, v in saved["params"].items()}
        )
    else:
        with stage("创建前景 Gaussian 参数（KNN / PCA）"):
            params, priors = initialize(scene.points, scene.colors, cfg.model, device, cfg.init)
        if priors is not None:
            with stage("写入 LiDAR PCA 属性"):
                np.savez(output / "lidar_surface_priors.npz", **priors)
            scene.initialization["pca_accepted"] = int(priors["accepted"].sum())
    with stage("创建天空模型" if cfg.sky.enabled else "天空模型已关闭"):
        sky, sky_optimizers = make_sky(
            scene, cfg, device, state=saved.get("sky") if saved else None
        )
    appearance = None
    if cfg.appearance.mode != "off":
        with stage(f"创建曝光补偿模块 {cfg.appearance.mode}"):
            appearance = Appearance(
                scene,
                cfg,
                device,
                saved=saved.get("appearance") if saved else None,
                completed=start,
            )
        (output / "appearance.json").write_text(json.dumps(appearance.mapping, indent=2))
    (output / "initialization.json").write_text(json.dumps(scene.initialization, indent=2))
    logger.info("创建前景优化器和增密策略 | Gaussian=%s", f"{len(params['means']):,}")
    optimizers = make_optimizers(params, cfg.train, scene.scale)
    strategy, state = make_strategy(cfg.train, scene.scale)
    sampler = torch.Generator().manual_seed(cfg.train.seed)
    if saved:
        for key, optimizer in optimizers.items():
            restore_adam(optimizer, saved["optimizers"][key])
        # Keep this strategy's state keys and take their values from the checkpoint, so a
        # resumed run with a different strategy drops the buffers it cannot use.
        saved_state = saved["strategy_state"]
        dropped = sorted(set(saved_state) - set(state))
        if dropped:
            logger.warning("检查点中的策略状态不适用于当前策略，已忽略：%s", dropped)
        state = {
            key: (
                saved_state[key].to(device)
                if isinstance(saved_state[key], torch.Tensor)
                else saved_state[key]
            )
            if key in saved_state
            else value
            for key, value in state.items()
        }
        for key, optimizer in sky_optimizers.items():
            restore_adam(optimizer, saved["sky_optimizers"][key])
        checkpoint.restore_rng(saved, sampler)
    strategy.check_sanity(params, optimizers)
    eval_steps = set(cfg.train.eval_steps)
    save_steps = set(cfg.train.save_steps)
    logger.info(
        "开始训练 | step=%s → %s | 本次评估步数=%s | 本次保存步数=%s（检查点 + 前景 PLY）",
        start,
        end,
        sorted(step for step in eval_steps if start < step <= end),
        sorted(step for step in save_steps if start < step <= end),
    )
    logger.info("Gaussian Adam=%s | FP32 状态 | 不支持的参数使用 PyTorch", gaussian_adam.backend)
    logger.info(
        "训练 L1/SSIM=%s | FP32 完整有效窗口 | 评估保持 reference", photometric_loss.backend
    )
    if cfg.appearance.mode == "global_local":
        logger.info("局部曝光使用融合实现 | 无梯度评估使用 torch")
    logger.info("首步将加载 CUDA 扩展；若缓存未命中，上游可能进行 JIT 编译")
    started = time.monotonic()
    last_display = started

    def publish_metrics(row):
        display, log = row.pop("_display"), row.pop("_log")
        vram = row.pop("_vram")
        if display:
            bar.set_postfix(
                loss=f"{row['loss']:.4f}",
                G=f"{row['gaussians']:,}",
                VRAM=f"{vram / 2**30:.2f}GiB",
                refresh=False,
            )
        if log:
            write_stats(output, "train", row)
            logger.info(
                "训练 | %s/%s | loss=%.5f | PSNR=%.2f | Gaussian=%s | 已用=%.1fs",
                row["step"],
                end,
                row["loss"],
                row["psnr"],
                f"{row['gaussians']:,}",
                row["seconds"],
            )

    with (
        InputPipeline(
            scene,
            sampler,
            end - start,
            cfg.data.workers,
            cfg.data.prefetch,
            device=device,
            gpu_prefetch=cfg.data.gpu_prefetch,
        ) as inputs,
        progress(desc="训练", total=end, initial=start, unit="步") as bar,
        TrainingProfile(output, profile_start, profile_steps) as profile,
        MetricReadback(publish_metrics) as readbacks,
    ):
        for step in range(start, end):
            readbacks.poll()
            profile.begin_step(step)
            index = scene.train_ids[
                torch.randint(len(scene.train_ids), (), generator=sampler).item()
            ]
            with profile.region("input"):
                sample = inputs.load(index, device)
            degree = min(cfg.model.sh_degree, step // cfg.model.sh_interval)
            # Absolute-step schedule permits exact continuation without extending/re-scaling it.
            lr = (
                cfg.train.means_lr
                * scene.scale
                * (cfg.train.means_lr_final / cfg.train.means_lr) ** (step / cfg.train.steps)
            )
            optimizers["means"].param_groups[0]["lr"] = lr
            with (
                profile.region("render"),
                stage("首次渲染 / 加载 CUDA 扩展") if step == start else nullcontext(),
            ):
                pixels, alpha, info = render_scene(params, sample, degree, cfg.train.eval3d, sky)
            strategy.step_pre_backward(params, optimizers, state, step, info)
            loss_pixels = pixels[0]
            global_reg = tv_loss = pixels.new_zeros(())
            if appearance is not None:
                with profile.region("appearance_forward"):
                    loss_pixels, _ = appearance.apply(loss_pixels, index, step)
                with profile.region("appearance_regularization"):
                    global_reg, tv_loss = appearance.regularization(step)
            with (
                profile.region("photometric"),
                stage("首次训练损失 / 加载融合内核") if step == start else nullcontext(),
            ):
                l1, ssim, psnr = photometric_loss(loss_pixels, sample["pixels"], sample["mask"])
            loss = (1 - cfg.train.ssim_weight) * l1 + cfg.train.ssim_weight * (1 - ssim)
            loss = loss + global_reg + tv_loss
            if cfg.train.opacity_reg:
                loss = loss + cfg.train.opacity_reg * params["opacities"].sigmoid().mean()
            if cfg.train.scale_reg:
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
            with (
                profile.region("backward"),
                stage("首次反向传播 / 加载融合内核") if step == start else nullcontext(),
            ):
                loss.backward()
            if appearance is not None:
                with profile.region("appearance_update"):
                    appearance.step(step)
            with (
                profile.region("gaussian_update"),
                stage("首次 Gaussian 更新 / 加载融合内核") if step == start else nullcontext(),
            ):
                gaussian_adam.step((*optimizers.values(), *sky_optimizers.values()))
            if sky is not None:
                clamp_sky_colors(sky)
            # ADC reads the position gradient, so it must see it before zero_grad.
            if cfg.train.strategy == "adc":
                kwargs = {"sensor_position": sample["camera_center"]}
            else:
                kwargs = {"packed": False}
            with profile.region("strategy"):
                strategy.step_post_backward(params, optimizers, state, step, info, **kwargs)
            with profile.region("gradient_reset"):
                for optimizer in (*optimizers.values(), *sky_optimizers.values()):
                    optimizer.zero_grad(set_to_none=True)
            done = step + 1
            now = time.monotonic()
            display = now - last_display >= 1 or done == start + 1 or done == end
            log = done % cfg.train.log_every == 0 or done == end or done == 1
            if display:
                last_display = now
            bar.update(1)
            if display or log:
                row = {
                    "_display": display,
                    "_log": log,
                    "_vram": torch.cuda.memory_allocated(),
                    "step": done,
                    "gaussians": len(params["means"]),
                    "sky_gaussians": 0 if sky is None else len(sky["means"]),
                    "seconds": time.monotonic() - started,
                    "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    "split": "train",
                }
                values = {"loss": loss}
                if log:
                    values.update(psnr=psnr, sky_alpha_loss=sky_alpha)
                if log and appearance is not None:
                    with torch.no_grad():
                        raw_psnr = masked_psnr(
                            pixels[0].detach().clamp(0, 1), sample["pixels"], sample["mask"]
                        )
                        saturated = (loss_pixels.detach() <= 0) | (loss_pixels.detach() >= 1)
                        saturated_fraction = (saturated & sample["mask"][..., None]).sum() / (
                            sample["mask"].sum() * loss_pixels.shape[-1]
                        )
                    values.update(
                        psnr=raw_psnr,
                        appearance_psnr=psnr,
                        appearance_global_reg=global_reg,
                        appearance_grid_tv=tv_loss,
                        appearance_saturated_fraction=saturated_fraction,
                    )
                    row.update(
                        appearance_mode=cfg.appearance.mode,
                        appearance_grid_active=appearance.grid_active(step),
                        appearance_global_lr=appearance_lrs["global"],
                        appearance_grid_lr=appearance_lrs.get("grid", 0.0)
                        if appearance.grid_active(step)
                        else 0.0,
                    )
                readbacks.submit(values, row)
            # Metrics above may still read the input: recycle only after they are enqueued.
            inputs.release()
            profile.end_step()
            if done in save_steps or done in eval_steps or done == end:
                readbacks.poll(wait=True)
            # Save before evaluation; checkpoint first so a failed PLY export still leaves a resumable model.
            if done in save_steps:
                with stage(f"保存检查点 step={done}"):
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
                # Foreground PLY mirrors this checkpoint; sky keeps its single final sky.ply.
                ply_path = output / "ply" / f"step_{done:06d}.ply"
                with stage(f"导出前景 PLY step={done}"):
                    export_params(params, ply_path)
                write_stats(
                    output,
                    "checkpoint",
                    {
                        "step": done,
                        "checkpoint": str(saved_path.relative_to(output)),
                        "checkpoint_bytes": saved_path.stat().st_size,
                        "ply": str(ply_path.relative_to(output)),
                        "ply_bytes": ply_path.stat().st_size,
                        "gaussians": len(params["means"]),
                        "sky_gaussians": 0 if sky is None else len(sky["means"]),
                        "seconds": time.monotonic() - started,
                        "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                    },
                )
            if done in eval_steps:
                with stage(f"评估 step={done}，{scene.eval_split} 集 {len(scene.eval_ids)} 张图"):
                    evaluate(params, scene, cfg, done, output, sky, appearance)
    with stage("导出 PLY"):
        export_params(params, output / "model.ply")
        if sky is not None:
            export_params(sky, output / "sky.ply")
    logger.info("训练完成 | step=%s | 输出=%s", end, output)


def export_params(params, path):
    from .exporting import export_params as write_ply

    write_ply(params, path)


def export_checkpoint(source, destination, component="foreground", bounds=None):
    from .exporting import export_checkpoint as write_checkpoint

    write_checkpoint(source, destination, component, bounds)
