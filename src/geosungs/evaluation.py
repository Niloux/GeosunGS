"""Evaluation, independent of whether a separate sky is enabled."""

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .eval_artifacts import ArtifactWriter, image_group
from .eval_report import write_report, write_report_index
from .losses import photometric
from .progress import logger, progress, reporting, stage
from .render import render, render_scene
from .stats import write_stats


@lru_cache(maxsize=1)
def lpips_model(device):
    import lpips

    # Model construction must not advance the training RNG (including on resume).
    with torch.random.fork_rng():
        model = lpips.LPIPS(net="alex", spatial=True, verbose=False).eval().to(device)
    model.requires_grad_(False)
    return model


def metrics_for(pred, sample, perceptual=None):
    pred = pred.clamp(0, 1)
    mask = sample["mask"]
    l1, ssim, psnr = photometric(pred, sample["pixels"], mask)
    result = {"l1": l1.item(), "ssim": ssim.item(), "psnr": psnr.item()}
    if perceptual is not None:
        pair = [
            torch.where(mask[..., None], v, 0).permute(2, 0, 1)[None]
            for v in (pred, sample["pixels"])
        ]
        # AlexNet needs at least 64 pixels; never silently rescale evaluation images.
        if min(mask.shape) < 64:
            raise ValueError("LPIPS requires images >=64x64; set evaluation.lpips=false")
        distance = perceptual(*pair, normalize=True)
        weight = F.interpolate(mask[None, None].float(), distance.shape[-2:], mode="area")
        result["lpips"] = ((distance * weight).sum() / weight.sum()).item()
    return result


@contextmanager
def evaluation_samples(scene, indices, device):
    """Decode a bounded lookahead on CPU, preserving deterministic image order."""
    executor = ThreadPoolExecutor(max_workers=scene.cfg.workers) if scene.cfg.workers else None
    pending = deque()
    remaining = iter(indices)

    def submit():
        index = next(remaining, None)
        if index is not None:
            pending.append((index, executor.submit(scene.load, index, "cpu", True)))

    def samples():
        if executor is None:
            for index in indices:
                yield index, scene.load(index, device)
            return
        for _ in range(min(len(indices), scene.cfg.prefetch)):
            submit()
        while pending:
            index, future = pending.popleft()
            sample = future.result()
            submit()
            sample = {
                k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in sample.items()
            }
            sample["pixels"] = sample["pixels"].float().div_(255)
            yield index, sample

    try:
        yield samples()
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def _evaluate_views(params, scene, cfg, step, directory, indices, split, sky, appearance):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    started = time.monotonic()
    artifact_ids = set(indices) if cfg.evaluation.artifacts else set()
    if cfg.evaluation.artifact_views and artifact_ids:
        positions = np.linspace(
            0, len(indices) - 1, min(len(indices), cfg.evaluation.artifact_views), dtype=int
        )
        artifact_ids = {indices[i] for i in positions}
    logger.info(
        "开始评估 | step=%s | %s | %s 张 | LPIPS=%s | 保存图片=%s 张",
        step,
        "训练集抽样" if split == "train" else "留出验证集",
        len(indices),
        cfg.evaluation.lpips,
        len(artifact_ids),
    )
    degree = min(cfg.model.sh_degree, max(0, step - 1) // cfg.model.sh_interval)
    perceptual = None
    if cfg.evaluation.lpips:
        with stage("准备 LPIPS 网络和权重"):
            perceptual = lpips_model(str(params["means"].device))
    metric_names = ("l1", "ssim", "psnr", "lpips") if perceptual else ("l1", "ssim", "psnr")
    writer = ArtifactWriter(
        cfg.evaluation.artifact_queue,
        cfg.evaluation.artifact_workers,
        cfg.evaluation.png_compress_level,
    )
    if artifact_ids:
        logger.info(
            "评估写图 | 并行线程=%s | 队列上限=%s | PNG 无损压缩级别=%s",
            writer.workers,
            cfg.evaluation.artifact_queue,
            cfg.evaluation.png_compress_level,
        )
    last_report = time.monotonic()
    bar = progress(total=len(indices), desc=f"评估 step={step} {split}", unit="张")
    try:
        with evaluation_samples(scene, indices, params["means"].device) as samples:
            for completed, (index, sample) in enumerate(samples, 1):
                if index in artifact_ids:
                    geometry, alpha, _ = render(params, sample, degree, cfg.train.eval3d, "RGB+ED")
                    raw = geometry[0, ..., :3]
                    if sky is not None:
                        sky_pixels, _, _ = render(sky, sample, degree, cfg.train.eval3d)
                        raw = raw + (1 - alpha[0]) * sky_pixels[0]
                else:
                    pixels, _, _ = render_scene(params, sample, degree, cfg.train.eval3d, sky)
                    raw = pixels[0]
                row = {
                    "index": index,
                    "image": sample["name"],
                    "group": image_group(sample["name"], scene.records[index][1]),
                    "camera_id": str(scene.records[index][1]),
                    "source": str(scene.records[index][2]),
                    "valid_pixels": int(sample["mask"].sum()),
                    **metrics_for(raw, sample, perceptual),
                }
                columns = {"gt": sample["pixels"], "raw": raw.clamp(0, 1)}
                if appearance is not None:
                    _, branches = appearance.apply(raw, index, max(0, step - 1))
                    row["appearance"] = {
                        name: metrics_for(rgb, sample, perceptual) for name, rgb in branches.items()
                    }
                    columns.update({k: v.clamp(0, 1) for k, v in branches.items()})
                row["columns"] = list(columns)
                rows.append(row)
                if index in artifact_ids:
                    writer.submit(
                        index,
                        directory,
                        sample["name"],
                        row["group"],
                        {k: v.cpu().numpy() for k, v in columns.items()},
                        sample["mask"].cpu().numpy(),
                        geometry[0, ..., 3].cpu().numpy(),
                        alpha[0, ..., 0].cpu().numpy(),
                        cfg.evaluation.depth_max,
                    )
                elapsed = time.monotonic() - started
                rate = completed / max(elapsed, 1e-9)
                bar.set_postfix(PSNR=f"{row['psnr']:.2f}", SSIM=f"{row['ssim']:.4f}")
                bar.update(1)
                if completed == 1 or completed == bar.total or time.monotonic() - last_report >= 15:
                    logger.info(
                        "评估进度 | %s | %s/%s | %.2f 张/s | 已用 %.1fs | 剩余约 %.1fs | %s",
                        split,
                        completed,
                        bar.total,
                        rate,
                        elapsed,
                        (bar.total - completed) / rate,
                        sample["name"],
                    )
                    last_report = time.monotonic()
    finally:
        bar.close()
        if artifact_ids:
            with stage("等待评估图片写入完成"):
                writer.close()
        else:
            writer.close()
    for row in rows:
        row["artifacts"] = writer.results.get(row["index"], {})
    summary = {
        "step": step,
        "split": split,
        "aggregation": "image_mean",
        "views": len(rows),
        "valid_pixels": sum(r["valid_pixels"] for r in rows),
        "gaussians": len(params["means"]),
        "sky_gaussians": 0 if sky is None else len(sky["means"]),
        "seconds": time.monotonic() - started,
        "artifact_wait_seconds": writer.wait_seconds,
        "artifact_worker_seconds": writer.work_seconds,
        "peak_vram_bytes": torch.cuda.max_memory_allocated() if params["means"].is_cuda else 0,
        **{key: float(np.mean([r[key] for r in rows])) for key in metric_names},
    }
    if appearance is not None:
        summary["appearance"] = {
            name: {
                key: float(np.mean([r["appearance"][name][key] for r in rows]))
                for key in metric_names
            }
            for name in rows[0]["appearance"]
        }
        summary["grid_active"] = appearance.grid_active(max(0, step - 1))
    (directory / "metrics.json").write_text(
        json.dumps({"summary": summary, "images": rows}, indent=2)
    )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "mask": "data.masks intersect camera valid FOV; no sky subtraction",
                "depth": "foreground expected camera depth in world units; zero where invalid or alpha<=1e-8",
                "depth_visualization_max": cfg.evaluation.depth_max,
                "error_visualization_max": 0.25,
                "lpips": "alex spatial, black outside mask, valid-weighted",
                "images": [
                    {
                        k: r[k]
                        for k in ("index", "image", "group", "camera_id", "source", "artifacts")
                    }
                    for r in rows
                ],
            },
            indent=2,
        )
    )
    logger.info(
        "评估完成 | step=%s | %s | %s 张 | %.1fs | %.2f 张/s | %s 个前景高斯",
        step,
        split,
        len(rows),
        summary["seconds"],
        len(rows) / max(summary["seconds"], 1e-9),
        f"{len(params['means']):,}",
    )
    if artifact_ids:
        logger.info(
            "写图耗时 | 主线程等待 %.1fs（含队列满和末尾等待）| 写图任务累计 %.1fs（%s 线程，可重叠）",
            writer.wait_seconds,
            writer.work_seconds,
            writer.workers,
        )
    logger.info("%-18s %10s %10s %10s %10s", split, "PSNR ↑", "SSIM ↑", "LPIPS ↓", "L1 ↓")
    for name, values in {"raw": summary, **summary.get("appearance", {})}.items():
        logger.info(
            "%-18s %10.3f %10.4f %10s %10.5f",
            name,
            values["psnr"],
            values["ssim"],
            f"{values['lpips']:.4f}" if "lpips" in values else "关闭",
            values["l1"],
        )
    write_report(directory, summary, rows)
    logger.info("打开评估报告 | %s", directory / "index.html")
    return summary


@torch.no_grad()
def evaluate(params, scene, cfg, step, output, sky=None, appearance=None):
    directory = Path(output) / "eval" / f"{step:06d}"
    summary = _evaluate_views(
        params, scene, cfg, step, directory, scene.eval_ids, scene.eval_split, sky, appearance
    )
    summaries = [summary]
    if appearance is not None and scene.eval_split == "val":
        positions = np.linspace(
            0,
            len(scene.train_ids) - 1,
            min(cfg.appearance.eval_train_views, len(scene.train_ids)),
            dtype=int,
        )
        indices = [scene.train_ids[i] for i in positions]
        summary["training_sample"] = _evaluate_views(
            params, scene, cfg, step, directory / "train", indices, "train", sky, appearance
        )
        summaries.append(summary["training_sample"])
    for result in summaries:
        base = {k: v for k, v in result.items() if k not in ("appearance", "training_sample")}
        write_stats(output, "eval", {**base, "branch": "raw"})
        for name, metrics in result.get("appearance", {}).items():
            write_stats(output, "eval", {**base, **metrics, "branch": name})
    write_report_index(Path(output) / "eval")
    return summary


def evaluate_checkpoint(source, output, overrides=()):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with reporting(output / "runtime.log"):
        logger.info("独立评估 | 检查点=%s | 输出=%s", source, output)
        return _evaluate_checkpoint(source, output, overrides)


def _evaluate_checkpoint(source, output, overrides):
    from . import checkpoint
    from .appearance import Appearance
    from .config import from_dict
    from .data import Scene

    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint evaluation requires a CUDA GPU")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    output = Path(output)
    with stage("读取检查点"):
        saved = checkpoint.load(source)
    import yaml

    raw = saved["config"]
    original_data = from_dict(raw).data
    for override in overrides:
        key, separator, value = override.partition("=")
        section, dot, field = key.partition(".")
        if (
            not separator
            or not dot
            or not (section == "evaluation" or key in ("data.use_test_split", "data.test_every"))
        ):
            raise ValueError(
                "evaluate --set accepts evaluation.* and data.use_test_split/data.test_every"
            )
        raw.setdefault(section, {})[field] = yaml.safe_load(value)
    cfg = from_dict(raw)
    with stage("读取评估数据索引"):
        scene = Scene(cfg.data)
    original_train_ids = [
        i
        for i in range(len(scene.records))
        if not original_data.use_test_split
        or original_data.test_every == 0
        or i % original_data.test_every != 0
    ]
    if scene.train_ids != original_train_ids:
        raise ValueError(
            "Independent evaluation cannot change checkpoint training membership; only change sampling with the same training split"
        )
    device = "cuda:0"
    with stage("恢复评估模型到 GPU"):
        params = {k: v.to(device) for k, v in saved["params"].items()}
        sky = (
            None if saved.get("sky") is None else {k: v.to(device) for k, v in saved["sky"].items()}
        )
        appearance = (
            None
            if saved.get("appearance") is None
            else Appearance(scene, cfg, device, saved=saved["appearance"], completed=saved["step"])
        )
    with stage(f"评估 step={saved['step']}，{scene.eval_split} 集 {len(scene.eval_ids)} 张图"):
        result = evaluate(params, scene, cfg, saved["step"], output, sky, appearance)
    (output / "source.json").write_text(
        json.dumps({"checkpoint": str(Path(source).resolve()), "config": cfg.to_dict()}, indent=2)
    )
    return result
