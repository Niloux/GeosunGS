"""Mask-valid evaluation, independent of whether a separate sky is enabled."""

import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .eval_artifacts import ArtifactWriter
from .losses import photometric
from .progress import logger, progress, stage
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


def _evaluate_views(params, scene, cfg, step, directory, indices, split, sky, appearance):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    degree = min(cfg.model.sh_degree, max(0, step - 1) // cfg.model.sh_interval)
    perceptual = None
    if cfg.evaluation.lpips:
        with stage("准备 LPIPS 网络和权重"):
            perceptual = lpips_model(str(params["means"].device))
    metric_names = ("l1", "ssim", "psnr", "lpips") if perceptual else ("l1", "ssim", "psnr")
    writer = ArtifactWriter(cfg.evaluation.artifact_queue)
    started = time.monotonic()
    try:
        for index in progress(indices, desc=f"评估 {split}", unit="张"):
            sample = scene.load(index, params["means"].device)
            pixels, _, _ = render_scene(params, sample, degree, cfg.train.eval3d, sky)
            raw = pixels[0]
            row = {
                "index": index,
                "image": sample["name"],
                "region": "mask_valid",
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
            if cfg.evaluation.artifacts:
                geometry, alpha, _ = render(params, sample, degree, cfg.train.eval3d, "RGB+ED")
                writer.submit(
                    index,
                    directory,
                    index,
                    {k: v.cpu().numpy() for k, v in columns.items()},
                    sample["mask"].cpu().numpy(),
                    geometry[0, ..., 3].cpu().numpy(),
                    alpha[0, ..., 0].cpu().numpy(),
                    cfg.evaluation.depth_max,
                )
    finally:
        with stage("等待评估图片写入完成"):
            writer.close()
    for row in rows:
        row["artifacts"] = writer.results.get(row["index"], {})
    summary = {
        "step": step,
        "split": split,
        "region": "mask_valid",
        "aggregation": "image_mean",
        "views": len(rows),
        "valid_pixels": sum(r["valid_pixels"] for r in rows),
        "gaussians": len(params["means"]),
        "sky_gaussians": 0 if sky is None else len(sky["means"]),
        "seconds": time.monotonic() - started,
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
                "region": "mask_valid",
                "mask": "data.masks intersect camera valid FOV; no sky subtraction",
                "depth": "foreground expected camera depth in world units; zero where invalid or alpha<=1e-8",
                "depth_visualization_max": cfg.evaluation.depth_max,
                "error_visualization_max": 0.25,
                "lpips": "alex spatial, black outside mask, valid-weighted",
                "images": [{k: r[k] for k in ("index", "image", "artifacts")} for r in rows],
            },
            indent=2,
        )
    )
    logger.info("评估产物已保存 | %s", directory)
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
    return summary


def evaluate_checkpoint(source, output):
    from . import checkpoint
    from .appearance import Appearance
    from .config import from_dict
    from .data import Scene

    if not torch.cuda.is_available():
        raise RuntimeError("Checkpoint evaluation requires a CUDA GPU")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    saved = checkpoint.load(source)
    cfg = from_dict(saved["config"])
    scene = Scene(cfg.data)
    device = "cuda:0"
    params = {k: v.to(device) for k, v in saved["params"].items()}
    sky = None if saved.get("sky") is None else {k: v.to(device) for k, v in saved["sky"].items()}
    appearance = (
        None
        if saved.get("appearance") is None
        else Appearance(scene, cfg, device, saved=saved["appearance"], completed=saved["step"])
    )
    result = evaluate(params, scene, cfg, saved["step"], output, sky, appearance)
    (output / "source.json").write_text(
        json.dumps({"checkpoint": str(Path(source).resolve()), "config": cfg.to_dict()}, indent=2)
    )
    return result
