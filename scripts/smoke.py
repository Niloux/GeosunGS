"""End-to-end synthetic COLMAP smoke check, no external dataset required.

Run with: scripts/run.sh python scripts/smoke.py
Outputs are kept under runs/smoke-<unique>/ for inspection.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy.spatial.transform import Rotation

from geosungs.appearance import Appearance
from geosungs.checkpoint import load, restore_rng, save
from geosungs.config import AppearanceConfig, Config, DataConfig, InitConfig, SkyConfig, TrainConfig
from geosungs.data import Scene
from geosungs.model import initialize, make_optimizers
from geosungs.sky import SH_C0, SKY_COLOR_MIN, make_sky
from geosungs.trainer import train, validate_scene


def make_scene(path, fisheye=False, exposure=False):
    (path / "images").mkdir(parents=True)
    sparse = path / "sparse/0"
    sparse.mkdir(parents=True)
    camera = "OPENCV_FISHEYE 40 40 32 32 0.01 -0.001 0 0" if fisheye else "PINHOLE 40 40 32 32"
    (sparse / "cameras.txt").write_text(
        "".join(
            f"{i} {camera.split()[0]} 64 64 {' '.join(camera.split()[1:])}\n"
            for i in range(1, 3 if exposure else 2)
        )
    )
    image_lines = []
    yy, xx = np.mgrid[:64, :64]
    for i in range(4):
        image = np.stack((xx / 63, yy / 63, np.full_like(xx, 0.5, dtype=float)), -1)
        if exposure:
            image = np.clip(
                image * np.array([0.8 + 0.04 * i, 0.7 + 0.06 * i, 0.9 - 0.05 * i]), 0, 1
            )
        Image.fromarray((image * 255).astype(np.uint8)).save(path / "images" / f"{i}.png")
        image_lines.append(
            f"{i + 1} 1 0 0 0 {(i - 1.5) * 0.15} 0 0 {1 + i // 2 if exposure else 1} {i}.png\n\n"
        )
    (sparse / "images.txt").write_text("".join(image_lines))
    rng = np.random.default_rng(5)
    points = rng.uniform([-1, -1, 2], [1, 1, 4], (80, 3))
    (sparse / "points3D.txt").write_text(
        "".join(f"{i + 1} {x} {y} {z} 128 150 180 0.1\n" for i, (x, y, z) in enumerate(points))
    )


def add_lidar_sky(path, binary):
    from plyfile import PlyData, PlyElement

    x, y = np.meshgrid(np.linspace(-1, 1, 8), np.linspace(-1, 1, 8))
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, 3)))
    points = np.vstack((points, np.tile([8, 8, 3], (32, 1)))).astype(np.float32)
    vertices = np.empty(
        len(points),
        dtype=[(k, "f4") for k in ("x", "y", "z")] + [(k, "u1") for k in ("red", "green", "blue")],
    )
    for i, key in enumerate(("x", "y", "z")):
        vertices[key] = points[:, i]
    for key in ("red", "green", "blue"):
        vertices[key] = 128
    PlyData([PlyElement.describe(vertices, "vertex")], text=not binary).write(path / "lidar.ply")
    (path / "sparse/0/points3D.txt").write_text("")  # LiDAR does not require SfM points.
    (path / "sky_masks").mkdir()
    (path / "masks").mkdir()
    for i in range(4):
        sky = np.zeros((64, 64), np.uint8)
        sky[:32] = 255
        valid = np.zeros_like(sky)
        valid[4:-4, 4:-4] = 255
        Image.fromarray(sky).save(path / "sky_masks" / f"{i}.png")
        Image.fromarray(valid).save(path / "masks" / f"{i}.png")


def cpu_check(scene, cfg, root):
    params, priors = initialize(scene.points, scene.colors, cfg.model, "cpu", cfg.init)
    assert torch.isfinite(params["scales"]).all()
    if priors is not None:
        assert priors["accepted"][:64].all()
        assert not priors["accepted"][64:].any()
        assert np.abs(priors["normals"][:64, 2]).min() > 0.999
        scales = params["scales"].exp().detach().numpy()
        assert (scales[:64, 2] < scales[:64, :2].min(1)).all()
        np.testing.assert_allclose(scales[64:, 0], scales[64:, 2])
        np.testing.assert_allclose(
            params["quats"].detach().numpy()[64:], np.tile([1, 0, 0, 0], (32, 1))
        )
    sky, sky_opts = make_sky(scene, cfg, "cpu")
    if sky is not None:
        assert not any(sky[k].requires_grad for k in ("means", "quats", "scales", "opacities"))
        geometry = sky["means"].clone()
        sky["sh0"].square().mean().backward()
        sky_opts["sh0"].step()
        torch.testing.assert_close(geometry, sky["means"])
        sample = scene.load(0)
        assert not sample["sky_mask"][~sample["mask"]].any()
    optimizers = make_optimizers(params, cfg.train, scene.scale)
    sampler = torch.Generator().manual_seed(7)
    path = root / "cpu-state.pt"
    save(
        path,
        params=params,
        optimizers=optimizers,
        strategy_state={},
        step=1,
        cfg=cfg,
        scene_scale=scene.scale,
        sampler=sampler,
        sky=sky,
        sky_optimizers=sky_opts,
        initialization=scene.initialization,
    )
    saved = load(path)
    expected = torch.randint(100, (8,), generator=sampler)
    restore_rng(saved, sampler)
    torch.testing.assert_close(expected, torch.randint(100, (8,), generator=sampler))
    if sky is not None:
        restored, opts = make_sky(scene, cfg, "cpu", saved["sky"])
        for key in opts:
            opts[key].load_state_dict(saved["sky_optimizers"][key])
        torch.testing.assert_close(restored["sh0"], sky["sh0"])
        assert opts["sh0"].state[restored["sh0"]]["step"].item() == 1
    print(f"CPU data/initialization/state checks passed: {root}")


def normalized_covariance(params):
    # Near-isotropic Gaussians have underdetermined rotations: compare represented
    # shape, not raw quaternions. Scales are also compared separately below.
    rotation = Rotation.from_quat(params["quats"].numpy()[:, [1, 2, 3, 0]]).as_matrix()
    variance = params["scales"].exp().square().numpy()
    return (
        (rotation * variance[:, None, :])
        @ rotation.transpose(0, 2, 1)
        / variance.sum(1)[:, None, None]
    )


def check_appearance(full, resumed, scene, cfg, output):
    a, b = full["appearance"], resumed["appearance"]
    assert a["mapping"] == b["mapping"]
    assert a["updates"] == b["updates"] == 6
    for component in ("global", "grid"):
        if a[component] is not None:
            for key in a[component]:
                torch.testing.assert_close(
                    a[component][key], b[component][key], rtol=2e-4, atol=2e-5
                )
    assert a["global"]["exposure_params"].abs().max() > 0
    assert a["global"]["color_params"].abs().max() > 0
    assert a["global"]["exposure_params"].mean().abs() < 1e-7
    assert a["global"]["color_params"].mean(0).abs().max() < 1e-7
    if a["grid"] is not None:
        assert a["grid_updates"] == b["grid_updates"] == 3
        assert a["grid"]["grids"].abs().max() > 0
        assert a["grid"]["grids"].mean((2, 3, 4)).abs().max() < 1e-7
        assert b["schedulers"]["grid"]["last_epoch"] == 3
    else:
        assert a["grid_updates"] == b["grid_updates"] == 0
    # Restore on CPU and verify held-out images ignore even extreme per-image adjustments.
    appearance = Appearance(scene, cfg, "cpu", saved=b, completed=6)
    rgb = torch.full((16, 16, 3), 0.4)
    if scene.eval_split == "val":
        index = scene.eval_ids[0]
        before, branches = appearance.apply(rgb, index, 5)
        assert set(branches) == {"shared_vignetting"}
        with torch.no_grad():
            appearance.global_model.exposure_params.fill_(4)
            appearance.global_model.color_params.fill_(2)
            if appearance.grid is not None:
                appearance.grid.grids.fill_(3)
        after, _ = appearance.apply(rgb, index, 5)
        torch.testing.assert_close(before, after, rtol=0, atol=0)
    metrics = json.loads((output / "eval/000006/metrics.json").read_text())
    expected = {"shared_vignetting"} if scene.eval_split == "val" else {"global"}
    if scene.eval_split == "train" and a["grid"] is not None:
        expected.add("global_local")
    assert set(metrics["summary"]["appearance"]) == expected
    train_file = (
        output / "eval/000006/train/metrics.json"
        if scene.eval_split == "val"
        else output / "eval/000006/metrics.json"
    )
    train_metrics = json.loads(train_file.read_text())["summary"]
    assert "global" in train_metrics["appearance"]
    if a["grid"] is not None:
        assert "global_local" in train_metrics["appearance"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lidar-sky", action="store_true")
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--appearance", choices=("off", "global", "global_local"), default="off")
    parser.add_argument("--all-train", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    Path("runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="smoke-", dir="runs")).resolve()
    for fisheye in (False, True):
        name = "fisheye" if fisheye else "pinhole"
        data = root / name
        make_scene(data, fisheye, exposure=args.appearance != "off")
        if args.lidar_sky:
            add_lidar_sky(data, binary=fisheye)
        cfg = Config(
            data=DataConfig(path=str(data), test_every=0 if args.all_train else 2),
            train=TrainConfig(
                steps=6,
                strategy="mcmc" if fisheye else "default",
                eval3d=fisheye,
                refine_start=1,
                refine_stop=5,
                refine_every=2,
                max_gaussians=128,
                log_every=2,
                save_every=4,
            ),
            output=str(root / f"{name}-full"),
        )
        if args.lidar_sky:
            cfg.init = InitConfig(source="lidar", pca=True, chunk_size=17)
            cfg.sky = SkyConfig(enabled=True, points=128, radius=20)
            cfg.data.sky_masks = "sky_masks"
            cfg.data.masks = "masks"
        cfg.appearance = AppearanceConfig(
            mode=args.appearance,
            grid_shape=[4, 4, 3],
            grid_start=3,
            warmup=1,
            camera_groups={} if args.appearance == "off" else {"1": "left", "2": "right"},
        )
        cfg.validate()
        scene = Scene(cfg.data)
        validate_scene(scene, cfg)
        assert len(scene.train_ids) == (4 if args.all_train else 2)
        if args.cpu_only:
            cpu_check(scene, cfg, data)
            continue
        train(cfg)
        full = load(Path(cfg.output) / "checkpoints/step_000006.pt")
        cfg.output = str(root / f"{name}-partial")
        train(cfg, stop_after=3)
        partial = Path(cfg.output) / "checkpoints/step_000003.pt"
        cfg.output = str(root / f"{name}-resumed")
        train(cfg, resume=partial)
        resumed = load(Path(cfg.output) / "checkpoints/step_000006.pt")
        for key in full["params"]:
            if key == "quats":
                continue
            torch.testing.assert_close(
                full["params"][key], resumed["params"][key], rtol=2e-4, atol=2e-5
            )
        np.testing.assert_allclose(
            normalized_covariance(full["params"]),
            normalized_covariance(resumed["params"]),
            rtol=2e-4,
            atol=2e-5,
        )
        assert torch.equal(full["sampler"], resumed["sampler"])
        for a, b in zip(full["rng"]["cuda"], resumed["rng"]["cuda"], strict=True):
            assert torch.equal(a, b)
        full_metrics = json.loads((root / f"{name}-full/eval/000006/metrics.json").read_text())[
            "images"
        ]
        resumed_metrics = json.loads((Path(cfg.output) / "eval/000006/metrics.json").read_text())[
            "images"
        ]
        for a, b in zip(full_metrics, resumed_metrics, strict=True):
            assert a["image"] == b["image"]
            np.testing.assert_allclose(
                [a[k] for k in ("l1", "ssim", "psnr")],
                [b[k] for k in ("l1", "ssim", "psnr")],
                rtol=2e-4,
                atol=2e-5,
            )
        if args.appearance != "off":
            check_appearance(full, resumed, scene, cfg, root / f"{name}-resumed")
            # Resume after the grid has already been enabled as well as before its first update.
            cfg.output = str(root / f"{name}-resumed-active")
            train(cfg, resume=root / f"{name}-full/checkpoints/step_000004.pt")
            active = load(Path(cfg.output) / "checkpoints/step_000006.pt")
            check_appearance(full, active, scene, cfg, Path(cfg.output))
            for key in full["params"]:
                if key != "quats":
                    torch.testing.assert_close(
                        full["params"][key], active["params"][key], rtol=2e-4, atol=2e-5
                    )
            np.testing.assert_allclose(
                normalized_covariance(full["params"]),
                normalized_covariance(active["params"]),
                rtol=2e-4,
                atol=2e-5,
            )
        if args.lidar_sky:
            for key in full["sky"]:
                torch.testing.assert_close(
                    full["sky"][key], resumed["sky"][key], rtol=2e-4, atol=2e-5
                )
            initial, _ = make_sky(scene, cfg, "cpu")
            for key in ("means", "scales", "quats", "opacities"):
                torch.testing.assert_close(full["sky"][key], initial[key])
            assert not torch.equal(full["sky"]["sh0"], initial["sh0"])
            from plyfile import PlyData

            for run in (f"{name}-full", f"{name}-partial", f"{name}-resumed"):
                for path in (root / run / "checkpoints").glob("*.pt"):
                    rgb = load(path)["sky"]["sh0"] * SH_C0 + 0.5
                    assert rgb.min() >= SKY_COLOR_MIN - 1e-6 and rgb.max() <= 1 + 1e-6
            vertices = PlyData.read(Path(cfg.output) / "sky.ply")["vertex"].data
            rgb = np.column_stack([vertices[f"f_dc_{i}"] for i in range(3)]) * SH_C0 + 0.5
            assert rgb.min() >= SKY_COLOR_MIN - 1e-6 and rgb.max() <= 1 + 1e-6
            assert (Path(cfg.output) / "sky.ply").stat().st_size > 100
        for run in (f"{name}-full", f"{name}-resumed"):
            directory = root / run
            metrics = json.loads((directory / "eval/000006/metrics.json").read_text())
            assert metrics["summary"]["region"] == "mask_valid"
            assert metrics["summary"]["split"] == ("train" if args.all_train else "val")
            assert metrics["summary"]["views"] == (4 if args.all_train else 2)
            with (directory / "stats.csv").open() as stream:
                stats = list(csv.DictReader(stream))
            assert {r["stage"] for r in stats} == {"train", "checkpoint", "eval"}
            for row in metrics["images"]:
                assert np.isfinite(row["lpips"])
                expected = scene.load(row["index"])["mask"].numpy()
                assert row["valid_pixels"] == int(expected.sum())
                for filename in row["artifacts"].values():
                    assert (directory / "eval/000006" / filename).is_file()
                with np.load(directory / "eval/000006" / row["artifacts"]["geometry"]) as geometry:
                    assert np.array_equal(geometry["mask"], expected)
                    assert np.isfinite(geometry["depth"]).all()
                    assert (geometry["depth"][~expected] == 0).all()
                    assert (geometry["alpha"][~expected] == 0).all()
        assert (Path(cfg.output) / "model.ply").stat().st_size > 100
        print(json.dumps({"check": name, "resume": "passed", "output": cfg.output}), flush=True)
    print(f"Smoke passed: {root}")


if __name__ == "__main__":
    main()
