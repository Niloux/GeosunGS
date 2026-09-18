"""Bounded CPU-only artifact writer; propagate worker failures before returning."""

import re
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

import numpy as np
from PIL import Image, ImageDraw


def rgb8(value):
    return (np.clip(value, 0, 1) * 255).astype(np.uint8)


def image_group(name, camera_id):
    path = PurePosixPath(name)
    for part in path.parts[:-1]:
        if part.upper() in ("L", "R"):
            return part.upper()
    match = re.search(r"(?:^|[-_])(L|R)$", path.stem, re.IGNORECASE)
    return match.group(1).upper() if match else f"camera_{camera_id}"


def write_artifacts(
    directory,
    image_name,
    group,
    columns,
    mask,
    depth,
    alpha,
    depth_max,
    *,
    png_compress_level=1,
):
    path = PurePosixPath(image_name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Invalid relative image name: {image_name}")
    parts = path.parts[1:] if path.parts[0].upper() == group else path.parts
    relative = PurePosixPath("images", group, *parts)
    target = directory.joinpath(*relative.parts)
    target.mkdir(parents=True, exist_ok=True)
    prefix = "comparison"
    directory = target
    tiles = []
    files = {}

    def save_png(image, filename):
        image.save(directory / filename, compress_level=png_compress_level)

    for name, rgb in columns.items():
        valid_rgb = np.where(mask[..., None], rgb, 0)
        rgb_image = Image.fromarray(rgb8(valid_rgb))
        filename = f"{prefix}_{name}.png"
        save_png(rgb_image, filename)
        files[name] = filename
        h, w = mask.shape
        tile = Image.new("RGB", (w, h + 22))
        tile.paste(rgb_image, (0, 22))
        ImageDraw.Draw(tile).text((3, 3), name, fill="white")
        tiles.append(tile)
        if name != "gt":
            error = np.abs(rgb - columns["gt"]).mean(-1)
            heat = np.stack(
                (np.clip(error * 4, 0, 1), np.zeros_like(error), 1 - np.clip(error * 4, 0, 1)), -1
            )
            filename = f"{prefix}_{name}_error.png"
            save_png(Image.fromarray(rgb8(np.where(mask[..., None], heat, 0))), filename)
            files[name + "_error"] = filename
    panel = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    offset = 0
    for tile in tiles:
        panel.paste(tile, (offset, 0))
        offset += tile.width
    save_png(panel, f"{prefix}.png")
    panel.thumbnail((960, 360))
    panel.save(directory / "thumbnail.jpg", quality=85)
    files["thumbnail"] = "thumbnail.jpg"
    save_png(Image.fromarray(mask.astype(np.uint8) * 255), f"{prefix}_mask.png")
    depth = np.where(mask & (alpha > 1e-8) & np.isfinite(depth), depth, 0)
    alpha = np.where(mask, alpha, 0)
    np.savez_compressed(directory / f"{prefix}_geometry.npz", depth=depth, alpha=alpha, mask=mask)
    save_png(Image.fromarray(rgb8(depth / depth_max)), f"{prefix}_depth.png")
    save_png(Image.fromarray(rgb8(alpha)), f"{prefix}_alpha.png")
    files.update(
        panel=f"{prefix}.png",
        mask=f"{prefix}_mask.png",
        geometry=f"{prefix}_geometry.npz",
        depth=f"{prefix}_depth.png",
        alpha=f"{prefix}_alpha.png",
    )
    return {key: str(relative / value) for key, value in files.items()}


class ArtifactWriter:
    def __init__(self, capacity, workers=2, png_compress_level=1):
        # Pending includes running jobs: concurrency never expands the memory queue.
        self.workers = min(workers, capacity)
        self.executor = ThreadPoolExecutor(max_workers=self.workers)
        self.pending = deque()
        self.capacity = capacity
        self.results = {}
        self.png_compress_level = png_compress_level
        self.wait_seconds = 0.0
        self.work_seconds = 0.0

    def _write(self, args):
        started = time.monotonic()
        result = write_artifacts(*args, png_compress_level=self.png_compress_level)
        return result, time.monotonic() - started

    def _collect(self):
        index, future = self.pending.popleft()
        started = time.monotonic()
        try:
            result, seconds = future.result()
            self.results[index] = result
            self.work_seconds += seconds
        finally:
            self.wait_seconds += time.monotonic() - started

    def submit(self, index, *args):
        if len(self.pending) >= self.capacity:
            self._collect()
        self.pending.append((index, self.executor.submit(self._write, args)))

    def close(self):
        try:
            while self.pending:
                self._collect()
        finally:
            self.executor.shutdown(wait=True)
