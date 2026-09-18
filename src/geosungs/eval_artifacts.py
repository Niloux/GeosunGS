"""Bounded CPU-only artifact writer; propagate worker failures before returning."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw


def rgb8(value):
    return (np.clip(value, 0, 1) * 255).astype(np.uint8)


def write_artifacts(directory, index, columns, mask, depth, alpha, depth_max):
    prefix = f"{index:06d}"
    tiles = []
    files = {}
    for name, rgb in columns.items():
        valid_rgb = np.where(mask[..., None], rgb, 0)
        filename = f"{prefix}_{name}.png"
        Image.fromarray(rgb8(valid_rgb)).save(directory / filename)
        files[name] = filename
        h, w = mask.shape
        tile = Image.new("RGB", (w, h + 22))
        tile.paste(Image.fromarray(rgb8(valid_rgb)), (0, 22))
        ImageDraw.Draw(tile).text((3, 3), name, fill="white")
        tiles.append(tile)
        if name != "gt":
            error = np.abs(rgb - columns["gt"]).mean(-1)
            heat = np.stack(
                (np.clip(error * 4, 0, 1), np.zeros_like(error), 1 - np.clip(error * 4, 0, 1)), -1
            )
            filename = f"{prefix}_{name}_error.png"
            Image.fromarray(rgb8(np.where(mask[..., None], heat, 0))).save(directory / filename)
            files[name + "_error"] = filename
    panel = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
    offset = 0
    for tile in tiles:
        panel.paste(tile, (offset, 0))
        offset += tile.width
    panel.save(directory / f"{prefix}.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(directory / f"{prefix}_mask.png")
    depth = np.where(mask & (alpha > 1e-8) & np.isfinite(depth), depth, 0)
    alpha = np.where(mask, alpha, 0)
    np.savez_compressed(directory / f"{prefix}_geometry.npz", depth=depth, alpha=alpha, mask=mask)
    Image.fromarray(rgb8(depth / depth_max)).save(directory / f"{prefix}_depth.png")
    Image.fromarray(rgb8(alpha)).save(directory / f"{prefix}_alpha.png")
    files.update(
        panel=f"{prefix}.png",
        mask=f"{prefix}_mask.png",
        geometry=f"{prefix}_geometry.npz",
        depth=f"{prefix}_depth.png",
        alpha=f"{prefix}_alpha.png",
    )
    return files


class ArtifactWriter:
    def __init__(self, capacity):
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.pending = deque()
        self.capacity = capacity
        self.results = {}

    def submit(self, index, *args):
        if len(self.pending) >= self.capacity:
            i, future = self.pending.popleft()
            self.results[i] = future.result()
        self.pending.append((index, self.executor.submit(write_artifacts, *args)))

    def close(self):
        try:
            while self.pending:
                i, future = self.pending.popleft()
                self.results[i] = future.result()
        finally:
            self.executor.shutdown(wait=True)
