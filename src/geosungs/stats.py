"""One append-only CSV for training, checkpoints and evaluation."""

import csv
import json
from pathlib import Path

FIELDS = [
    "stage",
    "step",
    "split",
    "branch",
    "views",
    "valid_pixels",
    "loss",
    "l1",
    "ssim",
    "psnr",
    "appearance_psnr",
    "lpips",
    "gaussians",
    "sky_gaussians",
    "seconds",
    "peak_vram_bytes",
    "checkpoint",
    "checkpoint_bytes",
    "details",
]


def write_stats(output, stage, values):
    path = Path(output) / "stats.csv"
    row = {k: v for k, v in values.items() if k in FIELDS}
    row["stage"] = stage
    row["details"] = json.dumps({k: v for k, v in values.items() if k not in FIELDS})
    exists = path.exists()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
