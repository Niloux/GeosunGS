"""Masked photometric losses; SSIM includes only fully valid 11x11 windows."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F


class TrainingPhotometric:
    """Run-owned fused workspace; the separable implementation remains a fallback."""

    def __init__(self):
        self.backend = os.environ.get("GEOSUNGS_LOSS_BACKEND", "fused")
        if self.backend not in ("fused", "separable"):
            raise ValueError("GEOSUNGS_LOSS_BACKEND must be fused or separable")
        self.workspace = None

    def __call__(self, pred, target, mask):
        if min(pred.shape[:2]) < 11:
            raise ValueError("SSIM requires images at least 11x11")
        if (
            self.backend == "fused"
            and pred.is_cuda
            and pred.dtype == target.dtype == torch.float32
            and target.device == mask.device == pred.device
            and pred.ndim == 3
            and pred.shape[-1] == 3
            and target.shape == pred.shape
            and mask.shape == pred.shape[:2]
            and mask.dtype == torch.bool
            and not target.requires_grad
        ):
            from ._photometric import Workspace
            from ._photometric import photometric as fused_photometric

            if self.workspace is None:
                self.workspace = Workspace()
            kernel = _separable_windows(pred.device, pred.dtype)[0][0, 0, 0]
            return fused_photometric(pred, target, mask, kernel, self.workspace)
        return training_photometric(pred, target, mask)


def photometric(pred, target, mask):
    valid = mask[..., None].expand_as(pred)
    l1 = (pred - target).abs()[valid].mean()
    mse = (pred - target).square()[valid].mean()
    if min(pred.shape[:2]) < 11:
        raise ValueError("SSIM requires images at least 11x11")
    x, y = [v.permute(2, 0, 1)[None] for v in (pred, target)]
    coords = torch.arange(11, device=x.device, dtype=x.dtype) - 5
    kernel = torch.exp(-coords.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None, :])[None, None].expand(3, 1, 11, 11)

    def blur(v):
        return F.conv2d(v, window, groups=3)

    mx, my = blur(x), blur(y)
    vx, vy, cov = blur(x * x) - mx.square(), blur(y * y) - my.square(), blur(x * y) - mx * my
    ssim_map = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2))
    )
    full = F.avg_pool2d(mask[None, None].float(), 11, stride=1) >= 1
    if not full.any():
        raise ValueError("Mask contains no fully valid 11x11 SSIM window")
    ssim = ssim_map[full.expand_as(ssim_map)].mean()
    return l1, ssim, -10 * torch.log10(mse.clamp_min(1e-12))


@lru_cache(maxsize=16)
def _separable_windows(device, dtype):
    coords = torch.arange(11, device=device, dtype=dtype) - 5
    kernel = torch.exp(-coords.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    return (
        kernel.view(1, 1, 1, 11).expand(3, 1, 1, 11).contiguous(),
        kernel.view(1, 1, 11, 1).expand(3, 1, 11, 1).contiguous(),
    )


def _masked_mean(values, valid, count):
    # Fixed-size reductions avoid CUDA nonzero/index compaction and its host sync.
    # where also prevents ignored nonfinite pixels from entering the sum.
    return torch.where(valid, values, 0).sum() / count


def training_photometric(pred, target, mask):
    if min(pred.shape[:2]) < 11:
        raise ValueError("SSIM requires images at least 11x11")
    valid = mask[..., None]
    count = mask.sum() * pred.shape[-1]
    delta = pred - target
    l1 = _masked_mean(delta.abs(), valid, count)
    mse = _masked_mean(delta.square(), valid, count)
    x, y = [v.permute(2, 0, 1)[None] for v in (pred, target)]
    horizontal, vertical = _separable_windows(x.device, x.dtype)

    def blur(value):
        return F.conv2d(F.conv2d(value, horizontal, groups=3), vertical, groups=3)

    mx, my = blur(x), blur(y)
    vx, vy, cov = (
        blur(x.square()) - mx.square(),
        blur(y.square()) - my.square(),
        blur(x * y) - mx * my,
    )
    ssim_map = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2))
    )
    # A valid window contains no invalid pixels; pooling stays in valid padding mode.
    invalid = (~mask)[None, None].to(dtype=x.dtype)
    full = F.max_pool2d(F.max_pool2d(invalid, (1, 11), stride=1), (11, 1), stride=1) == 0
    windows = full.sum()
    if not windows:
        raise ValueError("Mask contains no fully valid 11x11 SSIM window")
    ssim = _masked_mean(ssim_map, full, windows * pred.shape[-1])
    return l1, ssim, -10 * torch.log10(mse.clamp_min(1e-12))


def masked_psnr(pred, target, mask):
    """PSNR alone for logging, without constructing an unused SSIM graph."""
    mse = _masked_mean((pred - target).square(), mask[..., None], mask.sum() * pred.shape[-1])
    return -10 * torch.log10(mse.clamp_min(1e-12))
