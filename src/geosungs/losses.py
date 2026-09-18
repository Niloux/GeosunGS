"""Masked photometric losses; SSIM includes only fully valid 11x11 windows."""

import torch
import torch.nn.functional as F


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
