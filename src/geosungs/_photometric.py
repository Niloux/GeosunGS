"""FP32 masked photometric kernels for the single-image training loop.

Like LFS's loss workspace, intermediate buffers are reused across steps. This is
an independent implementation with GeosunGS's valid-window SSIM definition:
Gaussian sigma=1.5, width=11, no padding, and all 121 mask pixels must be valid.
Five local statistics share two separable passes; the analytic backward uses
two passes over three derivative fields. No pixel-sized autograd graph is built.
"""

import torch
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable


@tr.jit
def _horizontal(X, Y, MASK, K, TMP, HMASK, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = H * W * 3
    col = (i // 3) % W
    inside = (i < n) & (col >= 5) & (col < W - 5)
    mx = tl.full((BLOCK,), 0, tl.float32)
    my = tl.full((BLOCK,), 0, tl.float32)
    xx = tl.full((BLOCK,), 0, tl.float32)
    yy = tl.full((BLOCK,), 0, tl.float32)
    xy = tl.full((BLOCK,), 0, tl.float32)
    full = inside
    for j in tl.static_range(11):
        w = tl.load(K + j)
        at = i + (j - 5) * 3
        x = tl.load(X + at, inside, other=0)
        y = tl.load(Y + at, inside, other=0)
        full = full & tl.load(MASK + at // 3, inside, other=False)
        mx += w * x
        my += w * y
        xx += w * (x * x)
        yy += w * (y * y)
        xy += w * (x * y)
    tl.store(TMP + i, mx, i < n)
    tl.store(TMP + n + i, my, i < n)
    tl.store(TMP + 2 * n + i, xx, i < n)
    tl.store(TMP + 3 * n + i, yy, i < n)
    tl.store(TMP + 4 * n + i, xy, i < n)
    tl.store(HMASK + i // 3, full, (i < n) & (i % 3 == 0))


@tr.jit
def _vertical(
    X, Y, MASK, K, TMP, HMASK, DERIV, PART, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr
):
    block = tl.program_id(0)
    i = block * BLOCK + tl.arange(0, BLOCK)
    n = H * W * 3
    blocks = tl.cdiv(n, BLOCK)
    row, col = i // (W * 3), (i // 3) % W
    inside = (i < n) & (row >= 5) & (row < H - 5) & (col >= 5) & (col < W - 5)
    mx = tl.full((BLOCK,), 0, tl.float32)
    my = tl.full((BLOCK,), 0, tl.float32)
    xx = tl.full((BLOCK,), 0, tl.float32)
    yy = tl.full((BLOCK,), 0, tl.float32)
    xy = tl.full((BLOCK,), 0, tl.float32)
    full = inside
    for j in tl.static_range(11):
        w = tl.load(K + j)
        at = i + (j - 5) * W * 3
        mx += w * tl.load(TMP + at, inside, other=0)
        my += w * tl.load(TMP + n + at, inside, other=0)
        xx += w * tl.load(TMP + 2 * n + at, inside, other=0)
        yy += w * tl.load(TMP + 3 * n + at, inside, other=0)
        xy += w * tl.load(TMP + 4 * n + at, inside, other=0)
        full = full & tl.load(HMASK + at // 3, inside, other=False)

    a = 2 * mx * my + 0.01 * 0.01
    b = 2 * (xy - mx * my) + 0.03 * 0.03
    c = mx * mx + my * my + 0.01 * 0.01
    d = (xx - mx * mx) + (yy - my * my) + 0.03 * 0.03
    ssim = (a * b) / (c * d)
    # Independent statistics: mx=G*x, xx=G*x^2, xy=G*(x*y).
    dxx = -ssim / d
    dxy = 2 * a / (c * d)
    dmx = 2 * my * b / (c * d) - 2 * mx * ssim / c - 2 * mx * dxx - my * dxy
    tl.store(DERIV + i, tl.where(full, dmx, 0), i < n)
    tl.store(DERIV + n + i, tl.where(full, dxx, 0), i < n)
    tl.store(DERIV + 2 * n + i, tl.where(full, dxy, 0), i < n)

    valid = tl.load(MASK + i // 3, i < n, other=False)
    delta = tl.load(X + i, i < n, other=0) - tl.load(Y + i, i < n, other=0)
    tl.store(PART + block, tl.sum(tl.where(valid, tl.abs(delta), 0)))
    tl.store(PART + blocks + block, tl.sum(tl.where(full, ssim, 0)))
    tl.store(PART + 2 * blocks + block, tl.sum(tl.where(valid, delta * delta, 0)))
    tl.store(PART + 3 * blocks + block, tl.sum(valid.to(tl.float32)))
    tl.store(PART + 4 * blocks + block, tl.sum(full.to(tl.float32)))


@tr.jit
def _reduce(PART, OUT, COUNTS, N: tl.constexpr, BLOCK: tl.constexpr):
    # Strided partial reduction keeps the program size bounded at high resolution.
    i = tl.arange(0, BLOCK)
    l1 = tl.full((BLOCK,), 0, tl.float32)
    ss = tl.full((BLOCK,), 0, tl.float32)
    mse = tl.full((BLOCK,), 0, tl.float32)
    pixels = tl.full((BLOCK,), 0, tl.float32)
    windows = tl.full((BLOCK,), 0, tl.float32)
    for start in range(tl.cdiv(N, BLOCK)):
        at = start * BLOCK + i
        l1 += tl.load(PART + at, at < N, other=0)
        ss += tl.load(PART + N + at, at < N, other=0)
        mse += tl.load(PART + 2 * N + at, at < N, other=0)
        pixels += tl.load(PART + 3 * N + at, at < N, other=0)
        windows += tl.load(PART + 4 * N + at, at < N, other=0)
    p, w = tl.sum(pixels), tl.sum(windows)
    tl.store(OUT, tl.sum(l1) / p)
    tl.store(OUT + 1, tl.sum(ss) / w)
    tl.store(OUT + 2, tl.sum(mse) / p)
    tl.store(COUNTS, p)
    tl.store(COUNTS + 1, w)


@tr.jit
def _backward_horizontal(DERIV, K, TMP, H: tl.constexpr, W: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = H * W * 3
    col = (i // 3) % W
    a = tl.full((BLOCK,), 0, tl.float32)
    b = tl.full((BLOCK,), 0, tl.float32)
    c = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(11):
        x = col + j - 5
        valid = (i < n) & (x >= 0) & (x < W)
        at = i + (j - 5) * 3
        w = tl.load(K + j)
        a += w * tl.load(DERIV + at, valid, other=0)
        b += w * tl.load(DERIV + n + at, valid, other=0)
        c += w * tl.load(DERIV + 2 * n + at, valid, other=0)
    tl.store(TMP + i, a, i < n)
    tl.store(TMP + n + i, b, i < n)
    tl.store(TMP + 2 * n + i, c, i < n)


@tr.jit
def _backward_vertical(
    X,
    Y,
    MASK,
    K,
    TMP,
    COUNTS,
    GL1,
    GSSIM,
    GMSE,
    GX,
    H: tl.constexpr,
    W: tl.constexpr,
    HAS_L1: tl.constexpr,
    HAS_SSIM: tl.constexpr,
    HAS_MSE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = H * W * 3
    row = i // (W * 3)
    a = tl.full((BLOCK,), 0, tl.float32)
    b = tl.full((BLOCK,), 0, tl.float32)
    c = tl.full((BLOCK,), 0, tl.float32)
    if HAS_SSIM:
        for j in tl.static_range(11):
            y = row + j - 5
            valid = (i < n) & (y >= 0) & (y < H)
            at = i + (j - 5) * W * 3
            w = tl.load(K + j)
            a += w * tl.load(TMP + at, valid, other=0)
            b += w * tl.load(TMP + n + at, valid, other=0)
            c += w * tl.load(TMP + 2 * n + at, valid, other=0)
    x = tl.load(X + i, i < n, other=0)
    y = tl.load(Y + i, i < n, other=0)
    delta = x - y
    grad = tl.full((BLOCK,), 0, tl.float32)
    if HAS_SSIM:
        grad += (a + 2 * x * b + y * c) * (tl.load(GSSIM) / tl.load(COUNTS + 1))
    if HAS_L1:
        sign = tl.where(delta > 0, 1.0, tl.where(delta < 0, -1.0, 0.0))
        grad += sign * (tl.load(GL1) / tl.load(COUNTS))
    if HAS_MSE:
        grad += 2 * delta * (tl.load(GMSE) / tl.load(COUNTS))
    valid = tl.load(MASK + i // 3, i < n, other=False)
    tl.store(GX + i, tl.where(valid, grad, 0), i < n)


class Workspace:
    """One shape/stream at a time, bounded independently of dataset size.

    Version bumps make a retained old graph fail clearly after buffers have been
    reused instead of silently reading another image's derivatives. Normal
    training completes backward before the next forward, on the same stream.
    """

    def __init__(self):
        self.key = None

    def prepare(self, pred, kernel):
        key = (tuple(pred.shape), pred.device, torch.cuda.current_stream(pred.device).cuda_stream)
        if key != self.key:
            h, w, _ = pred.shape
            self.scratch = torch.empty((5, h, w, 3), device=pred.device, dtype=torch.float32)
            self.derivatives = torch.empty((3, h, w, 3), device=pred.device, dtype=torch.float32)
            self.horizontal_mask = torch.empty((h, w), dtype=torch.bool, device=pred.device)
            self.partial = torch.empty(
                (5, tr.cdiv(pred.numel(), 256)), device=pred.device, dtype=torch.float32
            )
            self.counts = torch.empty(2, device=pred.device, dtype=torch.float32)
            self.kernel = kernel.contiguous()
            self.key = key
        torch.autograd.graph.increment_version((self.derivatives, self.counts))


class _Photometric(torch.autograd.Function):
    @staticmethod
    def forward(ctx, pred, target, mask, kernel, workspace):
        pred, target, mask = (v.contiguous() for v in (pred, target, mask))
        workspace.prepare(pred, kernel)
        h, w, _ = pred.shape
        grid = (tr.cdiv(pred.numel(), 256),)
        args = dict(enable_fp_fusion=False)
        _horizontal[grid](
            pred,
            target,
            mask,
            workspace.kernel,
            workspace.scratch,
            workspace.horizontal_mask,
            h,
            w,
            256,
            **args,
        )
        _vertical[grid](
            pred,
            target,
            mask,
            workspace.kernel,
            workspace.scratch,
            workspace.horizontal_mask,
            workspace.derivatives,
            workspace.partial,
            h,
            w,
            256,
            **args,
        )
        out = torch.empty(3, device=pred.device, dtype=torch.float32)
        _reduce[(1,)](workspace.partial, out, workspace.counts, grid[0], 1024, **args)
        # Preserve the existing on-demand error and its timing; no dataset preflight.
        if not workspace.counts[1].item():
            raise ValueError("Mask contains no fully valid 11x11 SSIM window")
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            pred, target, mask, workspace.kernel, workspace.derivatives, workspace.counts
        )
        ctx.scratch = workspace.scratch
        return tuple(out.unbind())

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_l1, grad_ssim, grad_mse):
        pred, target, mask, kernel, derivatives, counts = ctx.saved_tensors
        h, w, _ = pred.shape
        grid = (tr.cdiv(pred.numel(), 256),)
        if grad_ssim is not None:
            _backward_horizontal[grid](
                derivatives, kernel, ctx.scratch, h, w, 256, enable_fp_fusion=False
            )
        grad = torch.empty_like(pred)
        # Unused pointers are removed by constexpr branches, not dereferenced.
        _backward_vertical[grid](
            pred,
            target,
            mask,
            kernel,
            ctx.scratch,
            counts,
            counts if grad_l1 is None else grad_l1,
            counts if grad_ssim is None else grad_ssim,
            counts if grad_mse is None else grad_mse,
            grad,
            h,
            w,
            grad_l1 is not None,
            grad_ssim is not None,
            grad_mse is not None,
            256,
            enable_fp_fusion=False,
        )
        return grad, None, None, None, None


def photometric(pred, target, mask, kernel, workspace):
    l1, ssim, mse = _Photometric.apply(pred, target, mask, kernel, workspace)
    return l1, ssim, -10 * torch.log10(mse.clamp_min(1e-12))
