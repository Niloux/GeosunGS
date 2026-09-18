"""CUDA float32 trilinear slicing with sharded grid-gradient accumulation.

Imported lazily by the fused appearance backend. Triton ships with Linux CUDA
PyTorch. No gsplat extension changes, persistent workspaces, or CPU readbacks.
"""

import torch
import triton as tr
import triton.language as tl
from torch.autograd.function import once_differentiable


@tr.jit
def _geometry(
    Z,
    X,
    Y,
    p,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    N: tl.constexpr,
):
    valid = p < N
    z = tl.load(Z + p, valid, other=0)
    x = tl.load(X + p % W, valid, other=-1)
    y = tl.load(Y + (p // W) % H, valid, other=-1)
    # Match grid_sample align_corners=True, padding_mode='border'.
    xf = tl.minimum(tl.maximum(((x + 1) / 2) * (GW - 1), 0), GW - 1)
    yf = tl.minimum(tl.maximum(((y + 1) / 2) * (GH - 1), 0), GH - 1)
    zu = ((z + 1) / 2) * (D - 1)
    zf = tl.minimum(tl.maximum(zu, 0), D - 1)
    x0 = xf.to(tl.int32)
    y0 = yf.to(tl.int32)
    z0 = zf.to(tl.int32)
    return x0, y0, z0, xf - x0, yf - y0, zf - z0, zu


@tr.jit
def _slice_forward(
    G,
    Z,
    X,
    Y,
    OUT,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    p = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, 16)
    x0, y0, z0, fx, fy, fz, _ = _geometry(Z, X, Y, p, H, W, D, GH, GW, N)
    base = ((p // (H * W))[:, None] * 9 + c[None, :]) * (D * GH * GW)
    value = tl.full((BLOCK, 16), 0, tl.float32)
    mask = (p[:, None] < N) & (c[None, :] < 9)
    for dz in tl.static_range(2):
        iz = tl.minimum(z0 + dz, D - 1)
        wz = fz if dz else 1 - fz
        for dy in tl.static_range(2):
            iy = tl.minimum(y0 + dy, GH - 1)
            wy = fy if dy else 1 - fy
            for dx in tl.static_range(2):
                ix = tl.minimum(x0 + dx, GW - 1)
                wx = fx if dx else 1 - fx
                offset = (iz * GH + iy) * GW + ix
                node = tl.load(G + base + offset[:, None], mask, other=0)
                value += node * (wx * wy * wz)[:, None]
    tl.store(OUT + p[:, None] * 9 + c[None, :], value, mask)


@tr.jit
def _slice_backward(
    G,
    Z,
    X,
    Y,
    GO,
    PARTIAL,
    GZ,
    H: tl.constexpr,
    W: tl.constexpr,
    D: tl.constexpr,
    GH: tl.constexpr,
    GW: tl.constexpr,
    N: tl.constexpr,
    GRID_SIZE: tl.constexpr,
    SHARDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    p = block * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, 16)
    x0, y0, z0, fx, fy, fz, zu = _geometry(Z, X, Y, p, H, W, D, GH, GW, N)
    base = ((p // (H * W))[:, None] * 9 + c[None, :]) * (D * GH * GW)
    mask = (p[:, None] < N) & (c[None, :] < 9)
    grad = tl.load(GO + p[:, None] * 9 + c[None, :], mask, other=0)
    dz_value = tl.full((BLOCK, 16), 0, tl.float32)
    for dz in tl.static_range(2):
        iz = tl.minimum(z0 + dz, D - 1)
        wz = fz if dz else 1 - fz
        sign = 1.0 if dz else -1.0
        for dy in tl.static_range(2):
            iy = tl.minimum(y0 + dy, GH - 1)
            wy = fy if dy else 1 - fy
            for dx in tl.static_range(2):
                ix = tl.minimum(x0 + dx, GW - 1)
                wx = fx if dx else 1 - fx
                offset = base + ((iz * GH + iy) * GW + ix)[:, None]
                node = tl.load(G + offset, mask, other=0)
                dz_value += node * (wx * wy * sign)[:, None]
                # Neighboring blocks use separate small grids, reducing contention.
                tl.atomic_add(
                    PARTIAL + (block % SHARDS) * GRID_SIZE + offset,
                    grad * (wx * wy * wz)[:, None],
                    mask,
                    sem="relaxed",
                )
    # grid_sample's border derivative is zero at both endpoints (also z == +/-1).
    grad_z = tl.sum(grad * dz_value, axis=1) * ((D - 1) / 2)
    grad_z = tl.where((zu > 0) & (zu < D - 1), grad_z, 0.0)
    tl.store(GZ + p, grad_z, p < N)


class _Slice(torch.autograd.Function):
    @staticmethod
    def forward(ctx, grid, z, x, y):
        grid, z, x, y = (v.contiguous() for v in (grid, z, x, y))
        batch, height, width = z.shape
        out = torch.empty((batch, height, width, 9), device=z.device, dtype=z.dtype)
        _, _, depth, gh, gw = grid.shape
        _slice_forward[(tr.cdiv(z.numel(), 64),)](
            grid,
            z,
            x,
            y,
            out,
            height,
            width,
            depth,
            gh,
            gw,
            z.numel(),
            64,
            enable_fp_fusion=False,
        )
        ctx.save_for_backward(grid, z, x, y)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        grid, z, x, y = ctx.saved_tensors
        _, height, width = z.shape
        _, _, depth, gh, gw = grid.shape
        # Transient storage scales with selected grids, never the full frame table.
        shards = 32
        partial = torch.zeros((shards, *grid.shape), device=grid.device, dtype=grid.dtype)
        gz = torch.empty_like(z)
        _slice_backward[(tr.cdiv(z.numel(), 64),)](
            grid,
            z,
            x,
            y,
            grad_output.contiguous(),
            partial,
            gz,
            height,
            width,
            depth,
            gh,
            gw,
            z.numel(),
            grid.numel(),
            shards,
            64,
            enable_fp_fusion=False,
        )
        return partial.sum(dim=0), gz, None, None


def slice_grid(grid, z, x, y):
    """Only called for CUDA float32; x/y are constant normalized coordinates."""
    return _Slice.apply(grid, z, x, y)
