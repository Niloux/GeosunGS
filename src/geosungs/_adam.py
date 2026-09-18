"""Cross-parameter Adam dispatch, retaining ordinary FP32 PyTorch state tensors."""

import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@tr.jit
def _prepare(STEPS, RATES, COEFF, BETA1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr):
    for j in tl.static_range(len(STEPS)):
        step = tl.load(STEPS[j]) + 1.0
        tl.store(STEPS[j], step)
        # Match PyTorch's double-precision bias-correction calculation without
        # reading counters onto the CPU. The parameter kernel remains FP32.
        t = step.to(tl.float64)
        bc1 = 1.0 - libdevice.pow(tl.full((), BETA1, tl.float64), t)
        bc2 = libdevice.sqrt(1.0 - libdevice.pow(tl.full((), BETA2, tl.float64), t))
        tl.store(COEFF + j * 2, RATES[j].to(tl.float64) / bc1)
        tl.store(COEFF + j * 2 + 1, bc2)


@tr.jit
def _update(
    PARAMS,
    GRADS,
    FIRST,
    SECOND,
    SIZES,
    COEFF,
    BETA1: tl.constexpr,
    BETA2: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    block = tl.program_id(0)
    start = 0
    for j in tl.static_range(len(PARAMS)):
        blocks = tl.cdiv(SIZES[j], BLOCK)
        if (block >= start) & (block < start + blocks):
            i = (block - start) * BLOCK + tl.arange(0, BLOCK)
            valid = i < SIZES[j]
            p = tl.load(PARAMS[j] + i, valid, other=0)
            g = tl.load(GRADS[j] + i, valid, other=0)
            m = tl.load(FIRST[j] + i, valid, other=0)
            v = tl.load(SECOND[j] + i, valid, other=0)
            m = BETA1 * m + (1.0 - BETA1) * g
            v = BETA2 * v + (1.0 - BETA2) * g * g
            step_size = tl.load(COEFF + j * 2)
            bc2 = tl.load(COEFF + j * 2 + 1)
            p -= step_size * m / (tl.sqrt(v) / bc2 + EPS)
            tl.store(PARAMS[j] + i, p, valid)
            tl.store(FIRST[j] + i, m, valid)
            tl.store(SECOND[j] + i, v, valid)
        start += blocks


def update(entries, coefficients, betas, eps):
    params, grads, first, second, steps, rates = zip(*entries, strict=True)
    sizes = tuple(p.numel() for p in params)
    _prepare[(1,)](steps, rates, coefficients, *betas, eps, enable_fp_fusion=False)
    _update[(sum(tr.cdiv(n, 256) for n in sizes),)](
        params,
        grads,
        first,
        second,
        sizes,
        coefficients,
        *betas,
        eps,
        256,
        enable_fp_fusion=False,
    )
