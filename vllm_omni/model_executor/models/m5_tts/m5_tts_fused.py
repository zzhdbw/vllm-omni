# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused kernels for the M5-TTS decode loop.

At serving batch size the depth decoder issues ~3700 kernels per 80 ms frame, and
profiling shows most of the GPU time is spent in kernels that each do a few
microseconds of work: RMSNorm alone expands into a pow, a mean, an rsqrt and two
multiplies, and every projection is a batch-1 GEMV. These kernels collapse the
per-layer elementwise chains into one launch each; the projections are fused by
concatenating their weights at load time, which needs no kernel.

Every entry point falls back to the equivalent PyTorch expression when Triton or
CUDA is unavailable, so the CPU tests and non-CUDA backends keep working.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:  # pragma: no cover - import guard
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - Triton is optional
    triton = None
    tl = None
    _HAS_TRITON = False


def fused_kernels_available(device: torch.device | str | None = None) -> bool:
    """Whether the Triton path can run here."""
    if not _HAS_TRITON:
        return False
    if device is None:
        return torch.cuda.is_available()
    return torch.device(device).type == "cuda"


if _HAS_TRITON:

    @triton.jit
    def _rms_norm_kernel(
        X, W, Y,
        stride: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + cols, (x * rstd * w).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rms_norm_kernel(
        X, R, W, Y, OUT,
        stride: tl.constexpr,
        n_cols: tl.constexpr,
        eps: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        off = row * stride + cols
        x = tl.load(X + off, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(R + off, mask=mask, other=0.0).to(tl.float32)
        total = x + r
        var = tl.sum(total * total, axis=0) / n_cols
        rstd = 1.0 / tl.sqrt(var + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(OUT + off, total.to(OUT.dtype.element_ty), mask=mask)
        tl.store(Y + off, (total * rstd * w).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _silu_mul_kernel(G, U, O, n_elem, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elem
        g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
        silu = g * tl.sigmoid(g)
        tl.store(O + offs, (silu * u).to(O.dtype.element_ty), mask=mask)

    @triton.jit
    def _rope_kernel(
        X, COS, SIN, Y,
        n_rows: tl.constexpr,
        n_heads: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        head = row % n_heads
        t = row // n_heads
        half = head_dim // 2
        d = tl.arange(0, BLOCK)
        mask = d < head_dim
        base = (t * n_heads + head) * head_dim
        x = tl.load(X + base + d, mask=mask, other=0.0).to(tl.float32)
        partner_index = tl.where(d < half, d + half, d - half)
        partner = tl.load(X + base + partner_index, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(COS + t * head_dim + d, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(SIN + t * head_dim + d, mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(d < half, -1.0, 1.0)
        tl.store(Y + base + d, (x * cos + sign * partner * sin).to(Y.dtype.element_ty), mask=mask)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, computed in float32 like the reference."""
    if not fused_kernels_available(x.device) or x.shape[-1] > 8192:
        xf = x.float()
        return ((weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype))

    x = x.contiguous()
    out = torch.empty_like(x)
    n_cols = x.shape[-1]
    rows = x.numel() // n_cols
    _rms_norm_kernel[(rows,)](
        x, weight, out,
        stride=n_cols, n_cols=n_cols, eps=eps,
        BLOCK=triton.next_power_of_2(n_cols),
    )
    return out


def add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``residual + x`` and its RMSNorm in one launch; returns (total, normed)."""
    if not fused_kernels_available(x.device) or x.shape[-1] > 8192:
        total = residual + x
        xf = total.float()
        return total, (weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    x = x.contiguous()
    residual = residual.contiguous()
    total = torch.empty_like(x)
    normed = torch.empty_like(x)
    n_cols = x.shape[-1]
    rows = x.numel() // n_cols
    _add_rms_norm_kernel[(rows,)](
        x, residual, weight, normed, total,
        stride=n_cols, n_cols=n_cols, eps=eps,
        BLOCK=triton.next_power_of_2(n_cols),
    )
    return total, normed


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """``silu(gate) * up`` in one launch."""
    if not fused_kernels_available(gate.device):
        return F.silu(gate) * up

    gate = gate.contiguous()
    up = up.contiguous()
    out = torch.empty_like(gate)
    n = gate.numel()
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n, block),)](gate, up, out, n, BLOCK=block)
    return out


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotary embedding for ``[T, H, D]`` with ``cos``/``sin`` shaped ``[T, D]``."""
    if not fused_kernels_available(x.device) or x.shape[-1] % 2:
        return _apply_rope_torch(x, cos, sin)

    x = x.contiguous()
    out = torch.empty_like(x)
    t, h, d = x.shape
    _rope_kernel[(t * h,)](
        x, cos.contiguous(), sin.contiguous(), out,
        n_rows=t, n_heads=h, head_dim=d,
        BLOCK=triton.next_power_of_2(d),
    )
    return out


def _apply_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


__all__ = [
    "add_rms_norm",
    "apply_rope",
    "fused_kernels_available",
    "rms_norm",
    "silu_mul",
]
