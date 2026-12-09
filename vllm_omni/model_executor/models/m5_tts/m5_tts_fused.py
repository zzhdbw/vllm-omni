# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: E741, N803 - Triton kernel parameters use kernel-style capitals.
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
        X,
        W,
        Y,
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
        X,
        R,
        W,
        Y,
        OUT,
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
        X,
        COS,
        SIN,
        Y,
        offset,
        row_stride,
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
        x_base = offset + t * row_stride + head * head_dim
        y_base = (t * n_heads + head) * head_dim
        x = tl.load(X + x_base + d, mask=mask, other=0.0).to(tl.float32)
        partner_index = tl.where(d < half, d + half, d - half)
        partner = tl.load(X + x_base + partner_index, mask=mask, other=0.0).to(tl.float32)
        cos = tl.load(COS + t * head_dim + d, mask=mask, other=0.0).to(tl.float32)
        sin = tl.load(SIN + t * head_dim + d, mask=mask, other=0.0).to(tl.float32)
        sign = tl.where(d < half, -1.0, 1.0)
        tl.store(Y + y_base + d, (x * cos + sign * partner * sin).to(Y.dtype.element_ty), mask=mask)


if _HAS_TRITON:

    @triton.jit
    def _topk_gumbel_kernel(
        LOGITS,
        NOISE,
        OUT,
        n_elem,
        k,
        forbid_zero: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.arange(0, BLOCK)
        mask = offs < n_elem
        x = tl.load(LOGITS + offs, mask=mask, other=float("-inf")).to(tl.float32)
        if forbid_zero:
            x = tl.where(offs == 0, -1e5, x)

        remaining = x
        threshold = tl.min(x)
        for _ in range(k):
            current_max = tl.max(remaining)
            first_index = tl.max(tl.where(remaining == current_max, offs, -1))
            threshold = current_max
            remaining = tl.where(offs == first_index, float("-inf"), remaining)

        noise = tl.load(NOISE + offs, mask=mask, other=0.0).to(tl.float32)
        score = tl.where(x >= threshold, x + noise, float("-inf"))
        best = tl.max(score)
        code = tl.max(tl.where(score == best, offs, -1))
        tl.store(OUT, code.to(tl.int64))


def sample_top_k_gumbel(
    logits: torch.Tensor,
    noise: torch.Tensor,
    *,
    top_k: int,
    forbid_zero: bool = False,
) -> torch.Tensor:
    """Top-k threshold and Gumbel-max sampling for one codebook row.

    Matches ``topk(logits, k).values[-1]`` followed by
    ``argmax(where(logits < kth, -inf, logits + noise))`` exactly: the k-th
    largest is found by removing the first index of the running maximum k times,
    so duplicates behave like torch's topk. Falls back to torch when the kernel
    cannot run.
    """
    n = logits.numel()
    k = int(min(max(top_k, 1), n))
    use_kernel = fused_kernels_available(logits.device) and k <= 64 and logits.dtype == torch.float32
    if not use_kernel:
        scores = logits.float()
        if forbid_zero:
            scores = scores.clone()
            scores[0] = -1e5
        if k < n:
            kth = torch.topk(scores, k).values[-1]
            scores = scores.masked_fill(scores < kth, float("-inf"))
        return torch.argmax(scores + noise.to(torch.float32)).to(torch.int64)

    out = torch.zeros((), device=logits.device, dtype=torch.int64)
    _topk_gumbel_kernel[(1,)](
        logits.contiguous(),
        noise.contiguous(),
        out,
        n,
        k,
        forbid_zero=forbid_zero,
        BLOCK=triton.next_power_of_2(n),
    )
    return out


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """RMSNorm over the last dim, computed in float32 like the reference."""
    if not fused_kernels_available(x.device) or x.shape[-1] > 8192:
        xf = x.float()
        return (weight * xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)

    x = x.contiguous()
    out = torch.empty_like(x)
    n_cols = x.shape[-1]
    rows = x.numel() // n_cols
    _rms_norm_kernel[(rows,)](
        x,
        weight,
        out,
        stride=n_cols,
        n_cols=n_cols,
        eps=eps,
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
        x,
        residual,
        weight,
        normed,
        total,
        stride=n_cols,
        n_cols=n_cols,
        eps=eps,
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
        x,
        cos.contiguous(),
        sin.contiguous(),
        out,
        0,
        h * d,
        n_heads=h,
        head_dim=d,
        BLOCK=triton.next_power_of_2(d),
    )
    return out


def apply_rope_slice(
    fused_qkv: torch.Tensor,
    offset: int,
    n_heads: int,
    head_dim: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """RoPE straight out of a column slice of a fused QKV projection.

    Slicing ``[t, 3 * hidden]`` into q/k/v yields non-contiguous views, and the
    generic kernel's ``contiguous()`` call copied them first -- two extra kernels
    per layer per frame. Reading with an explicit row stride writes the result
    contiguous in one launch instead.
    """
    t = fused_qkv.shape[0]
    out = torch.empty(t, n_heads, head_dim, device=fused_qkv.device, dtype=fused_qkv.dtype)
    if not fused_kernels_available(fused_qkv.device) or head_dim % 2:
        view = fused_qkv[:, offset : offset + n_heads * head_dim].view(t, n_heads, head_dim)
        return _apply_rope_torch(view, cos, sin)
    _rope_kernel[(t * n_heads,)](
        fused_qkv,
        cos.contiguous(),
        sin.contiguous(),
        out,
        int(offset),
        int(fused_qkv.shape[1]),
        n_heads=n_heads,
        head_dim=head_dim,
        BLOCK=triton.next_power_of_2(head_dim),
    )
    return out


def _apply_rope_torch(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


__all__ = [
    "add_rms_norm",
    "apply_rope",
    "apply_rope_slice",
    "fused_kernels_available",
    "rms_norm",
    "sample_top_k_gumbel",
    "silu_mul",
]
