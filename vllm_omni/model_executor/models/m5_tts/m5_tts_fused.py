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


if _HAS_TRITON:

    @triton.jit
    def _decode_attn_kernel(
        Q,
        K,
        V,
        OUT,
        length,
        n_heads: tl.constexpr,
        n_kv_heads: tl.constexpr,
        head_dim: tl.constexpr,
        BLOCK_L: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        head = tl.program_id(0)
        group = n_heads // n_kv_heads
        kv_head = head // group
        d = tl.arange(0, BLOCK_D)
        d_mask = d < head_dim
        q = tl.load(Q + head * head_dim + d, mask=d_mask, other=0.0).to(tl.float32)

        l = tl.arange(0, BLOCK_L)
        l_mask = l < length
        kv_offset = l[:, None] * (n_kv_heads * head_dim) + kv_head * head_dim + d[None, :]
        kv_mask = l_mask[:, None] & d_mask[None, :]
        k = tl.load(K + kv_offset, mask=kv_mask, other=0.0).to(tl.float32)
        v = tl.load(V + kv_offset, mask=kv_mask, other=0.0).to(tl.float32)

        scores = tl.sum(k * q[None, :], axis=1) * (1.0 / tl.sqrt(float(head_dim)))
        scores = tl.where(l_mask, scores, float("-inf"))
        weights = tl.exp(scores - tl.max(scores))
        denom = tl.sum(weights)
        out = tl.sum(weights[:, None] * v, axis=0) / denom
        tl.store(OUT + head * head_dim + d, out.to(OUT.dtype.element_ty), mask=d_mask)


def decode_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    """Single-token attention over the whole cached prefix, in one launch.

    The decode step runs one query row against at most a few dozen cached keys.
    SDPA still pays a fixed cost per call, and the grouped-query path expanded
    K/V with ``repeat_interleave`` first -- two copies per layer per frame. This
    kernel indexes the KV head directly, so neither is needed.
    """
    length = k.shape[0]
    if not fused_kernels_available(q.device) or q.shape[0] != 1:
        return _sdpa_fallback(q, k, v, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim)

    out = torch.empty(1, num_heads, head_dim, device=q.device, dtype=q.dtype)
    _decode_attn_kernel[(num_heads,)](
        q.reshape(-1),
        k,
        v,
        out.reshape(-1),
        length,
        n_heads=num_heads,
        n_kv_heads=num_kv_heads,
        head_dim=head_dim,
        BLOCK_L=triton.next_power_of_2(max(length, 1)),
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return out


def _sdpa_fallback(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> torch.Tensor:
    groups = num_heads // num_kv_heads
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    qh = q.transpose(0, 1).unsqueeze(0)
    kh = k.transpose(0, 1).unsqueeze(0)
    vh = v.transpose(0, 1).unsqueeze(0)
    mask = None
    if q.shape[0] > 1:
        query_pos = torch.arange(k.shape[0] - q.shape[0], k.shape[0], device=q.device)
        key_pos = torch.arange(k.shape[0], device=q.device)
        mask = (key_pos[None, :] <= query_pos[:, None])[None, None]
    out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
    return out.transpose(1, 2).reshape(q.shape[0], num_heads, head_dim)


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
    "decode_attention",
    "fused_kernels_available",
    "rms_norm",
    "sample_top_k_gumbel",
    "sample_top_k_gumbel_batched",
    "silu_mul",
]


if _HAS_TRITON:

    @triton.jit
    def _topk_gumbel_rows_kernel(
        LOGITS,
        NOISE,
        OUT,
        n_elem,
        k,
        forbid_zero: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0)
        offs = tl.arange(0, BLOCK)
        mask = offs < n_elem
        base = row * n_elem
        x = tl.load(LOGITS + base + offs, mask=mask, other=float("-inf")).to(tl.float32)
        if forbid_zero:
            x = tl.where(offs == 0, -1e5, x)

        remaining = x
        threshold = tl.min(x)
        for _ in range(k):
            current_max = tl.max(remaining)
            first_index = tl.max(tl.where(remaining == current_max, offs, -1))
            threshold = current_max
            remaining = tl.where(offs == first_index, float("-inf"), remaining)

        noise = tl.load(NOISE + base + offs, mask=mask, other=0.0).to(tl.float32)
        score = tl.where(x >= threshold, x + noise, float("-inf"))
        best = tl.max(score)
        code = tl.max(tl.where(score == best, offs, -1))
        tl.store(OUT + row, code.to(tl.int64))


def sample_top_k_gumbel_batched(
    logits: torch.Tensor,
    noise: torch.Tensor,
    *,
    top_k: int,
    forbid_zero: bool = False,
) -> torch.Tensor:
    """Row-wise top-k threshold + Gumbel-max for ``[B, V]`` logits in one launch.

    One program per row, so a batch of co-scheduled requests completes in a single
    kernel instead of B launches. Semantics match ``sample_top_k_gumbel`` exactly:
    the k-th largest is found by removing the first index of the running maximum k
    times, so duplicates behave like ``torch.topk``.
    """
    if logits.dim() != 2:
        raise ValueError(f"expected [B, V] logits, got shape {tuple(logits.shape)}")
    rows, n = int(logits.shape[0]), int(logits.shape[1])
    k = int(min(max(top_k, 1), n))

    if not fused_kernels_available(logits.device) or k > 64:
        out = torch.empty(rows, dtype=torch.int64, device=logits.device)
        for row in range(rows):
            scores = logits[row].float()
            if forbid_zero:
                scores = scores.clone()
                scores[0] = -1e5
            if k < n:
                kth = torch.topk(scores, k).values[-1]
                scores = scores.masked_fill(scores < kth, float("-inf"))
            out[row] = torch.argmax(scores + noise[row].to(torch.float32))
        return out

    out = torch.empty(rows, dtype=torch.int64, device=logits.device)
    _topk_gumbel_rows_kernel[(rows,)](
        logits.contiguous(),
        noise.contiguous(),
        out,
        n,
        k,
        forbid_zero=forbid_zero,
        BLOCK=triton.next_power_of_2(n),
    )
    return out
