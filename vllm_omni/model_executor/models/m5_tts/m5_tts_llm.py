# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-compatible LLaMA primitives for M5-TTS.

M5's backbone and depth decoder are stock LLaMA decoder layers (RMSNorm,
SwiGLU, GQA, Llama-3 RoPE scaling) loaded from a plain ``model.safetensors``
whose key layout is ``backbone.layers.N.self_attn.q_proj.weight`` etc. Rather
than depend on a transformers version's ``LlamaDecoderLayer`` signature --
which has churned repeatedly (``past_key_value`` vs ``past_key_values``,
``position_embeddings`` plumbing) -- this module re-implements the ~80 lines of
math that actually matter, so the numerics are pinned and reviewable.

Reference values that must not drift (they silently degrade audio, they do not
crash): RMSNorm eps 1e-5, no q/k norm, no attention bias, SwiGLU, and the
Llama-3 RoPE rescaling (theta 5e5, factor 32, high 4.0, low 1.0, original
max position 2048).
"""

from __future__ import annotations

import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import m5_tts_fused as fused
from .configuration_m5_tts import M5StackSpec


def _fused_enabled(device: torch.device) -> bool:
    """Triton fusion is on by default where it can run; the env var forces it off."""
    if os.environ.get("M5_TTS_FUSED_KERNELS", "1") == "0":
        return False
    return fused.fused_kernels_available(device)


class M5RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _fused_enabled(x.device):
            return fused.rms_norm(x, self.weight, self.eps)
        input_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(input_dtype)


def llama3_rope_inv_freq(spec: M5StackSpec, device: torch.device) -> torch.Tensor:
    """Inverse frequencies with the Llama-3 long-context rescaling applied.

    Mirrors ``transformers``' ``_compute_llama3_parameters``: frequencies whose
    wavelength is shorter than ``orig_max/high_freq_factor`` are untouched,
    longer than ``orig_max/low_freq_factor`` are divided by ``factor``, and the
    band in between is linearly blended. Skipping the blend keeps audio
    intelligible but shifts prosody, so it is applied unconditionally.
    """
    dim = spec.head_dim
    exponents = torch.arange(0, dim, 2, device=device).float() / dim
    inv_freq = 1.0 / (spec.rope_theta**exponents)
    wavelen = 2 * math.pi / inv_freq
    low_freq_wavelen = spec.rope_original_max_position / spec.rope_low_freq_factor
    high_freq_wavelen = spec.rope_original_max_position / spec.rope_high_freq_factor
    scaled = inv_freq / spec.rope_scale_factor
    smooth = (spec.rope_original_max_position / wavelen - spec.rope_low_freq_factor) / (
        spec.rope_high_freq_factor - spec.rope_low_freq_factor
    )
    blended = (1 - smooth) * scaled + smooth * inv_freq
    inv_freq = torch.where(
        wavelen < high_freq_wavelen, inv_freq, torch.where(wavelen > low_freq_wavelen, scaled, blended)
    )
    return inv_freq


def rope_cos_sin(inv_freq: torch.Tensor, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``positions`` [T] -> cos/sin broadcastable against ``[T, H, D]``."""
    freqs = torch.outer(positions.float(), inv_freq.to(positions.device))
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if _fused_enabled(x.device):
        return fused.apply_rope(x, cos, sin)
    return x * cos + _rotate_half(x) * sin


class M5LayerKVCache:
    """Fixed-capacity append-only KV cache for **one layer** of one request.

    Preallocated so the decode loop performs no allocation per frame; M5 emits
    16 codes per frame at 12.5 fps, so this runs ~200 times per second of
    audio and allocator noise shows up as latency jitter.
    """

    __slots__ = ("k", "v", "length", "max_len", "num_kv_heads", "head_dim", "batch_size")

    def __init__(
        self,
        spec: M5StackSpec,
        max_len: int,
        device: torch.device,
        dtype: torch.dtype,
        batch_size: int = 0,
    ) -> None:
        self.max_len = int(max_len)
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        # The default layout is the unbatched one the graph runner bakes its
        # offsets into; a batch dimension is only allocated when a caller asks
        # for it, so the validated single-request path stays byte-identical.
        self.batch_size = int(batch_size)
        if self.batch_size > 0:
            shape = (self.batch_size, self.max_len, spec.num_kv_heads, spec.head_dim)
        else:
            shape = (self.max_len, spec.num_kv_heads, spec.head_dim)
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros_like(self.k)
        self.length = 0

    def reset(self) -> None:
        self.length = 0

    def append(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write rows at the cursor; a 4-D input is the batched case."""
        batched = k.dim() == 4
        if batched != (self.batch_size > 0):
            raise RuntimeError(f"M5 KV cache layout mismatch: batch_size={self.batch_size}, input rank={k.dim()}")
        t = k.shape[1] if batched else k.shape[0]
        end = self.length + t
        if end > self.max_len:
            raise RuntimeError(f"M5 KV cache overflow: {end} > {self.max_len}")
        if batched:
            self.k[:, self.length : end].copy_(k)
            self.v[:, self.length : end].copy_(v)
        else:
            self.k[self.length : end].copy_(k)
            self.v[self.length : end].copy_(v)
        self.length = end
        if batched:
            return self.k[:, :end], self.v[:, :end]
        return self.k[:end], self.v[:end]


class M5KVCache:
    """One per-layer cache per stack, with a shared position counter.

    Attention state is per layer -- a single shared buffer would interleave
    every layer's keys into the same rows and silently produce garbage audio
    while still looking shape-correct. Callers only ever need ``length`` and
    the per-layer handles, so this wrapper keeps the ergonomics simple.
    """

    __slots__ = ("layers",)

    def __init__(self, layers: list[M5LayerKVCache]) -> None:
        self.layers = layers

    @property
    def length(self) -> int:
        return self.layers[0].length if self.layers else 0

    def reset(self) -> None:
        for layer in self.layers:
            layer.reset()

    def set_length(self, length: int) -> None:
        """Force the write cursor without touching the buffers.

        Only meaningful for CUDA-graph capture: ``append`` computes its slice
        bounds from ``length`` in Python, so the value is *baked into* the
        captured ops. Setting it before each capture lets one shared buffer
        back a whole set of per-position graphs while keeping the K/V contents
        that earlier replays wrote.
        """
        for layer in self.layers:
            layer.length = int(length)


class M5Attention(nn.Module):
    def __init__(self, spec: M5StackSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_heads
        self.num_kv_heads = spec.num_kv_heads
        self.head_dim = spec.head_dim
        self.num_groups = spec.num_heads // spec.num_kv_heads
        self.q_proj = nn.Linear(spec.hidden_size, spec.num_heads * spec.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, spec.num_kv_heads * spec.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, spec.num_kv_heads * spec.head_dim, bias=False)
        self.o_proj = nn.Linear(spec.num_heads * spec.head_dim, spec.hidden_size, bias=False)
        self._qkv_weight: torch.Tensor | None = None

    def _forward_batched(self, x, cos, sin, cache):
        """Attention for ``[B, T, hidden]``: one SDPA over the whole batch.

        The single-row path keeps its fused kernels; batching here is about
        amortising the decode loop across requests, so this path favours clarity
        and lets each row use the same RoPE kernel in turn (B is at most
        ``max_num_seqs``).
        """
        b, t, _ = x.shape
        d = self.head_dim
        use_fused = _fused_enabled(x.device)
        if use_fused:
            qkv = self._fused_qkv(x)
            q_end = self.num_heads * d
            k_end = q_end + self.num_kv_heads * d
            v = qkv[..., k_end:].reshape(b, t, self.num_kv_heads, d)
            q = torch.empty(b, t, self.num_heads, d, device=x.device, dtype=x.dtype)
            k = torch.empty(b, t, self.num_kv_heads, d, device=x.device, dtype=x.dtype)
            for row in range(b):
                q[row] = fused.apply_rope_slice(qkv[row], 0, self.num_heads, d, cos, sin)
                k[row] = fused.apply_rope_slice(qkv[row], q_end, self.num_kv_heads, d, cos, sin)
        else:
            q = apply_rope(self.q_proj(x).reshape(b, t, self.num_heads, d), cos, sin)
            k = apply_rope(self.k_proj(x).reshape(b, t, self.num_kv_heads, d), cos, sin)
            v = self.v_proj(x).reshape(b, t, self.num_kv_heads, d)

        k_all, v_all = cache.append(k, v)
        if self.num_groups > 1:
            k_all = k_all.repeat_interleave(self.num_groups, dim=2)
            v_all = v_all.repeat_interleave(self.num_groups, dim=2)

        qh = q.transpose(1, 2)
        kh = k_all.transpose(1, 2)
        vh = v_all.transpose(1, 2)
        mask = None
        if t > 1:
            length = k_all.shape[1]
            query_pos = torch.arange(length - t, length, device=x.device)
            key_pos = torch.arange(length, device=x.device)
            mask = (key_pos[None, :] <= query_pos[:, None])[None, None]
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))

    def _fused_qkv(self, x: torch.Tensor) -> torch.Tensor:
        """Q, K and V in one GEMV instead of three.

        The three projections read the same input row, so at batch size 1 each is
        a latency-bound GEMV; concatenating their weights turns three launches
        into one. Built lazily because weights are copied in after construction.
        """
        weight = self._qkv_weight
        if weight is None or weight.dtype != self.q_proj.weight.dtype:
            weight = torch.cat([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight], dim=0)
            self._qkv_weight = weight
        return F.linear(x, weight)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: M5LayerKVCache,
    ) -> torch.Tensor:
        """Attend over the cached prefix plus this call's rows.

        Tensors are ``[1, H, T, D]`` against ``[1, H, L, D]``; the boolean mask
        keeps causal order across the cached prefix (K/V positions ``0..L-1``,
        this call's query rows at ``L-T..L-1``) and is only needed when ``T > 1``.
        """
        if x.dim() == 3:
            return self._forward_batched(x, cos, sin, cache)

        t = x.shape[0]
        use_fused = _fused_enabled(x.device)
        if use_fused:
            qkv = self._fused_qkv(x)
            q_end = self.num_heads * self.head_dim
            k_end = q_end + self.num_kv_heads * self.head_dim
            v = qkv[:, k_end:].view(t, self.num_kv_heads, self.head_dim)
            q = fused.apply_rope_slice(qkv, 0, self.num_heads, self.head_dim, cos, sin)
            k = fused.apply_rope_slice(qkv, q_end, self.num_kv_heads, self.head_dim, cos, sin)
        else:
            q = apply_rope(self.q_proj(x).view(t, self.num_heads, self.head_dim), cos, sin)
            k = apply_rope(self.k_proj(x).view(t, self.num_kv_heads, self.head_dim), cos, sin)
            v = self.v_proj(x).view(t, self.num_kv_heads, self.head_dim)
        k_all, v_all = cache.append(k, v)

        if use_fused:
            attn = fused.decode_attention(
                q,
                k_all,
                v_all,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
            )
            return self.o_proj(attn.reshape(t, -1))

        length = k_all.shape[0]
        if self.num_groups > 1:
            k_all = k_all.repeat_interleave(self.num_groups, dim=1)
            v_all = v_all.repeat_interleave(self.num_groups, dim=1)

        qh = q.transpose(0, 1).unsqueeze(0)
        kh = k_all.transpose(0, 1).unsqueeze(0)
        vh = v_all.transpose(0, 1).unsqueeze(0)
        mask = None
        if t > 1:
            query_pos = torch.arange(length - t, length, device=x.device)
            key_pos = torch.arange(length, device=x.device)
            mask = key_pos[None, :] <= query_pos[:, None]
            mask = mask[None, None]
        out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).reshape(t, -1))


class M5MLP(nn.Module):
    def __init__(self, spec: M5StackSpec) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)
        self._gate_up_weight: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not _fused_enabled(x.device):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        weight = self._gate_up_weight
        if weight is None or weight.dtype != self.gate_proj.weight.dtype:
            weight = torch.cat([self.gate_proj.weight, self.up_proj.weight], dim=0)
            self._gate_up_weight = weight
        gate_up = F.linear(x, weight)
        gate, up = gate_up.chunk(2, dim=-1)
        return self.down_proj(fused.silu_mul(gate, up))


class M5DecoderLayer(nn.Module):
    def __init__(self, spec: M5StackSpec) -> None:
        super().__init__()
        self.self_attn = M5Attention(spec)
        self.mlp = M5MLP(spec)
        self.input_layernorm = M5RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.post_attention_layernorm = M5RMSNorm(spec.hidden_size, spec.rms_norm_eps)

    def forward(self, x, cos, sin, cache):
        attn_out = self.self_attn(self.input_layernorm(x), cos, sin, cache)
        if _fused_enabled(x.device):
            total, normed = fused.add_rms_norm(
                attn_out, x, self.post_attention_layernorm.weight, self.post_attention_layernorm.eps
            )
            return total + self.mlp(normed)
        x = x + attn_out
        return x + self.mlp(self.post_attention_layernorm(x))


class M5TransformerStack(nn.Module):
    """LLaMA-shaped stack; keys match ``backbone.*`` / ``decoder.*`` exactly."""

    def __init__(self, spec: M5StackSpec) -> None:
        super().__init__()
        self.spec = spec
        self.layers = nn.ModuleList([M5DecoderLayer(spec) for _ in range(spec.num_layers)])
        self.norm = M5RMSNorm(spec.hidden_size, spec.rms_norm_eps)
        self.register_buffer("_inv_freq", llama3_rope_inv_freq(spec, torch.device("cpu")), persistent=False)

    def rope(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Cos/sin in the *weight* dtype.

        ``rope_cos_sin`` naturally produces float32 (the inverse frequencies are
        float32). Multiplying a bf16 activation by float32 cos/sin silently
        promotes the query to float32 while the KV cache keeps bf16, and SDPA
        then fails with "Expected query, key, and value to have the same
        dtype". Cast to the stack's dtype so the whole attention path is
        uniform.
        """
        cos, sin = rope_cos_sin(self._inv_freq, positions)
        dtype = self.norm.weight.dtype
        if dtype.is_floating_point:
            return cos.to(dtype), sin.to(dtype)
        return cos, sin

    def forward(
        self,
        x: torch.Tensor,
        cache: M5KVCache,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        cos, sin = self.rope(positions)
        for index, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache.layers[index])
        return self.norm(x)

    def new_cache(self, max_len: int, batch_size: int = 0) -> M5KVCache:
        weight = self.norm.weight
        per_layer = [
            M5LayerKVCache(self.spec, max_len, weight.device, weight.dtype, batch_size)
            for _ in range(self.spec.num_layers)
        ]
        return M5KVCache(per_layer)


__all__ = [
    "M5Attention",
    "M5KVCache",
    "M5LayerKVCache",
    "M5DecoderLayer",
    "M5KVCache",
    "M5MLP",
    "M5RMSNorm",
    "M5TransformerStack",
    "apply_rope",
    "llama3_rope_inv_freq",
    "rope_cos_sin",
]
