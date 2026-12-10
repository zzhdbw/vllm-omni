# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS network: backbone + local MTP depth decoder.

One "frame" is a 17-wide vector: 16 audio codebooks (stored as ``codec_id + 1``,
0 meaning pad/absent) plus the text token in the last slot. The backbone embeds
the masked sum of all 17 and predicts codebook 0 of the *next* frame; the depth
decoder then expands that frame autoregressively, consuming
``[h_t, embed(c0), embed(c1), ...]`` and emitting c1..c_{N-1} from the shifted
positions.

This is a faithful port of upstream ``CSM.forward``/``CSM.generate_frame``
(see ``m5/model/model.py``). The two easy-to-get-wrong shapes:

* the depth decoder's per-frame cache is **reset every frame** -- it is a
  within-frame autoregressive decoder, not a sequence model;
* its first call consumes two positions (``h_t`` and ``c0``) and every later
  call one, so ``num_codebooks`` positions produce ``num_codebooks - 1``
  predictions.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .configuration_m5_tts import M5TTSConfig
from .m5_tts_llm import M5TransformerStack


def sample_top_k(
    logits: torch.Tensor,
    *,
    top_k: int,
    temperature: float,
    generator: torch.Generator | None = None,
    forbid_zero: bool = False,
) -> torch.Tensor:
    """Top-k sample from a 1-D logit vector.

    ``forbid_zero`` reproduces upstream's ``need_finish`` flag: the first few
    frames of an utterance suppress id 0 (end-of-speech) so a hesitant start
    cannot truncate the output to nothing.
    """
    logits = logits.float()
    if forbid_zero:
        logits = logits.clone()
        logits[0] = -1e5
    if temperature and temperature > 0:
        logits = logits / temperature
    k = int(min(max(top_k, 1), logits.numel()))
    if k < logits.numel():
        kth = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(0)


class M5TTSNetwork(nn.Module):
    """Parameter container whose state_dict keys match ``model.safetensors``."""

    def __init__(self, config: M5TTSConfig) -> None:
        super().__init__()
        self.config = config
        self.backbone = M5TransformerStack(config.backbone_spec)
        self.decoder = M5TransformerStack(config.decoder_spec)

        hidden = config.backbone_spec.hidden_size
        dec_hidden = config.decoder_spec.hidden_size
        self.text_embeddings = nn.Embedding(config.text_vocab_size, hidden)
        self.audio_embeddings = nn.Embedding(config.audio_vocab_size * config.audio_num_codebooks, hidden)
        self.projection = nn.Linear(hidden, dec_hidden, bias=False)
        self.codebook0_head = nn.Linear(hidden, config.audio_vocab_size, bias=False)
        self.audio_head = nn.Parameter(torch.empty(config.audio_num_codebooks - 1, dec_hidden, config.audio_vocab_size))
        self.register_buffer(
            "_codebook_offsets",
            torch.arange(config.audio_num_codebooks) * config.audio_vocab_size,
            persistent=False,
        )

    def embed_frames(
        self,
        audio_ids: torch.Tensor,
        audio_mask: torch.Tensor,
        text_ids: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        """``[T, C]`` + ``[T, C]`` + ``[T]`` + ``[T]`` -> ``[T, hidden]``."""
        text_e = self.text_embeddings(text_ids) * text_mask.unsqueeze(-1)
        audio_e = self.audio_embeddings(audio_ids + self._codebook_offsets)
        audio_e = (audio_e * audio_mask.unsqueeze(-1)).sum(dim=1)
        return text_e + audio_e

    def embed_codebooks(self, codes: torch.Tensor) -> torch.Tensor:
        """``[C]`` codec ids -> ``[C, hidden]`` one embedding per codebook."""
        ids = codes + self._codebook_offsets
        return self.audio_embeddings(ids)

    def decode_frame_depth(
        self,
        last_h: torch.Tensor,
        c0: torch.Tensor,
        *,
        top_k: int,
        temperature: float,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        """Expand ``c0`` into all ``num_codebooks`` ids for this frame.

        The first call consumes two positions -- ``h_t`` and ``embed(c0)`` -- and
        every later call one, so ``num_codebooks`` positions produce
        ``num_codebooks - 1`` predictions. The cache is per frame: this is a
        within-frame autoregressive decoder, not a sequence model.
        """
        num_cb = self.config.audio_num_codebooks
        max_len = num_cb + 2
        cache = self.decoder.new_cache(max_len)
        curr_h = torch.stack([last_h, self.audio_embeddings(c0)], dim=0)
        positions = torch.arange(2, device=curr_h.device)
        codes = [c0]
        for step in range(1, num_cb):
            hidden = self.decoder(self.projection(curr_h), cache, positions)
            logits = hidden[-1] @ self.audio_head[step - 1]
            ci = sample_top_k(logits, top_k=top_k, temperature=temperature, generator=generator)
            codes.append(ci)
            curr_h = self.audio_embeddings(ci + step * self.config.audio_vocab_size).unsqueeze(0)
            positions = torch.tensor([cache.length], device=curr_h.device)
        return torch.stack(codes)

    def decode_frame_depth_batched(
        self,
        last_h: torch.Tensor,
        c0: torch.Tensor,
        *,
        top_k: int,
        temperature: float,
        noise: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Batched ``decode_frame_depth``: ``[B, hidden]`` and ``[B]`` -> ``[B, C]``.

        Every row runs the same 15 dependent steps, so they share one kernel per
        step instead of B launches. ``noise`` (``[B, C, vocab]``) makes the sampling
        deterministic; without it each row samples through ``sample_top_k`` the way
        the single-request path does.
        """
        from . import m5_tts_fused as fused

        num_cb = int(self.config.audio_num_codebooks)
        vocab = int(self.config.audio_vocab_size)
        batch = int(last_h.shape[0])
        cache = self.decoder.new_cache(num_cb + 2, batch_size=batch)
        curr_h = torch.stack([last_h, self.audio_embeddings(c0)], dim=1)
        positions = torch.arange(2, device=last_h.device)
        codes = [c0]
        for step in range(1, num_cb):
            hidden = self.decoder(self.projection(curr_h), cache, positions)
            logits = hidden[:, -1, :] @ self.audio_head[step - 1]
            if noise is not None:
                sampled = fused.sample_top_k_gumbel_batched(logits.float() / temperature, noise[:, step], top_k=top_k)
            else:
                sampled = torch.stack(
                    [
                        sample_top_k(logits[row], top_k=top_k, temperature=temperature, generator=generator)
                        for row in range(batch)
                    ]
                )
            codes.append(sampled)
            curr_h = self.audio_embeddings(sampled + step * vocab).unsqueeze(1)
            positions = torch.tensor([cache.length], device=last_h.device)
        return torch.stack(codes, dim=1)

    def predict_frame(
        self,
        last_h: torch.Tensor,
        *,
        top_k: int,
        temperature: float,
        generator: torch.Generator | None,
        forbid_eos: bool,
        depth_runner=None,
    ) -> torch.Tensor | None:
        """Predict one frame's codec ids, or ``None`` when the model emits EOS.

        Ids come back in upstream's ``codec_id + 1`` convention and are shifted
        down here: the codec only understands ``0..2047``. EOS is the whole frame
        being zero, not codebook 0 alone.

        ``depth_runner`` replays a captured CUDA graph for codebooks 1..N-1.
        Codebook 0 stays eager: its EOS-suppression flag changes per frame (only
        the opening frames forbid id 0), and a Python boolean branch cannot live
        inside a captured graph.
        """
        c0 = sample_top_k(
            self.codebook0_head(last_h),
            top_k=top_k,
            temperature=temperature,
            generator=generator,
            forbid_zero=forbid_eos,
        )
        if depth_runner is not None:
            frame = depth_runner.run(last_h, c0, top_k=top_k, temperature=temperature, generator=generator)
        else:
            frame = self.decode_frame_depth(last_h, c0, top_k=top_k, temperature=temperature, generator=generator)
        if bool((frame == 0).all()):
            return None
        return (frame - 1).clamp_(min=0, max=2047)


__all__ = ["M5TTSNetwork", "sample_top_k"]
