# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS single-stage model that batches the frame loop across requests.

``M5TTSForGeneration`` keeps one Python generator per request, so a request's
eight-frame chunk runs start to finish before the next request is touched. That is
fine for one user and wasteful for several: the depth decoder -- the most expensive
part of a frame -- is a fixed 15-step loop whose tensors are identical in shape for
every request.

This model keeps the single-stage topology (codec in stage, eight-frame chunks,
depth CUDA graph) but drives it from per-request state instead of generators, so all
requests that advance in the same ``forward`` call share one depth decode. One
request keeps the original path exactly: same graph runner, same sampling, same
audio.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import torch

from vllm_omni.model_executor.models.m5_tts.m5_tts_network import sample_top_k
from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import (
    _DEFAULT_CODEC_CHUNK_FRAMES,
    _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES,
    _DEFAULT_MAX_NEW_FRAMES,
    _DEFAULT_TEMPERATURE,
    _DEFAULT_TOP_K,
    _MIN_FRAMES_BEFORE_EOS,
    M5TTSForGeneration,
    _M5StreamState,
    _pick,
    _request_key,
    _sampling_param,
)
from vllm_omni.model_executor.models.output_templates import OmniOutput

logger = logging.getLogger(__name__)


@dataclass
class _FrameState(_M5StreamState):
    """A request's stream state plus the frame-loop cursor."""

    last_h: torch.Tensor | None = None
    rng: torch.Generator | None = None
    top_k: int = _DEFAULT_TOP_K
    temperature: float = _DEFAULT_TEMPERATURE
    max_new_frames: int = _DEFAULT_MAX_NEW_FRAMES
    chunk_frames: int = _DEFAULT_CODEC_CHUNK_FRAMES
    left_ctx: int = _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES
    step: int = 0
    done: bool = False
    emitted: bool = False
    rows_left: int = 0
    pending: list[torch.Tensor] = field(default_factory=list)


class M5TTSBatchedForGeneration(M5TTSForGeneration):
    """Single-stage M5-TTS with a batchable frame loop."""

    def __init__(self, *, vllm_config: Any, prefix: str = "", **_kwargs: Any) -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._frame_states: dict[str, _FrameState] = {}
        self._batch_runners: dict[int, Any] = {}
        self._depth_graph_ok = self._depth_runner is not None

    # -- request lifecycle ---------------------------------------------
    def on_requests_finished(self, finished_req_ids: set[str] | list[str]) -> None:
        for req_id in finished_req_ids:
            self._frame_states.pop(str(req_id), None)
            self._truncated_requests.pop(str(req_id), None)

    # -- frame loop -----------------------------------------------------
    def _start_state(self, info: dict[str, Any]) -> _FrameState:
        """Build the prompt and prefill the backbone for one request."""
        text = str(_pick(info, "text", "") or "")
        lang = _pick(info, "lang", None)
        accent = _pick(info, "accent", None)
        from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import normalize_text

        text = normalize_text(text, lang=lang, accent=accent)

        temperature = float(_sampling_param(info, "temperature", "temperature", _DEFAULT_TEMPERATURE))
        raw_top_k = int(_sampling_param(info, "top_k", "top_k", _DEFAULT_TOP_K))
        top_k = raw_top_k if raw_top_k > 0 else _DEFAULT_TOP_K
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(f"temperature must be positive and finite, got {temperature}")
        if not 1 <= top_k <= self.config.audio_vocab_size:
            raise ValueError(f"top_k must be in [1, {self.config.audio_vocab_size}], got {top_k}")

        seed_raw = _sampling_param(info, "seed", "seed", None)
        rng = None
        if seed_raw is not None:
            rng = torch.Generator(device=self._device)
            rng.manual_seed(int(seed_raw))

        frames, mask, _n_text, ref_codes = self._build_prompt(info, text)
        max_seq = self.config.max_sequence_length
        if frames.shape[0] >= max_seq:
            raise ValueError(
                f"M5-TTS prompt is {frames.shape[0]} frames, exceeding max_sequence_length={max_seq}; "
                "shorten the input or the reference transcript"
            )

        network = self.network
        n_cb = self.config.audio_num_codebooks
        cache = network.backbone.new_cache(max_seq)
        prompt_embeds = network.embed_frames(frames[:, :n_cb], mask[:, :n_cb], frames[:, -1], mask[:, -1])
        hidden = network.backbone(prompt_embeds, cache, torch.arange(frames.shape[0], device=self._device))

        state = _FrameState(
            backbone_cache=cache,
            last_h=hidden[-1],
            rng=rng,
            top_k=top_k,
            temperature=temperature,
            max_new_frames=int(_pick(info, "max_new_frames", _DEFAULT_MAX_NEW_FRAMES)),
            chunk_frames=int(_pick(info, "codec_chunk_frames", _DEFAULT_CODEC_CHUNK_FRAMES)),
            left_ctx=int(_pick(info, "codec_left_context_frames", _DEFAULT_CODEC_LEFT_CONTEXT_FRAMES)),
            rows_left=max_seq - int(frames.shape[0]),
        )
        if ref_codes is not None:
            state.code_rows = list(ref_codes.unbind(0))
            state.n_context = len(state.code_rows)
            state.decoded_frames = state.n_context
        return state

    def _batch_runner(self, batch_size: int):
        """Depth graph captured for this batch size, or ``None`` to stay eager."""
        if not self._depth_graph_ok:
            return None
        runner = self._batch_runners.get(batch_size)
        if runner is None:
            try:
                from .m5_tts_depth_graph import M5DepthGraphRunner

                runner = M5DepthGraphRunner(
                    self.network, num_steps=self.config.audio_num_codebooks, batch_size=batch_size
                )
                runner.ensure_captured(_DEFAULT_TOP_K)
            except Exception:
                logger.warning("M5-TTS: batched depth graph capture failed for B=%d", batch_size, exc_info=True)
                self._depth_graph_ok = False
                return None
            self._batch_runners[batch_size] = runner
        return runner

    def _noise_for(self, states: list[_FrameState]) -> torch.Tensor:
        n_cb = int(self.config.audio_num_codebooks)
        vocab = int(self.config.audio_vocab_size)
        noise = torch.empty(len(states), n_cb, vocab, device=self._device, dtype=torch.float32)
        for row, state in enumerate(states):
            noise[row] = torch.randn(vocab, device=self._device, generator=state.rng)
        return noise

    def _step_frames(self, states: list[_FrameState]) -> list[torch.Tensor | None]:
        """Advance every request one frame; rows share one depth decode."""
        if len(states) == 1:
            state = states[0]
            return [
                self.network.predict_frame(
                    state.last_h,
                    top_k=state.top_k,
                    temperature=state.temperature,
                    generator=state.rng,
                    forbid_eos=state.step < _MIN_FRAMES_BEFORE_EOS,
                    depth_runner=self._depth_runner,
                )
            ]

        params = {(state.top_k, state.temperature) for state in states}
        if len(params) > 1:
            # The batched kernel takes one sampling setting for the whole batch;
            # mixed requests fall back to the per-row path rather than silently
            # using someone else's temperature.
            return [self._step_frames([state])[0] for state in states]

        top_k, temperature = params.pop()
        last_h = torch.stack([state.last_h for state in states])
        codebook0 = torch.stack(
            [
                sample_top_k(
                    self.network.codebook0_head(state.last_h),
                    top_k=top_k,
                    temperature=temperature,
                    generator=state.rng,
                    forbid_zero=state.step < _MIN_FRAMES_BEFORE_EOS,
                )
                for state in states
            ]
        )
        runner = self._batch_runner(len(states))
        if runner is not None:
            raw = runner.run(last_h, codebook0, top_k=top_k, temperature=temperature, generator=states[0].rng)
        else:
            noise = self._noise_for(states)
            raw = self.network.decode_frame_depth_batched(
                last_h, codebook0, top_k=top_k, temperature=temperature, noise=noise
            )
        stopped = (raw == 0).all(dim=1)
        shifted = (raw - 1).clamp_(min=0, max=2047)
        return [None if bool(stopped[row]) else shifted[row] for row in range(len(states))]

    def _advance_backbone(self, state: _FrameState, frame: torch.Tensor) -> None:
        n_cb = self.config.audio_num_codebooks
        inputs = (frame + 1).unsqueeze(0)
        in_mask = torch.ones(1, n_cb, dtype=torch.bool, device=self._device)
        state.last_h = self.network.backbone(
            self.network.embed_frames(
                inputs,
                in_mask,
                torch.zeros(1, dtype=torch.long, device=self._device),
                torch.zeros(1, dtype=torch.bool, device=self._device),
            ),
            state.backbone_cache,
            torch.tensor([state.backbone_cache.length], device=self._device),
        )[-1]

    def _run_chunk(self, states: list[_FrameState]) -> None:
        """Run up to one audio chunk worth of frames for every request."""
        budget = max(state.chunk_frames for state in states)
        for _ in range(budget):
            active = [state for state in states if not state.done and state.step < state.max_new_frames]
            if not active:
                return
            frames = self._step_frames(active)
            for state, frame in zip(active, frames):
                if frame is None:
                    state.done = True
                    continue
                state.code_rows.append(frame)
                state.n_generated += 1
                state.step += 1
                if state.rows_left <= 1:
                    state.truncated = True
                    state.done = True
                    continue
                state.rows_left -= 1
                self._advance_backbone(state, frame)

    # -- engine entry points --------------------------------------------
    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        runtime_additional_information: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> OmniOutput:
        sr_tensor = torch.tensor(self._sample_rate, dtype=torch.int32)
        empty = torch.zeros((0,), dtype=torch.float32)
        hidden = self._make_dummy_hidden(input_ids)
        infos = runtime_additional_information or [{}]

        if all(not info or info.get("_is_dummy") for info in infos):
            self._ar_last_chunk_flags = [True] * len(infos)
            return OmniOutput(
                text_hidden_states=hidden,
                multimodal_outputs={
                    "model_outputs": [empty] * len(infos),
                    "sr": [sr_tensor] * len(infos),
                    "audio_truncated": [False] * len(infos),
                },
            )

        if len(infos) == 1:
            # One request: keep the original generator path byte for byte. The
            # batched driver only pays off when there is more than one row.
            return super().forward(
                input_ids=input_ids,
                positions=positions,
                intermediate_tensors=intermediate_tensors,
                inputs_embeds=inputs_embeds,
                runtime_additional_information=runtime_additional_information,
                **kwargs,
            )

        states: list[_FrameState] = []
        for info in infos:
            key = _request_key(info)
            state = self._frame_states.get(key)
            if state is None:
                text = str(_pick(info, "text", "") or "")
                if not text.strip():
                    state = _FrameState(backbone_cache=None, done=True, emitted=True)
                else:
                    state = self._start_state(info)
                self._frame_states[key] = state
            states.append(state)

        live = [state for state in states if not state.done]
        if live:
            self._run_chunk(live)

        outputs: list[torch.Tensor] = []
        last_chunk_flags: list[bool] = []
        truncated_flags: list[bool] = []
        for state in states:
            audio = None
            if state.n_generated or state.done:
                audio = self._drain_audio(
                    state,
                    final=state.done,
                    chunk_frames=state.chunk_frames,
                    left_ctx=state.left_ctx,
                )
            if state.done and (audio is None or not audio.numel()) and not state.emitted and state.n_generated == 0:
                raise RuntimeError("M5-TTS generated no audio frames")
            if audio is not None and audio.numel():
                state.emitted = True
                outputs.append(audio.float().cpu())
                last_chunk_flags.append(bool(state.done))
            elif state.done:
                outputs.append(empty)
                last_chunk_flags.append(True)
            else:
                outputs.append(empty)
                last_chunk_flags.append(False)
            truncated_flags.append(bool(state.truncated) if state.done else False)

        self._ar_last_chunk_flags = last_chunk_flags
        for info, state, is_last in zip(infos, states, last_chunk_flags):
            if is_last:
                self._truncated_requests[_request_key(info)] = bool(state.truncated)
                self._frame_states.pop(_request_key(info), None)

        return OmniOutput(
            text_hidden_states=hidden,
            multimodal_outputs={
                "model_outputs": outputs,
                "sr": [sr_tensor] * len(outputs),
                "audio_truncated": truncated_flags,
            },
        )
