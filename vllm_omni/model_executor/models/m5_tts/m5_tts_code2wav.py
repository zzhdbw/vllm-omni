# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS code2wav: the stage-1 model that turns codec frames into audio.

Stage 0 (``m5_tts_talker``) emits one 16-codebook frame per engine step under
``codes.audio``. This stage owns the codec: it accumulates those frames per
request, decodes a chunk at a time with a bounded left context so streaming stays
incremental, and emits waveform deltas.

The codec is the shared Qwen3-TTS 12 Hz tokenizer, so decoding goes through the
same ``CUDAGraphDecoderWrapper`` the other TTS models use, captured for every
window length the chunker can produce.
"""

from __future__ import annotations

import os

import torch
import torch.nn as nn

from vllm_omni.model_executor.models.output_templates import OmniOutput

from .modeling_m5_tts import load_codec

_DEFAULT_CHUNK_FRAMES = 8
_DEFAULT_LEFT_CONTEXT_FRAMES = 32
_SAMPLES_PER_FRAME = 1920


class _Code2WavState:
    """Codes and decode cursor for one in-flight request."""

    __slots__ = ("codes", "decoded_frames")

    def __init__(self) -> None:
        self.codes: list[torch.Tensor] = []
        self.decoded_frames = 0


class M5TTSCode2Wav(nn.Module):
    """Stage-1 model: codec frames -> 24 kHz waveform deltas."""

    input_modalities = "audio"
    requires_request_ids = True
    have_multimodal_outputs = True
    has_preprocess = False
    has_postprocess = False
    enable_update_additional_information = True
    requires_raw_input_tokens = True

    def __init__(
        self,
        *,
        vllm_config=None,
        model_path: str | None = None,
        config=None,
        device: str = "cuda",
        prefix: str = "",
    ) -> None:
        super().__init__()
        if model_path is None and vllm_config is not None:
            model_path = vllm_config.model_config.model
        if model_path is None:
            raise ValueError("M5TTSCode2Wav needs the bundle path")
        self.model_path = model_path
        self._device = torch.device(device)

        if config is None:
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
        codec_path = config.codec_path() if callable(getattr(config, "codec_path", None)) else config.codec_path
        self.codec = load_codec(str(codec_path), self._device)
        self._sample_rate = 24000
        self._graph = self._build_codec_graph()
        self._states: dict[str, _Code2WavState] = {}

    # -- setup ---------------------------------------------------------
    def _build_codec_graph(self):
        """Capture the decoder for every window the chunker can emit."""
        if os.environ.get("M5_TTS_CODEC_GRAPH", "1") == "0":
            return None
        try:
            from vllm_omni.model_executor.models.qwen3_tts.cuda_graph_decoder_wrapper import (
                CUDAGraphDecoderWrapper,
            )

            # Capture on a quiet device: a previous capture's pool left behind by
            # another component can otherwise hand the graph recycled memory.
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()
            max_window = _DEFAULT_CHUNK_FRAMES + _DEFAULT_LEFT_CONTEXT_FRAMES
            wrapper = CUDAGraphDecoderWrapper(
                self.codec.model.decoder,
                capture_sizes=list(range(1, max_window + 1)),
                num_quantizers=16,
                enabled=True,
            )
            wrapper.warmup(self._device)
            torch.accelerator.synchronize()
            return wrapper
        except Exception:  # pragma: no cover - optional acceleration
            return None

    def on_requests_finished(self, finished_req_ids) -> None:
        for req_id in finished_req_ids:
            self._states.pop(str(req_id), None)

    # -- decoding ------------------------------------------------------
    def _decode(self, codes: torch.Tensor) -> torch.Tensor:
        """``[T, 16]`` codec ids -> 1-D float32 waveform."""
        batched = codes.transpose(0, 1).unsqueeze(0)
        if self._graph is not None:
            return self._graph.decode(batched).reshape(-1).to(torch.float32)
        wavs, _sr = self.codec.decode({"audio_codes": [codes]})
        return torch.as_tensor(wavs[0], dtype=torch.float32, device=self._device).reshape(-1)

    def _drain(self, state: _Code2WavState, *, final: bool) -> torch.Tensor:
        """Decode newly available frames with bounded left context."""
        available = len(state.codes) - state.decoded_frames
        ready = available if final else (available if available >= _DEFAULT_CHUNK_FRAMES else 0)
        if ready <= 0:
            return torch.zeros((0,), dtype=torch.float32, device=self._device)

        start = state.decoded_frames
        end = min(len(state.codes), start + ready)
        window_start = max(0, start - _DEFAULT_LEFT_CONTEXT_FRAMES)
        window = torch.stack(state.codes[window_start:end])
        audio = self._decode(window)

        samples_per_frame = audio.numel() // int(window.shape[0])
        audio = audio[(start - window_start) * samples_per_frame :]
        state.decoded_frames = end
        return audio

    def load_weights(self, weights):
        """The codec is built and loaded in ``__init__``; consume nothing here."""
        del weights
        return set(self.state_dict().keys())

    def compute_logits(self, hidden_states=None, sampling_metadata=None):
        """vLLM model protocol; this stage samples nothing."""
        return None

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """vLLM model protocol; this stage takes its content from the payload."""
        return torch.zeros((*input_ids.shape, 1), device=input_ids.device, dtype=torch.float32)

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        intermediate_tensors=None,
        inputs_embeds=None,
        runtime_additional_information: list[dict] | None = None,
        model_intermediate_buffer: list[dict] | None = None,
        **kwargs,
    ):
        """Consume the frames staged by stage 0 and emit waveform deltas."""
        # The full-payload path delivers stage 0's output through the intermediate
        # buffer, not the per-request runtime info.
        infos = kwargs.get("model_intermediate_buffer") or model_intermediate_buffer
        if not infos:
            infos = runtime_additional_information or [{}]
        request_ids = kwargs.get("request_ids") or [str(i) for i in range(len(infos))]
        sr_tensor = torch.tensor(self._sample_rate, dtype=torch.int32)
        empty = torch.zeros((0,), dtype=torch.float32, device=self._device)

        outputs: list[torch.Tensor] = []
        for index, info in enumerate(infos):
            req_id = str(request_ids[index])
            state = self._states.setdefault(req_id, _Code2WavState())

            staged = None
            if isinstance(info, dict):
                staged = info.get("codes_audio")
                if staged is None:
                    staged = info.get("codes.audio")
                if staged is None:
                    nested = info.get("codes")
                    if isinstance(nested, dict):
                        staged = nested.get("audio")
                if staged is None:
                    # The runner may hand the payload over under a per-step list.
                    candidates = info.get("multimodal_outputs") or info.get("payload")
                    if isinstance(candidates, dict):
                        staged = candidates.get("codes.audio")
                        if staged is None and isinstance(candidates.get("codes"), dict):
                            staged = candidates["codes"].get("audio")
            if staged is not None:
                staged = staged.reshape(-1, staged.shape[-1]).to(self._device).long()
                state.codes.extend(staged.unbind(0))

            finished = bool(info.get("finished")) if isinstance(info, dict) else False
            audio = self._drain(state, final=finished)
            outputs.append(audio if audio.numel() else empty)
            if finished:
                self._states.pop(req_id, None)

        return OmniOutput(
            text_hidden_states=None,
            multimodal_outputs={"model_outputs": outputs, "sr": [sr_tensor] * len(outputs)},
        )

    def make_omni_output(self, model_outputs, **kwargs) -> OmniOutput:
        """vLLM protocol hook; ``forward`` already returns an ``OmniOutput``."""
        if isinstance(model_outputs, OmniOutput):
            return model_outputs
        return OmniOutput(text_hidden_states=None, multimodal_outputs={"model_outputs": [model_outputs]})
