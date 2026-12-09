# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS serving adapter for ``/v1/audio/speech``.

``_PLACEHOLDER_TOKENS`` only sizes scheduler bookkeeping: the stage tokenizes
and builds the real 17-wide frames itself.

Two modes, matching upstream ``inference.py``:

* **Custom voice** -- text only. The checkpoint's fine-tuned speaker is
  selected inside the text prompt by ``speaker`` (M5 encodes it as a control
  marker, not as a separate embedding table).
* **Voice cloning** -- ``ref_audio`` plus its ``ref_text``. The reference is
  encoded by the speech codec and prepended as context; M5 has no
  embedding-only clone path, so ``ref_text`` is mandatory.
"""

import math
from typing import TYPE_CHECKING, Any

from vllm.inputs import tokens_input
from vllm.utils.async_utils import make_async

from vllm_omni.entrypoints.openai.tts_adapters import register_tts_adapter
from vllm_omni.entrypoints.openai.tts_adapters.base import (
    ARTTSAdapter,
    PreparedRequest,
    apply_max_new_tokens,
)

if TYPE_CHECKING:
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest

_PLACEHOLDER_TOKENS = 64


@register_tts_adapter
class M5TTSAdapter(ARTTSAdapter):
    """M5-TTS (50M LM + Qwen3-TTS 12 Hz codec): custom voice and cloning."""

    stage_keys = frozenset({"m5_tts"})
    name = "m5_tts"
    max_new_tokens_max = 1200
    supported_sampling_keys = frozenset({"temperature", "top_k"})
    reports_length_truncation = True
    _cached_tokenizer: Any = None

    @staticmethod
    def _unsupported_public_field(request: "OpenAICreateSpeechRequest") -> str | None:
        """Reject speech-request fields M5 cannot honour.

        These are shared across TTS models, so accepting them silently would tell
        the caller a voice/embedding was applied when M5 only knows preset ids and
        ``ref_audio`` + ``ref_text`` cloning.
        """
        if request.speaker_embedding is not None:
            return "M5-TTS does not support speaker_embedding; use ref_audio + ref_text"
        if request.x_vector_only_mode:
            return "M5-TTS does not support x_vector_only_mode; use ref_audio + ref_text"
        if request.task_type is not None:
            return "M5-TTS does not use task_type; use ref_audio + ref_text for cloning"
        if request.instructions is not None:
            return "M5-TTS does not support instructions"
        return None

    @staticmethod
    def _reserved_delimiter_error(request: "OpenAICreateSpeechRequest") -> str | None:
        """Reject user text that would collide with the conditioning markers.

        The model wraps text in four marker pairs; a caller-supplied marker is
        rejected inside ``forward()``, which the engine treats as fatal. Catching
        it at admission turns that into a plain 400.
        """
        from vllm_omni.model_executor.models.m5_tts.conditioning import CONTROL_TOKENS

        for field_name in ("input", "ref_text"):
            value = getattr(request, field_name, None)
            if isinstance(value, str) and any(marker in value for marker in CONTROL_TOKENS):
                return (
                    f"'{field_name}' contains a reserved conditioning delimiter "
                    f"({'/'.join(CONTROL_TOKENS[:2])} ...); remove it and use the request fields instead"
                )
        return None

    def _tokenizer(self):
        """The bundle's Llama-3 BPE with the eight control markers installed."""
        if self._cached_tokenizer is None:
            from vllm_omni.model_executor.models.m5_tts.modeling_m5_tts import _load_m5_tokenizer

            engine = self.ctx.engine_client
            if engine is None or engine.vllm_config is None:
                raise ValueError("M5-TTS tokenizer unavailable: engine not initialised")
            model_path = engine.vllm_config.model_config.model
            self._cached_tokenizer = _load_m5_tokenizer(model_path, "tokenizer")
        return self._cached_tokenizer

    def _prompt_frame_error(self, request: "OpenAICreateSpeechRequest", ref_audio: tuple | None) -> str | None:
        """Reject a prompt that cannot fit the model's frame budget.

        The model builds one frame per tokenized text id plus one per reference
        frame; exceeding ``max_sequence_length`` used to raise inside
        ``forward()``, which the engine treats as fatal for the whole stage.
        Counting here uses the same tokenizer and conditioning format, so the
        number matches what the model would build.
        """
        import math

        from vllm_omni.model_executor.models.m5_tts.conditioning import encode_conditioned_text

        tokenizer = self._tokenizer()
        engine = self.ctx.engine_client
        if engine is None or engine.vllm_config is None:
            raise ValueError("M5-TTS sequence budget unavailable: engine not initialised")
        hf_config = getattr(engine.vllm_config.model_config, "hf_config", None)
        max_seq = int(getattr(hf_config, "max_sequence_length", 2048))

        cloning = ref_audio is not None
        text = (request.ref_text or "").strip() + request.input if cloning else request.input
        speaker: int | str | None = 0 if cloning else None
        if not cloning and request.voice is not None:
            voice = str(request.voice).strip()
            speaker = int(voice) if voice.isdigit() else voice
        if not cloning and speaker is None:
            speaker = 1

        ids = encode_conditioned_text(tokenizer, text, speaker=speaker, lang=request.language)
        frames = len(ids)
        if cloning and ref_audio is not None:
            wav_list, sample_rate = ref_audio[0], ref_audio[1]
            duration = len(wav_list) / float(sample_rate)
            frames += int(math.ceil(duration * 12.5)) - 1

        if frames >= max_seq:
            return (
                f"M5-TTS prompt is {frames} frames, exceeding max_sequence_length={max_seq}; "
                "shorten the input or the reference transcript"
            )
        return None

    @staticmethod
    def max_top_k() -> int:
        """Largest admissible ``top_k``: the audio vocabulary size.

        ``top_k`` beyond the vocabulary cannot select anything and used to reach
        the model's sampler, where it raised after the request had already been
        admitted; it is rejected at admission instead.
        """
        from vllm_omni.model_executor.models.m5_tts.configuration_m5_tts import AUDIO_VOCAB_SIZE

        return int(AUDIO_VOCAB_SIZE)

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        server = self.ctx.server
        err = server._apply_uploaded_speaker(request)
        if err:
            return err
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

        extra = request.extra_params or {}

        temperature = request.temperature if request.temperature is not None else extra.get("temperature")
        if temperature is not None:
            try:
                temperature = float(temperature)
            except (TypeError, ValueError):
                return "temperature must be positive and finite"
            if not math.isfinite(temperature) or temperature <= 0:
                return "temperature must be positive and finite"

        if request.repetition_penalty is not None:
            return "M5-TTS does not implement repetition_penalty"

        unsupported_field = self._unsupported_public_field(request)
        if unsupported_field:
            return unsupported_field

        reserved = self._reserved_delimiter_error(request)
        if reserved:
            return reserved

        unsupported = set(extra) - self.supported_sampling_keys
        if unsupported:
            return f"Unsupported M5-TTS extra_params: {', '.join(sorted(unsupported))}"
        if "top_k" in extra:
            try:
                top_k = int(extra["top_k"])
            except (TypeError, ValueError):
                return "extra_params.top_k must be an integer"
            max_top_k = self.max_top_k()
            if not 1 <= top_k <= max_top_k:
                return f"extra_params.top_k must be in [1, {max_top_k}], got {top_k}"

        if request.ref_audio is not None:
            fmt_err = server._validate_ref_audio_format(request.ref_audio)
            if fmt_err:
                return fmt_err
            if not request.ref_text or not request.ref_text.strip():
                return (
                    "M5-TTS voice cloning requires 'ref_text' (the transcript of the reference audio); "
                    "M5 has no embedding-only clone path"
                )
        elif request.ref_text:
            return "'ref_text' requires 'ref_audio'"
        return self._validate_max_new_tokens(request)

    async def build(
        self,
        request: "OpenAICreateSpeechRequest",
        sampling_params_list: list,
        has_inline_ref_audio: bool,
    ) -> PreparedRequest:
        """Assemble the engine prompt and per-request parameters.

        The stage tokenizes and builds the real 17-wide frames itself, so the
        prompt only carries scheduler bookkeeping. Model parameters must be
        attached to ``additional_information`` as well as returned as
        ``tts_params``: the serving layer keeps ``tts_params`` for gating and
        metrics, while the stage reads ``additional_information``. Omitting the
        copy leaves the stage with empty text and it answers with silence at
        HTTP 200.

        ``accent``/``caption`` conditioning exists in the model but has no field
        in the speech request schema, and unknown JSON keys are dropped before an
        adapter runs (the diffusion-only ``extra_body_params`` mechanism does not
        cover AR TTS), so those two stay offline-only until a schema field exists.

        ``tokens_input`` returns the narrow ``TokensInput`` TypedDict, which does
        not declare ``additional_information``; widening it with ``dict(...)``
        satisfies both the extra key and the ``dict[str, Any]`` prompt contract.
        """
        del sampling_params_list, has_inline_ref_audio
        server = self.ctx.server

        tts_params: dict[str, Any] = {"text": [request.input]}
        if request.language:
            tts_params["lang"] = [request.language]
        if request.voice is not None and request.ref_audio is None:
            voice = str(request.voice).strip()
            tts_params["speaker"] = [int(voice) if voice.isdigit() else voice]

        if request.ref_audio is not None:
            wav_list, sample_rate, _cache_key = await server._resolve_ref_audio(request.ref_audio)

            from vllm_omni.model_executor.models.m5_tts.reference_audio import validate_reference_audio

            content_error = await make_async(
                lambda: validate_reference_audio(wav_list, sample_rate),
                executor=server._tts_executor,
            )()
            if content_error:
                raise ValueError(content_error)

            tts_params["ref_audio_array"] = (wav_list, sample_rate)
            tts_params["ref_text"] = [request.ref_text]
            ref_audio_args = (wav_list, sample_rate)
        else:
            ref_audio_args = None

        budget_error = await make_async(
            lambda: self._prompt_frame_error(request, ref_audio_args),
            executor=server._tts_executor,
        )()
        if budget_error:
            raise ValueError(budget_error)

        prompt: dict[str, Any] = dict(
            await make_async(
                lambda: tokens_input(prompt_token_ids=[1] * _PLACEHOLDER_TOKENS),
                executor=server._tts_executor,
            )()
        )
        prompt["additional_information"] = tts_params
        return PreparedRequest(prompt=prompt, tts_params=tts_params, model_type=self.name)

    def collect_response_metadata(self, audio_output: Any, collect: dict) -> None:
        """Surface the model's truncation flag as ``X-Audio-Truncated``.

        The engine only knows whether its own token budget ran out; the model's
        frame caps (``max_new_frames`` and the 2048-frame sequence limit) are
        internal, so it reports them per request and serving promotes them here.
        """
        value = None
        if isinstance(audio_output, dict):
            value = audio_output.get("audio_truncated")
        elif hasattr(audio_output, "get"):
            value = audio_output.get("audio_truncated")
        if value is None:
            return
        if hasattr(value, "reshape"):
            flat = value.reshape(-1)
            value = bool(flat[-1].item()) if flat.numel() else False
        elif isinstance(value, (list, tuple)):
            value = any(bool(item) for item in value)
        if value:
            collect["audio_truncated"] = True

    def apply_sampling_overrides(
        self,
        sampling_params_list: list,
        request: "OpenAICreateSpeechRequest",
        prompt: dict[str, Any] | None = None,
        request_id: str | None = None,
    ) -> list:
        del prompt, request_id
        sampling_params_list = apply_max_new_tokens(sampling_params_list, request)
        if not sampling_params_list:
            return sampling_params_list

        import copy

        overrides: dict[str, object] = {}
        extra = request.extra_params or {}
        temperature = request.temperature if request.temperature is not None else extra.get("temperature")
        if temperature is not None:
            overrides["temperature"] = float(temperature)
        if extra.get("top_k") is not None:
            overrides["top_k"] = int(extra["top_k"])
        if not overrides:
            return sampling_params_list

        sampling_params_list = copy.deepcopy(sampling_params_list)
        stage0 = sampling_params_list[0]
        for key, value in overrides.items():
            setattr(stage0, key, value)
        return sampling_params_list


__all__ = ["M5TTSAdapter"]
