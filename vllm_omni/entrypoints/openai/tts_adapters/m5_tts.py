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

        prompt: dict[str, Any] = dict(
            await make_async(
                lambda: tokens_input(prompt_token_ids=[1] * _PLACEHOLDER_TOKENS),
                executor=server._tts_executor,
            )()
        )
        prompt["additional_information"] = tts_params
        return PreparedRequest(prompt=prompt, tts_params=tts_params, model_type=self.name)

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
