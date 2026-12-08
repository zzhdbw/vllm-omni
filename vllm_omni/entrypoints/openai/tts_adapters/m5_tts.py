# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""M5-TTS serving adapter for ``/v1/audio/speech``.

Two modes, matching upstream ``inference.py``:

* **Custom voice** -- text only. The checkpoint's fine-tuned speaker is
  selected inside the text prompt by ``speaker`` (M5 encodes it as a control
  marker, not as a separate embedding table).
* **Voice cloning** -- ``ref_audio`` plus its ``ref_text``. The reference is
  encoded by the speech codec and prepended as context; M5 has no
  embedding-only clone path, so ``ref_text`` is mandatory.
"""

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

#: Placeholder length for the engine prompt. The stage tokenizes and builds
#: the real 17-wide frames itself; this only sizes scheduler bookkeeping.
_PLACEHOLDER_TOKENS = 64


@register_tts_adapter
class M5TTSAdapter(ARTTSAdapter):
    """M5-TTS (50M LM + Qwen3-TTS 12 Hz codec): custom voice and cloning."""

    stage_keys = frozenset({"m5_tts"})
    name = "m5_tts"
    #: Sampling is checkpoint-tuned (temperature 0.9 / top-k 10); the request
    #: temperature reaches the model through ``extra_args`` instead.
    max_new_tokens_max = 1200

    def validate(self, request: "OpenAICreateSpeechRequest") -> str | None:
        server = self.ctx.server
        err = server._apply_uploaded_speaker(request)
        if err:
            return err
        if not request.input or not request.input.strip():
            return "Input text cannot be empty"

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
        del sampling_params_list, has_inline_ref_audio
        server = self.ctx.server

        tts_params: dict[str, Any] = {"text": [request.input]}
        if request.language:
            tts_params["lang"] = [request.language]
        if request.voice is not None and request.ref_audio is None:
            # Custom-voice checkpoints index speakers by integer id.
            voice = str(request.voice).strip()
            tts_params["speaker"] = [int(voice) if voice.isdigit() else voice]

        # NOTE: M5 also conditions on accent/caption markers, but the speech
        # request schema has no field for them and sets ``extra="ignore"``, so
        # unknown JSON keys are dropped before an adapter ever sees them (the
        # diffusion-only ``extra_body_params`` mechanism does not cover AR TTS).
        # They stay reachable through the offline API's ``additional_information``
        # and the example scripts; wiring them into HTTP needs a schema field.

        if request.ref_audio is not None:
            wav_list, sample_rate, _cache_key = await server._resolve_ref_audio(request.ref_audio)
            tts_params["ref_audio_array"] = (wav_list, sample_rate)
            tts_params["ref_text"] = [request.ref_text]

        # The stage tokenizes and assembles the real 17-wide frames itself; the
        # prompt is only scheduler bookkeeping. Crucially the model reads its
        # parameters from `additional_information`, not from `tts_params`
        # (which the serving layer keeps for gating/metrics) -- omitting this
        # assignment leaves the stage with an empty `text` and it emits silence.
        # ``tokens_input`` returns the narrow ``TokensInput`` TypedDict, which
        # does not declare ``additional_information``. Widen it once so the
        # extra key (and the PreparedRequest contract, which takes
        # ``dict[str, Any]``) type-check.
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
        if sampling_params_list and request.temperature is not None:
            import copy

            sampling_params_list = copy.deepcopy(sampling_params_list)
            stage0 = sampling_params_list[0]
            if stage0.extra_args is None:
                stage0.extra_args = {}
            stage0.extra_args.setdefault("temperature", float(request.temperature))
        return sampling_params_list


__all__ = ["M5TTSAdapter"]
