# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""E2E online tests for M5-TTS: ``/v1/audio/speech`` against a live server.

Covers both modes the checkpoint supports -- preset custom voice and zero-shot
cloning -- plus the contract that cloning without a transcript is rejected
rather than silently degraded to a default voice.

Needs a *converted* bundle (``tools/convert_m5_tts_checkpoint.py``); point
``M5_TTS_MODEL`` at the directory. Cloning cases need
``M5-TTS-50M-VoiceClone`` and skip on a CustomVoice bundle, and vice versa for
the custom-voice cases, so one bundle still exercises the pipeline.

The reference clip is the vendored ``tests/assets/qwen3_tts/clone_2.wav``
inlined as a data URL: no external fetch, and no dependence on the CI host's
network egress.
"""

from __future__ import annotations

import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest

from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path

pytestmark = [
    pytest.mark.slow,
    pytest.mark.tts,
]

MODEL = os.environ.get("M5_TTS_MODEL", "ASLP-lab/M5-TTS-50M-CustomVoice")

#: Transcript of the vendored clip. M5 has no embedding-only clone path, so the
#: exact transcript is part of the request contract.
REF_TEXT = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."

tts_server_params = [
    pytest.param(
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("m5_tts.yaml"),
            server_args=["--disable-log-stats"],
        ),
        id="m5_tts",
    )
]


def _is_custom_voice_bundle() -> bool:
    return "customvoice" in MODEL.lower()


def _is_voice_clone_bundle() -> bool:
    return "voiceclone" in MODEL.lower()


@pytest.fixture(scope="module")
def ref_audio_data_url() -> str:
    return get_asset_path("qwen3_tts/clone_2.wav", as_data_url=True)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.core_model
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_001(omni_server, online_client) -> None:
    """Custom voice, non-streaming WAV -- the shortest full path.

    Dual-marked on purpose: this is the baseline smoke case for both L2
    (``core_model``, ready pipeline) and L3 (``advanced_model``, merge).
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    request_config = {
        "model": omni_server.model,
        "input": "你好，这是 M5-TTS 的在线合成测试。",
        "stream": False,
        "response_format": "wav",
        "voice": "1",
        "language": "Chinese",
    }
    online_client.send_audio_speech_request(request_config)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_text_to_audio_002_streaming(omni_server, online_client) -> None:
    """Custom voice over the PCM stream path (delta output, invariant I1).

    ``transcript_pcm_sample_rate`` is the model's real 24 kHz mono int16 rate; the
    harness needs it to reason about duration and HNR.
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    request_config = {
        "model": omni_server.model,
        "input": "流式输出测试。",
        "stream": True,
        "stream_format": "audio",
        "response_format": "pcm",
        "voice": "1",
        "language": "Chinese",
        "transcript_pcm_sample_rate": 24000,
    }
    online_client.send_audio_speech_request(request_config)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_voice_clone_003(omni_server, online_client, ref_audio_data_url) -> None:
    """Zero-shot cloning: reference clip plus its transcript."""
    if not _is_voice_clone_bundle():
        pytest.skip("cloning needs the VoiceClone checkpoint; set M5_TTS_MODEL")

    request_config = {
        "model": omni_server.model,
        "input": "This is a cloned voice served by M5-TTS through the speech API.",
        "stream": False,
        "response_format": "wav",
        "ref_audio": ref_audio_data_url,
        "ref_text": REF_TEXT,
        "language": "English",
    }
    online_client.send_audio_speech_request(request_config)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_voice_clone_without_ref_text_is_rejected(omni_server, online_client, ref_audio_data_url) -> None:
    """``ref_audio`` without ``ref_text`` must 4xx, not fall back to a default voice.

    M5 conditions on the reference *codes*, so a missing transcript would make
    the model continue from text it cannot see. The adapter rejects it up front.

    ``send_audio_speech_http_request`` takes a raw HTTP payload (``json`` /
    ``raw_body``), unlike the OpenAI-client-style ``send_audio_speech_request``.
    """
    if not _is_voice_clone_bundle():
        pytest.skip("cloning needs the VoiceClone checkpoint; set M5_TTS_MODEL")

    request_config = {
        "model": omni_server.model,
        "input": "This request is missing the reference transcript.",
        "stream": False,
        "response_format": "wav",
        "ref_audio": ref_audio_data_url,
    }
    online_client.send_audio_speech_http_request(
        {"json": request_config, "timeout": 120},
        err_code=400,
        err_message="requires 'ref_text'",
    )
