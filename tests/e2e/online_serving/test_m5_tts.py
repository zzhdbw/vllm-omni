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
network egress. ``REF_TEXT`` is that clip's transcript, which cloning requires.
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

MODEL = os.environ.get("M5_TTS_MODEL")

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


@pytest.fixture(scope="module", autouse=True)
def require_converted_bundle() -> None:
    if not MODEL:
        pytest.fail(
            "M5_TTS_MODEL must point to a converted M5-TTS bundle; run "
            "`python tools/convert_m5_tts_checkpoint.py --src <hub id> --dst <dir>` first",
            pytrace=False,
        )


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


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_seed_is_reproducible(omni_server, online_client) -> None:
    """Two identical seeded requests must return byte-identical audio.

    Request ``seed`` used to be dropped on the floor: the model only read
    ``additional_information``, so this pair produced different WAVs.
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    request_config = {
        "model": omni_server.model,
        "input": "Seed reproducibility test.",
        "voice": "1",
        "language": "English",
        "response_format": "wav",
        "temperature": 0.9,
        "seed": 1234,
    }
    first = online_client.send_audio_speech_request(request_config)[0]
    second = online_client.send_audio_speech_request(request_config)[0]
    assert first.audio_bytes, "first request returned no audio"
    assert first.audio_bytes == second.audio_bytes


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_temperature_zero_is_rejected(omni_server, online_client) -> None:
    """``temperature=0`` is admitted by the schema but M5 divides by temperature."""
    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "invalid temperature",
                "response_format": "wav",
                "temperature": 0.0,
            },
            "timeout": 60,
        },
        err_code=400,
        err_message="temperature",
    )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_unsupported_sampling_override_is_rejected(omni_server, online_client) -> None:
    """Silently ignoring a sampling override is worse than refusing it."""
    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "unsupported sampling override",
                "response_format": "wav",
                "repetition_penalty": 1.2,
            },
            "timeout": 60,
        },
        err_code=400,
        err_message="repetition_penalty",
    )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_top_k_override_is_honoured(omni_server, online_client) -> None:
    """``extra_params.top_k`` must reach the sampler, not be dropped."""
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    response = online_client.send_audio_speech_request(
        {
            "model": omni_server.model,
            "input": "Top-k override.",
            "voice": "1",
            "language": "English",
            "response_format": "wav",
            "seed": 7,
            "extra_params": {"top_k": 1},
        }
    )[0]
    assert response.audio_bytes


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_top_k_above_vocabulary_is_rejected(omni_server, online_client) -> None:
    """Out-of-range ``top_k`` is a 4xx at admission, not a late model error."""
    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "bad top_k",
                "response_format": "wav",
                "extra_params": {"top_k": 9999},
            },
            "timeout": 60,
        },
        err_code=400,
        err_message="top_k",
    )


def _silent_ref_audio_data_url(seconds: float = 1.0, sample_rate: int = 24000) -> str:
    """A format-valid but all-zero WAV, as a data URL."""
    import base64
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * int(sample_rate * seconds))
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _smoke_payload(omni_server, ref_audio_data_url: str) -> dict:
    """A request this bundle is expected to answer 200 to."""
    if _is_voice_clone_bundle():
        return {
            "model": omni_server.model,
            "input": "Still healthy after a rejected request.",
            "language": "English",
            "ref_text": REF_TEXT,
            "ref_audio": ref_audio_data_url,
            "response_format": "wav",
            "seed": 5,
        }
    return {
        "model": omni_server.model,
        "input": "Still healthy after a rejected request.",
        "voice": "1",
        "language": "English",
        "response_format": "wav",
        "seed": 5,
    }


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_nested_temperature_zero_is_rejected_and_stage_survives(omni_server, online_client, ref_audio_data_url) -> None:
    """A nested zero must 400 at admission and leave the engine usable.

    Before the fix it passed admission, raised inside model forward and the
    engine marked the stage dead: this request 500'd and every later request
    failed too.
    """
    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "invalid nested temperature",
                "response_format": "wav",
                "extra_params": {"temperature": 0.0},
            },
            "timeout": 60,
        },
        err_code=400,
        err_message="temperature",
    )
    online_client.send_health_http_request({})
    assert online_client.send_audio_speech_request(_smoke_payload(omni_server, ref_audio_data_url))[0].audio_bytes


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_silent_reference_audio_is_rejected_and_stage_survives(omni_server, online_client, ref_audio_data_url) -> None:
    """Unusable reference audio must 400 at admission, not kill the stage."""
    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "silent reference",
                "language": "English",
                "ref_text": "silent reference",
                "ref_audio": _silent_ref_audio_data_url(),
                "response_format": "wav",
            },
            "timeout": 120,
        },
        err_code=400,
        err_message="Reference audio",
    )
    online_client.send_health_http_request({})
    assert online_client.send_audio_speech_request(_smoke_payload(omni_server, ref_audio_data_url))[0].audio_bytes


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_long_prompt_is_rejected_and_stage_survives(omni_server, online_client, ref_audio_data_url) -> None:
    """Over-long text must 400 at admission and leave the engine usable.

    Before the fix it passed admission, exceeded ``max_sequence_length`` inside
    model forward, and the engine marked the stage dead for every later request.
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "word " * 3000,
                "voice": "1",
                "language": "English",
                "response_format": "wav",
            },
            "timeout": 120,
        },
        err_code=400,
        err_message="max_sequence_length",
    )
    online_client.send_health_http_request({})
    assert online_client.send_audio_speech_request(_smoke_payload(omni_server, ref_audio_data_url))[0].audio_bytes


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_reserved_conditioning_delimiter_is_rejected(omni_server, online_client) -> None:
    """A caller-supplied marker is model syntax, not speech."""
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "hello <|caption_begin|> world",
                "voice": "1",
                "language": "English",
                "response_format": "wav",
            },
            "timeout": 60,
        },
        err_code=400,
        err_message="delimiter",
    )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
@pytest.mark.parametrize(
    "payload",
    [
        {"speaker_embedding": [0.1, 0.2]},
        {"x_vector_only_mode": True},
        {"task_type": "Base"},
        {"instructions": "whisper softly"},
    ],
    ids=["speaker_embedding", "x_vector_only_mode", "task_type", "instructions"],
)
def test_unsupported_request_fields_are_rejected(omni_server, online_client, payload) -> None:
    """Silently ignoring a voice-control field misleads the caller about the voice."""
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    online_client.send_audio_speech_http_request(
        {
            "json": {
                "model": omni_server.model,
                "input": "unsupported field",
                "voice": "1",
                "language": "English",
                "response_format": "wav",
                **payload,
            },
            "timeout": 60,
        },
        err_code=400,
        err_message=next(iter(payload)),
    )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_max_new_tokens_truncation_is_reported(omni_server, online_client) -> None:
    """A clipped stream must say so in ``X-Audio-Truncated``."""
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    import httpx

    response = httpx.post(
        f"http://{omni_server.host}:{omni_server.port}/v1/audio/speech",
        json={
            "model": omni_server.model,
            "input": "This sentence is deliberately longer than one token of budget.",
            "voice": "1",
            "language": "English",
            "response_format": "wav",
            "max_new_tokens": 1,
            "seed": 11,
        },
        timeout=300,
    )
    assert response.status_code == 200, response.text[:300]
    assert response.headers.get("X-Audio-Truncated") == "true", response.headers


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_top_k_override_changes_sampling(omni_server, online_client) -> None:
    """``extra_params.top_k`` must reach the sampler, not just be accepted.

    Same seed and input, different ``top_k``: top-1 is deterministic and must
    repeat byte-for-byte, while top-10 must produce different audio.
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    def _audio(top_k: int) -> bytes:
        return online_client.send_audio_speech_request(
            {
                "model": omni_server.model,
                "input": "Top-k sensitivity probe.",
                "voice": "1",
                "language": "English",
                "response_format": "wav",
                "seed": 7,
                "extra_params": {"top_k": top_k},
            }
        )[0].audio_bytes

    top1_a = _audio(1)
    top1_b = _audio(1)
    top10 = _audio(10)
    assert top1_a == top1_b
    assert top1_a != top10


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.advanced_model
@pytest.mark.parametrize("omni_server", tts_server_params, indirect=True)
def test_concurrent_requests_do_not_cross_talk(omni_server, online_client) -> None:
    """Four in-flight requests must produce exactly what they produce alone.

    ``max_num_seqs: 4`` is the deploy default, so request isolation is a user
    facing promise. Each request has its own text and seed; running them
    concurrently must reproduce the serial result byte for byte, which rules out
    shared codec/RNG/KV state and any request-id mix-up.
    """
    if not _is_custom_voice_bundle():
        pytest.skip("custom-voice case needs the CustomVoice checkpoint; set M5_TTS_MODEL")

    import concurrent.futures
    import hashlib

    prompts = [
        ("A concurrent request about the sea.", 101),
        ("B concurrent request about the mountains.", 202),
        ("C concurrent request about a city at night.", 303),
        ("D concurrent request about a quiet library.", 404),
    ]

    def _payload(text: str, seed: int) -> dict:
        return {
            "model": omni_server.model,
            "input": text,
            "voice": "1",
            "language": "English",
            "response_format": "wav",
            "seed": seed,
        }

    serial = {}
    for text, seed in prompts:
        audio = online_client.send_audio_speech_request(_payload(text, seed))[0].audio_bytes
        serial[text] = audio

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            text: pool.submit(
                lambda t=text, s=seed: online_client.send_audio_speech_request(_payload(t, s))[0].audio_bytes
            )
            for text, seed in prompts
        }
        concurrent_audio = {text: future.result() for text, future in futures.items()}

    for text, _seed in prompts:
        assert concurrent_audio[text] == serial[text], f"{text!r} differed when run concurrently"

    digests = {hashlib.sha256(concurrent_audio[text]).hexdigest() for text, _ in prompts}
    assert len(digests) == len(prompts), "distinct prompts produced identical audio"
