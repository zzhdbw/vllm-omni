# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The shared TTS streaming player forwards a reference transcript.

Cloning models such as M5-TTS and GLM-TTS condition on the reference *codes*
and reject a request that carries ``ref_audio`` without ``ref_text``. The
shared player used to send only the audio, so those models could not be driven
from it at all and every one of them grew its own near-identical Gradio demo.

This pins the generic capability so a new cloning model does not need a
model-specific player: the field travels only when the caller supplies it, so
models that ignore ``ref_text`` are unaffected.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import io
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]

_PLAYER = Path(__file__).resolve().parents[2] / "apps" / "tts_streaming_player" / "gradio_demo.py"


class _StubModule(ModuleType):
    """Every attribute is a mock; ``gradio`` is never actually launched here."""

    __path__: list[str] = []

    def __getattr__(self, attr: str) -> MagicMock:
        return MagicMock(name=f"{self.__name__}.{attr}")


@pytest.fixture(scope="module")
def player() -> ModuleType:
    for name in ("gradio", "pybase64"):
        if name not in sys.modules:
            stub = _StubModule(name)
            stub.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
            sys.modules[name] = stub
    spec = importlib.util.spec_from_file_location("tts_streaming_player", _PLAYER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeResponse:
    status_code = 200

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc: Any) -> bool:
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_bytes(self, chunk_size: int | None = None):
        # One 20 ms chunk of silence at 24 kHz, as int16 PCM.
        yield np.zeros(480, dtype="<i2").tobytes()


@pytest.fixture()
def reference_wav(tmp_path: Path) -> str:
    path = tmp_path / "ref.wav"
    sf.write(path, np.zeros(2400, dtype=np.float32), 24000, format="WAV")
    return str(path)


def _sent_payload(player: ModuleType, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> dict:
    captured: dict[str, Any] = {}

    def fake_stream(method: str, url: str, *, json: dict, timeout: float):
        captured.update(json)
        return _FakeResponse()

    monkeypatch.setattr(player.httpx, "stream", fake_stream)
    # ``pybase64`` is stubbed above; use the real encoder so the data URL is checkable.
    import base64

    monkeypatch.setattr(player, "pybase64", MagicMock(b64encode=base64.b64encode), raising=False)

    args = {"model": "m5_tts", "voice": "1", "sample_rate": 24000}
    args.update(kwargs)
    list(player.stream_speech("http://127.0.0.1:8091", "hello", **args))
    return captured


def test_reference_transcript_is_forwarded(player, monkeypatch, reference_wav) -> None:
    payload = _sent_payload(player, monkeypatch, reference=reference_wav, ref_text="  exact transcript  ")
    assert payload["ref_audio"].startswith("data:audio/wav;base64,")
    assert payload["ref_text"] == "exact transcript"


def test_blank_transcript_is_omitted(player, monkeypatch, reference_wav) -> None:
    """Models that ignore ``ref_text`` must not receive an empty one."""
    payload = _sent_payload(player, monkeypatch, reference=reference_wav, ref_text="   ")
    assert "ref_text" not in payload


def test_transcript_without_reference_audio_is_not_sent(player, monkeypatch) -> None:
    payload = _sent_payload(player, monkeypatch, reference=None, ref_text="orphan transcript")
    assert "ref_audio" not in payload
    assert "ref_text" not in payload
