# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Payload assembly in the M5-TTS Gradio demo.

The demo is the only place that turns UI state into a ``/v1/audio/speech``
body, and the two modes take disjoint fields: cloning must send
``ref_audio`` + ``ref_text`` and no ``voice``, preset voice the reverse. Getting
that wrong is not caught by the server (an absent ``ref_text`` is rejected, but
a stray ``voice`` is silently ignored), so it is pinned here.

``gradio`` is stubbed: the module is imported for its pure helpers only, and the
demo extra is not installed in CPU CI.
"""

from __future__ import annotations

import base64
import importlib.machinery
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.example]

_DEMO = (
    Path(__file__).resolve().parents[2] / "examples" / "online_serving" / "text_to_speech" / "m5_tts" / "gradio_demo.py"
)


class _StubGradio(ModuleType):
    """Just enough ``gradio`` to import the demo and raise its user-facing errors."""

    class Error(Exception):
        pass

    def __getattr__(self, attr: str) -> MagicMock:
        return MagicMock(name=f"gradio.{attr}")


def _load_demo() -> ModuleType:
    if "gradio" not in sys.modules:
        stub = _StubGradio("gradio")
        stub.__spec__ = importlib.machinery.ModuleSpec("gradio", loader=None, is_package=True)
        sys.modules["gradio"] = stub
    spec = importlib.util.spec_from_file_location("m5_tts_gradio_demo", _DEMO)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    return _load_demo()


@pytest.fixture()
def ref_clip() -> tuple[int, np.ndarray]:
    return 24000, np.zeros(24000, dtype=np.float32)


def test_custom_voice_payload_carries_voice_and_language(demo) -> None:
    payload = demo.build_payload(
        model="m5_tts",
        text="你好",
        mode="custom",
        speaker_id=2,
        language="Chinese",
        ref_audio=None,
        ref_text="",
    )
    assert payload["voice"] == "2"
    assert payload["language"] == "Chinese"
    # Cloning fields must not leak into a preset-voice request.
    assert "ref_audio" not in payload
    assert "ref_text" not in payload


def test_clone_payload_carries_reference_and_transcript(demo, ref_clip) -> None:
    payload = demo.build_payload(
        model="m5_tts",
        text="Hello",
        mode="clone",
        speaker_id=1,
        language="English",
        ref_audio=ref_clip,
        ref_text="  exact transcript  ",
    )
    assert payload["ref_audio"].startswith("data:audio/wav;base64,")
    assert base64.b64decode(payload["ref_audio"].split(",", 1)[1])[:4] == b"RIFF"
    assert payload["ref_text"] == "exact transcript"
    # A preset voice would make the server ignore the clone entirely.
    assert "voice" not in payload


def test_clone_without_reference_audio_is_rejected(demo) -> None:
    with pytest.raises(demo.gr.Error, match="reference audio"):
        demo.build_payload(
            model="m5_tts",
            text="Hello",
            mode="clone",
            speaker_id=1,
            language="English",
            ref_audio=None,
            ref_text="transcript",
        )


def test_clone_without_transcript_is_rejected(demo, ref_clip) -> None:
    """M5 conditions on the reference codes; a missing transcript is not optional."""
    with pytest.raises(demo.gr.Error, match="reference transcript"):
        demo.build_payload(
            model="m5_tts",
            text="Hello",
            mode="clone",
            speaker_id=1,
            language="English",
            ref_audio=ref_clip,
            ref_text="   ",
        )


def test_blank_language_is_omitted(demo) -> None:
    """An empty language leaves the conditioning span empty rather than neutral."""
    payload = demo.build_payload(
        model="m5_tts",
        text="Hello",
        mode="custom",
        speaker_id=1,
        language="  ",
        ref_audio=None,
        ref_text="",
    )
    assert "language" not in payload
