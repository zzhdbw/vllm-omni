# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gradio demo for M5-TTS via the OpenAI-compatible ``/v1/audio/speech`` API.

Two modes, matching the two released checkpoints:

* **Custom voice** -- text plus a preset speaker id baked into
  ``M5-TTS-50M-CustomVoice``. M5 encodes the speaker as a control marker in the
  prompt, not as an embedding lookup.
* **Voice cloning** -- ``M5-TTS-50M-VoiceClone`` plus a reference clip *and its
  exact transcript*. M5 has no embedding-only clone path, so the transcript is
  mandatory and a mismatch degrades both stability and similarity.

Streaming uses ``gr.Audio(streaming=True)`` fed by the server's PCM stream, so
playback starts after roughly one codec chunk (~0.6 s) instead of after the
whole utterance.

Usage:
    # Serve the converted bundle first (see run_server.sh), then:
    python gradio_demo.py --api-base http://localhost:8091 --model m5_tts
"""

from __future__ import annotations

import argparse
import base64
import io

try:
    import gradio as gr
except ImportError:
    raise ImportError("gradio is required to run this demo. Install it with: pip install 'vllm-omni[demo]'") from None

import httpx
import numpy as np
import soundfile as sf

#: M5 decodes at 24 kHz mono; raw PCM must be interpreted at that rate.
PCM_SAMPLE_RATE = 24000
DEFAULT_API_BASE = "http://localhost:8091"
DEFAULT_MODEL = "m5_tts"


def encode_audio_to_base64(audio_data: tuple | None) -> str | None:
    """Encode a Gradio ``(sample_rate, numpy_array)`` input as a data URL."""
    if audio_data is None:
        return None
    sample_rate, audio_np = audio_data
    if audio_np.dtype != np.int16:
        if np.issubdtype(audio_np.dtype, np.floating):
            audio_f = np.clip(audio_np.astype(np.float64), -1.0, 1.0)
        else:
            # Integer PCM uses the full dtype range as full scale; pydub pads
            # 24-bit sources to int32, so a bare astype(int16) would wrap.
            audio_f = audio_np.astype(np.float64) / (1 << (np.iinfo(audio_np.dtype).bits - 1))
        audio_np = np.clip(audio_f * 32768, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, audio_np, sample_rate, format="WAV")
    return f"data:audio/wav;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"


def build_payload(
    model: str,
    text: str,
    mode: str,
    speaker_id: int,
    language: str,
    ref_audio: tuple | None,
    ref_text: str,
    response_format: str = "wav",
    stream: bool = False,
) -> dict:
    """Build the ``/v1/audio/speech`` payload for the selected mode."""
    payload: dict = {
        "model": model,
        "input": text,
        "response_format": response_format,
        "stream": stream,
    }
    if language and language.strip():
        payload["language"] = language.strip()

    if mode == "clone":
        data_url = encode_audio_to_base64(ref_audio)
        if data_url is None:
            raise gr.Error("Voice cloning needs a reference audio clip.")
        if not ref_text or not ref_text.strip():
            raise gr.Error(
                "Voice cloning needs the reference transcript. M5 conditions on the "
                "reference codes, so a missing transcript would make it continue from "
                "text it cannot see."
            )
        payload["ref_audio"] = data_url
        payload["ref_text"] = ref_text.strip()
    else:
        payload["voice"] = str(int(speaker_id))

    return payload


def _post(api_base: str, payload: dict) -> httpx.Response:
    try:
        with httpx.Client(timeout=300.0) as client:
            return client.post(
                f"{api_base}/v1/audio/speech",
                json=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            )
    except httpx.TimeoutException:
        raise gr.Error("Request timed out. The server may be busy.") from None
    except httpx.ConnectError:
        raise gr.Error(f"Cannot connect to server at {api_base}. Is the server running?") from None


def generate_speech(api_base: str, model: str, text: str, *args, response_format: str = "wav"):
    """Non-streaming request; returns the whole waveform."""
    payload = build_payload(model, text, *args, response_format=response_format, stream=False)
    resp = _post(api_base, payload)
    if resp.status_code != 200:
        raise gr.Error(f"Server error ({resp.status_code}): {resp.text}")
    if "application/json" in resp.headers.get("content-type", ""):
        raise gr.Error(f"Server error: {resp.text}")

    try:
        if response_format == "pcm":
            audio_np = np.frombuffer(resp.content, dtype=np.int16).astype(np.float32) / 32767.0
            return (PCM_SAMPLE_RATE, audio_np)
        audio_np, sample_rate = sf.read(io.BytesIO(resp.content))
        if audio_np.ndim > 1:
            audio_np = audio_np[:, 0]
        return (sample_rate, audio_np.astype(np.float32))
    except Exception as e:
        raise gr.Error(f"Failed to decode audio: {e}") from None


def generate_speech_stream(api_base: str, model: str, text: str, *args, chunk_seconds: float = 0.5):
    """Streaming request; yields PCM chunks for progressive playback.

    Yields **deltas** only -- the server already emits each codec chunk once,
    so concatenating what we yield here reproduces the full utterance.
    """
    payload = build_payload(model, text, *args, response_format="pcm", stream=True)
    min_chunk_samples = int(PCM_SAMPLE_RATE * chunk_seconds)
    pending: list[np.ndarray] = []
    pending_len = 0
    chunks_yielded = 0
    prebuffer: list[np.ndarray] = []
    leftover = b""

    try:
        with (
            httpx.Client(timeout=300.0) as client,
            client.stream(
                "POST",
                f"{api_base}/v1/audio/speech",
                json=payload,
                headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
            ) as resp,
        ):
            if resp.status_code != 200:
                resp.read()
                raise gr.Error(f"Server error ({resp.status_code}): {resp.text}")
            for chunk in resp.iter_bytes():
                if not chunk:
                    continue
                raw = leftover + chunk
                # s16le: never split a sample across chunk boundaries.
                usable = len(raw) - (len(raw) % 2)
                leftover = raw[usable:]
                if usable == 0:
                    continue
                samples = np.frombuffer(raw[:usable], dtype=np.int16).copy().astype(np.float32) / 32767.0
                pending.append(samples)
                pending_len += len(samples)
                if pending_len < min_chunk_samples:
                    continue
                audio_chunk = np.concatenate(pending)
                pending.clear()
                pending_len = 0
                # Prebuffer two chunks before the first yield so browser
                # playback does not underrun immediately.
                if chunks_yielded < 2:
                    prebuffer.append(audio_chunk)
                    chunks_yielded += 1
                    if chunks_yielded == 2:
                        yield (PCM_SAMPLE_RATE, np.concatenate(prebuffer))
                        prebuffer.clear()
                else:
                    yield (PCM_SAMPLE_RATE, audio_chunk)
        remaining = prebuffer + pending
        if remaining:
            yield (PCM_SAMPLE_RATE, np.concatenate(remaining))
    except httpx.TimeoutException:
        raise gr.Error("Request timed out. The server may be busy.") from None
    except httpx.ConnectError:
        raise gr.Error(f"Cannot connect to server at {api_base}. Is the server running?") from None


def on_stream_change(stream: bool):
    """Streaming only makes sense with raw PCM."""
    if stream:
        return gr.update(value="pcm", interactive=False)
    return gr.update(value="wav", interactive=True)


def on_mode_change(mode: str):
    """Custom voice and cloning expose disjoint inputs."""
    cloning = mode == "clone"
    return (
        gr.update(visible=cloning),
        gr.update(visible=cloning),
        gr.update(visible=not cloning),
    )


def build_interface(api_base: str, model: str, stream_chunk_seconds: float = 0.5):
    with gr.Blocks(title="M5-TTS Demo") as demo:
        gr.Markdown("# M5-TTS — Text to Speech")
        gr.Markdown(
            f"**Server:** `{api_base}` | **Model id:** `{model}` | **Output:** 24 kHz mono\n\n"
            "50M-parameter LM (30M temporal backbone + 20M local MTP depth decoder) driving the "
            "Qwen3-TTS 12 Hz codec."
        )

        with gr.Row():
            with gr.Column(scale=3):
                text_input = gr.Textbox(
                    label="Text to Synthesize",
                    placeholder="Enter text here...",
                    lines=4,
                )

                mode = gr.Radio(
                    choices=[("Preset custom voice", "custom"), ("Voice cloning", "clone")],
                    value="custom",
                    label="Mode",
                )

                speaker_id = gr.Number(
                    value=1,
                    precision=0,
                    label="Speaker ID (preset voices baked into the CustomVoice checkpoint)",
                )

                with gr.Column(visible=False) as clone_box:
                    gr.Markdown(
                        "Upload a short reference recording (5-30 s) **and paste its exact transcript**. "
                        "M5 has no embedding-only clone path: the transcript is part of the prompt."
                    )
                    ref_audio = gr.Audio(label="Reference Audio", type="numpy", sources=["upload", "microphone"])
                    ref_text = gr.Textbox(
                        label="Reference Transcript (required)",
                        placeholder="Exact transcript of the reference audio...",
                        lines=2,
                    )

                language = gr.Textbox(
                    value="Chinese",
                    label="Language (optional)",
                    placeholder="Chinese / English / German / French / Japanese / Korean",
                )

                with gr.Row():
                    response_format = gr.Dropdown(
                        choices=["wav", "mp3", "flac", "pcm"],
                        value="wav",
                        label="Audio Format",
                        scale=1,
                    )
                    stream_checkbox = gr.Checkbox(
                        label="Stream output",
                        value=False,
                        info="Progressive PCM streaming",
                        scale=1,
                    )

                generate_btn = gr.Button("Generate Speech", variant="primary", size="lg")

            with gr.Column(scale=2):
                audio_output = gr.Audio(label="Generated Audio", interactive=False, streaming=True, autoplay=True)
                gr.Markdown(
                    "### About\n"
                    "- **M5-TTS** — single-stage AR: 50M LM + 170M Qwen3-TTS 12 Hz codec\n"
                    "- **Languages**: Chinese, English, German, French, Japanese, Korean\n"
                    "- **Dialects**: Cantonese (Yue), Sichuanese (Chuan)\n"
                    "- **Voice cloning**: zero-shot, reference clip + transcript required\n"
                    "- **24 kHz** output, 12.5 codec frames per second\n\n"
                    "Accent and caption conditioning exist in the model but have no field in the\n"
                    "speech request schema yet; use the offline example to set them."
                )

        mode.change(fn=on_mode_change, inputs=[mode], outputs=[clone_box, ref_audio, speaker_id])
        stream_checkbox.change(fn=on_stream_change, inputs=[stream_checkbox], outputs=[response_format])

        all_inputs = [text_input, mode, speaker_id, language, ref_audio, ref_text]

        def dispatch(stream_enabled, *args):
            if stream_enabled:
                yield from generate_speech_stream(
                    api_base, model, args[0], *args[1:], chunk_seconds=stream_chunk_seconds
                )
            else:
                yield generate_speech(api_base, model, args[0], *args[1:], response_format="wav")

        generate_btn.click(fn=dispatch, inputs=[stream_checkbox] + all_inputs, outputs=[audio_output])
        demo.queue()
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Gradio demo for M5-TTS")
    parser.add_argument("--api-base", default=DEFAULT_API_BASE, help=f"API base URL (default: {DEFAULT_API_BASE})")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Served model id (GET /v1/models). With a plain `vllm serve <path> --omni` "
        "this is the checkpoint path unless --served-model-name was given.",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Gradio host")
    parser.add_argument("--port", type=int, default=7862, help="Gradio port")
    parser.add_argument("--share", action="store_true", help="Create a public share link")
    parser.add_argument("--stream-chunk-seconds", type=float, default=0.5, help="Seconds of audio per yielded chunk")
    args = parser.parse_args()

    print(f"Connecting to vLLM-Omni server at: {args.api_base} (model id: {args.model})")
    build_interface(args.api_base, args.model, stream_chunk_seconds=args.stream_chunk_seconds).launch(
        server_name=args.host, server_port=args.port, share=args.share
    )


if __name__ == "__main__":
    main()
