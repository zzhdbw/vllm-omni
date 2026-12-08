# M5-TTS

## Summary

- Model: `ASLP-lab/M5-TTS-50M-CustomVoice`, `ASLP-lab/M5-TTS-50M-VoiceClone`
  (plus `ASLP-lab/M5-TTS-50M-ONNX` for the upstream ONNX path)
- Task: multilingual + Chinese multi-dialect TTS, zero-shot voice cloning,
  preset multilingual voices
- Architecture: single-stage AR — 50M LLaMA-shaped LM (30M temporal backbone +
  20M local multi-token-prediction decoder) driving a 170M Qwen3-TTS 12 Hz
  speech codec
- Output: 24 kHz mono audio
- Serving API: OpenAI-compatible `/v1/audio/speech`

## What "50M" counts

M5-TTS is frequently quoted as a 50M-parameter model. That number covers **only
the two Transformer stacks**:

| Component | Parameters |
| --- | ---: |
| Temporal backbone (8 layers, hidden 512, 8 heads / 2 KV heads) | 30.42 M |
| Local MTP depth decoder (5 layers, same width) | 19.01 M |
| **Advertised "50M LM"** | **49.43 M** |
| Text embedding table (129,992 × 512, Llama-3 BPE + 8 control markers) | 66.56 M |
| Audio embeddings (2051 × 16 × 512) | 16.80 M |
| Audio/depth output heads | 16.80 M |
| **Released `model.safetensors`** | **149.85 M** |
| Speech codec (`ASLP-lab/M5-TTS-Audio-Tokenizer`) | 170.56 M |
| **Full system** | **320.41 M** |

Budget for the 150M checkpoint plus the 170M codec, not 50M. In BF16 that is
~286 MB of LM weights and ~325 MB of codec weights.

## Checkpoint conversion (required)

Upstream `config.json` carries only five architecture fields and no
`model_type`, which `AutoConfig` cannot resolve. Convert once per checkpoint:

```bash
python tools/convert_m5_tts_checkpoint.py \
    --src ASLP-lab/M5-TTS-50M-CustomVoice --dst ./M5-TTS-50M-CustomVoice
python tools/convert_m5_tts_checkpoint.py \
    --src ASLP-lab/M5-TTS-50M-VoiceClone --dst ./M5-TTS-50M-VoiceClone
```

The converter adds `model_type: "m5_tts"`, pins the geometry and vocabulary,
and flattens `tokenizer/` into the bundle root so the AR stage (which owns
tokenization) finds it.

## Deployment

A bundled deploy config ships at `vllm_omni/deploy/m5_tts.yaml` and auto-loads:

```bash
vllm serve ./M5-TTS-50M-CustomVoice --omni --host 0.0.0.0 --port 8091
```

Key fields and why:

| Field | Value | Reason |
| --- | --- | --- |
| `enforce_eager` | `true` | Stage-level setting: the model drives its own generator loop rather than vLLM's paged decode path. The loop's hot part (the 15-step depth decoder) is CUDA-graph captured inside the model — see [CUDA graph acceleration](#cuda-graph-acceleration). |
| `gpu_memory_utilization` | `0.2` | Measured footprint is 1.6 GiB of GPU memory (150M LM in bf16 + 170M codec in fp32 + activations); 0.2 of an 80 GiB card leaves headroom on a shared GPU. |
| `trust_remote_code` | `false` | `m5_tts` resolves through vllm-omni's registered `AutoConfig`; remote code would bypass it. |
| `max_num_seqs` | `4` | Per-request KV cache / RNG / codec state is keyed by request id. The stage worker still replays the single shared depth-graph runner serially, so this allows request interleaving, not parallel graph replay. |
| `skip_mm_profiling` | `true` | No multimodal preprocessor to profile. |

The codec (`ASLP-lab/M5-TTS-Audio-Tokenizer`) is downloaded on first load.
It declares `model_type = "qwen3_tts_tokenizer_12hz"`, so vllm-omni reuses the
existing Qwen3-TTS 12 Hz codec implementation rather than a second copy.

## Usage

Start the server once; every path below talks to the same OpenAI-compatible
endpoint. This model ships no per-model script — run it through the shared
entry points.

```bash
vllm serve ./M5-TTS-50M-CustomVoice --omni --served-model-name m5_tts --port 8091
```

Preset custom voice:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"m5_tts","input":"你好，这是 M5-TTS。","voice":"1","language":"Chinese","response_format":"wav"}' \
  -o out.wav
```

Voice cloning (`ref_audio` **and** `ref_text` are both required — M5 has no
embedding-only clone path):

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"m5_tts","input":"This is a cloned voice.","language":"English",
       "ref_text":"exact transcript of the reference clip",
       "ref_audio":"data:audio/wav;base64,<...>","response_format":"wav"}' \
  -o clone.wav
```

Streaming UI — the shared player speaks this API, including the reference
transcript field that cloning models need:

```bash
python apps/tts_streaming_player/gradio_demo.py \
    --api-base http://localhost:8091 --model m5_tts --voice 1 --sample-rate 24000
```

Offline, straight through the engine:

```python
from vllm import SamplingParams
from vllm_omni import Omni

omni = Omni(model="./M5-TTS-50M-CustomVoice")
request = {
    "prompt": "<|begin_of_text|>",
    "additional_information": {
        "text": ["你好，这是 M5-TTS 的语音合成示例。"],
        "speaker": [1],
        "lang": ["Chinese"],
        "max_new_frames": [500],  # 80 ms frames; 500 ~ 40 s
    },
}
for output in omni.generate(request, SamplingParams(temperature=0.9, top_k=10, max_tokens=2048, seed=42)):
    audio = output.outputs[0].multimodal_output["audio"]
```

Or benchmark it through the shared CLI (registered in
`benchmarks/tts/model_configs.yaml`):

```bash
python benchmarks/tts/bench_tts.py --model ASLP-lab/M5-TTS-50M-CustomVoice \
    --task default_voice --concurrency 1 --num-prompts 1
```

## Conditioning

M5 does not read a bare sentence. Every prompt is wrapped in four marker pairs,
and the eight markers occupy the final eight vocabulary ids:

```text
<|caption_begin|>..<|caption_end|><|accent_begin|>..<|accent_end|>
<|speaker_start|>..<|speaker_end|><|lang_begin|>..<|lang_end|>{text}
```

- `language` maps to `lang`. `accent` (e.g. `chuan`, `yue`) and `caption` have
  no field in the speech request schema, and Pydantic drops unknown JSON keys
  before the adapter runs, so they are **offline-only** today (offline examples
  and `Omni` pass them via `additional_information`).
- An omitted condition is **not** a neutral value: it leaves the span empty.
  Upstream treats `None` as unspecified and `"0"`/empty as `None` speaker.
- Getting the format wrong does not crash — it produces the wrong accent or a
  garbled voice.

## Sampling

Upstream defaults (`inference.py`): temperature `0.9`, top-k `10`. Codebook 0
suppresses id 0 (end-of-speech) for the first 6 frames so a hesitant opening
cannot truncate the utterance. Frames are 80 ms (12.5 Hz); `max_new_frames:
500` is ~40 s, matching upstream's `max_audio_length_ms=40000`.

## Verification status

All of the following was run end-to-end in the official
`vllm/vllm-openai:v0.34.0` image (torch 2.14.0+cu130, vllm 0.34.0,
transformers 5.22.2) on one A800-80GB:

| Check | Result |
| --- | --- |
| `tests/model_executor/models/m5_tts/` (L1 + parity + streaming + CUDA graph) | **34 passed** |
| `tests/e2e/offline_inference/test_m5_tts.py` (CustomVoice) | 2 passed, 1 skipped |
| `tests/e2e/offline_inference/test_m5_tts.py` (VoiceClone) | 1 passed, 2 skipped |
| `tests/e2e/online_serving/test_m5_tts.py` (CustomVoice) | 2 passed, 2 skipped |
| `tests/e2e/online_serving/test_m5_tts.py` (VoiceClone) | 2 passed, 2 skipped |
| `tests/examples/test_tts_streaming_player_ref_text.py` (shared player) | 3 passed |
| LLaMA stacks vs `transformers.LlamaModel` (released weights) | **bit-exact, max abs err 0.0** |
| Frame embedding vs upstream `CSM._embed_tokens` | bit-exact |
| Codec encode→decode roundtrip | 193,920 samples @ 24 kHz, envelope correlation 0.897 |
| `/v1/audio/speech` non-streaming WAV | 200, 2.54 s @ 24 kHz, finite |
| TTFA / RTF (streaming, idle A800) | 162-182 ms / 0.22-0.23 |
| `/v1/audio/speech` `stream=true` PCM | 200, 1.69 s, finite |
| Voice cloning via API (`ref_audio` + `ref_text`) | 200, 3.98 s (reference correctly excluded) |
| `ref_audio` without `ref_text` | **400** with an actionable message |
| Concurrent requests at `max_num_seqs: 4` | 3 prompts in flight, all 200, distinct audio, no crosstalk |

## Bugs this integration had to fix (for future maintainers)

These all produced plausible-looking output before being caught, which is why
the tests above assert on exact numbers rather than shapes:

1. **KV cache shared across layers.** A single `M5KVCache` per stack fed every
   layer; audio was coherent-looking garbage. Now one cache per layer.
2. **`get_text_config()` picked up a frozen dataclass.** A config property named
   `backbone` returning the frozen `M5StackSpec` made vLLM write `rope_theta`
   onto it, aborting engine startup with
   `FrozenInstanceError: cannot assign to field 'rope_theta'`. Renamed to
   `backbone_spec` / `decoder_spec` and `get_text_config()` now returns `self`.
3. **RoPE cos/sin were float32.** Multiplying bf16 activations by float32
   cos/sin promoted the query to float32 while the KV cache stayed bf16, so
   SDPA failed with a dtype mismatch on GPU. Cos/sin are now cast to the weight
   dtype.
4. **Codec encoder keys did not match.** The checkpoint names the conv encoder
   `encoder.encoder.layers.*`; `transformers`' `MimiModel` nests it as
   `encoder.encoder.encoder_seanet.layers.*`. 125 of 496 tensors loaded as
   freshly-initialised weights -- decoding still worked, so only voice cloning
   broke. `load_codec()` now re-keys them and raises if anything under
   `encoder.` is still uninitialised.
5. **`codec.device` was stale.** The tokenizer wrapper moves inputs to its own
   `device` attribute; moving only `model.to(cuda)` left encode/decode with a
   CPU/GPU mismatch.
6. **Adapter dropped its parameters.** `tts_params` is not what the model reads;
   the adapter must also set `prompt["additional_information"]`, otherwise the
   stage sees empty text and returns silence (silent failure, HTTP 200).

## Measured performance

Measured end-to-end through `/v1/audio/speech` on **one idle A800-80GB**
(24 kHz mono output, 59-character Chinese prompt, ~11.5 s of audio,
temperature 0.9 / top-k 10, default deploy config):

| | eager | CUDA graph | improvement |
| --- | ---: | ---: | ---: |
| Time to first audio (streaming) | 517 ms | **162-182 ms** | 3.2x |
| Total latency, 11.5 s of audio | 8.6-9.5 s | **2.6-2.7 s** | 3.4x |
| RTF (wall / audio) | 0.80 | **0.22-0.23** | 3.5x |
| Real-time factor | 1.25x realtime | **4.3-4.5x realtime** | — |
| Cost per 80 ms frame | 64 ms | **17.9 ms** | 3.6x |
| Aggregate RTF at max_concurrency 4 (3 prompts) | 0.80 | 0.68 | — |

Other measured numbers:

- **Startup**: 53 s from process launch to `/health` 200 (interpreter + vLLM
  import, weight load, codec load, 0.8 s of graph capture).
- **Footprint**: 1.6 GiB GPU memory, 1.9 GiB RSS.
- **Codec is not the bottleneck**: ~1 ms per 80 ms frame, versus 17.9 ms for the
  LM loop.

Two caveats worth knowing before quoting these:

- Concurrency does **not** raise aggregate throughput here. Parallel requests
  take proportionally longer and land at a worse aggregate RTF, because a
  request's AR loop runs serially in the stage worker against one shared
  depth-graph runner, and the GPU is already far from saturated at batch 1. The
  win is per-request latency, not batching. The measured sweep used 3 prompts at
  `max_concurrency: 4`, i.e. 3 requests in flight, not 4.
- These are GPU numbers. Upstream reports 0.653 RTF for four-core **CPU**
  streaming; the two are not comparable, and this integration does not target
  the CPU path.

## CUDA graph acceleration

The depth decoder runs 15 x 5 layer-steps per 80 ms frame at sequence length 1,
where Python dispatch dominates. `M5DepthGraphRunner` captures the loop into one
graph per codebook position and replays them per frame
(`m5_tts_depth_graph.py`). Measured on one A800-80GB with the released
CustomVoice checkpoint and the real codec:

| | eager | CUDA graph |
| --- | ---: | ---: |
| LM per frame | 110.3 ms | **37.7 ms** (2.9x) |
| Codec per frame | 1.0 ms | 1.0 ms |
| RTF (LM + codec) | 1.39 (slower than real time) | **0.48** (about 2x real time) |

Design points worth knowing before touching it:

- Graph 0 consumes the upstream *two-position* prefix `[h_t, embed(c0)]`. An
  earlier revision split it into two single-position calls; that is
  mathematically equivalent but a different floating-point order, which flipped
  near-tie samples. Keeping the two-position form makes the KV cache
  bit-identical to the eager path (see
  `tests/model_executor/models/m5_tts/test_m5_tts_depth_graph.py`).
- Sampling inside a graph is Gumbel-max over a noise buffer refreshed once per
  frame; `torch.multinomial` reads RNG state and cannot be captured.
- Top-k is baked into a graph, so graphs are captured lazily per distinct
  `top_k` (~0.8 s for the full set). Temperature is a tensor and can vary
  freely.
- Capture failure is not fatal: the model logs a warning and keeps the eager
  path. Disable it explicitly with `use_cuda_graph: false` in the HF config
  (via `hf_overrides`) or `M5_TTS_DISABLE_CUDA_GRAPH=1`.

## Known limitations

- The whole 16-codebook frame is captured, but the **backbone** step (8 layers,
  one call) still runs eagerly inside the stage. Capturing it too would need a
  per-request KV cache with a fixed length, which is not compatible with the
  variable prompt lengths M5 conditions on.
- Codebooks are returned to the AR loop through a graph-owned buffer, so the
  generation loop is effectively single-stream; batching is per request, not
  across requests.
- ONNX export is upstream-only; vllm-omni serves the PyTorch path.
