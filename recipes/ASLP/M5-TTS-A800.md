# M5-TTS for speech synthesis — A800

## Summary

- Vendor: ASLP-lab
- Model: `ASLP-lab/M5-TTS-50M-CustomVoice`, `ASLP-lab/M5-TTS-50M-VoiceClone`
- Task: multilingual text-to-speech (Chinese and English; dialect/accent
  conditioning is offline-only and not validated), preset speakers and
  zero-shot voice cloning
- Mode: offline engine and online serving through the OpenAI-compatible
  `/v1/audio/speech` API
- Hardware: 1x NVIDIA A800-SXM4-80GB
- Maintainer: vLLM-Omni TTS maintainers

## When to use this recipe

Use this recipe to serve M5-TTS as a low-footprint TTS endpoint. The model is a
single-stage autoregressive LM (30.4M-parameter temporal backbone plus a
19.0M-parameter local depth decoder) that drives a separate 170.6M speech codec,
so it fits in ~1.6 GiB of GPU memory and produces 24 kHz mono audio one 80 ms
frame at a time. Pick it when you want real-time synthesis on a small slice of a
shared GPU and need both preset voices and reference-audio cloning behind one
API. For higher-throughput batch synthesis, prefer a model with a batched
talker/code2wav split; M5-TTS replays one shared CUDA-graph runner per request.

## Supported model contract

| Item | Value |
| --- | --- |
| Tasks | `default_voice` (preset speaker id), `voice_clone` (`ref_audio` + `ref_text`) |
| Entry points | `vllm serve <bundle> --omni`, `Omni(...)` offline, `/v1/audio/speech` |
| Input text | required, non-empty; wrapped in four conditioning marker pairs by the model |
| Language | `Chinese`, `English`; dialect accents exist upstream but are offline-only (see Notes) |
| Reference audio | optional; required for cloning, together with its exact transcript |
| Reference audio rate | any rate the codec wrapper accepts; resampled to 24 kHz internally |
| Output | WAV / PCM s16le, 24 kHz mono |
| Frame rate | 12.5 Hz (80 ms); `max_new_frames: 500` is ~40 s |
| Prompt budget | `max_sequence_length` 2048 frames, counting the tokenized text (`ref_text + text` when cloning) plus one frame per reference frame; longer prompts are rejected with 400 |
| Reserved delimiters | The eight conditioning markers (for example `caption_begin`, `lang_end`, `speaker_start`) are rejected with 400 when they appear in `input` or `ref_text` |
| Sampling | temperature `0.9`, top-k `10` (upstream `inference.py` defaults) |
| Deploy profile | `vllm_omni/deploy/m5_tts.yaml` (auto-loads for `m5_tts`) |

The bundle must be converted before serving; upstream `config.json` has no
`model_type`, so `AutoConfig` cannot resolve it. See
[Checkpoint conversion](#checkpoint-conversion-required).

## References

- Upstream repository: <https://github.com/ASLP-lab/M5-TTS>
- Upstream inference entry points: `inference.py`, `infer_speaker.py`,
  `infer_clone.py`
- Speech codec: `ASLP-lab/M5-TTS-Audio-Tokenizer` (declares
  `model_type = "qwen3_tts_tokenizer_12hz"`, so vLLM-Omni reuses the existing
  Qwen3-TTS 12 Hz implementation)
- Shared TTS examples: `examples/offline_inference/text_to_speech/README.md`,
  `examples/online_serving/text_to_speech/README.md`
- Shared streaming UI: `apps/tts_streaming_player/gradio_demo.py`

## Hardware

- Accelerator: NVIDIA A800-SXM4-80GB
- Devices: 1
- Interconnect: not used (single device)
- Host memory: 1.9 GiB RSS measured
- Qualification scope: single-GPU serving; AMD GPU, Ascend NPU and Intel GPU are
  **not validated** for this model (see [Not validated](#not-validated))

## Software environment

- OS: Ubuntu 24.04 (container base `vllm/vllm-openai:v0.34.0`)
- Python: 3.12
- Driver / runtime: CUDA 13.0 runtime from the image (torch `2.14.0+cu130`)
- vLLM: 0.34.0
- vLLM-Omni: branch under test, see the PR for the exact commit
- transformers: 5.22.2

## Command

```bash
# 1. Convert the bundle once (upstream config.json has no model_type)
python tools/convert_m5_tts_checkpoint.py \
    --src ASLP-lab/M5-TTS-50M-CustomVoice --dst ./M5-TTS-50M-CustomVoice

# 2. Serve; the deploy YAML auto-loads for model_type m5_tts
vllm serve ./M5-TTS-50M-CustomVoice --omni --served-model-name m5_tts --port 8091
```

Preset voice:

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
        "max_new_frames": [500],
    },
}
for output in omni.generate(request, SamplingParams(temperature=0.9, top_k=10, max_tokens=2048, seed=42)):
    audio = output.outputs[0].multimodal_output["audio"]
```

Benchmark through the shared CLI. `--model` must be the key registered in
`benchmarks/tts/model_configs.yaml`; `--served-model-name` is what the server
actually answers to. `--dataset-path` (or `--seed-tts-root`) is mandatory for
`default_voice` and `voice_clone`; point it at a seed-tts-format directory:

```bash
python benchmarks/tts/bench_tts.py \
    --model ASLP-lab/M5-TTS-50M-CustomVoice \
    --served-model-name ./M5-TTS-50M-CustomVoice \
    --task default_voice --locale zh \
    --dataset-path /path/to/seed-tts-text \
    --num-prompts 3 --num-warmups 1 --concurrency 1
```

## Verification

Run end-to-end in the image listed above on one A800-80GB. Counts are from the
revision under review; re-run them rather than trusting the numbers.

```bash
export M5_TTS_LM_REPO=/path/to/M5-TTS-50M-CustomVoice
pytest tests/model_executor/models/m5_tts/ -q
pytest tests/examples/test_tts_streaming_player_ref_text.py -q
export M5_TTS_MODEL=/path/to/M5-TTS-50M-CustomVoice
pytest tests/e2e/offline_inference/test_m5_tts.py -q --run-level advanced_model
pytest tests/e2e/online_serving/test_m5_tts.py -m "advanced_model and cuda" -q
```

| Check | Result |
| --- | --- |
| `tests/model_executor/models/m5_tts/` (L1 + parity + streaming + CUDA graph) | **51 passed** |
| `tests/examples/test_tts_streaming_player_ref_text.py` | **3 passed** |
| offline e2e, CustomVoice | 2 passed, 2 skipped |
| offline e2e, VoiceClone | 2 passed, 2 skipped |
| online e2e, CustomVoice | 18 passed, 2 skipped |
| online e2e, VoiceClone | 7 passed, 13 skipped |
| LLaMA stacks vs `transformers.LlamaModel` (released weights) | bit-exact, max abs err 0.0 |
| Frame embedding vs upstream `CSM._embed_tokens` | bit-exact |
| Codec encode→decode roundtrip | 193,920 samples in and out @ 24 kHz, envelope correlation **0.9965** (hop 240; artifact `codec_roundtrip/roundtrip.json`) |
| Same-seed online requests | byte-identical WAV |
| Whisper-small WER vs the synthesis text (4 canonical pairs) | 0.00 en / 0.00 zh, both sides |
| `temperature: 0` / unsupported sampling override / `top_k` out of range | 400 with an actionable message |

Cross-implementation check against the **upstream** implementation
(`infer_speaker.py --attention sdpa`, same preset speaker, same text, same
top-k/temperature) — see the PR's evidence packet for the paired WAVs and the
comparison script:

| Case | Duration (upstream → ours) | log-mel cosine | log-mel corr |
| --- | --- | ---: | ---: |
| English, `top_k: 1` | 4.46 s → 3.98 s | 0.967 | 0.784 |
| Chinese, `top_k: 1` | 6.06 s → 6.22 s | 0.959 | 0.754 |
| English, `top_k: 10`, seed 42 | 4.38 s → 3.66 s | 0.920 | 0.428 |
| Chinese, `top_k: 10`, seed 42 | 6.06 s → 5.26 s | 0.906 | 0.462 |

Neither implementation is deterministic at top-k 1 because both add Gumbel
noise, so the near-identical spectral envelope across the `top_k: 1` rows is the
correctness signal, not sample-level equality. The `top_k: 10` rows differ because
the two implementations draw from different RNG streams; they are included to show
the output distribution stays in the same acoustic range, not as an equivalence
claim. Every number in this table is in `canonical/comparison.json` and
`wer/wer.json` of the PR evidence packet.

## Notes

- Memory usage: ~1.6 GiB GPU, ~1.9 GiB RSS at `gpu_memory_utilization: 0.2`.
- Key flags:
    - `enforce_eager: true` is stage-level. The model drives its own generator
    loop instead of vLLM's paged decode path; the hot part of that loop (the
    15-step depth decoder) is captured as CUDA graphs inside the model.
    - `trust_remote_code: false` — `m5_tts` resolves through vLLM-Omni's
    registered `AutoConfig`.
    - `max_num_seqs: 4` allows request interleaving. The stage worker still
    replays the single shared depth-graph runner serially, so it does not make
    graph replay parallel.
    - `M5_TTS_DISABLE_CUDA_GRAPH=1` (or `use_cuda_graph: false`) forces the eager
    path; capture failure also falls back with a warning.
- Known limitations:
    - The backbone step still runs eagerly; only the depth decoder is captured.
    - Batching is per request, not across requests.
    - ONNX export is upstream-only; vLLM-Omni serves the PyTorch path.
    - `top_k` is baked into each captured graph. The graph cache keeps at most two
    distinct `top_k` values and evicts the least recently used, so a client
    sweeping `top_k` cannot grow GPU memory without bound.

## Not validated

- AMD GPU, Ascend NPU and Intel GPU: no run, no claim.
- Speaker-similarity (SIM) and MOS: **not measured**. Duration, level and
  spectral-envelope comparisons against upstream are reported above, but they
  are not a perceptual quality or speaker-similarity claim.
- WER: measured with Whisper-small on four fixed canonical pairs (see the
  verification table). It is a content-recovery check, not a quality score.
- Text normalization: upstream uses WeTextProcessing/pynini; this integration
  feeds text through the same conditioning format but the TN dependency is not
  installed or exercised in the tested image.
- `accent` / dialect and `caption` conditioning: reachable only through the
  offline `additional_information` path. There is no request-schema field, and
  no test covers `accent=yue`, so treat them as unsupported over HTTP.
- Real abort/cancel against a live engine: only generator cleanup is unit
  tested.
- Multi-request crosstalk under load: the batched path was checked with four
  concurrent requests on a quiet GPU, but there is no soak test, no queue-depth
  sweep past four, and no abort-during-generation run.
- Streaming output from `m5_tts_batch`: only whole-response requests were
  exercised. `m5_tts` carries streaming and underrun tests; the batched variant
  has not been checked for chunk boundaries or underruns.
- Bit-identical batches: `m5_tts_batch` uses one RNG stream per row but the
  batched depth graph draws its Gumbel noise from the first row's generator, so
  a seeded multi-row batch is not reproduced sample for sample.
- Greedy decoding never emits EOS. With `temperature=0, top_k=1` the model runs
  to `max_tokens` (observed: 2048 frames, 4217 engine steps). Any caller asking
  for deterministic output needs an explicit `max_tokens`, or the request burns
  its whole budget.

### Before production

The defects above are the gate: EOS on greedy decoding, a quality number, and the
streaming/soak coverage. Then:

1. run SIM on a few dozen reference/clone pairs and listen to a handful of clips;
2. exercise streaming end to end and check `audio_truncated` / underrun stats;
3. soak at 8-16 concurrent requests and abort some mid-generation;
4. pre-capture the batched depth graphs at startup so the first multi-request
   call does not pay the ~1 s capture.

## Supported features

| Feature | Status | Guide |
| --- | --- | --- |
| Preset speaker synthesis | Supported | this recipe |
| Zero-shot voice cloning (`ref_audio` + `ref_text`) | Supported | this recipe |
| Streaming PCM output | Supported | [TTS online serving](../../examples/online_serving/text_to_speech/README.md) |
| Request-level `temperature` / `top_k` / `seed` | Supported | this recipe, `Sampling` |
| `ref_audio` without `ref_text` | Rejected with 400 | this recipe |
| `accent` / dialect, `caption` | Offline-only, untested | [Not validated](#not-validated) |
| `top_p`, `repetition_penalty` | Rejected with 400 | this recipe |
| `speaker_embedding`, `x_vector_only_mode`, `task_type`, `instructions` | Rejected with 400 | this recipe |
| Truncation reporting | `X-Audio-Truncated: true` when a frame cap clipped the audio | this recipe |

## What "50M" counts

M5-TTS is quoted as a 50M-parameter model. That number covers **only the two
Transformer stacks**:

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

## Conditioning

M5 does not read a bare sentence. Every prompt is wrapped in four marker pairs,
and the eight markers occupy the final eight vocabulary ids:

```text
<|caption_begin|>..<|caption_end|><|accent_begin|>..<|accent_end|>
<|speaker_start|>..<|speaker_end|><|lang_begin|>..<|lang_end|>{text}
```

- `language` maps to `lang`. An omitted condition is **not** a neutral value: it
  leaves the span empty, and getting the format wrong produces the wrong accent
  or a garbled voice instead of an error.

## Sampling

Upstream defaults (`inference.py`): temperature `0.9`, top-k `10`. Codebook 0
suppresses id 0 (end-of-speech) for the first 6 frames so a hesitant opening
cannot truncate the utterance. End-of-speech is the **whole frame** being zero,
matching upstream's `if torch.all(sample == 0): break`. Frames are 80 ms
(12.5 Hz); `max_new_frames: 500` is ~40 s, matching upstream's
`max_audio_length_ms=40000`.

Request-level overrides are honoured: `temperature` and `seed` travel on
`SamplingParams`, `extra_params.top_k` on `SamplingParams.extra_args`, and the
model resolves `additional_information` > `extra_args` > `SamplingParams`
fields > checkpoint default. Overrides M5 cannot honour (`top_p`,
`repetition_penalty`, `top_k` outside the audio vocabulary, `temperature <= 0`)
are rejected with 400 rather than dropped.

## Measured performance

Same image, same GPU, same converted checkpoint, same prompt set (3 Chinese
prompts), 3 repetitions per mode, `--request-seed 42`, top-k 1 via
`extra_params` (a top-level `top_k` is not a request field and is dropped), through
`vllm-omni bench serve --omni`. Eager and CUDA graph are selected with
`M5_TTS_DISABLE_CUDA_GRAPH=1` and the default deploy config respectively.

| Metric | eager (n=3) | CUDA graph (n=3) | ratio |
| --- | ---: | ---: | ---: |
| `mean_audio_rtf` | 0.939 (0.904-0.984) | **0.331 (0.283-0.365)** | 2.84x |
| `audio_throughput` (x realtime) | 1.06 (1.00-1.12) | **3.12 (2.84-3.51)** | 2.94x |
| `mean_audio_ttfp_ms` | 573.0 (550.9-615.8) | **237.1 (183.9-266.5)** | 2.42x |

Neither path is deterministic at top-k 1: both samplers add Gumbel noise, and the
two run different RNG streams, so the same seed produced 52.90 s of audio on the
graph path and 16.74 s on the eager path. End-to-end latency is therefore not
compared; RTF and throughput are normalised per second of generated audio and are
the only comparable numbers here. Depth-code divergence also feeds back into the
backbone, so per-clip audio is not expected to match between the two paths.

Two caveats worth knowing before quoting these:

- Concurrency does **not** raise aggregate throughput on the generator topology:
  a request's AR loop runs serially in the stage worker against one shared
  depth-graph runner. ``m5_tts_batch`` exists for that case; see
  [Topology choice](#topology-choice).
- These are GPU numbers. Upstream reports ~0.65 RTF for four-core **CPU**
  streaming; the two are not comparable and this integration does not target the
  CPU path.

### Batching A/B

Four identical requests (same text, **no** `seed`, so the engine is free to coalesce
them) against `m5_tts_batch`, one warm-up request first so the depth graphs and the
codec graph are already captured:

| Arm | Audio generated | Wall clock | Throughput |
| --- | ---: | ---: | ---: |
| serial, one request at a time | 9.84 s | 1.32 s | 7.45x realtime |
| four in flight | 12.86 s | 1.37 s | **9.41x realtime** |

The two arms produced different amounts of audio because sampling without a seed
gives each request its own length, so the comparable number is audio-seconds per
wall-second: 26% more with four requests in flight for the same wall time. The
first batch of a run pays the depth-graph capture (about one second per batch size);
the warm-up above keeps that out of both arms.

A request that carries `seed` is isolated by the scheduler to keep its RNG
reproducible and is scheduled alone, so it never batches -- budget the serial rate
for seeded traffic.

## Topology choice

M5 ships two pipelines over the same checkpoint. Both are single stage; pick by
what you are optimising.

| `model_type` | Shape | Throughput | Use when |
| --- | --- | ---: | --- |
| `m5_tts` | per-request generator | 7.5x realtime | default; simplest, one user at a time |
| `m5_tts_batch` | batchable frame loop | **9.4x** at c=4 | several concurrent requests, no `seed` |

Numbers are aggregate audio-seconds per wall-second on one A800, same checkpoint,
same prompts, warm graphs.

### Why the single-stage shapes win here

The LM is 50M parameters. One frame costs about 10 ms end to end (backbone, 15
depth steps, codec slice) when the loop runs inside the model, but roughly 50 ms
when the engine schedules one step per frame, because scheduler, runner, sampler
and output handling dominate at this size. Batching has to be obtained inside the
loop, not by adding a stage.

`m5_tts` does the eight-frame chunk in one `forward`, keeps the depth decoder and
codec in CUDA graphs, and therefore lands at 7.5x. `m5_tts_batch` keeps that shape
and additionally runs one depth decode for every request that advances in the same
call, which is where the extra 26% at four concurrent requests comes from. A lone
request still delegates to the generator path, so it does not regress.

### Why not a two-stage split

A talker stage plus a codec stage, the way Qwen3-TTS is built, was measured and
rejected for this model: one engine step per frame costs about 40 ms of scheduling
per 80 ms of audio, the talker cannot use the depth CUDA graph, and the codec can
only start after generation finishes, so a single request lands at 1.6x realtime
against 7.5x here. The split pays off when the talker is large enough to need
paged-KV batching; at 50M it is dominated by scheduling overhead.

### Seeded requests do not batch

The AR scheduler isolates a seeded request so its RNG stays reproducible, which
means one request per step. Requests without `seed` are free to share a step.
Measured on the same four prompts: 7.45x sequential versus 9.41x batched. If you
need bit-reproducible output, budget for the sequential rate.

## Kernel fusion

At serving batch size the depth decoder is launch- and latency-bound, not
compute-bound: a profile of one 80 ms frame shows **3705 kernel launches** whose
average duration is ~3 us. `m5_tts_fused.py` collapses the per-layer elementwise
chains into single Triton kernels and merges the projections whose weights can be
concatenated at load time:

| Fusion | Before | After |
| --- | --- | --- |
| RMSNorm (`pow`, `mean`, `rsqrt`, two multiplies) | ~5 launches | 1 (`_rms_norm_kernel`) |
| Residual add + RMSNorm | 2+ launches | 1 (`_add_rms_norm_kernel`) |
| SwiGLU (`silu`, `mul`) | 2 launches | 1 (`_silu_mul_kernel`) |
| RoPE (`rotate_half` cat, two muls, add) | ~5 launches | 1 (`_rope_kernel`) |
| Q/K/V projections | 3 GEMVs | 1 (concatenated weight) |
| Gate/up projections | 2 GEMVs | 1 (concatenated weight) |
| Top-k threshold + Gumbel-max | `torch.topk` + `masked_fill` + `argmax` (3 kernels, ~32 us) | 1 (`_topk_gumbel_kernel`, ~10 us) |
| Decode attention | SDPA over `repeat_interleave`-expanded K/V (~8.3 us + 2 copies) | 1 (`_decode_attn_kernel`, ~3.0 us) |

Measured on one A800-80GB, one 80 ms frame of the depth decoder, CUDA graph
replay:

| Metric | torch path | fused path | change |
| --- | ---: | ---: | ---: |
| kernel launches per frame | 3705 | **1355** | -63% |
| GPU time per frame | 12.72 ms | **3.94 ms** | 3.23x |
| graph replay per frame | 13.93 ms | **4.35 ms** | 3.20x |
| end-to-end streaming RTF (seed 42, 3 runs) | 0.32-0.53 | **0.24-0.40** | 1.3x |

The end-to-end gain is smaller than the kernel-count gain because the codec
decode, the scheduler and the HTTP path do not shrink with it. A Triton
batch-1 matvec for the four projections was tried twice -- once with a fresh
output per call and once with a per-module preallocated buffer -- and lost both
times (3.68 -> 3.88 ms/frame on an idle A800), so cuBLAS GEMV stays.

The kernels accumulate in float32 where the torch path evaluates in bf16, so
they agree to within one bf16 ulp rather than bit for bit. The CPU parity suite
keeps the torch path, which is the bit-exact reference against transformers;
`test_fused_kernels_match_the_torch_path` covers the fused path on GPU.
`M5_TTS_FUSED_KERNELS=0` restores the torch path (it is also the fallback when
Triton or CUDA is unavailable).

Taken on an idle A800-80GB. The decode loop shrinks 3.2x, but end-to-end
streaming RTF only moves 0.301 -> 0.255 (1.18x): at that point a frame's 20.4 ms
is ~3.7 ms depth decoder, ~1.9 ms codec, the backbone call, and the rest is the
stage/HTTP orchestration around one 80 ms frame. Further kernel fusion has little
left to win here -- the next lever is the per-frame orchestration, not the math.

### Codec decoder CUDA graph

The codec is the same Qwen3-TTS 12 Hz tokenizer the other TTS models in this
engine serve through `CUDAGraphDecoderWrapper`, so this recipe reuses that
wrapper instead of calling `codec.decode()`. The wrapper is captured for every
window length the chunker can produce (1-40 frames = chunk + left context), so
replays are exact: `max abs err = 0.0` against eager decoding for every captured
size. Longer windows (the final flush) fall back to eager.

| Metric | eager codec | graphed codec |
| --- | ---: | ---: |
| 40-frame decode | 11.6 ms | **9.85 ms** (1.18x) |
| per-frame cost at chunk 8 | 1.45 ms | **1.23 ms** |
| end-to-end streaming RTF (idle A800, steady state) | 0.136 | **0.127** |

Capture costs ~3.3 s at startup (40 shapes). `M5_TTS_CODEC_GRAPH=0` disables it.
The gain is small because the codec is compute-bound over a 40-frame window, not
launch-bound; the larger codec win would need persistent decoder state across
chunks, which this tokenizer does not expose.

### Codec chunk size is a latency/throughput trade-off

The codec re-decodes a 32-frame left-context window with every chunk, so a small
chunk repeats work. Measured decode cost for 101 frames on one A800-80GB:

| `codec_chunk_frames` | decode cost per frame | time to first audio |
| ---: | ---: | ---: |
| 8 (default) | 1.89 ms | ~180 ms |
| 16 | 1.08 ms | ~320 ms |
| 24 | 0.80 ms | ~480 ms |
| 32 | 0.69 ms | ~640 ms |

The default stays at 8 because the first chunk must finish generating before any
audio is audible: that chunk size *is* the time-to-first-audio floor. Offline
callers can raise it per request through `additional_information`
(`codec_chunk_frames`), trading first-audio latency for throughput.

## CUDA graph acceleration

The depth decoder runs 15 x 5 layer-steps per 80 ms frame at sequence length 1,
where Python dispatch dominates. `M5DepthGraphRunner` captures the loop into one
graph per codebook position and replays them per frame
(`m5_tts_depth_graph.py`).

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
  `top_k` (~0.8 s for the full set) and the cache is bounded to two entries with
  LRU eviction. Temperature is a tensor and can vary freely.

## Bugs this integration had to fix (for future maintainers)

These all produced plausible-looking output before being caught, which is why
the tests assert on exact numbers rather than shapes:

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
5. **Raw reference audio was encoded instead of preprocessed.** Upstream
   `prepare_prompt` mixes to mono, resamples, peak-normalises, cuts at >=150 ms
   gaps and pads each segment by 50 ms. Skipping it fed the codec a reference
   from a different distribution than training.
6. **Sampling overrides were silently dropped.** The model read only
   `additional_information`, so request `temperature`, `top_k` and `seed` never
   reached the sampler; two `seed=42` requests returned different audio.
7. **Cancelled requests leaked their generator.** `global_request_id` arrives
   list-wrapped, so state was keyed `"['speech-abc']"` while cleanup popped
   `"speech-abc"`. State is now keyed by the scalar `req_id`.
8. **Adapter dropped its parameters.** `tts_params` is not what the model reads;
   the adapter must also set `prompt["additional_information"]`, otherwise the
   stage sees empty text and returns silence (silent failure, HTTP 200).
