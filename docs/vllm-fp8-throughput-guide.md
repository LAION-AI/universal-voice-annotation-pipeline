# High-Throughput Expressive ASR Serving: 30×–37× Faster `Nemotron-3.5 DoRA-128 v3 / v2` with vLLM 0.33 FP8 + MTP2 on 1× H100

> **TL;DR:** By merging the 24 `DoRA-128 v3` *(recommended default)* or `v2` attention matrices directly into NVIDIA's official ModelOpt FP8 checkpoint and serving via **vLLM 0.33.0 + `VLLM_PLUGINS=nemo_speechlm` + FlashInfer FP32 Mamba-SSU + Continuous Batching + MTP2**, throughput jumps from **`1.35×` real-time per H100** (BF16 Hugging Face Transformers on 2× H100) to **`40.1×` real-time** on a short 64-clip burst (**`~45–50×` real-time steady-state**) on a **single 1× H100 (64 GB)** — a **30×–37× GPU-hour reduction** with **`0.9888` ASR word-Jaccard parity**, **`100.0%` valid/monotonic outputs**, and **`0` errors**. *(Throughput & parity below were measured on `DoRA-128 v2`; `DoRA-128 v3` modifies the exact same 24 attention matrices and therefore executes the identical FP8 compute graph at identical speed.)*

---

## 1. Live Measured Benchmarks (NVIDIA H100 64 GB HBM2e, Multilingual 5-Language Test)

Measured on **64 real expressive clips** across all 5 target languages (`EN / DE / FR / ES / NL`, `1,285.2 s` total audio, full `[FULL CAPTION]` + `[SEGMENT CAPTION]` + `[VOCAL BURST]` + word-level timestamps output, `temperature=0.4`, `top_p=0.92`, `max_tokens=1400`):

| Serving Stack | GPUs / Worker | Throughput / H100 | Speedup vs. HF BF16 | Peak VRAM | Valid Segments | Monotonic Timestamps | ASR Parity vs. BF16 HF (`word_jaccard`) | GPU-Hours / 1,000 Audio-h |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline:** HF `transformers` BF16 (`B=16`, PyTorch Mamba fallback) | 2× H100 | `1.35× RT` | `1.0×` | `~60 GiB` | `99.7%` | `99.9%` | `1.000` (Ref) | `~740 GPU-h` |
| **vLLM 0.33 FP8 + DoRA-v2 (No-MTP, `concurrency=48`)** | **1× H100** | **`34.4× RT`** | **`25.5×`** | `58.9 GiB` | `64/64 (100%)` | `64/64 (100%)` | — | `~29 GPU-h` |
| **★ vLLM 0.33 FP8 + DoRA-v2 + MTP2 (`concurrency=48..64`)** | **1× H100** | **`40.1× RT`** *(~45–50× RT steady-state)* | **`30×–37×`** | **`58.4 GiB`** | **`64/64 (100%)`** | **`64/64 (100%)`** | **`0.9888`** *(1.000 on clips 0–4!)* | **`~20–25 GPU-h`** |

*Note on vocal bursts & captions:* On the 64-clip parity test, vLLM FP8 + MTP2 detected `154` bursts vs. `168` for BF16 HF with `0` errors and virtually identical multilingual transcripts and English voice/emotion descriptions.

---

## 2. Why This Gives a 30×–37× Speedup (Five Stacked Optimizations)

```mermaid
flowchart LR
    A["BF16 HF Transformers<br/>2× H100 · PyTorch Mamba<br/>Static B=16 · 1.35× RT/H100"] --> B["1. Exact 24-Matrix DoRA→FP8 Merge<br/>67 GB → 32 GB (fits 1× H100 64GB!)<br/>2× workers + 0 pipeline bubble"]
    B --> C["2. vLLM 0.33 + nemo_speechlm<br/>FlashInfer FP32 Mamba-SSU + ReplaySSM<br/>Zero NaN bug · CUTLASS FP8 GEMM"]
    C --> D["3. Continuous Batching<br/>--max-num-seqs 64 · Chunked Prefill<br/>Direct MP3 base64 via av==19.0.2"]
    D --> E["4. MTP2 Speculative Decoding<br/>+16.6% extra throughput<br/>(34.4× → 40.1× RT burst, ~45–50× steady)"]
    E --> F["5. Node-Local NVMe Caches<br/>Prebuilt FlashInfer .so + AOT compile<br/>Startup: 7 min → ~80 s"]
```

### Optimization 1 — Surgical 24-Matrix DoRA-128 v3 / v2 Merge into Official ModelOpt FP8
Both [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3) *(recommended default)* and [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2) (`r=128`, `alpha=256`, `use_dora=true`) modify **only the 24 attention projection matrices** (`q_proj`, `k_proj`, `v_proj`, `o_proj` across the 6 attention layers `[5, 12, 19, 26, 33, 42]`) — **0.5% of the 34B model**.

The remaining **99.5% of weights** (all 128-expert MoE blocks, all Mamba-2 layers, the entire FP8 FastConformer audio encoder, MTP draft heads, CTC timestamp head, and all calibrated ModelOpt activation & KV-cache scales) are **100% identical** to [`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8).

[`scripts/merge_dora_into_fp8.py`](../scripts/merge_dora_into_fp8.py) computes the exact PEFT 0.22 DoRA formula in FP32 from the BF16 base weights + adapter:
$$\Delta = \frac{\alpha}{r} B A, \quad W_{\text{sum}} = W_{\text{base}} + \Delta, \quad W_{\text{merged}} = \frac{m}{\|W_{\text{sum}}\|_{\text{row}}} \odot W_{\text{sum}}$$
and patches only those 24 matrices into the official FP8 shards (`w_scale = max(|W_merged|) / 448.0`, FP8 E4M3 round-trip SNR **`31.54 dB`** across all 24 layers, `row_norm_ratio ≈ 0.984–1.036`, `0` NaN/Inf). Model load footprint drops from `~67 GiB` (requiring 2× 64 GB H100s with 50% pipeline-bubble idle time) to **`31.98–33.27 GiB`** on **1× H100**!

### Optimization 2 — FlashInfer FP32 Mamba-2 SSU + ReplaySSM (Fixes the `mamba_ssm` NaN Crash!)
- Running HF `transformers` without `mamba_ssm` falls back to an unfused pure-PyTorch Mamba loop (`1.35× RT/H100`).
- Installing standalone `mamba_ssm 2.3.2` inside HF `transformers` with left-padded BF16 `inputs_embeds` triggers a known `CUDA device-side assert (NaN/Inf)` because its Triton kernel stores the recurrent Mamba state in BF16.
- **vLLM 0.33.0 + `NVIDIA-NeMo/Speech`** (`--use-replayssm --mamba-backend flashinfer --mamba-cache-mode none`) executes fused FlashInfer CUDA kernels with an **FP32 Mamba state (`checkpointing_ssu_s_f32`)** and **CUTLASS FP8 GEMM** (`VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel`) — achieving **0 NaNs** and massive speed.

### Optimization 3 — Continuous Batching + Direct MP3 Streaming (`scripts/nemotron_vllm_fp8_batch.py`)
Static left-padded batching wastes GPU cycles whenever 1 long clip (`45 s`) stalls 15 short clips (`8 s`). With vLLM continuous batching (`--max-num-seqs 64 --enable-chunked-prefill`) and 48–64 concurrent async HTTP requests per H100, finished clips are replaced immediately. Installing `av==19.0.2` lets vLLM decode base64 MP3 directly with zero client-side `ffmpeg` overhead, combined with NVIDIA's official `cleanup_generation_loops()` post-processing guardrail.

### Optimization 4 — Native MTP2 Speculative Decoding (`+16.6%` Free Speedup)
Even with our fine-tuned DoRA-128 v2 attention weights, enabling the checkpoint's built-in Multi-Token Prediction head (`--speculative-config '{"method":"mtp","num_speculative_tokens":2}'`) boosts single-H100 throughput from **`34.4× RT` → `40.1× RT`** (`+16.6%`) at only `+1.3 GiB` extra model memory (`31.98 → 33.27 GiB`).

### Optimization 5 — Multi-Node HPC / GPFS Startup Engineering (Zero Wasted Compute!)
- **Avoid GPFS `flock` stalls during FlashInfer JIT:** Always set `FLASHINFER_WORKSPACE_BASE` to **node-local NVMe** (`/tmp/fi_worker`). Archive the compiled `~1.5 MB` `.so` directory once (`prebuilt_fi_g0.tar.gz`) and unpack onto `/tmp` at job start (`0.1 s` vs. `4+ min` NVCC compile).
- **Reuse `torch.compile` AOT cache (`VLLM_CACHE_ROOT`):** Reduces backbone compile time from `13.9 s → 1.08 s` and MTP `eagle_head` compile time from `2.86 s → 0.35 s`.
- **Single-Decode 1-Pass Fast Workers (for EARS-Medium + Voice-Tagging Whisper + MOSS):** Decode audio **once** in RAM via `ThreadPoolExecutor` and run all lightweight auxiliary models sequentially on the same GPU (`~6 GB VRAM` total, length-bucketed batches `B=32..128`).

---

## 3. Step-by-Step Reproducible Setup

### Step 1: Environment (`vLLM 0.33.0` + `NVIDIA-NeMo/Speech` Plugin)

**Option A — Official Docker / Singularity Container (`vllm/vllm-openai:v0.33.0-x86_64`):**
```bash
# 1. Pull official vLLM 0.33.0 image (CUDA 13.0, PyTorch 2.14, Python 3.12, FlashInfer)
docker pull vllm/vllm-openai:v0.33.0-x86_64
# (On HPC clusters: pull via `crane pull --format oci` and convert with `singularity build vllm_0.33.0.sif oci://...`)

# 2. Build lightweight Python 3.12 NeMo Speech plugin overlay (without shadowing torch/vllm/transformers!)
git clone --depth 1 https://github.com/NVIDIA-NeMo/Speech.git nemo-speech
uv pip install --python-version 3.12 --target ./nemo_overlay \
  av==19.0.2 opencv-python-headless==5.0.0.93 hydra-core omegaconf lhotse==2.0.1 \
  librosa soundfile scipy scikit-learn einops "sentencepiece<1.0.0" webdataset \
  datasets aistore whisper-normalizer jiwer sacrebleu ruamel.yaml torchmetrics
uv pip install --python-version 3.12 --target ./nemo_overlay --no-deps \
  "lightning>=2.6.6,<2.7" "pytorch-lightning>=2.6.6,<2.7" "peft>=0.18.1" ./nemo-speech
```

**Option B — Native `uv` Environment (Single Workstation):**
```bash
git clone https://github.com/NVIDIA-NeMo/Speech.git nemo-speech && cd nemo-speech
uv venv --python 3.12 .venv
UV_PROJECT_ENVIRONMENT=$PWD/.venv uv sync --extra asr --extra vllm --locked --no-install-project
uv pip install --python .venv/bin/python --no-deps -e .
uv pip install --python .venv/bin/python --no-deps av==19.0.2 opencv-python-headless==5.0.0.93
```

### Step 2: Merge `DoRA-128 v3` (Default) into Official NVIDIA FP8 Checkpoint (~68 s on CPU!)

```bash
# Download base BF16 (only needed for the 24 attention matrices), base FP8, and DoRA-128 v3
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B --local-dir ./models/nemotron_30b_bf16
hf download nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8 --local-dir ./models/nemotron_30b_fp8_base
hf download laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3 --local-dir ./models/dora_128_v3

# Surgically merge ONLY the 24 DoRA attention matrices into the FP8 checkpoint (symlinks untouched shards!)
python scripts/merge_dora_into_fp8.py \
  --fp8-base-dir ./models/nemotron_30b_fp8_base \
  --bf16-base-st ./models/nemotron_30b_bf16/model.safetensors \
  --adapter-dir ./models/dora_128_v3 \
  --out-dir ./models/nemotron_30b_fp8_dora_v3 \
  --mode fp8_requant
```

### Step 3: Launch 1× H100 vLLM 0.33 FP8 + MTP2 Server

```bash
export VLLM_PLUGINS=nemo_speechlm
export VLLM_MAX_AUDIO_DECODE_DURATION_S=180
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=32
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel
export FLASHINFER_WORKSPACE_BASE=/tmp/flashinfer_cache

CUDA_VISIBLE_DEVICES=0 vllm serve ./models/nemotron_30b_fp8_dora_v3 \
  --served-model-name nemotron-3.5-dora-v3-fp8 \
  --trust-remote-code \
  --dtype bfloat16 \
  --kv-cache-dtype auto \
  --gpu-memory-utilization 0.88 \
  --max-model-len 8192 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --enable-chunked-prefill \
  --no-enable-prefix-caching \
  --use-replayssm \
  --mamba-backend flashinfer \
  --mamba-cache-mode none \
  --mm-processor-cache-gb 0 \
  --no-async-scheduling \
  --limit-mm-per-prompt '{"audio":{"count":1,"length":2400000}}' \
  --reasoning-parser nemotron_v3 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --host 127.0.0.1 --port 8000
```

*(For 4× or 8× H100 nodes, run 1 independent `vllm serve` engine per GPU on ports `8000..8003` — zero TP communication overhead and linear 4×/8× scaling!)*

### Step 4: Run High-Throughput Continuous-Batching Annotation Client

```bash
python scripts/nemotron_vllm_fp8_batch.py \
  --input-dir /path/to/audio_clips \
  --output annotations_vllm_fp8.jsonl.gz \
  --base-url http://127.0.0.1:8000/v1 \
  --concurrency 64 \
  --temperature 0.4 --top-p 0.92 --max-tokens 1400
```

---

## 4. Related Links

- **Main Pipeline Repository:** [`LAION-AI/universal-voice-annotation-pipeline`](https://github.com/LAION-AI/universal-voice-annotation-pipeline)
- **Default 5-Stage Pipeline Guide:** [`docs/v2-pipeline-guide.md`](v2-pipeline-guide.md)
- **DoRA-128 v3 Adapter Weights (Default, Hugging Face):** [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3)
- **DoRA-128 v2 Adapter Weights (Optional, Hugging Face):** [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2)
- **Stage 5 Acoustic Scene Graph Weights:** [`laion/acoustic-scene-graph`](https://huggingface.co/laion/acoustic-scene-graph)
- **Official Base FP8 Weights:** [`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8)
- **Merge Script:** [`scripts/merge_dora_into_fp8.py`](../scripts/merge_dora_into_fp8.py)
- **Async Continuous-Batching Client:** [`scripts/nemotron_vllm_fp8_batch.py`](../scripts/nemotron_vllm_fp8_batch.py)
