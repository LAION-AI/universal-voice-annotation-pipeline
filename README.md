# Universal Voice Annotation Pipeline

**Turn any 1-to-60+ minute audio recording** — podcasts, films, audio dramas, interviews, or meetings, even with **loud background music, sound effects, overlapping speech, whispers, crying, screaming, and 8–30 speakers** — into a single, richly annotated, time-aligned transcript containing:

- **Accurate spoken text** with **word-level timestamps** (`word<start–end>`) across 5 languages (`EN / DE / FR / ES / NL`)
- **Globally consistent speaker IDs** (`Speaker 1 .. Speaker K`, or real names via optional voice enrollment) — if someone whispers at minute 2 and screams at minute 45, the pipeline recognizes it is the **same person** without needing to know how many speakers exist in advance
- **English voice & emotion/delivery captions** (`[FULL CAPTION]` and per-sentence `[SEGMENT CAPTION]`)
- **Acoustically verified vocal bursts** (`[VOCAL BURST: start–end | description]` — laughs, sighs, gasps, sobs, chuckles — double-checked against a dedicated audio detector so hallucinated bursts are filtered out)

---

### Interactive Live Demos & Open Hugging Face Releases

Click any link below to **listen to full 30-minute noisy multi-speaker recordings** and inspect live synchronized predictions right in your browser:

| Resource | What You Can Explore | Link |
| --- | --- | --- |
| **⚡ 30×–37× Faster vLLM FP8 + MTP2 Guide** | Run `Nemotron-3.5 DoRA-128 v2` at **40–50× real-time on 1× H100 (64 GB)** (`0.9888` ASR parity, `0` errors) via 24-matrix DoRA→FP8 merge + vLLM 0.33 + FlashInfer Mamba + MTP2 | [**Open Throughput Guide**](docs/vllm-fp8-throughput-guide.md) |
| **🎬 30-Min Full-Pipeline Explorer Space** | Listen to 30-min 8-speaker & 30-speaker soundscapes with **live synchronized transcripts, emotions, EARS-verified bursts & global speaker timelines** | [**Open Explorer Space**](https://huggingface.co/spaces/laion/LongDiarBench-30m-Speaker-Ensemble-Explorer) |
| **🎙️ Expressive ASR & EARS-Gate Showcase** | Interactive comparison of `Nemotron-3.5 DoRA-128 v2` + `EARS-Medium Gate` across 5 languages & 32 emotions | [**Open ASR Showcase**](https://huggingface.co/spaces/laion/Nemotron-3.5-Transcribe-Expressive-Explorer) |
| **🧠 DoRA-128 v2 Adapter Weights** | Download `Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2` (Epoch 1 default + Epoch 2) | [**HF Model Repo**](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2) |
| **📦 LongDiarBench-30m Benchmark Dataset** | All `12 × 30 min` (`6.0 hours`) FLAC recordings, ground truth, 14-encoder benchmarks & E2E results | [**HF Dataset Repo**](https://huggingface.co/datasets/laion/LongDiarBench-30m-Expressive) |
| **🎧 Legacy v1 AMI Listening Gallery** | Original modular v1 baseline (`Base Nemotron + MOSS-Audio-8B`) on AMI meeting clips | [**Open Legacy Gallery**](https://laion-ai.github.io/universal-voice-annotation-pipeline/) |

---

## How the Default v2 Pipeline Works (Plain-English Overview)

Think of annotating a 60-minute audio drama as a job for **four specialists working in sequence** — all inside **one single Python environment** (no more dual-venv MOSS conflicts!):

```mermaid
flowchart LR
    A["🎵 Raw Audio<br/>(up to 60+ min<br/>music + SFX + overlaps)"] --> B["1. Expressive Transcriber<br/>Nemotron-3.5 + DoRA-128 v2 Ep1<br/>45s chunks · T=0.4 · top_p=0.95<br/>Words + Timestamps + Emotions + Bursts"]
    B --> C["2. Burst Verifier<br/>EARS-Medium Acoustic Gate<br/>50 Hz audio check + NMS<br/>Drops hallucinated micro-bursts"]
    A --> D["3. Boundary Scissors<br/>PyAnnote 3.1 Segmentation ONLY<br/>(~22s / 30m · discards PyA clustering)<br/>or zero-PyAnnote DoRA-PauseSplit"]
    D --> E["4. Global Voice Detective<br/>Round-4 4-Model C4 Ensemble<br/>W2V-BERT 2.0 + ReDimNet-B6 + M + SimAM-100<br/>LOO-vMF-BIC + Repulsion + Spherical EM + CL"]
    C --> F["5. Timeline Merger<br/>Maps words, emotions & verified bursts<br/>onto global Speaker 1..K (or Roster Names)"]
    E --> F
    F --> G["📄 Structured JSON +<br/>Readable 60-Min Script"]
```

Why split the work like this instead of using one single model?

1. **Stage 1 — Expressive Transcriber (`Nemotron-3.5 + DoRA-128 v2 Ep1`):** Reads the audio in `45 s` windows and writes out every spoken word with exact start/end times, emotion/delivery directions, and candidate vocal bursts. Even through ~11 dB background music and 40% overlapping speech, it hears **90.5%** of all spoken speech.
2. **Stage 2 — Acoustic Burst Verifier (`EARS-Medium Gate`):** Large audio-LLMs occasionally hallucinate or spam tiny laughs/sniffs during chaotic overlaps. `EARS-Medium` listens directly to the waveform at 50 Hz and keeps **only bursts backed by real acoustic evidence** — keeping DoRA's rich descriptions while removing burst spam.
3. **Stage 3 — The Scissors (`PyAnnote 3.1 Segmentation`, or pure `DoRA-PauseSplit`):** Because `DoRA-v2` was trained on 1–2-speaker clips, its raw `Speaker 1/2` headers merge multiple voices when 4–6 actors talk rapidly inside 45 seconds. Running `PyAnnote 3.1` **purely for speech boundaries** (~22 s per 30 min) — and throwing away PyAnnote's weak speaker clustering — gives crisp single-speaker cuts. *(No PyAnnote token? Use `--boundary-mode dora-split` to cut purely at DoRA's own pauses & segment captions!)*
4. **Stage 4 — The Voice Detective (`Round-4 4-Model C4 Ensemble`):** Extracts voice fingerprints from every non-overlapping speech span using **4 complementary neural speaker models across 3 architecture families** (`W2V-BERT 2.0 MFA`, `ReDimNet-B6`, multilingual `ReDimNet-M`, `SimAM-ResNet100`), then discovers the unknown number of speakers `K` automatically via **Leave-One-Out `vMF-BIC` + Inter-Centroid Repulsion + Overlap Cannot-Link**.

> **Want every single formula, temperature, threshold, and pinned model revision?**  
> Read the complete step-by-step reproducibility guide: [**`docs/v2-pipeline-guide.md`**](docs/v2-pipeline-guide.md)

---

## Why This Pipeline Wins — Evaluations Explained for Everyone

We tested **every design decision** with strict blind evaluations and zero test-set peeking. Full tables for all 14 speaker encoders, 30+ clustering methods, and all blind audio-judge rounds live in [**`docs/benchmarks-and-evaluations.md`**](docs/benchmarks-and-evaluations.md).

### 1. Expressive Transcription, Emotions & Vocal Bursts (Blind Audio-Judge)

How do you fairly grade emotion captions and vocal bursts when no simple string metric captures *"did the actor really whisper nervously here?"*? We ran **5 parallel multimodal Audio-Judge agents** that listened natively to **20 blind, diverse 45–50 s recordings** (5 languages: EN/DE/FR/ES/NL, 32 extreme acting emotions, 19/20 overlapping dialogues) with randomized A/B order (`0–5` scale):

| Model / Recipe | ASR Accuracy | Word Timestamps | Segment Captions | Burst Detection | Stability (No Loops) | Heavy Collapses (`<2.0`) | Overall Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA-128 v1 (Legacy Fine-Tune) | 2.97 | 2.71 | 2.67 | 2.54 | 3.19 | 5 / 20 | 2.61 |
| DoRA-128 v1 (`T=0.4`) | 3.48 | 3.15 | 2.80 | 3.03 | 3.70 | 3 / 20 | 2.73 |
| **★ DoRA-128 v2 Epoch 1 (`T=0.4`)** | **4.38** | **4.15** | **3.90** | **3.78** | **4.20** | **0 / 20** | **4.00** *(18–1–1 vs v1!)* |
| **★ DoRA-128 v2 Ep1 + EARS-Medium Gate** *(Default)* | **4.08** *(3-way)* | **3.98** | **3.73** | **4.30** *(+0.52!)* | **4.60** | **0 / 20** | **#1 Overall** *(beats Ep2 `T=0.2` & `T=0.65`)* |

- **In plain English:** Upgrading to `DoRA-128 v2 Ep1` eliminated transcription collapses (`3/20 → 0/20`) and jumped ASR accuracy by **+0.90 points** (`3.48 → 4.38 / 5.0`). Adding the `EARS-Medium Gate` then pushed vocal-burst quality to **4.30 / 5.0** and stability to **4.60 / 5.0**. On 3 hours of noisy 30-minute audio dramas (`241` chunks), `DoRA-v2 Ep1` achieved **90.5% speech recall** (vs. PyAnnote 3.1's `63.1%`) with only `2.5%` chunks hitting the token cap.

### 2. Long-Audio Unknown-`K` Speaker Identification (`LongDiarBench-30m`, 6.0 Hours)

We built [**LongDiarBench-30m-Expressive**](https://huggingface.co/datasets/laion/LongDiarBench-30m-Expressive): **12 realistic 30-minute audio dramas** (6 Dev for tuning, 6 strictly unseen Held-Out Test with disjoint unseen 8-speaker voices, disjoint instrumental music, disjoint AudioSet SFX, ~11 dB SNR, 40 extreme emotions, and 28–43% overlapping turns — half with **8 speakers**, half with **30 speakers**).

To stay 100% scientifically honest, we separate **two benchmark tracks**:
- **Track 2 — True End-to-End (ZERO Oracle Boundaries):** Raw 30-minute audio in → predicted segments & speakers out. *This is what happens in real life.*
- **Track 1 — Oracle Turn Boundaries:** Gives every clustering algorithm the exact same ground-truth speech cuts so we can see how strong the **Voice Detective** alone is.

| Pipeline (One Frozen Config · Zero Knowledge of Speaker Count `K`) | 8-Spk Test Acc | 30-Spk Test Acc | **Test AVG Acc** | Non-Ov DER ↓ | Speaker Count Error `K_err` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Track 2 (True End-to-End · ZERO Oracle Boundaries)** | | | | | |
| PyAnnote `speaker-diarization-3.1` (Out-of-the-Box) | 50.9% | 47.7% | **49.3%** | 70.1% | 22.5 *(predicts ~27 / ~56!)* |
| Nemotron `DoRA-v2 Ep1` (Raw Headers) + `R4 C4` *(90.5% speech recall)* | 41.8% | 38.2% | **40.0%** | 67.4% | 6.8 |
| **★ Pure `DoRA-v2 Ep1` (`Pause/SegCaption Split`) + `R4 C4`** *(Zero PyAnnote!)* | **73.0%** | **70.4%** | **71.7%** | **58.3%** | 6.8 |
| **★ DEFAULT: `PyAnnote 3.1 Segmentation` + `R4 C4` Stitcher** | **82.0%** *(up to 93.8%!)* | **72.7%** | **77.3%** | **47.9%** *(−22.2 pp!)* | **5.7** *(−75%!)* |
| **Track 1 (Oracle Turn Boundaries · Pure Clustering Reference)** | | | | | |
| LAION Online Greedy Baseline (`t=0.275`) | 69.1% | 38.6% | **53.8%** | — | 7.8 |
| HDBSCAN-`leaf` (`Center + Cannot-Link`) | 82.2% | 64.7% | **73.5%** | — | 8.2 |
| **★ Round-4 `C4` Ensemble + LOO-`vMF-BIC` + Repulsion** *(same frozen stitcher!)* | **95.6%** | **81.2%** | **88.4%** | — | **0.7** *(±1 on ALL 6 tracks!)* |

### 3. Three Surprising "What *Not* To Do" Discoveries

1. **Do NOT run Demucs vocal separation before speaker embeddings:** Separating vocals from ~11 dB music with `htdemucs` **hurt** speaker ROC-AUC by up to **−5.13%** (`0.9038 → 0.8525`) because Demucs erases quiet whispers, sobs, and delicate vocal-tract formants.
2. **Do NOT use `repetition_penalty > 1.0` with Nemotron DoRA-v2:** Even `repetition_penalty=1.03` breaks structured `[VOCAL BURST:]` tags (`176 → 65` bursts). Use `no_repeat_ngram_size=28` with `temperature=0.4, top_p=0.95` instead.
3. **Do NOT trust raw `Speaker 1/2` headers from DoRA-v2 on 8–30 speaker audio:** Because DoRA-v2 was fine-tuned on 1–2-speaker clips, always refine boundaries with PyAnnote 3.1 segmentation (`--boundary-mode pyannote`, default) or DoRA pause-splitting (`--boundary-mode dora-split`) before running `C4` clustering!

---

## Quick Start

### Option A: Default v2 Pipeline (Recommended — Single Python Environment)

Works on any Linux CUDA GPU (`≥ 2× 40–80 GB` or `1× 80 GB` BF16 GPU for Nemotron-3.5 30B-A4B; `EARS + PyAnnote + C4` run easily on a single 24 GB RTX 3090).

```bash
git clone https://github.com/LAION-AI/universal-voice-annotation-pipeline.git
cd universal-voice-annotation-pipeline

# 1. One clean Python environment (no dual-venv needed!)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-v2.txt -e .

# 2. Download pinned speaker & EARS weights (Nemotron + DoRA-v2 + ReDimNet auto-download from HF/torch.hub)
python scripts/fetch_models.py weights

# 3. Export your Hugging Face token (needed once for gated pyannote/speaker-diarization-3.1)
export HF_TOKEN="hf_..."

# 4. Run the Default Best-Practice Pipeline on a 60-minute recording!
voice-annotate \
  --audio my_podcast_60min.flac \
  --out runs/my_podcast \
  --models-dir weights
```

**Useful options:**
- **Zero PyAnnote mode (no gated HF token needed):** add `--boundary-mode dora-split`
- **Ultra-lightweight 26 MB speaker embedder (no `weights/` needed):** add `--embedder r34`
- **Optional real speaker names via enrollment clips:** add `--roster roster.json` where `roster.json` is `{"Alice": "refs/alice.wav", "Bob": "refs/bob.wav"}`
- **Re-stitch precomputed DoRA chunks in seconds:** add `--chunks-dir runs/my_podcast/dora_chunks`

Output files in `runs/my_podcast/`:
- `my_podcast_60min_annotated.json` — full structured timeline (`turns`, `words`, `events`, `speakers`, `refined_diarization`, `ears_gate_summary`, `inline`)
- `my_podcast_60min_transcript.txt` — clean human-readable 60-minute annotated script

---

### ⚡ High-Throughput Batch Mode: 30×–37× Faster on 1× H100 (vLLM 0.33 FP8 + Continuous Batching + MTP2)

Annotating **hundreds or hundreds of thousands of hours**? Standard Hugging Face BF16 Transformers runs `Nemotron-3.5 DoRA-128 v2` at only **`1.35×` real-time per H100** (requiring 2× 64 GB H100s per worker).

By surgically merging ONLY the **24 DoRA attention matrices** (`0.5%` of weights, `31.54 dB` FP8 SNR) into NVIDIA's official [`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8) checkpoint and serving on **1× H100 (64 GB)** with **vLLM 0.33.0 + `VLLM_PLUGINS=nemo_speechlm` + FlashInfer FP32 Mamba-SSU + ReplaySSM + MTP2 + Continuous Batching (`concurrency=64`)**, throughput jumps **30×–37× per GPU** with near-identical quality:

| Serving Setup | GPUs / Engine | Throughput / H100 | Speedup | Peak VRAM | Valid / Monotonic | ASR Parity vs. BF16 HF | GPU-h / 1,000 Audio-h |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HF `transformers` BF16 (PyTorch Mamba fallback) | 2× H100 | `1.35× RT` | `1.0×` | `~60 GiB` | `99.7%` | `1.000` (Ref) | `~740 GPU-h` |
| vLLM 0.33 FP8 + DoRA-v2 (`No-MTP`) | **1× H100** | **`34.4× RT`** | **`25.5×`** | `58.9 GiB` | `100.0%` | — | `~29 GPU-h` |
| **★ vLLM 0.33 FP8 + DoRA-v2 + MTP2** | **1× H100** | **`40.1× RT`** *(~45–50× steady)* | **`30×–37×`** | **`58.4 GiB`** | **`100.0%`** | **`0.9888`** *(0 errors)* | **`~20–25 GPU-h`** |

👉 **Full step-by-step guide, container setup, NVMe FlashInfer/AOT caching & Slurm commands:** [**`docs/vllm-fp8-throughput-guide.md`**](docs/vllm-fp8-throughput-guide.md)  
👉 **Ready-to-run scripts:** [`scripts/merge_dora_into_fp8.py`](scripts/merge_dora_into_fp8.py) · [`scripts/nemotron_vllm_fp8_batch.py`](scripts/nemotron_vllm_fp8_batch.py)

---

### Option B: Legacy v1 Modular Pipeline (`Base Nemotron + 4-WeSpeaker Verifier + EARS + MOSS-Audio-8B`)

The original v1 modular pipeline (which uses unmodified NVIDIA Nemotron-3.5 + 3 task-specific `MOSS-Audio-8B-Instruct` LoRA adapters + the 4-WeSpeaker cosine/AS-Norm enrollment verifier on AMI meetings) remains **100% preserved** via the `legacy` subcommand (and automatically if called with the original 3 positional arguments):

```bash
python3 -m venv .venv-asr
python3 -m venv .venv-moss
.venv-asr/bin/python -m pip install -r requirements-asr.txt -e .
.venv-moss/bin/python -m pip install -r requirements-captions.txt -e .
.venv-asr/bin/python scripts/fetch_models.py weights

# Run Legacy v1 Pipeline (explicit `legacy` subcommand, or omit `legacy` for backwards compatibility)
.venv-asr/bin/python -m voice_annotation legacy examples/manifest.jsonl weights/models.json runs/ami \
    --asr-python "$PWD/.venv-asr/bin/python" --moss-python "$PWD/.venv-moss/bin/python" \
    --gpus 0 --batch 4 --batch-seconds 100
```

---

## Documentation Map

| Document | Audience & Contents |
| --- | --- |
| [**`docs/vllm-fp8-throughput-guide.md`**](docs/vllm-fp8-throughput-guide.md) | **⚡ 30×–37× Faster High-Throughput Serving (`vLLM 0.33 FP8 + MTP2`):** surgical 24-matrix DoRA→FP8 merge, FlashInfer FP32 Mamba-SSU + ReplaySSM, continuous batching (`40–50× RT` on 1× H100), NVMe cache engineering & full parity benchmarks |
| [**`docs/v2-pipeline-guide.md`**](docs/v2-pipeline-guide.md) | **Complete Reproducibility Manual (Default v2):** exact models, decoding parameters (`T`, `top_p`, `no_repeat_ngram_size`), EARS-Medium gating thresholds, PyAnnote 3.1 segmentation & consolidation rules, Round-4 `C4` weights & `LOO-vMF-BIC` equations, hardware specs & detailed Mermaid diagrams |
| [**`docs/benchmarks-and-evaluations.md`**](docs/benchmarks-and-evaluations.md) | **Full Transparent Benchmarks:** all 14 neural speaker encoders, all 30+ clustering pipelines, blind audio-judge tables (`LoRA vs DoRA v1 vs DoRA v2 Ep1/Ep2 + EARS`), Track 1 vs. Track 2 tables, and negative ablations |
| [**`docs/speaker-verification.md`**](docs/speaker-verification.md) | Legacy v1 320-conversation enrollment verification study, AS-Norm/QMF calibration & AMI meeting check |
| [**`docs/components.md`**](docs/components.md) · [**`docs/operation.md`**](docs/operation.md) · [**`docs/benchmark.md`**](docs/benchmark.md) | Legacy v1 model revisions, multi-GPU worker batching/resumability & GH200 throughput measurements |

*(Legacy AMI meeting examples & listening copies remain in [`examples/`](examples/) and the [Legacy AMI Listening Gallery](https://laion-ai.github.io/universal-voice-annotation-pipeline/).)*
