# Universal Voice & Acoustic Scene Annotation Pipeline

**Turn any 1-to-60+ minute audio recording** — podcasts, films, audio dramas, interviews, or meetings, even with **loud background music, sound effects, overlapping speech, whispers, crying, screaming, and 8–30 speakers** — into a **single coherent multi-track timeline and acoustic scene graph** containing:

- **Verbatim multilingual speech** with **word-level timestamps** (`word<start–end>`) via **`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3`** *(default recommended adapter)*
- **Globally consistent speaker IDs** (`Speaker 1 .. Speaker K`, or real names via optional voice enrollment) — if someone whispers at minute 2 and screams at minute 45, the pipeline recognizes it is the **same person** without needing to know how many speakers exist in advance
- **Speaker-level general/paragraph voice profiles** (`[FULL CAPTION]`) and **per-sentence directed emotion/delivery captions** (`[SEGMENT CAPTION]`)
- **Acoustically verified vocal bursts** (`[VOCAL BURST: start–end | description]` — laughs, sighs, gasps, sobs, chuckles — double-checked against `EARS-Medium` so hallucinated micro-bursts are filtered out)
- **Full soundscape, SFX & music annotation with distance/proximity regimes, radial motion & directed relationships** via **`laion/acoustic-scene-graph`** — automatically reconciled by temporal overlap onto the authoritative `DoRA-128 v3 + C4` speaker tracks!

---

### Interactive Live Demos & Open Hugging Face Releases

Click any link below to **listen to full 30-minute noisy multi-speaker recordings** or download the open weights:

| Resource | What You Can Explore | Link |
| --- | --- | --- |
| **★ DoRA-128 v3 Adapter Weights (Default)** | GRPO-RLVR upgrade of v2 (`70.5%` raw / `63.6%` gated OOD-48 win rate, `7–1` on unseen non-European languages, `0.933` raw Burst F1, `0/6` clean hard-neg FPs) | [**HF Model Repo (v3)**](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3) |
| **★ LAION Acoustic Scene Graph (Stage 5)** | 9.05B mono soundscape model with native 32 kHz `SpatialCueBranch`: SFX, music, `close`/`room`/`distant`/`non_diegetic` regimes, radial motion & `-3..+3` loudness/causal relations | [**HF Model Repo (ASG)**](https://huggingface.co/laion/acoustic-scene-graph) |
| **⚡ 30×–37× Faster vLLM FP8 + MTP2 Guide** | Run `Nemotron-3.5 DoRA-128 v3/v2` at **40–50× real-time on 1× H100 (64 GB)** (`0.9888` ASR parity, `0` errors) via 24-matrix DoRA→FP8 merge + vLLM 0.33 + FlashInfer Mamba + MTP2 | [**Open Throughput Guide**](docs/vllm-fp8-throughput-guide.md) |
| **🎬 30-Min Full-Pipeline Explorer Space** | Listen to 30-min 8-speaker & 30-speaker soundscapes with **live synchronized transcripts, emotions, EARS-verified bursts & global speaker timelines** | [**Open Explorer Space**](https://huggingface.co/spaces/laion/LongDiarBench-30m-Speaker-Ensemble-Explorer) |
| **🎙️ Expressive ASR & EARS-Gate Showcase** | Interactive comparison of `Nemotron-3.5 DoRA-128` + `EARS-Medium Gate` across 5 languages & 32 emotions | [**Open ASR Showcase**](https://huggingface.co/spaces/laion/Nemotron-3.5-Transcribe-Expressive-Explorer) |
| **🧠 DoRA-128 v2 Adapter Weights (Optional)** | Parent SFT checkpoint (still selectable via `--adapter`; slightly higher recall on clean EN VoxConverse debates when EARS-gated) | [**HF Model Repo (v2)**](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2) |
| **📦 LongDiarBench-30m Benchmark Dataset** | All `12 × 30 min` (`6.0 hours`) FLAC recordings, ground truth, 14-encoder benchmarks & E2E results | [**HF Dataset Repo**](https://huggingface.co/datasets/laion/LongDiarBench-30m-Expressive) |
| **🎧 Legacy v1 AMI Listening Gallery** | Original modular v1 baseline (`Base Nemotron + MOSS-Audio-8B`) on AMI meeting clips | [**Open Legacy Gallery**](https://laion-ai.github.io/universal-voice-annotation-pipeline/) |

---

## How the Default 5-Stage Pipeline Works (Plain-English Overview)

Think of annotating a 60-minute audio drama as a job for **five specialists working together** — all inside **one single Python environment** (no dual-venv MOSS conflicts!):

```mermaid
flowchart LR
    A["🎵 Native Audio<br/>(up to 60+ min · 32–48 kHz<br/>music + SFX + 8–30 speakers)"] --> B["1. Expressive Transcriber<br/>Nemotron-3.5 + DoRA-128 v3 (default)<br/>45s chunks · T=0.4 · top_p=0.92<br/>Words + Full/Segment Captions + Bursts"]
    B --> C["2. Burst Verifier<br/>EARS-Medium Acoustic Gate<br/>50 Hz audio check + NMS<br/>Drops hallucinated micro-bursts"]
    A --> D["3. Boundary Scissors<br/>PyAnnote 3.1 Segmentation ONLY<br/>(~22s / 30m · discards PyA clustering)<br/>or zero-PyAnnote DoRA-PauseSplit"]
    D --> E["4. Global Voice Detective<br/>Round-4 4-Model C4 Ensemble<br/>W2V-BERT 2.0 + ReDimNet-B6 + M + SimAM-100<br/>LOO-vMF-BIC + Repulsion + Spherical EM + CL"]
    A --> S["5. Acoustic Scene Graph<br/>laion/acoustic-scene-graph (32 kHz)<br/>SFX + Music + Distance Regimes<br/>Radial Motion + Causal/Loudness Graph"]
    C --> F["Unified Multi-Track Timeline<br/>& Overlap Graph Reconciler<br/>Replaces coarse ASG speech with DoRA-v3 + C4<br/>Rewires all relations onto SPK_T*/VB_*/SFX_*/MUS_*"]
    E --> F
    E -.->|speech_turns context| S
    S --> F
    F --> G["📄 Unified Multi-Track JSON +<br/>Director's Script"]
```

Why split the work like this instead of relying on one monolithic model?

1. **Stage 1 — Expressive Transcriber ([`Nemotron-3.5 + DoRA-128 v3`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3)):** Reads the audio in `45 s` windows (`T=0.4, top_p=0.92, no_repeat_ngram_size=28`) and emits verbatim words with word-level timestamps, speaker-level `[FULL CAPTION]` profiles, sentence-level directed `[SEGMENT CAPTION]` acting cues, and candidate `[VOCAL BURST]` tags. As a GRPO-RLVR upgrade over v2, **v3** dramatically reduces clean-speech/music false bursts (`0/6` hard-neg FPs on Global-24-Lang, `1.000` raw precision) and generalizes far better to unseen non-European languages (`7–1` gated win rate). *(Need v2 for clean English broadcast debates? Simply pass `--adapter laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2`.)*
2. **Stage 2 — Acoustic Burst Verifier (`EARS-Medium Gate`):** Listens directly to the waveform at 50 Hz and keeps **only vocal bursts backed by real acoustic evidence** — retaining DoRA-v3's rich descriptions while removing residual `< 80 ms` micro-bursts and NMS duplicates.
3. **Stage 3 — The Scissors (`PyAnnote 3.1 Segmentation`, or pure `DoRA-PauseSplit`):** Produces crisp single-speaker cuts & non-overlapping `sole_spans` (~22 s per 30 min) without using PyAnnote's weak speaker clustering. *(No gated HF token? Use `--boundary-mode dora-split`.)*
4. **Stage 4 — The Voice Detective (`Round-4 4-Model C4 Ensemble`):** Extracts voice fingerprints from every uncontested speech span across **4 complementary speaker encoders (`W2V-BERT 2.0 MFA`, `ReDimNet-B6`, multilingual `ReDimNet-M`, `SimAM-ResNet100`)** and discovers global `Speaker 1 .. K` (or enrollment roster names) across 30–60+ minutes via **Leave-One-Out `vMF-BIC` + Inter-Centroid Repulsion + Overlap Cannot-Link**.
5. **Stage 5 — Soundscapes, Distance & Relationships ([`laion/acoustic-scene-graph`](https://huggingface.co/laion/acoustic-scene-graph)) + Overlap Reconciliation:** Runs LAION's 9.05B mono Acoustic Scene Graph model on the **native high-sample-rate audio** (preserving `8–16 kHz` ISO 9613-1 air-absorption & `20–80 Hz` proximity cues for its 32 kHz `SpatialCueBranch`), conditioned on Stage 1–4's globally diarized `speech_turns`. It outputs timestamped `sfx` and `music` tracks, 4 physical/mix **acoustic regimes** (`close`, `room`, `distant`, `non_diegetic`), **radial motion** (`stationary`, `approaching`, `receding`, `passing_by`, `n/a`), and directed **semantic, causal & relative-loudness (`-3..+3`) relationships**. Finally, `reconcile_scene_graph_with_speech()` fuses everything into **one coherent multi-track JSON + director script**:
   - **Speech replacement by temporal overlap:** Coarse ASG speech events (`S1..S8`) are matched onto authoritative `DoRA-128 v3 + C4` speech turns (`SPK_T*`) and EARS-verified bursts (`VB_*`), transferring `acoustic_regime` & `motion` onto each speaker turn while keeping DoRA-v3's verbatim words, speaker IDs, directed captions, general captions, and verified vocal bursts as ground truth.
   - **Vocal-burst deduplication:** Short ASG `sfx` vocalizations (e.g. a gasp or laugh) overlapping an EARS-verified `VB_*` are folded onto `VB_*` instead of appearing twice.
   - **Background speech preservation:** Unmatched muffled street crowds or background chatter stay intact on the `background_speech` track (`BG_SPK_*`).
   - **Reconciled relationships:** Every directed edge (`E_a -> E_b`) is rewired onto canonical track node IDs (`SPK_T*`, `VB_*`, `SFX_*`, `MUS_*`, `BG_SPK_*`) and inline generic tags (`S1`, `voice(S2)`) inside `relationship_caption` are atomically rewritten to the global speaker names (e.g. `Detective Lena`, `Speaker 4`).

> **See complete multi-track outputs right now:**  
> - **Live GPU output on real [`examples/meeting-4.flac`](examples/meeting-4.flac) (`EARS + C4 + --roster + laion/acoustic-scene-graph`):** [`examples/meeting-4_live_multitrack.txt`](examples/meeting-4_live_multitrack.txt) · [`examples/meeting-4_live_multitrack.json`](examples/meeting-4_live_multitrack.json)  
> - **8-speaker overlapping audio-drama schema walkthrough (runnable on CPU in < 1 s via `python scripts/demo_reconcile_scene_graph.py`):** [`examples/unified_multitrack_example.txt`](examples/unified_multitrack_example.txt) · [`examples/unified_multitrack_example.json`](examples/unified_multitrack_example.json)
>
> **Want every formula, temperature, threshold, and live validation finding?**  
> Read [**`docs/v2-pipeline-guide.md`**](docs/v2-pipeline-guide.md) and [**`docs/e2e-validation-and-insights.md`**](docs/e2e-validation-and-insights.md) *(8 real-world audio scenarios, 11 bugs found & fixed, honest listening audit)*.

---

## Why This Pipeline Wins — Evaluations Explained for Everyone

We tested **every design decision** with strict blind evaluations and zero test-set peeking. Full tables for `DoRA-128 v3 vs v2`, `laion/acoustic-scene-graph`, all 14 speaker encoders, and 30+ clustering methods live in [**`docs/benchmarks-and-evaluations.md`**](docs/benchmarks-and-evaluations.md).

### 1. Expressive Transcription, Emotions & Vocal Bursts (`DoRA-128 v3` vs. `v2` + EARS Gate)

1. **Out-of-Domain 48-Clip Blind Native-Audio Evaluation (`DoRA-128 v3` vs. `v2`, 6 real-world domains, 20 unseen corpora):**
   - **Raw weights (no EARS):** **DoRA-128 v3 wins `31W – 13L – 4T` (`70.5%` excl. ties)**, overall `2.74 → 3.30` (`+0.56`), NVV precision `2.76 → 3.63`.
   - **With EARS-Medium + TAC gating on both sides:** **DoRA-128 v3 still wins `28W – 16L – 4T` (`63.6%`)**, led by **unseen non-European & regional languages (`7–1`, `+0.75`)**, **non-speech/music hard negatives (`4–2`, `+0.69`)**, and **expressive acting (`5–3`, `+0.37`)**. *(On clean English `VoxConverse` broadcast debates with EARS gating active, v2 slightly edges v3 `3.81` vs `3.56` and remains selectable via `--adapter`.)*
   - **Global-24-Lang exact-ms benchmark:** Raw Burst F1 jumps **`0.824 → 0.933`** (`1.000` precision, **`0 / 6`** clean hard-negative false positives vs. `4 / 6` for raw v2).
   - **Official NVVSpeech Challenge Track-1 (`1,946` EN+ZH clips):** Overall Track-1 score improves **`17.90 → 21.25` (`+3.35`)**.
2. **Adapter Foundation Progression (20-Clip 5-Language Blind Audio-Judge, `EN/DE/FR/ES/NL`, 32 emotions, 19/20 overlapping dialogues):**

| Model / Recipe | ASR Accuracy | Word Timestamps | Segment Captions | Burst Detection | Stability (No Loops) | Heavy Collapses (`<2.0`) | Overall Quality |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LoRA-128 v1 (Legacy Fine-Tune) | 2.97 | 2.71 | 2.67 | 2.54 | 3.19 | 5 / 20 | 2.61 |
| DoRA-128 v1 (`T=0.4`) | 3.48 | 3.15 | 2.80 | 3.03 | 3.70 | 3 / 20 | 2.73 |
| DoRA-128 v2 Epoch 1 (`T=0.4`) | 4.38 | 4.15 | 3.90 | 3.78 | 4.20 | 0 / 20 | 4.00 *(18–1–1 vs v1)* |
| **★ DoRA-128 v2 Ep1 + EARS-Medium Gate** | **4.08** *(3-way)* | **3.98** | **3.73** | **4.30** *(+0.52!)* | **4.60** | **0 / 20** | **#1 among v2 sweeps** |
| **★ DoRA-128 v3 (GRPO-RLVR from v2) + EARS** *(Default)* | **OOD +0.30 vs v2** | **OOD +0.22** | **OOD +0.28** | **Global-24 F1 0.933 · 0/6 FPs** | **6× fewer raw OOD FPs** | **0** | **#1 Default (`63.6%` gated / `70.5%` raw vs v2)** |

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

### 3. Four Crucial "What *Not* To Do" Discoveries

1. **Do NOT run Demucs vocal separation before speaker embeddings:** Separating vocals from ~11 dB music with `htdemucs` **hurt** speaker ROC-AUC by up to **−5.13%** (`0.9038 → 0.8525`) because Demucs erases quiet whispers, sobs, and delicate vocal-tract formants.
2. **Do NOT use `repetition_penalty > 1.0` with Nemotron DoRA-v3/v2:** Even `repetition_penalty=1.03` breaks structured `[VOCAL BURST:]` tags (`176 → 65` bursts) and timestamp brackets. Use `no_repeat_ngram_size=28` with `temperature=0.4, top_p=0.92` (`scale=1.0`) instead.
3. **Do NOT trust raw `Speaker 1/2` headers from DoRA-v3/v2 on 8–30 speaker audio:** Always refine boundaries with PyAnnote 3.1 segmentation (`--boundary-mode pyannote`, default) or DoRA pause-splitting (`--boundary-mode dora-split`) before running `C4` clustering!
4. **Do NOT downsample audio to 16 kHz before Stage 5 (`laion/acoustic-scene-graph`):** The `8–16 kHz` band carries `-14.6 dB` of ISO 9613-1 air-absorption distance cues used by the 32 kHz `SpatialCueBranch` (`pipeline_v2.py` automatically passes the native audio file path to Stage 5).

---

## Quick Start

### Option A: Default 5-Stage Pipeline (Recommended — Single Python Environment)

Works on any Linux CUDA GPU (`≥ 2× 40–80 GB` or `1× 80 GB` BF16 GPU for Nemotron-3.5 30B-A4B; `EARS + PyAnnote + C4 + Acoustic Scene Graph (18 GB BF16)` each run comfortably on a single 24 GB RTX 3090 sequentially as VRAM is freed between stages).

```bash
git clone https://github.com/LAION-AI/universal-voice-annotation-pipeline.git
cd universal-voice-annotation-pipeline

# 1. One clean Python environment (no dual-venv needed!)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-v2.txt -e .

# 2. Download pinned speaker & EARS weights (Nemotron + DoRA-v3 + Acoustic Scene Graph + ReDimNet auto-download from HF/torch.hub)
python scripts/fetch_models.py weights

# 3. Export your Hugging Face token (needed once for gated pyannote/speaker-diarization-3.1)
export HF_TOKEN="hf_..."

# 4. Run the Full 5-Stage Pipeline (DoRA-128 v3 + EARS + C4 + LAION Acoustic Scene Graph)!
voice-annotate \
  --audio my_audio_drama_60min.flac \
  --out runs/my_audio_drama \
  --models-dir weights
```

**Useful options:**
- **Hierarchical scene summary + soundscape graph:** add `--scene-graph-mode hierarchical`
- **Speech-only mode (skip Stage 5 Acoustic Scene Graph):** add `--no-scene-graph`
- **Remote Acoustic Scene Graph server (SGLang/vLLM, zero local 9B VRAM):** add `--scene-graph-endpoint http://127.0.0.1:8001`
- **Reconcile a precomputed Acoustic Scene Graph JSON onto Stages 1–4:** add `--scene-graph-json raw_asg.json`
- **Use DoRA-128 v2 instead of default v3 (e.g. clean EN broadcast debates):** add `--adapter laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2`
- **Zero PyAnnote mode (no gated HF token needed):** add `--boundary-mode dora-split`
- **Ultra-lightweight 26 MB speaker embedder (no `weights/` needed):** add `--embedder r34`
- **Optional real speaker names via enrollment clips:** add `--roster roster.json` where `roster.json` is `{"Alice": "refs/alice.wav", "Bob": "refs/bob.wav"}`
- **Re-stitch precomputed DoRA chunks in seconds:** add `--chunks-dir runs/my_audio_drama/dora_chunks`

Output files in `runs/my_audio_drama/`:
- `my_audio_drama_60min_annotated.json` — **unified multi-track timeline & scene graph** (`tracks.{speech, vocal_bursts, sfx, music, background_speech}`, chronological `timeline`, reconciled `relations`, enriched `speakers` with `general_caption` & `dominant_acoustic_regime`, plus 100% backward-compatible `turns`, `words`, `events`, `refined_diarization`, `ears_gate_summary`, `scene_graph_summary`, `inline`)
- `my_audio_drama_60min_transcript.txt` — human-readable **multi-track director's script** (scene summary, speaker profiles, interleaved speech/bursts/SFX/music with acoustic regimes & motion, and reconciled relationships)
- `my_audio_drama_60min_scene_graph_raw.json` — raw Stage 5 `laion/acoustic-scene-graph` output for auditability or fast offline re-reconciliation

---

### ⚡ High-Throughput Batch Mode: 30×–37× Faster on 1× H100 (vLLM 0.33 FP8 + Continuous Batching + MTP2)

Annotating **hundreds or hundreds of thousands of hours**? Standard Hugging Face BF16 Transformers runs `Nemotron-3.5 DoRA-128 v3/v2` at only **`1.35×` real-time per H100** (requiring 2× 64 GB H100s per worker).

By surgically merging ONLY the **24 DoRA attention matrices** (`0.5%` of weights — identical target layout for **DoRA-128 v3** and **v2**) into NVIDIA's official [`NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8) checkpoint and serving on **1× H100 (64 GB)** with **vLLM 0.33.0 + `VLLM_PLUGINS=nemo_speechlm` + FlashInfer FP32 Mamba-SSU + ReplaySSM + MTP2 + Continuous Batching (`concurrency=64`)**, throughput jumps **30×–37× per GPU** with near-identical quality (benchmarked on v2; exact same compute graph for v3):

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
| [**`docs/v2-pipeline-guide.md`**](docs/v2-pipeline-guide.md) | **Complete 5-Stage Reproducibility Manual:** `DoRA-128 v3` decoding (`T=0.4, top_p=0.92`), EARS-Medium gating, PyAnnote 3.1 / DoRA-split boundaries, Round-4 `C4` clustering, **Stage 5 `laion/acoustic-scene-graph` & multi-track overlap reconciliation schema** |
| [**`docs/benchmarks-and-evaluations.md`**](docs/benchmarks-and-evaluations.md) | **Full Transparent Benchmarks:** `DoRA-128 v3 vs v2` (OOD-48, Global-24-Lang, NVVSpeech), **`laion/acoustic-scene-graph` benchmarks**, all 14 neural speaker encoders, all 30+ clustering pipelines, Track 1 vs. Track 2 tables & negative ablations |
| [**`docs/e2e-validation-and-insights.md`**](docs/e2e-validation-and-insights.md) | **Rigorous Live GPU End-to-End Validation (8 Scenarios / 11 CLI Runs):** FLAC/WAV/MP3, 16–48 kHz mono/stereo, EN & DE, `K=0..8` edge cases, 11 bugs caught & fixed (`C4Embedder`, `K=1` guard, caption-bleed, `transformers 5.x`, temporal relation filter) & honest listening audit |
| [**`examples/meeting-4_live_multitrack.txt`**](examples/meeting-4_live_multitrack.txt) · [**`.json`**](examples/meeting-4_live_multitrack.json) | **Real Live GPU Multi-Track Output (`examples/meeting-4.flac`):** live `EARS + C4 + --roster + laion/acoustic-scene-graph` output matching `Guest-B` across turns & relationships |
| [**`examples/unified_multitrack_example.txt`**](examples/unified_multitrack_example.txt) · [**`.json`**](examples/unified_multitrack_example.json) | **8-Speaker Overlapping Audio-Drama Schema Walkthrough:** synthetic complete multi-track fixture interleaving `SPK_T*`, `VB_*`, `SFX_*`, `MUS_*`, `BG_SPK_*` & directed relationships (runnable via [`scripts/demo_reconcile_scene_graph.py`](scripts/demo_reconcile_scene_graph.py)) |
| [**`docs/speaker-verification.md`**](docs/speaker-verification.md) | Legacy v1 320-conversation enrollment verification study, AS-Norm/QMF calibration & AMI meeting check |
| [**`docs/components.md`**](docs/components.md) · [**`docs/operation.md`**](docs/operation.md) · [**`docs/benchmark.md`**](docs/benchmark.md) | Legacy v1 model revisions, multi-GPU worker batching/resumability & GH200 throughput measurements |

*(Legacy AMI meeting examples & listening copies remain in [`examples/`](examples/) and the [Legacy AMI Listening Gallery](https://laion-ai.github.io/universal-voice-annotation-pipeline/).)*
