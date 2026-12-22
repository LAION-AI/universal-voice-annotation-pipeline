# Benchmarks & Evaluations — Complete Transparent Reference

Every component of the Default 5-Stage Pipeline (`Nemotron-3.5 DoRA-128 v3 + EARS-Medium Gate + PyAnnote 3.1 Boundaries + Round-4 4-Model C4 Ensemble + LAION Acoustic Scene Graph`) was selected via strict, leak-free evaluations. This document presents **all results, protocols, and negative ablations** in plain English alongside full scientific metrics.

- **Default Expressive ASR Adapter (`DoRA-128 v3`):** https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3
- **Stage 5 Acoustic Scene Graph (`laion/acoustic-scene-graph`):** https://huggingface.co/laion/acoustic-scene-graph
- **Interactive 30-Min Explorer Space:** https://huggingface.co/spaces/laion/LongDiarBench-30m-Speaker-Ensemble-Explorer
- **6-Hour Open Benchmark Dataset:** https://huggingface.co/datasets/laion/LongDiarBench-30m-Expressive
- **Expressive ASR & EARS Showcase Space:** https://huggingface.co/spaces/laion/Nemotron-3.5-Transcribe-Expressive-Explorer

---

## 1. Expressive ASR, Captions & Vocal-Burst Evaluations (Blind Audio-Judge)

### How the Blind Audio-Judge Works
Standard string metrics like WER cannot measure whether an emotion caption (`"whisper with trembling exhaustion"`) or a vocal burst (`[VOCAL BURST: 12.40–13.10 | soft nervous chuckle]`) actually matches what the actor did in the audio. Therefore, we evaluated **20 challenging, multi-speaker 45–50 s voice-acting clips** spanning **5 languages** (`6 EN, 6 DE, 3 FR, 3 ES, 2 NL`), **32 extreme acting emotions**, and **19/20 overlapping dialogues** using **5 parallel multimodal Audio-Judge agents** that listened natively to each audio clip with randomized blind labels (`A/B` or `A/B/C`, `0.0–5.0` scale across 10 rubrics).

### 1A. Adapter Progression: LoRA-128 → DoRA-128 v1 → DoRA-128 v2 Epoch 1 (`n = 20`)

| Rubric (`0.0 – 5.0`) | LoRA-128 v1 | DoRA-128 v1 (`T=0.4`) | **★ DoRA-128 v2 Ep1 (`T=0.4`)** | Gain (`v2 Ep1` vs `v1`) |
| --- | ---: | ---: | ---: | ---: |
| **ASR Transcript Accuracy** | 2.97 | 3.48 | **4.38** | **+0.90** |
| **Word Timestamps** | 2.71 | 3.15 | **4.15** | **+1.00** |
| **General / Full Voice Caption** | 2.90 | 2.58 | **4.00** | **+1.43** |
| **Segment / Delivery Captions** | 2.67 | 2.80 | **3.90** | **+1.10** |
| **Diarization & Overlap (1–2 spk clips)** | 2.40 | 2.70 | **3.98** | **+1.28** |
| **Vocal-Burst Timestamps** | 2.47 | 2.93 | **3.83** | **+0.90** |
| **Vocal-Burst Caption Quality** | 2.55 | 2.85 | **3.78** | **+0.93** |
| **Vocal-Burst Detection Overall** | 2.54 | 3.03 | **3.78** | **+0.75** |
| **Structural Stability (No Loops)** | 3.19 | 3.70 | **4.20** | **+0.50** |
| **Overall Quality** | 2.61 | 2.73 | **4.00** | **+1.28** *(18W – 1L – 1T!)* |
| **Heavy Collapses (`overall < 2.0`)** | 5 / 20 (25%) | 3 / 20 (15%) | **0 / 20 (0%)** | **Eliminated** |

### 1B. EARS-Medium Gate & Epoch 2 Sampling Sweep (Blind 3-Way Judge, `n = 20`, All + EARS Gate)

| Candidate (All + EARS-Medium Gate) | ASR | Word TS | Seg Cap | Burst Detect | Stability | **Overall** | 1st-Place Wins | Avg Rank ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **★ DoRA-128 v2 Ep1 (`T=0.4, top_p=0.95`) + EARS** *(Default)* | **4.08** | **3.98** | 3.73 | **4.30** | **4.60** | **3.83** | **9 / 20** | 2.00 |
| DoRA-128 v2 Ep2 (`T=0.20, top_p=0.90`) + EARS | 3.90 | **3.98** | **3.75** | 4.25 | 4.55 | 3.68 | 6 / 20 | **1.90** *(fewest 3rds: 4)* |
| DoRA-128 v2 Ep2 (`T=0.65, min_p=0.06`) + EARS | 3.75 | 3.53 | 3.53 | 4.10 | 4.23 | 3.40 | 5 / 20 | 2.10 |

- **Why `Ep1 (T=0.4) + EARS` won among v2 sweeps:** Highest mean ASR (`4.08`), diarization (`4.00`), burst detection (`4.30`), stability (`4.60`), and overall score (`3.83`, 9 first-place wins).
- **Negative decoding ablation:** Adding `repetition_penalty = 1.03 / 1.04 / 1.08` severely degraded structured `[VOCAL BURST:]` tags (`176 → 65–110` bursts) and ASR sequence match (`69.0% → 6.4%` at `1.08`). Never enable `repetition_penalty > 1.0`.

### 1C. GRPO-RLVR Upgrade: `DoRA-128 v3` (Default) vs. `DoRA-128 v2`

[`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3) continues directly from `DoRA-128 v2` using on-policy GRPO-RLVR (`36` steps × `240` rollouts/step = `8,640` rollouts, `kl_beta=0.08`) targeting hard-negative false-burst suppression, exact millisecond burst IoU/duration alignment, and unseen multilingual generalization:

| Benchmark | `DoRA-128 v2` | **★ `DoRA-128 v3` (Default)** | Notes |
| --- | ---: | ---: | --- |
| **OOD-48 Blind Native-Audio (Raw, no EARS)** | `2.74 / 5.0` | **`3.30 / 5.0` (`+0.56`)** | **31W – 13L – 4T (`70.5%` excl. ties)**; NVV prec `2.76 → 3.63` |
| **OOD-48 Blind Native-Audio (+ EARS & TAC Gate)** | `2.98 / 5.0` | **`3.27 / 5.0` (`+0.29`)** | **28W – 16L – 4T (`63.6%`)**; Non-EU langs **`7–1` (`+0.75`)**; Hard-neg music/SFX **`4–2` (`+0.69`)** |
| **Global-24-Lang Exact-ms Burst F1 (Raw)** | `0.824` (`4/6` FPs) | **`0.933` (`1.000` prec · `0/6` FPs)** | Eliminates clean-speech false bursts without hurting recall (`0.875`) |
| **Official NVVSpeech Track-1 (`1,946` EN+ZH clips, Raw)** | `17.90` | **`21.25` (`+3.35`)** | EN `22.05 → 27.95` (`+5.90`), ZH `13.74 → 14.55` (`+0.81`) |
| *Honest exception: Clean EN `VoxConverse` debates (EARS-gated)* | **`3.81`** | `3.56` | Pass `--adapter laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2` if optimizing specifically for clean EN broadcast debates |

---

## 2. Long-Audio Unknown-`K` Speaker Identification (`LongDiarBench-30m-Expressive`)

### Benchmark Design (Strict Disjoint Dev → Held-Out Test)
- **12 × 30-minute recordings = 6.0 hours** (`2,026` unique utterances, zero reuse across all 12 tracks; `8 EN + 4 DE`).
- **Two Unknown-`K` Regimes:** `6 × 8 speakers (4M + 4F)` and `6 × 30 speakers`.
- **Zero-Leakage Separation:**
  - **8-Speaker Voices:** Dev Pool A (`6M + 6F`) vs. Held-Out Test Pool B (`6M + 6F`) — **0% speaker overlap**.
  - **Background Soundscapes (`eff_SNR = 10.7 – 11.5 dB`):** Dev uses 21 instrumental music tracks + 63 AudioSet SFX + 3 atmosphere beds; Test uses 22 completely different instrumental tracks + 63 different SFX + 3 different atmosphere beds.
  - **Overlaps & Emotions:** `28% – 43%` of turns overlap (`0.3 – 2.2 s`) across 40 extreme acting emotions.
- **Strict Freezing Rule:** All encoder weights, clustering algorithms, and hyperparameters were chosen **exclusively on the 6 Dev tracks**, then frozen and evaluated once on the 6 unseen Held-Out Test tracks with **one single configuration** for both 8-speaker and 30-speaker recordings.

---

### 2A. All 14 Neural Speaker Encoders Benchmarked (Strict Dev Pairwise Centered ROC-AUC)

| Rank | Branch ID | Architecture Family & Pretraining Source | Dim | Dev ROC-AUC | R4 `C4` Weight |
| ---: | --- | --- | ---: | ---: | ---: |
| **#1** | **`w2v`** | **SSL Transformer:** W2V-BERT 2.0 + Adapter MFA LM (4.5M hr SSL → VoxBlink2+Vox2) | 256 | **0.9443** | **2.00** |
| **#2** | **`redim_b6`** | **2D-1D Reshaping:** IDRnD ReDimNet-B6 (VoxCeleb2 Large-Margin FT, 61 MB) | 192 | **0.9296** | **1.36** |
| **#3** | **`redim_m_vb2`** | **2D-1D Reshaping:** IDRnD ReDimNet-M (VoxBlink2+Vox2+CNCeleb, 1.1M+ multilingual spks) | 192 | **0.9262** | **1.23** |
| **#4** | **`sim100`** | **Deep 2D CNN:** WeSpeaker VoxBlink2 SimAM-ResNet100 FT | 256 | **0.9261** | **1.23** |
| #5 | `r293` | Deep 2D CNN: WeSpeaker ResNet293-LM (VoxCeleb2) | 256 | 0.9249 | — |
| #6 | `r221` | Deep 2D CNN: WeSpeaker ResNet221-LM (VoxCeleb2) | 256 | 0.9225 | — |
| #7 | `redim_b5` | 2D-1D Reshaping: IDRnD ReDimNet-B5 (VoxCeleb2 LM) | 192 | 0.9206 | — |
| #8 | `ecapa1024_lm` | 1D TDNN: WeSpeaker ECAPA-TDNN1024-LM | 192 | 0.9198 | — |
| #9 | `campplus_lm` | Dense CAM TDNN: WeSpeaker CAM++-LM | 192 | 0.9194 | — |
| #10 | `gemini_df114` | Depth-First CNN: WeSpeaker Gemini DF-ResNet114-LM | 256 | 0.9157 | — |
| #11 | `r34` | Lightweight CNN: WeSpeaker ResNet34-LM (26 MB fallback) | 256 | 0.9115 | — |
| #12 | `titanet` | 1D ContextNet: NVIDIA NeMo TitaNet-Large | 192 | 0.9093 | — |
| #13 | `ecapa` | 1D TDNN: SpeechBrain ECAPA-TDNN512 | 192 | 0.9061 | — |
| #14 | `wavlm_sv` | SSL Base: Microsoft WavLM-Base-Plus-SV | 512 | 0.8348 | — |

---

### 2B. Track 2: True End-to-End Benchmark (ZERO Oracle Boundaries, ZERO Oracle `K` — 6 Held-Out Test Tracks)

Every system processes the raw 30-minute audio with **zero ground-truth timestamps** and clusters only its own predicted non-overlapping spans:

| Track 2 End-to-End Pipeline (ZERO Oracle Boundaries) | 8-Spk GT-Turn | 30-Spk GT-Turn | AVG PredNonOv | **AVG GT-Turn** | Det-Frame Acc | Speech Recall | **Non-Ov DER ↓** | **Mean `K_err` ↓** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| PyAnnote `speaker-diarization-3.1` (Out-of-the-Box) | 50.9% | 47.7% | — | **49.3%** | 48.4% | 63.1% | **70.1%** | 22.5 |
| Nemotron `DoRA-v2 Ep1` (Raw Turn Headers) + `R4 C4` | 41.8% | 38.2% | 57.9% | **40.0%** | 41.3% | **90.5%** | **67.4%** | 6.8 |
| **★ Pure `DoRA-v2 Ep1` (`Pause/SegCaption Split`) + `R4 C4`** *(Zero PyAnnote!)* | **73.0%** | **70.4%** | **73.0%** | **71.7%** | **72.2%** | 59.2% | **58.3%** | 6.8 |
| **★ DEFAULT: `PyAnnote 3.1 Segmentation` + `R4 C4` Stitcher** | **82.0%** | **72.7%** | **77.6%** | **77.3%** | **76.0%** | 70.1% | **47.9%** | **5.7** |

#### Per-Track Breakdown on All 6 Held-Out Test 30-Minute Recordings (Track 2)

| Test Track | Lang | True `K` | PyAnnote OOB (GT / DER) | DoRA Raw + `C4` (GT / DER) | Pure DoRA-Split + `C4` (GT / DER / `K`) | **★ PyASeg + `C4` (GT / DER / `K`)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `test_8spk_01` | EN | 8 | 57.4% / 63.4% | 49.2% / 58.0% | 65.7% / 59.8% (`K=18`) | **88.6% / 38.7%** (`K=10`) |
| `test_8spk_02` | DE | 8 | 41.0% / 76.2% | 34.4% / 74.7% | **86.9% / 50.6%** (`K=10`) | 63.6% / 56.3% (`K=15`) |
| `test_8spk_03` | EN | 8 | 54.4% / 66.2% | 41.8% / 63.8% | 66.4% / 63.0% (`K=19`) | **93.8% / 37.8%** (`K=9`) |
| `test_30spk_01` | EN | 30 | 44.5% / 70.1% | 37.0% / 68.5% | 69.5% / 59.5% (`K=42`) | **74.0% / 51.8%** (`K=40`) |
| `test_30spk_02` | DE | 30 | 47.0% / 75.8% | 38.4% / 72.1% | 69.2% / 58.9% (`K=34`) | **70.4% / 52.6%** (`K=33`) |
| `test_30spk_03` | EN | 30 | 51.6% / 69.1% | 39.4% / 67.3% | 72.5% / 57.8% (`K=28`) | **73.6% / 50.0%** (`K=41`) |

---

### 2C. Track 1: Oracle Turn-Boundary Clustering (Isolating Unknown-`K` Clustering on GT `sole_spans`)

| Clustering Pipeline (Unknown `K`, One Frozen Config) | Dev AVG | Test 8-Spk | Test 8-Spk `K_err` | Test 30-Spk | Test 30-Spk `K_err` | **Test AVG** | **Test `B3-F1`** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NVIDIA NeMo `diar_sortformer_4spk-v1` (OOB) | — | OOM (`29.9 GiB`) / max 4 spk | — | OOM / max 4 spk | — | — | — |
| LAION Online Greedy Baseline (`t=0.275`) | 56.2% | 69.1% | 6.0 | 38.6% | 9.7 | **53.8%** | 57.0% |
| HDBSCAN-`eom` (`Center + CL`) | 56.2% | 62.2% | 6.3 | 51.8% | 6.3 | **57.0%** | 64.2% |
| HDBSCAN-`leaf` (`Center + CL`) | 67.6% | 82.2% | 12.7 | 64.7% | 3.7 | **73.5%** | 69.9% |
| Leiden-CPM (`Center + CL`) | 71.7% | 82.7% | 26.7 | 71.1% | 24.7 | **76.9%** | 69.3% |
| AHC-Average (`Center + Whiten + CL`) | 74.4% | 89.9% | 12.3 | 68.4% | 4.3 | **79.1%** | 74.6% |
| R4 3-Model Ultra-Compact (`W2V+ReDimB6+M`) | 81.5% | 91.4% | 1.3 | 78.1% | 2.0 | **84.7%** | 78.9% |
| R2/3 Pure LAION-4 Weighted NME-SC + EM + CL | 75.0% | 93.8% | 0.3 | 77.6% | 3.7 | **85.7%** | 79.8% |
| R4 6-Model `C6` Consensus + LOO-BIC (`#1 Dev`) | **83.9%** | 90.9% | 1.7 | 81.0% | 3.0 | **86.0%** | 79.9% |
| R3 5-Model `ALL-5` Consensus NME-SC + EM + CL | 79.6% | **96.5%** | **0.3** | 77.0% | 3.3 | **86.8%** | 80.3% |
| **★ R4 SOTA 4-Model `C4` + LOO-`vMF-BIC` + Rep (`γ=4.0`)** | **82.7%** | **95.6%** | **0.3** (`8,9,8`) | **81.2%** | **1.0** (`31,29,29`) | **88.4%** | **81.5%** |
| *Reference: R4 Oracle-`K` Ceiling (`C6`, true `K` given)* | *84.4%* | *94.5%* | *0.0* | *81.8%* | *0.0* | *88.1%* | *81.4%* |

---

## 3. Crucial Negative Ablations (What Actively *Hurt* Performance)

1. **Demucs `htdemucs` Vocal Separation HURT by up to `−5.13%` ROC-AUC:** On `dev_30spk_02` (DE), `sim100` dropped `0.9038 → 0.8525` (`−5.13%`) and `r293` dropped `0.9018 → 0.8521` (`−4.97%`); even fusing `RAW + DEMUCS` stayed worse (`0.8947` / `0.8894`). Demucs suppresses quiet whispers, sobs, and expressive vocal-tract formants.
2. **Energy-Trimmed Splicing TTA HURT Every ReDimNet Model:** Dropping quiet frames and concatenating disjoint spans degraded `ReDimNet-B6` (`0.9296 → 0.9250`, `−0.46%`), `ReDimNet-M` (`−0.24%`), and `ReDimNet-B5` (`−0.31%`) vs. contiguous `sole_span` crops.
3. **In-Recording Impostor-Tail AS-Norm & k-Reciprocal Diffusion HURT:** k-reciprocal diffusion fractured 8-speaker graphs (`47.6%`, `K_err = 21.7`), and in-recording AS-Norm compressed true same-speaker tails (`−0.86%` AUC). Clean recording-level mean-centering + multi-view consensus consistently wins.

---

## 4. Stage 5: LAION Acoustic Scene Graph (`laion/acoustic-scene-graph`) Benchmarks

Evaluated from native 32 kHz mono audio (via the 1.1M-parameter `SpatialCueBranch` preserving `8–16 kHz` ISO 9613-1 air absorption & `20–80 Hz` proximity cues; full details on the [HF model card](https://huggingface.co/laion/acoustic-scene-graph)):

| Evaluation Suite | Metric | Legacy 10-Band / Baseline | **★ `laion/acoustic-scene-graph`** |
| --- | --- | ---: | ---: |
| **Frozen 2,000-Clip Unseen Soundscapes** (`laion/High-Quality-Soundscapes`) | 4-Way Regime Acc / Macro-F1 | `59.37%` / `53.37%` | **`65.61%` / `65.02%`** (`close/room/distant/non_diegetic` F1: `71.5 / 63.7 / 59.0 / 65.8%`) |
| **Frozen 2,000-Clip Unseen Soundscapes** | Close–Distant Inversion ↓ / Pair Loudness ±1 | `3.22%` / `90.04%` | **`2.53%` / `93.08%`** (Event On1 `68.16%`) |
| **Controlled Unseen-Room `Acoustic-Physics-Bench` (300 clips)** | Equal-LUFS 3-Way Exact Acc / `Close < Distant` AUC | `45.56%` / `73.33%` | **`64.44%` / `85.83%`** (Doppler Moving F1 `36.04% → 74.68%`) |
| **Zero-Shot 6-Suite Grounding (`22,498` unseen clips, `mode="holistic"`)** | DESED On1 / SpotSound R1@0.5 / AudioSet-Strong On1 | Qwen3-Omni-30B: `39.96%` / `6.00%` / `37.30%` | **`67.59%` / `57.50%` / `53.75%`** (URBAN-SED On1 `66.44%`) |
| **Double-Blind Listening Audit (16 Stratified Clips)** | Overall (`0–5`) | `2.50 / 5.00` | **`2.91 / 5.00` (`+0.41`)** (Motion `3.69`, Timestamps `3.44`, Regimes `3.34`, Relations `3.19`) |
