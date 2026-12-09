# Default v2 Pipeline — Complete Architecture & Reproducibility Guide

This guide documents **every exact model, hyperparameter, threshold, algorithm, and command** needed to reproduce the Default v2 Best-Practice Pipeline (`Nemotron-3.5 DoRA-128 v2 Ep1 + EARS-Medium Gate + PyAnnote 3.1 Boundary Refinement + Round-4 4-Model C4 Speaker Ensemble`) on recordings up to **60+ minutes**.

---

## 1. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    IN["Raw Audio File<br/>(FLAC / WAV / MP3 · resampled to 16 kHz mono float32)"]

    subgraph S1["Stage 1: Chunked Expressive ASR (voice_annotation/pipeline_v2.py)"]
        CH["Slice into 45.0 s non-overlapping chunks"]
        NEMO["nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (BF16)<br/>+ PEFT Adapter: laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2 (Epoch 1)<br/>Prompt: No-reference expressive annotation prompt<br/>Decoding: T=0.4 · top_p=0.95 · no_repeat_ngram_size=28 · max_new_tokens=3600"]
        CH --> NEMO
    end

    subgraph S2["Stage 2: Acoustic Burst Verification (voice_annotation/ears_gate.py)"]
        EARS["laion/humaneness-ears-base-medium (rev 81850697)<br/>30 s windows · 20 s hop · 5 s seam collars → seamless 50 Hz (frame_p, onset_p)"]
        GATE["Gate every [VOCAL BURST: s–e | desc]:<br/>1) Drop inverted, < 80 ms, or post-clip<br/>2) Require max(frame_p) ≥ 0.32 OR max(onset_p) ≥ 0.35 within ±0.25 s collar<br/>3) Temporal NMS: collapse bursts with gap < 0.20 s to highest evidence"]
        EARS --> GATE
    end

    subgraph S3["Stage 3: Turn-Boundary Refinement 'Scissors' (voice_annotation/boundaries.py)"]
        BMODE{"--boundary-mode"}
        PYA["DEFAULT: pyannote<br/>pyannote/speaker-diarization-3.1 (segmentation ONLY)<br/>Merge same-label gaps ≤ 1.0 s (max 16 s)<br/>Subtract overlaps → sole_spans (≥ 0.35 s)<br/>Consolidate adjacent gaps ≤ 1.2 s if C4 cos ≥ 0.42"]
        DSPLIT["ZERO-PYANNOTE: dora-split<br/>Split DoRA chunks at [SEGMENT CAPTION] & pauses ≥ 0.70 s<br/>Keep phrases ≥ 0.65 s → sole_spans (≥ 0.55 s)<br/>Consolidate adjacent gaps ≤ 1.5 s if C4 cos ≥ 0.36"]
        BMODE -->|pyannote| PYA
        BMODE -->|dora-split| DSPLIT
    end

    subgraph S4["Stage 4: Global Unknown-K Speaker Clustering 'Voice Detective' (voice_annotation/stitcher.py)"]
        CROP["Extract longest contiguous sole_span per turn (up to 12.0 s, NO splicing, NO Demucs)"]
        C4["4-Model 3-Family C4 Ensemble (Zero NeMo):<br/>• W2V-BERT 2.0 Adapter MFA (w=2.00)<br/>• IDRnD ReDimNet-B6 vox2-ft_lm (w=1.36)<br/>• IDRnD ReDimNet-M vb2+vox2+cnc (w=1.23)<br/>• VoxBlink2 SimAM-ResNet100 FT (w=1.23)"]
        CLUST["cluster_speakers_loobic_consensus():<br/>1) Recording-level mean-centering + L2-norm<br/>2) Hard Cannot-Link (S[i,j]=-1) on overlaps ≥ 0.15 s<br/>3) Clean Multi-View Spectral Consensus (7 views)<br/>4) Multi-Scale Normalized Laplacian (p=4, 8, 15), K ∈ [2..42]<br/>5) Select K via Leave-One-Out vMF-BIC + Inter-Centroid Repulsion<br/>   (pen_k = 0.05·max(1, N/170), tau_rep = 0.55, gamma_rep = 4.0)<br/>6) Duration-Weighted Spherical EM + Hard Cannot-Link Polish"]
        ROSTER["Optional Enrollment Roster Matching<br/>(--roster roster.json · cos ≥ 0.36, margin ≥ 0.05)"]
        CROP --> C4 --> CLUST --> ROSTER
    end

    subgraph S5["Stage 5: Unified Timeline Merger"]
        MERGE["Map every DoRA word <s–e>, [SEGMENT CAPTION], [FULL CAPTION],<br/>and EARS-verified [VOCAL BURST] onto global Speaker 1..K timeline<br/>→ Output: *_annotated.json + *_transcript.txt"]
    end

    IN --> S1
    IN --> S2
    IN --> S3
    S1 --> S2
    S1 -.-> DSPLIT
    S3 --> S4
    S2 --> S5
    S4 --> S5
```

---

## 2. Exact Models & Pinned Revisions

| Stage | Component | Exact Model ID / Source | Revision / Variant | Role |
| --- | --- | --- | --- | --- |
| 1 | Base Audio-LLM | `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` | `c421d6acdb436edd7ae00565f6414631fb9bd56d` | Base 30B-A4B MoE ASR model (BF16) |
| 1 | Expressive Adapter | `laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2` | Root (`epoch_1`, default) | Adds emotions, segment captions, bursts & word times |
| 2 | Vocal-Burst Gate | `laion/humaneness-ears-base-medium` | `818506970d93c809a3295a0a02c40dee8ff2bfc3` | 50 Hz acoustic burst verification (frame & onset probs) |
| 3 | Boundary Scissors | `pyannote/speaker-diarization-3.1` | Official gated HF repo | Speech segmentation & overlap detection ONLY |
| 4 | C4 Branch 1 (`w2v`) | WeSpeaker `voxceleb_voxblink2_w2v_bert2_lora_adapterMFA_lm` + `facebook/w2v-bert-2.0` | `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | SSL Transformer speaker encoder (256-D, weight `2.00`) |
| 4 | C4 Branch 2 (`redim_b6`) | `torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="b6", train_type="ft_lm", dataset="vox2")` | `b6 / ft_lm / vox2` | 2D-1D Reshaping encoder (192-D, weight `1.36`) |
| 4 | C4 Branch 3 (`redim_m_vb2`) | `torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="M", train_type="ft_mix", dataset="vb2+vox2+cnc")` | `M / ft_mix / vb2+vox2+cnc` | Multilingual 1.1M+ speaker encoder (192-D, weight `1.23`) |
| 4 | C4 Branch 4 (`sim100`) | WeSpeaker `voxblink2_samresnet100_ft.onnx` | SHA-256 pinned in `fetch_models.py` | Deep 2D CNN encoder (256-D, weight `1.23`) |
| 4 *(opt)* | Lightweight Fallback (`r34`) | `Wespeaker/wespeaker-voxceleb-resnet34-LM` | `f0c48c298fd835726c27956a5d617bad7115627e` | 26 MB zero-config ONNX fallback (`--embedder r34`) |

---

## 3. Exact Hyperparameters & Why Each Value Was Chosen

### Stage 1: Nemotron-3.5 DoRA-128 v2 Decoding
- **`chunk_s = 45.0`** — DoRA-128 v2 was trained on clips up to `55 s`; `45.0 s` leaves generous headroom so decoding never drifts or truncates.
- **`temperature = 0.4`, `top_p = 0.95`** — Validated in our 20-clip blind decoding sweep as the best balance between crisp ASR (`4.38/5`), accurate timestamps (`4.15/5`), and rich non-generic emotion captions. *(For Epoch 2 checkpoints, `T=0.20, top_p=0.90` is preferred.)*
- **`no_repeat_ngram_size = 28`** — Prevents rare degeneration loops without suppressing legitimate short vocal-burst tags.
- **`repetition_penalty = 1.0` (DO NOT INCREASE!)** — Setting `repetition_penalty = 1.03–1.08` breaks structured `[VOCAL BURST:]` generation (cutting bursts by 40–65% and crashing ASR stability).
- **`max_new_tokens = 3600`** — Sufficient for dense 45 s multi-speaker segments (only `6 / 241` noisy 45 s chunks hit this cap).
- **Exact prompt:** Prepends `"There are no reference recordings. "` to the standard expressive transcription prompt (dropping unused in-context roster references prevents hallucinated alias drift across long audio).

### Stage 2: EARS-Medium Acoustic Vocal-Burst Gate
- **Seamless sliding windows:** `30.0 s` windows, `20.0 s` hop, discarding the outer `5.0 s` overlap margins on interior windows → continuous **50 Hz** `(frame_p, onset_p)` curves with zero 30 s boundary seams.
- **Structural filters:** Rejects inverted spans (`end <= start`), micro-bursts (`< 0.08 s`), post-clip bursts (`start >= dur - 0.05 s`), and standalone `"Unattributed "` spam lines.
- **Acoustic verification:** Within a `±0.25 s` collar around `[start, end]`, requires `max(frame_p) >= 0.32` **OR** `max(onset_p) >= 0.35`.
- **Anti-spam temporal NMS:** Sorts surviving bursts by `max(frame_p, onset_p)` descending and suppresses any lower-confidence burst overlapping or within `< 0.20 s` gap of a kept burst.

### Stage 3: Turn-Boundary Refinement ("The Scissors")
- **`--boundary-mode pyannote` (Default):**
  1. Run `pyannote/speaker-diarization-3.1` on the full recording.
  2. Merge consecutive segments sharing the same local PyAnnote label if `gap <= 1.00 s` and merged span `<= 16.0 s`.
  3. Subtract all overlapping intervals to compute strictly non-overlapping `sole_spans`; keep turns with `sole_dur_s >= 0.35 s`.
  4. Embed each turn's longest contiguous `sole_span` (capped at `12.0 s`, centered) with `C4`.
  5. Consolidate adjacent turns (`gap <= 1.20 s`, span `<= 16.0 s`) whose recording-centered weighted `C4` cosine `>= 0.42` (fixes PyAnnote's emotional over-fragmentation before clustering!).
- **`--boundary-mode dora-split` (Pure Zero-PyAnnote):**
  1. Inside each DoRA chunk, split every turn body at `[SEGMENT CAPTION: ...]` boundaries and word-timestamp pauses `>= 0.70 s` (keeping phrases `>= 0.65 s`).
  2. Compute strictly non-overlapping `sole_spans` (`>= 0.55 s`).
  3. Consolidate adjacent phrases (`gap <= 1.50 s`, span `<= 16.0 s`) whose recording-centered weighted `C4` cosine `>= 0.36`.

### Stage 4: Round-4 `C4` Global Unknown-`K` Clustering (`cluster_speakers_loobic_consensus`)
1. **Longest contiguous `sole_span` crop (up to `12.0 s`):** Never run Demucs vocal separation (hurts by up to `−5.13%` AUC) and never splice energy-trimmed snippets (hurts ReDimNet by `−0.24% to −0.46%`).
2. **Recording-level mean-centering + L2-normalization** per branch (`+2–3%` ROC-AUC by removing track-wide room/music bias).
3. **Hard Cannot-Link matrix:** Any two turns overlapping by `>= 0.15 s` receive `S[i, j] = -1.0` and are forbidden from sharing a cluster in EM refinement.
4. **Clean Multi-View Spectral Consensus:** Builds 7 complementary affinity views (weighted binary, weighted power `1.5`, whitened `reg=0.10`, unsupervised per-recording within-class `S_W`-whitened, and per-family SSL / ReDimNet / CNN views) into a symmetric co-association graph `C`.
5. **Multi-Scale Normalized Laplacian (`p ∈ {4, 8, 15}`):** Evaluates candidate clusterings `K ∈ [2 .. min(42, N-2)]`.
6. **Global Leave-One-Out `vMF-BIC` + Non-Conflicting Inter-Centroid Repulsion:**
   $$\mathcal{J}(y) = \sum_{i=1}^{N} w_i \cos\big(u_i, \mu_{y_i}^{(-i)}\big) \;-\; \text{pen}_K \cdot K \;-\; \gamma_{\text{rep}} \sum_{c=1}^{K} \max\!\Big(0,\; \max_{c' \neq c,\, \neg\text{CL}(c,c')} \cos(\mu_c, \mu_{c'}) - \tau_{\text{rep}}\Big)$$
   - `pen_k = 0.05 * max(1.0, N / 170.0)` (scales smoothly when end-to-end segmentation creates more turns than ~170!)
   - `tau_rep = 0.55`, `gamma_rep = 4.0`
   - Why this equation is a breakthrough: Leave-one-out similarity $\mu_{y_i}^{(-i)}$ prevents tiny emotional sub-clusters from cheating via self-similarity, escapes the `K=2` male/female eigengap trap on 30-speaker tracks, and suppresses emotional over-splitting on 8-speaker tracks — all with **one frozen parameter set**.
7. **Duration-Weighted Spherical EM + Hard Cannot-Link Polish (`5 iterations`):** Re-assigns turns in descending confidence-margin order using `sqrt(crop_dur)`-weighted multi-branch prototypes while strictly honoring every overlap Cannot-Link constraint.

---

## 4. Hardware, VRAM & Runtime Expectations

| Component | Recommended GPU VRAM | Runtime for 30-Min Audio | Notes |
| --- | --- | --- | --- |
| Stage 1: Nemotron-3.5 30B-A4B + DoRA-128 v2 | ~64 GB BF16 (`1× 80 GB H100/A100` or `2× 40–48 GB`) | ~4–12 min (parallelizable across chunks!) | 40 independent 45 s chunks; scales linearly across GPUs/nodes |
| Stage 2: EARS-Medium Gate | ~2 GB | ~6 s | Runs on any RTX 3090 / 4090 / A100 / H100 |
| Stage 3: PyAnnote 3.1 Segmentation | ~2 GB | ~22 s | Only needed for `--boundary-mode pyannote` |
| Stage 4: Round-4 `C4` Embedder + Clustering | ~5 GB | ~45–90 s | Zero NeMo dependency! `--embedder r34` uses `< 500 MB` (runs on CPU!) |

---

## 5. Step-by-Step Reproducible Commands

### Full End-to-End Run (Default v2)
```bash
export HF_TOKEN="hf_..."
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_60min \
  --models-dir weights \
  --boundary-mode pyannote \
  --embedder c4 \
  --chunk-s 45.0 \
  --temperature 0.4 \
  --top-p 0.95 \
  --no-repeat-ngram-size 28
```

### Pure Zero-PyAnnote Run (No Gated HF Token Needed)
```bash
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_60min_pure_dora \
  --models-dir weights \
  --boundary-mode dora-split \
  --embedder c4
```

### With Optional Voice Enrollment Roster (Real Speaker Names)
Create `roster.json`:
```json
{
  "Alice": "refs/alice_10s.wav",
  "Bob": "refs/bob_10s.wav"
}
```
Run:
```bash
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_named \
  --models-dir weights \
  --roster roster.json
```
Matched clusters receive `"Alice"` / `"Bob"`; any unenrolled speaker keeps a globally consistent `"Speaker N"` label across the entire recording.

### Running Unit Tests
```bash
python -m unittest discover -s tests -v
```
