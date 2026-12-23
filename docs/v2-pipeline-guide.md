# Default 5-Stage Pipeline — Complete Architecture & Reproducibility Guide

This guide documents **every exact model, hyperparameter, threshold, algorithm, schema field, and command** needed to reproduce the Default Best-Practice Pipeline (`Nemotron-3.5 DoRA-128 v3 + EARS-Medium Gate + PyAnnote 3.1 Boundary Refinement + Round-4 4-Model C4 Speaker Ensemble + LAION Acoustic Scene Graph`) on recordings up to **60+ minutes**.

---

## 1. End-to-End Architecture & Data Flow

```mermaid
flowchart TD
    IN["Native Audio File<br/>(FLAC / WAV / MP3 · 32–48 kHz preserved for Stage 5;<br/>resampled to 16 kHz mono float32 for Stages 1–4)"]

    subgraph S1["Stage 1: Chunked Expressive ASR (voice_annotation/pipeline_v2.py)"]
        CH["Slice into 45.0 s non-overlapping chunks"]
        NEMO["nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B (BF16)<br/>+ PEFT Adapter: laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3 (default; v2 optional)<br/>Prompt: No-reference expressive annotation prompt<br/>Decoding: T=0.4 · top_p=0.92 · no_repeat_ngram_size=28 · max_new_tokens=3600"]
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

    subgraph S5["Stage 5: Acoustic Scene Graph & Multi-Track Reconciliation (voice_annotation/scene_graph.py)"]
        ASG["laion/acoustic-scene-graph (9.05B · Native 32 kHz SpatialCueBranch)<br/>Input: native full-bandwidth audio + Stage 1–4 speech_turns (include_asr=False)<br/>Predicts SFX, Music, 4 acoustic regimes (close/room/distant/non_diegetic),<br/>radial motion & directed relative-loudness (-3..+3) / causal relations"]
        REC["reconcile_scene_graph_with_speech():<br/>1) Match ASG speech → DoRA-v3 SPK_T* / VB_* via temporal overlap + speaker affinity<br/>2) Transfer acoustic_regime & motion onto DoRA-v3 turns & speaker profiles<br/>3) Deduplicate human vocal-burst SFX onto EARS-verified VB_*<br/>4) Preserve unmatched background chatter as BG_SPK_*<br/>5) Remap all relations onto canonical IDs + atomically rewrite S1..SK → global speakers<br/>→ Output: *_annotated.json + *_transcript.txt + *_scene_graph_raw.json"]
        ASG --> REC
    end

    IN --> S1
    IN --> S2
    IN --> S3
    IN --> ASG
    S1 --> S2
    S1 -.-> DSPLIT
    S3 --> S4
    S2 --> REC
    S4 --> REC
    S4 -.->|speech_turns| ASG
```

---

## 2. Exact Models & Pinned Revisions

| Stage | Component | Exact Model ID / Source | Revision / Variant | Role |
| --- | --- | --- | --- | --- |
| 1 | Base Audio-LLM | [`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) | `c421d6acdb436edd7ae00565f6414631fb9bd56d` | Base 30B-A4B MoE ASR model (BF16) |
| 1 | Expressive Adapter (Default) | [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3) | Root (`GRPO-RLVR` from v2, default) | Adds emotions, directed/general captions, bursts & word times |
| 1 *(opt)* | Expressive Adapter (v2) | [`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2`](https://huggingface.co/laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2) | Root (`epoch_1`, `--adapter ...-v2`) | Optional parent SFT adapter (clean EN broadcast debates) |
| 2 | Vocal-Burst Gate | [`laion/humaneness-ears-base-medium`](https://huggingface.co/laion/humaneness-ears-base-medium) | `818506970d93c809a3295a0a02c40dee8ff2bfc3` | 50 Hz acoustic burst verification (frame & onset probs) |
| 3 | Boundary Scissors | [`pyannote/speaker-diarization-3.1`](https://huggingface.co/pyannote/speaker-diarization-3.1) | Official gated HF repo | Speech segmentation & overlap detection ONLY |
| 4 | C4 Branch 1 (`w2v`) | WeSpeaker `voxceleb_voxblink2_w2v_bert2_lora_adapterMFA_lm` + `facebook/w2v-bert-2.0` | `da985ba0987f70aaeb84a80f2851cfac8c697a7b` | SSL Transformer speaker encoder (256-D, weight `2.00`) |
| 4 | C4 Branch 2 (`redim_b6`) | `torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="b6", train_type="ft_lm", dataset="vox2")` | `b6 / ft_lm / vox2` | 2D-1D Reshaping encoder (192-D, weight `1.36`) |
| 4 | C4 Branch 3 (`redim_m_vb2`) | `torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="M", train_type="ft_mix", dataset="vb2+vox2+cnc")` | `M / ft_mix / vb2+vox2+cnc` | Multilingual 1.1M+ speaker encoder (192-D, weight `1.23`) |
| 4 | C4 Branch 4 (`sim100`) | WeSpeaker `voxblink2_samresnet100_ft.onnx` | SHA-256 pinned in `fetch_models.py` | Deep 2D CNN encoder (256-D, weight `1.23`) |
| 4 *(opt)* | Lightweight Fallback (`r34`) | `Wespeaker/wespeaker-voxceleb-resnet34-LM` | `f0c48c298fd835726c27956a5d617bad7115627e` | 26 MB zero-config ONNX fallback (`--embedder r34`) |
| 5 | Acoustic Scene Graph | [`laion/acoustic-scene-graph`](https://huggingface.co/laion/acoustic-scene-graph) | Root (`9.05B`, 32 kHz `SpatialCueBranch`) | SFX, music, distance regimes, motion & directed relations |

---

## 3. Exact Hyperparameters & Why Each Value Was Chosen

### Stage 1: Nemotron-3.5 DoRA-128 v3 (Default) Decoding
- **`chunk_s = 45.0`** — Leaves generous headroom below the `48–55 s` training window so decoding never drifts or truncates.
- **`temperature = 0.4`, `top_p = 0.92`** — Recommended default from the `DoRA-128 v3` model card; delivers crisp multilingual ASR, accurate word/burst timestamps, and rich non-generic captions.
- **`no_repeat_ngram_size = 28`** — Prevents rare degeneration loops without suppressing legitimate short vocal-burst tags.
- **`repetition_penalty = 1.0` & `scale = 1.0` (DO NOT CHANGE!)** — Setting `repetition_penalty > 1.0` penalizes recurring timestamp brackets (`<`, `–`, `>`) and breaks structured `[VOCAL BURST:]` generation; DoRA magnitude vectors are coupled to `scale = 1.0`.
- **`max_new_tokens = 3600`** — Sufficient for dense 45 s multi-speaker segments.
- **Exact prompt:** Prepends `"There are no reference recordings. "` to the standard expressive transcription prompt (prevents hallucinated alias drift across long audio).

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

### Stage 5: LAION Acoustic Scene Graph (`laion/acoustic-scene-graph`) & Overlap Reconciliation
- **Native full-bandwidth audio input:** `pipeline_v2.py` passes the original `a.audio` file path (NOT the 16 kHz `wav16` array) directly into `run_acoustic_scene_graph(...)` so the 1.1M-parameter 32 kHz `SpatialCueBranch` (`12.5 Hz`, 24 physical features including `8–16 kHz` ISO 9613-1 air absorption and `20–80 Hz` capsule proximity) runs at full acoustic resolution.
- **Grounded `speech_turns` injection (default):** Exports Stage 1–4's globally clustered `DoRA-128 v3 + C4` speech turns via `build_asg_speech_turns()` and passes them into `laion/acoustic-scene-graph` with `include_asr=False` (avoiding redundant Whisper ASR and anchoring scene-graph speaker labels to global `S1..SK`). Pass `--scene-graph-standalone` to run ASG unconditioned and rely purely on overlap reconciliation.
- **Reconciliation rules (`voice_annotation/scene_graph.py` → `reconcile_scene_graph_with_speech()`):**
  1. **Global ASG→DoRA speaker affinity:** Accumulates temporal overlap between every ASG `speech` speaker tag (`S1..S8`) and every global `DoRA-v3 + C4` speaker; unambiguous majorities (`≥ 55%` overlap share) build a clean global translation map even when standalone ASG permutes speaker IDs.
  2. **Speech replacement & spatial enrichment:** Every ASG `speech` event is matched onto the best overlapping `SPK_T*` turn (`ov ≥ min(0.15 s, 0.25·dur)` or coverage `≥ 25%`, or short/same-speaker proximity `≤ 0.35 s`). The turn keeps DoRA-v3's verbatim words, word timestamps, `[FULL CAPTION]`, `[SEGMENT CAPTION]` (`directed_captions`), and EARS-verified `[VOCAL BURST]` tags while inheriting overlap-voted `acoustic_regime` (`close`, `room`, `distant`, `non_diegetic`) and radial `motion` (`stationary`, `approaching`, `receding`, `passing_by`, `n/a`). Same-speaker guarding prevents regimes from bleeding across overlapping distinct speakers.
  3. **Human vocal-burst deduplication:** Any ASG `sfx` event describing a human vocalization (laugh, chuckle, gasp, sigh, sob, cough, etc.) that overlaps an EARS-verified `VB_*` burst (`IoU ≥ 0.25` or containment `≥ 0.50`) is merged into that `VB_*` node rather than duplicated on the `sfx` track, and its graph edges rewire automatically to `VB_*`.
  4. **Unmatched background speech:** Distant muffled crowds or faint background chatter not transcribed by Stage 1 are preserved on the `background_speech` track (`BG_SPK_*`).
  5. **Graph rewiring, temporal-consistency validation & atomic speaker rewriting:** All directed `relations` (`E_a -> E_b`, `relative_loudness ∈ [-3..+3]`) are remapped onto canonical track node IDs (`SPK_T*`, `VB_*`, `SFX_*`, `MUS_*`, `BG_SPK_*`), tagged with `temporal_relation` (`"overlapping"` / `"sequential"`) and `gap_s`, self-loops and physically impossible overlap claims (`gap_s > 1.0 s`) are filtered (counted in `n_relations_filtered_temporal_mismatch`), stale chunk-local event-ID boilerplate (`in E1`, `of E2`) is cleaned, and coarse inline speaker tags (`voice(S1)`, `S2`, `Speaker S3`) inside `relationship_caption` are atomically rewritten in a single regex pass to global speaker labels (`Guest-B`, `Detective Lena`, `Speaker 4`, etc.), preserving `raw_relationship_caption` for auditability.
  6. **Digital-silence & zero-speech resilience:** Completely silent files (`< -100 dBFS` peak) short-circuit Stage 5 to `events=[]` in `< 0.01 s`, and music/SFX-only clips with `0` speech turns bypass Stage 4 clustering cleanly so Stage 5 still annotates the full soundscape. *(Full 8-scenario live GPU validation & listening audit: [`docs/e2e-validation-and-insights.md`](e2e-validation-and-insights.md).)*

#### Unified Multi-Track JSON Structure (`*_annotated.json`)
- **Top-level tracks & timeline:**
  - `tracks`: `{"speech": [SPK_T*], "vocal_bursts": [VB_*], "sfx": [SFX_*], "music": [MUS_*], "background_speech": [BG_SPK_*]}`
  - `timeline`: all track nodes interleaved in strict chronological `(start_s, end_s)` order
  - `relations`: directed acoustic/causal/relative-loudness (`-3..+3`) edges across all tracks
  - `scene_summary`: scene-level prose summary (populated in `--scene-graph-mode hierarchical`)
  - `scene_graph_summary`: counts of reconciled turns, deduped bursts, SFX, music, background speech, relations & `asg_speaker_mapping`
  - `speakers`: per-speaker profiles with `label`, `general_caption`, `voice_captions`, `paragraph_captions`, `n_turns`, `n_verified_bursts`, `total_speech_s`, `dominant_acoustic_regime`, `acoustic_regime_seconds`
- **100% backward-compatible legacy keys:** `turns`, `words`, `events`, `refined_diarization`, `ears_gate_summary`, `inline`, `inline_speech_only`, `metadata`.

---

## 4. Hardware, VRAM & Runtime Expectations

| Component | Recommended GPU VRAM | Runtime for 30-Min Audio | Notes |
| --- | --- | --- | --- |
| Stage 1: Nemotron-3.5 30B-A4B + DoRA-128 v3 | ~64 GB BF16 (`1× 80 GB H100/A100` or `2× 40–48 GB`, or `1× H100` in vLLM FP8) | ~4–12 min BF16 / ~40 s vLLM FP8 | VRAM freed automatically before Stages 2–5 |
| Stage 2: EARS-Medium Gate | ~2 GB | ~6 s | Runs on any RTX 3090 / 4090 / A100 / H100 / CPU |
| Stage 3: PyAnnote 3.1 Segmentation | ~2 GB | ~22 s | Only needed for `--boundary-mode pyannote` |
| Stage 4: Round-4 `C4` Embedder + Clustering | ~5 GB | ~45–90 s | Zero NeMo dependency! `--embedder r34` uses `< 500 MB` (runs on CPU) |
| Stage 5: `laion/acoustic-scene-graph` (9.05B) | ~18–20 GB BF16 (`1× 24 GB RTX 3090` / `A100` / `H100`) | ~2–4 min (local) / < 1 min (remote SGLang/vLLM) | Use `--scene-graph-endpoint` for zero local VRAM, or `--no-scene-graph` for speech-only |

---

## 5. Step-by-Step Reproducible Commands

### Full 5-Stage End-to-End Run (Default: DoRA-128 v3 + Acoustic Scene Graph)
```bash
export HF_TOKEN="hf_..."
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_60min \
  --models-dir weights \
  --adapter laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3 \
  --boundary-mode pyannote \
  --embedder c4 \
  --chunk-s 45.0 \
  --temperature 0.4 \
  --top-p 0.92 \
  --no-repeat-ngram-size 28 \
  --scene-graph-mode hierarchical
```

### Fast Remote Scene-Graph Endpoint (or Offline Reconciliation)
```bash
# Option 1: Call an SGLang/vLLM server hosting `laion/acoustic-scene-graph` (downloads only pipeline_tac.py!)
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_60min \
  --models-dir weights \
  --scene-graph-endpoint http://127.0.0.1:8001

# Option 2: Reconcile precomputed DoRA chunks + precomputed Scene Graph JSON in seconds on CPU
voice-annotate \
  --audio recording_60min.flac \
  --out runs/reconciled \
  --chunks-dir runs/recording_60min/dora_chunks \
  --scene-graph-json runs/recording_60min/recording_60min_scene_graph_raw.json \
  --boundary-mode dora-split --embedder r34 --no-ears-gate --device cpu
```

### Speech-Only Run (Skip Stage 5) or Optional DoRA-128 v2 Adapter
```bash
voice-annotate \
  --audio recording_60min.flac \
  --out runs/recording_speech_only \
  --models-dir weights \
  --adapter laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2 \
  --no-scene-graph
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
Matched clusters receive `"Alice"` / `"Bob"` across both speech turns AND reconciled Acoustic Scene Graph relationships; any unenrolled speaker keeps a globally consistent `"Speaker N"` label across the entire recording.

### Running Unit Tests & the 8-Speaker Multi-Track Demo (CPU, < 1 Second)
```bash
python -m unittest discover -s tests -v
python scripts/demo_reconcile_scene_graph.py
```
