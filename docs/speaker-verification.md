# Speaker verification and the open-set experiment

The roster is local to one recording. Each alias has an independent audio reference. A guessed diarization channel from Nemotron provides a time interval. The verification stage determines whether evidence for a roster entry is strong enough to print its alias. With an empty roster, the system can still group recurring anonymous speakers.

## Four independent branches

All outputs have 256 dimensions. Each embedding space is normalized separately. The three ONNX models share one 80-bin, zero-dither, Hamming-window Kaldi filterbank per waveform. The features are mean-centered, and the networks run in separate CPU sessions while the fourth branch works on the GPU. W2V-BERT uses its own native waveform frontend. The four scalar scores receive equal weights.

| Branch | Source |
| --- | --- |
| VoxCeleb ResNet34 large-margin | [Official pinned ONNX](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM/tree/f0c48c298fd835726c27956a5d617bad7115627e) |
| VoxCeleb ResNet293 large-margin | [Official pinned ONNX](https://huggingface.co/Wespeaker/wespeaker-voxceleb-resnet293-LM/tree/6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83) |
| VoxBlink2 SimAM-ResNet100, fine-tuned | [WeSpeaker pretrained collection](https://modelscope.cn/datasets/wenet/wespeaker_pretrained_models) |
| VoxBlink2/VoxCeleb W2V-BERT 2.0, adapter MFA, large-margin fine-tune | [WeSpeaker collection](https://modelscope.cn/datasets/wenet/wespeaker_pretrained_models) · [Meta acoustic frontend](https://huggingface.co/facebook/w2v-bert-2.0/tree/da985ba0987f70aaeb84a80f2851cfac8c697a7b) |

We select the longest contiguous region in the turn where the proposed channel is the only active channel. A usable region must last at least one second. For long regions the central 12 seconds are sufficient for one comparison. Insufficient evidence leaves the turn anonymous. Each eligible reference embedding is cached, including its original magnitude and duration. Independent references from the same competing roster are scored together.

## What was measured

The earlier English VoxCeleb study assembled conversations from real utterances with inserted silence and rosters of zero through eight known voices. It used 60 episodes for fitting, a further 60 for threshold selection, and 320 held-out conversations for evaluation. Calibration and test speakers were disjoint. The blind boundary finder split on at least 125 ms of digital silence; its segment count matched the scripted count on 319 of 320 conversations. This boundary task is considerably easier than tracking voices in a continuous meeting.

| Four-model scoring rule | Threshold | Correct enrolled turns | Rejected outsider turns with a roster | Mean of the two rates |
| --- | ---: | ---: | ---: | ---: |
| Mean cosine, portable default | 0.28 | 753/807 (93.31%) | 308/333 (92.49%) | 92.90% |
| Adaptive symmetric score normalization | 1.75 | 755/807 (93.56%) | 296/333 (88.89%) | 91.22% |
| Adaptive normalization and quality-aware logistic calibration | 0.75 | 766/807 (94.92%) | 316/333 (94.89%) | 94.91% |

At the historical calibrated operating point **17 of 333** outsider turns received a roster name. Across 1,230 turns, 1,145 labels matched exactly and 261 of 320 conversations had every label correct. These rates are an earlier embedding experiment. The AMI examples in this repository use predicted Nemotron boundaries, mixed headset audio, overlapping speech and brief interjections. The example player is a qualitative check on that harder input. [Recorded aggregate results](historical-verification.json)

## Thresholds and unknown speakers

A candidate must pass the score threshold and runner-up margin. The historical balanced operating points used margin zero. The deployment code also rejects numerical ties. Increase `score_threshold` or `min_margin` in the input model configuration to trade coverage for fewer names. Choose thresholds on separate labeled audio from your application and report both known-speaker accuracy and false naming of outsiders. A score of 0.75 in the calibrated backend is a logistic score, not a 75% probability. A cosine score of 0.28 belongs to a different scale.

A rejected turn is compared with earlier anonymous clusters in the same recording. The mean of the four turn-to-turn cosine scores is averaged over all members of each cluster. The best cluster is reused at a score of at least 0.275. An ambiguous or too-short turn without a reliable embedding gets a fresh anonymous label. The system never infers a name from being the only person left on the roster.

## Fit a calibration package for your own speakers

The historical cohort contains voice-derived vectors from the private experiment. The repository ships a portable cosine backend and a calibration recipe. The following workflow uses independent, locally authorized reference and query recordings. Simulate the intended enrollment lengths, microphone differences, positive trials and absent speakers. Reserve separate speakers for threshold selection and final evaluation.

1. Prepare fit-only episodes as JSONL. Use the same anonymous person identifier for the same speaker across fit episodes. Include more than 20 distinct unrelated enrollment speakers after excluding everyone in each fit episode. Each reference and query is a single-speaker clip, with separate recordings for same-speaker trials.
2. Run `python scripts/embed_calibration.py fit-episodes.jsonl weights/models.json fit-features` in the ASR environment on a GPU. Each episode's metadata contains reference and query speaker IDs, durations in seconds and the full list of speakers to exclude from its normalization cohort. The NPZ contains raw, pre-normalization vectors named `r34_refs`, `r34_query` and so forth.
3. Run `python scripts/fit_calibration.py fit-features my-calibration.npz`. Add an absolute `calibration` path to the model configuration. Exclude these voice-derived artifacts from public release unless their use and redistribution are authorized.
4. Tune the calibrated threshold on the reserved selection split. Freeze it before evaluating held-out speakers. A new cohort or changed encoder requires a new calibration and evaluation.

```jsonl
{"refs":[{"person":"P1","audio":"refs/p1.wav"},{"person":"P2","audio":"refs/p2.wav"}],"queries":[{"person":"P1","audio":"other-recording/p1.wav"},{"person":"P3","audio":"outsider/p3.wav"}]}
```

For each encoder, average its normalized enrollment vectors per fit speaker and normalize the resulting centroid. The 20 closest unrelated cohort centroids provide the reference-side and query-side means and standard deviations for adaptive symmetric normalization (standard deviations are floored at 0.0001). The logistic regressor uses 13 features: the normalized score and four symmetric statistics for each of duration, original embedding magnitude and cohort mean. The symmetric statistics are minimum, maximum, difference and ratio. Features are standardized on the fit split; the ratio denominator is floored at 0.001. Actual positives and negatives each contribute half of the training loss. Each encoder is fitted separately. Inference averages the four calibrated scalar outputs.

## Replay the original 440 trials

The repository includes the original 60 fit, 60 threshold-selection and 320 held-out episode recipes. Each recipe records the source clip IDs, exact enrollment crops, audio-rate conversion, gain, echo and noise parameters, seeds, inserted gaps and target alias labels. The 1,441 unique decoded source waveforms are identified by their SHA-256 digests. The replay uses the original digital-silence boundary finder. You can reconstruct the historical calibrated backend locally and then select it in the meeting annotation pipeline. [Trial manifest](../experiments/speaker-trials.jsonl) · [PCM checksums](../experiments/source-pcm-sha256.json)

Obtain the corresponding SLUE–VoxCeleb recordings through an authorized distribution and retain the original attribution. Each provided WAV/FLAC must be mono at 16 kHz and have the source ID as its filename stem. The replay checks the decoded little-endian 16-bit PCM against the manifest. For Parquet distributions with embedded audio, the optional extractor matches by waveform digest even if file names differ. [SLUE dataset card and upstream conditions](https://huggingface.co/datasets/asapp/slue) · [SLUE authors' toolkit](https://github.com/asappresearch/slue-toolkit)

```bash
# Optional when starting with local Parquet shards. Requires pyarrow.
.venv-asr/bin/python scripts/extract_study_clips.py /path/to/authorized-parquet study-audio
.venv-asr/bin/python scripts/replay_speaker_study.py fit study-audio weights/models.json runs/speaker-replay
.venv-asr/bin/python scripts/replay_speaker_study.py threshold study-audio weights/models.json runs/speaker-replay
.venv-asr/bin/python scripts/replay_speaker_study.py test study-audio weights/models.json runs/speaker-replay
```

The fit command writes `runs/speaker-replay/calibration.npz`; point the `calibration` key of your local model configuration at that file. Threshold selection reproduces the grid search on the second 60 episodes. The final test uses the frozen thresholds above. Replaying a split caches its four encoder outputs in the work directory. Use a new directory when changing the encoders. Keep locally generated speaker embeddings private. None of the AMI demo aliases is tied to a VoxCeleb identity.

## Continuous meeting check

For each predicted turn, intersect its full interval with human-annotated AMI word spans and sum each participant’s speech duration. A manual reference is usable when one participant contributes at least 0.4 seconds of speech and at least 80% of the total annotated speech duration in the turn. Other intervals are counted explicitly as ambiguous. This rule scores turns even when the verifier has too little uncontested audio to name anyone. It evaluates roster assignment on the selected excerpts; it does not measure word error rate, full diarization error or caption accuracy.

| Outcome | Public four-way cosine verifier | Reconstructed AS-Norm/QMF | Reconstructed AS-Norm/QMF |
| --- | ---: | ---: |
| Enrolled participant named correctly | 2 | 2 |
| Enrolled participant left anonymous | 0 | 0 |
| Enrolled participant given the wrong name | 0 | 0 |
| Unenrolled participant left anonymous | 5 | 5 |
| Unenrolled participant given a roster name | 0 | 0 |
| No sufficiently dominant human-annotated speaker | 18 | 18 |

The raw comparison gives the time and predicted name for every turn, so listeners can inspect false accepts, short replies and overlaps. The three crops share a meeting and were selected for variety before inference. [Cosine turn decisions](measurements/ami-names.json) · [QMF turn decisions](measurements/ami-calibrated-names.json) · [Calibrated meeting predictions](../examples/predictions-calibrated) · [Caption and word counts](measurements/ami-outputs.json)

```bash
.venv-asr/bin/python scripts/evaluate_ami.py ami_public_manual_1.6.2.zip examples examples/predictions runs/ami-manual-turns.json
```

## Calibration parity

Refitting the four branch calibrators from the original stored feature magnitudes and normalized vectors reproduced 766 of 807 correct enrolled turns and 316 of 333 correctly rejected outsider turns with a nonempty roster on the historical test. These are counts from matched held-out trials. [Parity receipt](measurements/historical-parity.json)

A second policy maximized correct enrolled names on the separate threshold-selection split subject to at least 98% correct outsider rejection there. The table shows its results on held-out voices. The 98% condition applies to the selection split; performance on new speakers can differ. The shipped defaults use the historical balanced settings.

| Backend | Strict threshold | Margin | Correct known | False outsider names |
| --- | ---: | ---: | ---: | ---: |
| cosine | 0.360 | 0.000 | 703/807 | 3/333 |
| qmf | -0.750 | 0.100 | 787/807 | 54/333 |

[Selection and held-out counts](measurements/cautious.json)
