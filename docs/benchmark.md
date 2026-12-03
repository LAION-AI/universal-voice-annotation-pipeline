# Throughput measurement

Measure one complete pass from audio files and enrollment references to final per-recording JSON. Use a fresh output directory for each setting. A run that resumes cached stages is tagged and has no end-to-end throughput figure.

```bash
.venv-asr/bin/python scripts/make_benchmark.py examples/manifest.jsonl benchmark.jsonl --repeats 2
for batch in 1 4; do
    .venv-asr/bin/python -m voice_annotation benchmark.jsonl weights/models.json "runs/batch-$batch" \
      --asr-python "$PWD/.venv-asr/bin/python" --moss-python "$PWD/.venv-moss/bin/python" \
      --batch "$batch" --group 3 --gpus 0
done
```

The timing manifest has **six rows and 130 seconds of target audio**, repeating three unique excerpts (65 seconds) twice under distinct IDs. Both batches process the same reference audio and decode every target. Reference embeddings can be reused inside each speaker worker. Repeated inputs are a performance workload, not six independent examples for a quality evaluation.

- **End-to-end speed** is target audio seconds divided by total wall seconds. Its numerical value is also audio hours processed per wall hour on that allocation.
- **Real-time factor** is total wall seconds divided by target audio seconds. Lower values are faster.
- **Stage wall time** includes interpreter startup, model initialization, CPU/GPU work, synchronization and saving the stage output. The enclosing process also times the final JSON assembly. Public weight downloads and software installation are outside the timed interval.
- **Warm processing time** in a worker receipt is measured after model initialization. The first group can include kernel warm-up. Later groups reuse the loaded models. The receipts also give peak memory allocated through PyTorch. ONNX CPU allocations and non-PyTorch memory are outside that metric.

Use a longer, representative mix of durations, roster sizes, overlaps and burst densities for capacity planning. A 65-second unique demo corpus has a high share of cold-start overhead. Decoder output lengths and the number of short and full captions affect throughput.

## Initial GPU pilot, December 3

Three distinct AMI targets (65.0 seconds total) were passed to the base transcriber and burst detector. One NVIDIA GH200 120 GB, BF16 model inference, PyTorch 2.9.1+cu128, batch cap four and a 100 padded-audio-second budget. Nemotron returned 182 aligned words and the frame/proposal detector returned 14 candidate intervals. These counts describe the models' outputs; the event count has not been graded by a listener.

| Stage | Model initialization | Processing three inputs after load | Audio seconds per processing second | Peak PyTorch allocation |
| --- | ---: | ---: | ---: | ---: |
| Nemotron ASR and word alignment | 174.06 s | 8.81 s | 7.38 | 62.41 GiB |
| Humaneness Ears Medium | 6.83 s | 0.37 s | 176.39 | 0.79 GiB |

Each processing time includes saving that stage's outputs. The pilot excludes speaker verification, MOSS captions and final assembly. An end-to-end cold run includes those stages and model loading. [ASR timing receipt](measurements/pilot/asr.json) · [Burst-detector timing receipt](measurements/pilot/ears.json)
