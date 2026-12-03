# Running at collection scale

Each stage processes the full manifest in bounded recording groups. A worker loads its stage's models once per process, writes each completed group's results atomically, and then advances. References can be reused across recordings within a worker. For a multi-GPU run use `--gpus 0,1,2,3`. These indices are relative to the parent CUDA allocation. Recordings are distributed by input order across workers. Shuffling a duration-sorted manifest can prevent one worker from receiving most of the long recordings.

## Memory and batching

ASR batches audio windows of similar duration and aligns each decoded text independently with the corresponding timestamp logits and activity mask. Humaneness Ears batches 30-second-or-shorter windows with true frame masks. For captions, **one MOSS backbone and all three adapters stay resident**. Work within each group is collected by adapter, sorted by duration, left-padded in text space and padded in mel space with true lengths. Each burst keeps its own relative times and time-marker prompts. One generated caption is requested per eligible task.

The speaker stage keeps all four encoders available. It shares filterbanks across the three ONNX networks and overlaps those CPU sessions with W2V-BERT inference on the GPU. The verification backend embeds each variable-length turn at its actual length, which preserves the statistics seen at calibration time. An LRU holds up to 256 enrollment clips per worker. The single-channel intervals are calculated once per recording. Anonymous clusters keep a running mean of their members’ normalized vectors. This gives the mean of the four branch cosines to the cluster members without allocating a square turn-by-turn similarity matrix. The ASR process exits before captioning starts, freeing its larger checkpoint. This also permits independent Transformers environments on one GPU.

| Option | Default | Effect |
| --- | ---: | --- |
| `--batch` | 4 | Maximum items in an ASR, burst-location or caption inference minibatch. |
| `--batch-seconds` | 100 | Padded audio budget. A batch of four 24-second inputs counts as 96 seconds. A single longer item can run alone. |
| `--group` | 8 | Target recordings collected for work scheduling and persisted before reading the next group. Reduce this for long files. |
| `--window` | 30 | Maximum ASR window in seconds, configurable from 5 to 45. |
| `--min-segment` | 2 | Minimum duration for a sentence direction, configurable from 1.5 to 2 seconds. |

A CUDA out-of-memory error on a minibatch causes the affected batch to be split recursively. An input that fails even alone raises an error with the failed stage visible in the log. Long files occupy decoded host memory per recording group, so choose a smaller group when processing hours-long inputs. File decoding, inter-stage JSON I/O, model loading and CPU execution are part of end-to-end wall time.

## Run state

`stages/{asr,ears,speakers,captions}/ID.json` holds intermediates. `predictions/ID.json` contains the joined result. `timing/` holds per-worker measurements and `run.json` holds the end-to-end wall-clock measurement. All devices synchronize before a stage timer is stopped. A resumed run is explicitly marked and has null throughput ratios. Use an empty output directory for a fresh benchmark.

Restart a failed run with the same command. A stage signature covers its worker settings, model configuration, source code and input names, sizes and modification times. Changed model settings, number of workers, manifest order or code require a fresh output directory. Keep model assets immutable while a run is in progress. For multiple concurrent invocations, assign separate output directories.

## Common diagnoses

- **No names returned.** Inspect the roster, verification crops, scores and margins in the JSON file. A short acknowledgment, overlapping talk or a wrong reference can leave every turn anonymous. Roster names and local ASR channels serve different purposes.
- **Words with no direction.** Short material can be merged only inside its speaker turn. A turn shorter than the minimum keeps its transcript and explicit status.
- **No burst detected.** A frame region must overlap an event proposal. Very quiet events can be missed. Nearby speech or background sounds can also cause false positives.
- **CUDA model or tokenizer import failure.** Check the two executable paths, CUDA-enabled PyTorch, matching TorchAudio build, staged model revisions and the installed Transformers versions. Download on a network-enabled host first if compute nodes have restricted egress.
