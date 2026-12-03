# Universal Voice Annotation Pipeline

Turn a collection of recordings into **time-aligned transcripts with optional speaker names and English performance captions**. Supply a short reference recording for each person you want the system to recognize. A turn that fails verification keeps an anonymous label such as `Unknown 1`. You can also run the entire pipeline with an empty roster.

The transcriber is the unmodified NVIDIA Nemotron 3.5 Transcribe 30B-A4B checkpoint. Four WeSpeaker encoders handle identity. Humaneness Ears Medium locates vocal bursts. Three task-specific adapters on a shared MOSS-Audio-8B-Instruct generate the descriptions. This modular pipeline gives researchers a baseline to compare with a single expressive ASR fine-tune.

| What you need | Where to go |
| --- | --- |
| Listen to real conversations with two, three or four participants | [Open the listening gallery](https://laion-ai.github.io/universal-voice-annotation-pipeline/) · [Examples and source intervals](examples/source.json) · [Audio credits](examples/ATTRIBUTION.md) |
| Run your own audio on one GPU or several | [Quick start](#quick-start) · [Batching and resumability](docs/operation.md) |
| Understand how the roster, rejection and recurring unknowns work | [Speaker verification and the 320-conversation experiment](docs/speaker-verification.md) |
| Look up a model revision, audio format or output field | [Components and outputs](docs/components.md) · [Pinned downloader](scripts/fetch_models.py) |
| Repeat the throughput experiment | [Benchmark protocol](docs/benchmark.md) |

## Listen to the meeting examples

[Open the listening gallery](https://laion-ai.github.io/universal-voice-annotation-pipeline/) for the target audio, reference players and timestamped predictions. The [standalone HTML download](https://raw.githubusercontent.com/LAION-AI/universal-voice-annotation-pipeline/main/docs/index.html) embeds the MP3s for offline listening. The [alignment files](examples/alignment) preserve the observed ASR channels, words and detector events independently of speaker naming.

| Real meeting excerpt | Listen | Enrollment roster from a separate session |
| --- | --- | --- |
| Two participants, 16 s | [Play MP3](examples/meeting-2.mp3) | Guest-B |
| Three participants, 21 s | [Play MP3](examples/meeting-3.mp3) | Guest-B |
| Four participants, 28 s | [Play MP3](examples/meeting-4.mp3) | Guest-A and Guest-B |

These are continuous headset-mix excerpts from one AMI meeting. Participant counts come from the human word annotations. Inference receives the audio and the supplied reference clips. The source annotations also make it possible to check where diarization merges two speakers or splits a short interjection. [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) · [Selection script](scripts/prepare_ami.py)

## What the models returned on the three meetings

These are outputs of the complete public cosine configuration. A named turn passed enrollment verification. An anonymous turn can represent an unenrolled guest, an uncertain comparison, or a turn too short to verify. The linked JSON preserves the score, comparison crop and caption status. A short interjection stays in the transcript even when it receives no separate direction.

| Excerpt and full JSON | Words | Turns | Named turns | General captions | Short directions | Short burst captions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [meeting-2](examples/predictions/meeting-2.json) | 32 | 5 | 2 | 5 | 2 | 2 |
| [meeting-3](examples/predictions/meeting-3.json) | 60 | 7 | 2 | 7 | 4 | 6 |
| [meeting-4](examples/predictions/meeting-4.json) | 90 | 13 | 1 | 13 | 6 | 6 |

Of the 25 predicted turns, 18 lacked a dominant manually annotated speaker under the rule below. The [manual-annotation comparison](docs/speaker-verification.md#continuous-meeting-check) separates correctly named, falsely named and anonymous turns. The excerpts all come from one meeting.

## Quick start

Use a Linux CUDA machine with BF16 support, compatible PyTorch and TorchAudio builds, Git, and enough disk space for the upstream models. The system uses two Python environments because the Nemotron and MOSS model implementations were validated against different Transformers versions. Replace `python3` below with the interpreter for your CUDA platform. Install a matching CUDA build of PyTorch and TorchAudio using your site's package index if necessary.

```bash
git clone https://github.com/LAION-AI/universal-voice-annotation-pipeline.git
cd universal-voice-annotation-pipeline
python3 -m venv .venv-asr
python3 -m venv .venv-moss
.venv-asr/bin/python -m pip install -r requirements-asr.txt -e .
.venv-moss/bin/python -m pip install -r requirements-captions.txt -e .
.venv-asr/bin/python scripts/fetch_models.py weights
.venv-asr/bin/python -m voice_annotation examples/manifest.jsonl weights/models.json runs/ami \
    --asr-python "$PWD/.venv-asr/bin/python" --moss-python "$PWD/.venv-moss/bin/python" \
    --gpus 0 --batch 4 --batch-seconds 100
```

Open `runs/ami/predictions/meeting-3.json`. Read `inline` for the transcript with directions. Use `words` for word-level times, `turns` for speaker decisions, bounds and captions, and `events` for precise burst intervals and descriptions. `run.json` records timing. The input FLACs are the files used for inference. The MP3s are listening copies.

## Bring your own recordings

Create a UTF-8 JSONL manifest. Each record needs a unique ID and an audio file. Paths are relative to the manifest. Each roster entry maps an alias to one clean reference clip containing that speaker. Use an alias consented to for your use case. An excerpt from another recording and at least five seconds of clearly audible speech usually give the verifier a more informative comparison. The input validator accepts 1–30 seconds of enrollment audio.

```jsonl
{"id":"conversation-a","audio":"audio/meeting.flac","roster":{"Guest-A":"references/a.wav","Guest-B":"references/b.wav"}}
{"id":"conversation-b","audio":"audio/interview.wav","roster":{}}
```

## How one recording is annotated

1. **Transcribe and diarize.** Nemotron predicts the words and speaker activity. The alignment head places each word on the input timeline. The output retains warnings for truncated text or alignment failure.
2. **Verify each proposed speaker turn.** The pipeline compares the longest sufficiently clear single-speaker portion with the enrolled voices. Three ResNets and a W2V-BERT branch contribute equal votes. Uncertain comparisons and very short turns can remain anonymous.
3. **Describe the voice and delivery.** The general caption describes the turn's audible timbre, apparent age and gender presentation where discernible, emotion, and style. These are perceptual model descriptions. Sentence-level captions focus on how the line is delivered. Short sentences can be combined with adjacent speech from the same turn to reach the default two-second minimum.
4. **Describe vocal bursts.** Frame-level evidence and event proposals identify candidate intervals. The burst adapter receives audio with surrounding context and an explicit timed interval. An event with ambiguous speaker activity remains unattributed.
5. **Write a common timeline.** Each recording produces one JSON result, including an inline reading view. Stage outputs retain enough detail to inspect a mistaken label, timing error or caption independently.

The public model configuration starts with the four-way cosine ensemble. The 440 original trial recipes and PCM checksums let you reconstruct the stronger AS-Norm/QMF backend from authorized SLUE source audio. The historical comparison, the operating thresholds and limitations on transferring the results to continuous meetings are documented separately. [Speaker-verification results](docs/speaker-verification.md)

## Measured end-to-end throughput

Six records with 130 seconds of target audio were processed from disk to complete predictions, including initialization, verification, all captions and final assembly. Each setting occupied one NVIDIA GH200 120 GB. The three unique meetings were repeated twice.

| Batch cap | Wall time | Audio hours per wall hour |
| ---: | ---: | ---: |
| 1 | 746.92 s | 0.174 |
| 4 | 466.92 s | 0.278 |

The [stage measurements](docs/benchmark.md#complete-gpu-runs) show cold loading, warm processing and peak GPU memory. The [calibrated predictions](examples/predictions-calibrated) use the historical quality-aware verifier rebuilt from the released trial recipes and locally held source audio.
