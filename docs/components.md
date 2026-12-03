# Components, timing and output fields

| Stage | Checkpoint or implementation | Role |
| --- | --- | --- |
| Speech recognition | [NVIDIA Nemotron 3.5 Transcribe 30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/tree/c421d6acdb436edd7ae00565f6414631fb9bd56d) | Greedy transcription with speaker tags, word-timestamp logits and activity logits. The base is loaded directly. |
| Verification | [WeSpeaker model guide](https://github.com/wenet-e2e/wespeaker/blob/9fecd6cb4f47475d01761d87c826298dff4ef18c/docs/pretrained.md) | Three official ONNX backends and one PyTorch W2V-BERT verification backend. See the [experiment](speaker-verification.md). |
| Burst location | [Humaneness Ears Base and Medium](https://huggingface.co/laion/humaneness-ears-base-medium/tree/818506970d93c809a3295a0a02c40dee8ff2bfc3) | The `medium` weights, a 0.5 frame probability threshold and a 0.5 event threshold. |
| Caption backbone | [OpenMOSS MOSS-Audio-8B-Instruct](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-8B-Instruct/tree/d4dc5a6d8cd79b43dcd82884c75e303b1ecd016d) | One resident BF16 checkpoint for all three caption tasks. |
| General turn description | [Voice caption, director and vocal bursts adapter](https://huggingface.co/laion/moss-audio-8b-instruct-voice-caption-director-vocal-bursts/tree/94739d397a220552b2e3d6f316401e64d5b93d14) | General observation requested on the complete turn. The adapter's own direct-answer prefix and audio frontend are used. |
| Short director caption | [Dual-prompt director adapter](https://huggingface.co/laion/moss-audio-director-caption-dual-gemini/tree/42670457f83483296d3c5cc88619ff7c5bd25131) | Requests one short English performance direction per eligible segment. Time markers are disabled. |
| Short burst caption | [Dual-prompt burst adapter](https://huggingface.co/laion/moss-audio-burst-caption-dual-gemini/tree/66310672b3b9c1d1eb7a7584a4d5aadcaa6d6e1b) | Uses the released concise prompt with relative start and end times. Time markers are enabled. |

The downloader retrieves the upstream files and verifies the four separately distributed WeSpeaker binaries against SHA-256 digests. Upstream licenses and notices apply component by component. The AMI examples carry separate attribution. Model weights and calibration voice embeddings are installed independently of this source repository.

## Output schema

All public times are seconds from the beginning of the target recording. Uploading or sending audio to a hosted inference API is unnecessary. The local decoder converts supported WAV, FLAC, MP3 and Ogg sources to 16 kHz mono floating-point audio. Codec support depends on the system's libsndfile build.

| Field | Interpretation |
| --- | --- |
| `id`, `duration`, `roster` | Input key, decoded target duration and aliases eligible in this recording. |
| `words[]` | Spoken text, start, end, local ASR channel and analysis window. The pair of window and channel identifies a local diarization stream. |
| `diarization[]` | Activity intervals. More than one channel may be active at the same time. |
| `turns[]` | Turn times, the exact list of word indices and their bounding half-open range, general caption, caption status, speaker decision and sentence segments. Words from simultaneous speakers stay in separate streams. A pause exceeding two seconds or at least 350 ms of uninterrupted other-speaker-only activity in the gap starts a new turn. |
| `turns[].speaker` | Assigned alias or recording-local anonymous label, acceptance flag, score, optional runner-up margin and exact verification crop. The score units depend on the backend. |
| `turns[].segments[]` | Sentence boundaries, word indices, short direction and status. An unmergeable short segment keeps its words and has a null direction. |
| `events[]` | Burst start/end, MOSS context bounds, short caption and zero-based turn index or null for ambiguous/unattributed events. |
| `inline` | Human-readable turn headings and directions preceding the words. Timed bursts appear at their predicted positions. |
| `warnings` | Decoder length limits, unaligned speaker tags or text alignment problems. A valid JSON result may contain partial predictions. |

General and short captions each use one greedy decoding. A null caption, truncated generation or too-short segment is represented explicitly. The short descriptions can be wrong even when fluent. Terms such as age or gender presentation describe how the model interprets audible qualities and do not establish personal attributes.

## Long clips and overlap

Nemotron processes bounded windows (30 seconds by default). Near each internal boundary the pipeline looks for a low-energy 10 ms frame in the preceding second. The output keeps original time coordinates. A cut inside continuous speech can split a word or turn. Long-target burst detection uses 30-second windows with a two-second overlap and assigns each event midpoint to one window. Binary activity gaps of at most 60 ms are joined. A resulting region must intersect a detector proposal. A separate burst can exist without aligned text. For long recordings the burst captioner gets up to four seconds of extra audio on each side.

Full captions and sentence directions on a mixed channel can contain contributions from simultaneous speakers. Identity assignment uses only a stretch with one diarized channel active. A burst is attributed only when its midpoint lies inside one predicted turn and exactly one channel is active. The models provide neither source separation nor a guarantee that every real participant is recovered.
