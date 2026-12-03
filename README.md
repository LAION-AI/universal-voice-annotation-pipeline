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

These are continuous headset-mix excerpts from one AMI meeting. Participant counts come from the human word annotations. Inference receives the audio and the supplied reference clips. The source annotations also make it possible to check where diarization merges two speakers or splits a short interjection. [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) · [Selection script](scripts/prepare_ami.py)

Each audio link has a transcript excerpt and its predicted director caption. Expand the example for the complete transcript, voice captions, segment directions and vocal bursts. Times are seconds from the start of the clip. Speaker names use the default four-model cosine verifier, and an anonymous label such as `Unknown 1` applies only within that recording.

### Two participants · 16 seconds

[Listen in the player](https://projects.laion.ai/universal-voice-annotation-pipeline/#meeting-2) · [MP3](examples/meeting-2.mp3) · [Prediction JSON](examples/predictions/meeting-2.json) · [Calibrated verifier JSON](examples/predictions-calibrated/meeting-2.json)

Reference audio was supplied for **Guest-B**.

> **0.00–3.76 s · Guest-B**
>
> Fine, am I supposed to be standing up there?
>
> *Director caption* — Ask with polite, slightly hesitant confusion and a rising question inflection.

<details>
<summary>Read all 5 predicted turns and 2 vocal bursts</summary>

**0.00–3.76 s · Guest-B**

*Voice caption* — A single speaker with a young-adult, feminine-coded vocal presentation speaks in a casual, conversational General American accent. The voice has a natural, balanced timbre with moderate warmth, clear oral resonance, and minimal roughness. The delivery is unhurried and relaxed, marked by a slight pause and a subtle, quiet chuckle between the initial acknowledgment and the subsequent question. The tone conveys mild confusion, amusement, and polite inquiry, sounding completely spontaneous and lived-in. The recording is clean with minimal room ambience.

- **0.00–3.76 s** · *Director caption* — Ask with polite, slightly hesitant confusion and a rising question inflection.
  <br>**Speech** — Fine, am I supposed to be standing up there?

**5.12–6.54 s · Guest-B**

*Voice caption* — A feminine-coded, young-adult speaker delivers a short instructional remark in British English with a calm, conversational tone. The voice is clear, bright, and well-balanced, centered in the mezzo-soprano register with prominent oral resonance and subtle head lift. Articulation is crisp and effortless, moving at a steady, natural tempo with smooth phrasing and no audible disfluency. The emotional state is neutral and task-focused, reflecting mild concentration and practical engagement without heightened arousal or dramatic inflection. The recording is technically clean and close-mic'd, with negligible background ambience and no non-speech vocal bursts.

- **5.12–6.54 s** · **Speech** — So we've got both of these clipped on.

**9.09–12.48 s · Unknown 1**

*Voice caption* — A brief, highly natural conversational exchange between two speakers with British English accents. The primary speaker presents a young-adult feminine-coded voice with a bright, clear, and slightly playful tone. The dialogue begins with a light, curious question delivered with rising intonation, followed by a brief, amused chuckle and a quick, casual confirmation. The pacing is brisk and spontaneous, with clean articulation and balanced oral resonance. The recording is clear with minimal background noise, capturing an authentic, unscripted moment of friendly banter.

- **9.09–12.48 s** · *Director caption* — Speak in a hushed, conspiratorial whisper with a quick giggle.
  <br>**Speech** — She gonna answer me or not, right? Both of them, okay?

**9.85–10.41 s · Unknown 2**

*Voice caption* — A single young-adult feminine-coded speaker delivers a brief, casual conversational agreement in General American English. The vocal delivery is natural, relaxed, and clear, featuring balanced oral and forward mask resonance with moderate brightness and healthy harmonicity. The pitch sits comfortably in a mezzo-soprano register with a subtle, friendly upward inflection on the final word. The pacing is standard and fluent, showing no audible disfluency or cognitive hesitation. The emotional tone is mildly positive, cooperative, and content, conveying simple agreement or acknowledgment. The recording is clean and dry with negligible background noise and balanced studio presence.

- **9.85–10.41 s** · **Speech** — Yeah, I've got,

**14.24–14.65 s · Unknown 3**

*Voice caption* — A single feminine-coded speaker, sounding like a young adult, utters a brief, quiet affirmative acknowledgment. The vocal delivery is soft, intimate, and slightly breathy, characterized by a gentle attack and a warm, balanced resonance centered in the oral and head cavities. The pitch is relatively restrained and low in arousal, conveying a calm, content, and slightly contemplative state. The recording is clean and dry with minimal background noise, capturing a natural, unforced conversational response.

- **14.24–14.65 s** · **Speech** — yes.

**Predicted vocal bursts**

| Time | Assigned speaker | Burst caption |
| --- | --- | --- |
| 10.38–11.64 s | Unattributed | Soft, quiet chuckle expressing mild amusement and relief. |
| 11.72–12.66 s | Unknown 1 | Soft, quiet chuckle blending naturally into amused conversational speech. |

</details>

### Three participants · 21 seconds

[Listen in the player](https://projects.laion.ai/universal-voice-annotation-pipeline/#meeting-3) · [MP3](examples/meeting-3.mp3) · [Prediction JSON](examples/predictions/meeting-3.json) · [Calibrated verifier JSON](examples/predictions-calibrated/meeting-3.json)

Reference audio was supplied for **Guest-B**.

> **17.95–21.00 s · Guest-B**
>
> And I get to do another fantastic Powerpoint presentation.
>
> *Director caption* — Speak with dry, deadpan British sarcasm and a flat pitch contour.

<details>
<summary>Read all 7 predicted turns and 6 vocal bursts</summary>

**0.34–2.90 s · Unknown 1**

*Voice caption* — A feminine-coded, young-adult speaker delivers a brief, polite conversational remark in British English. The voice is clear, bright, and resonant with balanced oral and mask placement, maintaining a warm and friendly tone. The delivery is brisk yet natural, characterized by an apologetic and slightly amused inflection as she acknowledges stepping on someone's territory. The recording is clean and well-balanced with minimal background noise, conveying high naturalness and genuine interpersonal engagement.

- **0.34–2.90 s** · *Director caption* — Apologize with a warm, self-effacing smile and brisk pace.
  <br>**Speech** — Produced. Sorry, I'm treading on your territory, Guy.

**0.83–1.26 s · Unknown 2**

*Voice caption* — Ahem

- **0.83–1.26 s** · **Speech** — Yeah,

**2.68–3.68 s · Unknown 3**

*Voice caption* — A single young-adult-sounding masculine-coded voice produces a brief, low-energy Japanese phrase followed by a soft, breathy chuckle. The vocal timbre is grounded in a baritone register with noticeable chest resonance, balanced warmth, and a slight natural grain. The delivery is casual, understated, and conversational, conveying mild amusement and relaxed contentment. The recording is clean and dry with minimal background noise, and the trailing chuckle blends organically into the end of the utterance.

- **2.68–3.68 s** · **Speech** — No, yeah,

**4.95–17.17 s · Guest-B**

*Voice caption* — A single speaker with a young-adult feminine-coded voice speaks in a natural, casual British English accent. The delivery is conversational, relaxed, and mildly contemplative, characterized by a moderate tempo, natural phrasing, and clear articulation. The vocal timbre is warm and balanced with predominantly oral and forward mask resonance, maintaining a low-to-moderate arousal level and neutral-to-content emotional valence. The speaker exhibits slight cognitive processing through natural hesitations and filler words ('um', 'right', 'I think'), but the overall flow remains smooth and coherent. The recording is clean with minimal room ambience, capturing an authentic, unscripted workplace or meeting wrap-up.

- **4.95–11.97 s** · *Director caption* — Conclude a meeting casually with a relaxed, matter-of-fact tone.
  <br>**Speech** — um, right, okay, we've got half an hour before the next meeting, so we're all gonna go off and do our individual things. Um,
- **13.17–17.17 s** · *Director caption* — Wrap up the meeting casually with a relaxed, conversational tone.
  <br>**Speech** — I think that's probably about it, and then we'll come back and meet again.

**17.37–17.91 s · Unknown 4**

*Voice caption* — Low Mumble

- **17.37–17.91 s** · **Speech** — yeah,

**17.95–21.00 s · Guest-B**

*Voice caption* — A feminine-coded, young-adult speaker delivers a short conversational phrase in British English with a warm, clear, and relaxed tone. The delivery is casual and lightly playful, featuring moderate tempo, natural phrasing, and clear articulation. A subtle, soft chuckle is embedded mid-utterance, enhancing the genuine, cheerful, and contented mood. The recording is clean and dry with minimal background noise.

- **17.95–21.00 s** · *Director caption* — Speak with dry, deadpan British sarcasm and a flat pitch contour.
  <br>**Speech** — And I get to do another fantastic Powerpoint presentation.

**20.83–21.00 s · Unknown 5**

*Voice caption* — Ahem

- **20.83–21.00 s** · **Speech** — s.

**Predicted vocal bursts**

| Time | Assigned speaker | Burst caption |
| --- | --- | --- |
| 0.84–1.08 s | Unknown 2 | Brief, quiet nasal snort of suppressed amusement. |
| 2.68–4.96 s | Unattributed | Light, breathy, multi-pulse giggle bubbling up naturally after playful apology. |
| 10.92–11.06 s | Unattributed | Brief audible nasal inhalation occurring during conversational pause. |
| 11.20–11.24 s | Unattributed | Brief low pitched nasal hesitation hum bridging conversational clauses. |
| 11.60–11.62 s | Guest-B | Brief low pitched nasal hesitation hum bridging conversational pauses. |
| 17.26–17.80 s | Unknown 4 | Quiet, low-pitched affirmative grunt from secondary speaker. |

</details>

### Four participants · 28 seconds

[Listen in the player](https://projects.laion.ai/universal-voice-annotation-pipeline/#meeting-4) · [MP3](examples/meeting-4.mp3) · [Prediction JSON](examples/predictions/meeting-4.json) · [Calibrated verifier JSON](examples/predictions-calibrated/meeting-4.json)

Reference audio was supplied for **Guest-A** and **Guest-B**.

> **6.54–11.74 s · Unknown 1**
>
> Please, please leave me a space at the bottom. I'm little and I want to be standing on a chair.
>
> *Director caption* — Speak with a polite, slightly self-deprecating British lilt and a soft giggle.

<details>
<summary>Read all 13 predicted turns and 6 vocal bursts</summary>

**0.08–1.24 s · Unknown 3**

*Voice caption* — A feminine-coded, young-adult speaker delivers a brief, polite conversational exchange in General American English. The timbre is clean, bright, and forward with prominent oral and mask resonance, supported by a healthy periodic tone and minimal roughness. The delivery is brisk yet clear, moving smoothly through two short phrases with a friendly, cooperative stance and a mild upward inflection of gratitude. The recording is studio-clean with virtually no background noise or audible non-verbal vocal bursts.

- **0.08–1.24 s** · **Speech** — Okay, thank you,

**1.12–6.67 s · Unknown 4**

*Voice caption* — A masculine-coded young adult speaker delivers a very quiet, fragmented, and weary utterance in English with a General American accent. The voice is characterized by low pitch, prominent chest and throat resonance, and a breathy, half-whispered quality with noticeable vocal fry. The delivery is slow, hesitant, and low in arousal, conveying fatigue, mild confusion, and quiet contemplation. The recording is close-mic'd with minimal background noise, capturing natural breathing and subtle mouth sounds that blend seamlessly into the sparse speech.

- **1.12–6.67 s** · *Director caption* — Mutter quietly in a tired, low-energy baritonal register.
  <br>**Speech** — Thank you. Okay, sorry,

**3.92–4.72 s · Unknown 5**

*Voice caption* — A single young-adult to mature masculine-coded speaker delivers a brief, casual conversational acknowledgment in General American English. The vocal delivery is relaxed and low-key, characterized by a baritone register with balanced chest and oral resonance. The timbre is warm and slightly grainy with natural vocal fry at the phrase endings, maintaining a low-to-moderate arousal level and neutral-to-content emotional valence. Articulation is casual and slightly softened, with a gentle attack and natural conversational pacing. The recording is clean with minimal room ambience, capturing an authentic, unforced interpersonal response.

- **3.92–4.72 s** · **Speech** — Yeah, I've

**6.54–11.74 s · Unknown 1**

*Voice caption* — A young adult feminine-coded speaker delivers a casual, lighthearted request in British English with a conversational, playful tone. The voice is clear, bright, and resonant with predominantly oral and forward mask placement, maintaining a warm and approachable timbre. The delivery is brisk yet natural, featuring a slight self-deprecating chuckle after explaining her height, which seamlessly integrates into the ongoing speech. The recording is clean and well-balanced with minimal background noise.

- **6.54–11.74 s** · *Director caption* — Speak with a polite, slightly self-deprecating British lilt and a soft giggle.
  <br>**Speech** — Please, please leave me a space at the bottom. I'm little and I want to be standing on a chair.

**7.03–7.24 s · Unknown 6**

*Voice caption* — Soft Hum

- **7.03–7.24 s** · **Speech** — it's

**7.44–9.75 s · Unknown 7**

*Voice caption* — A feminine-coded, young-adult speaker delivers a short, casual remark in British English with a light, conversational tone. The voice is clear, bright, and forward in oral and mask resonance, maintaining a relaxed, slightly playful cadence. The delivery is unhurried and natural, punctuated by a soft, breathy chuckle following the phrase 'I'm little', which blends seamlessly into the surrounding speech. The recording is clean and dry with minimal background noise, conveying an authentic, spontaneous, and mildly amused interaction.

- **7.44–9.75 s** · *Director caption* — Speak in a relaxed, casual tone with a slight self-deprecating chuckle.
  <br>**Speech** — got one, oh right, yeah,

**11.74–17.51 s · Unknown 2**

*Voice caption* — A casual, multi-speaker conversational exchange between two young-adult-sounding speakers with British English accents. The primary speaker presents a masculine-coded, baritone register with balanced warmth and natural oral-chest resonance, speaking in an easygoing, collaborative tone. The second speaker, presenting a feminine-coded, higher-pitched voice, interjects with a brief, amused chuckle and a cheerful, cooperative response. The pacing is natural and conversational, with clear articulation, moderate dynamic range, and low cognitive friction. The recording is clean with minimal room ambience, conveying high spontaneous genuineness and seamless vocal burst integration.

- **11.74–17.51 s** · *Director caption* — Speak in a relaxed, casual bar voice with a warm smile.
  <br>**Speech** — well, since you guys have chosen your ones, I wanted to do. I wanted to maybe do something a bit random.

**13.44–14.40 s · Unknown 8**

*Voice caption* — A single young-adult-sounding masculine-coded speaker delivers a brief, reflective fragment in General American English. The vocal delivery is grounded in a comfortable baritone register with balanced chest and oral resonance, moderate warmth, and a clean, natural periodic tone. The tempo is steady and conversational, with clear articulation and a slight downward melodic cadence toward the end of the phrase. The emotional tone is neutral to mildly contemplative, showing low arousal and steady composure without notable tension or disfluency. The recording is technically clean with minimal background interference, capturing a natural, spontaneous conversational moment.

- **13.44–14.40 s** · **Speech** — on.

**15.93–17.26 s · Unknown 9**

*Voice caption* — A single young-adult-sounding masculine-coded voice speaks in a casual, conversational American English accent. The vocal delivery is natural, relaxed, and slightly amused, characterized by a warm baritone register with balanced chest and oral resonance. The tempo is brisk yet comfortable, with clear articulation and a subtle smile audible in the phonation. The recording is clean and dry with minimal background noise, capturing an authentic, spontaneous conversational moment without any distinct non-speech vocal bursts.

- **15.93–17.26 s** · **Speech** — You didn't pick a

**21.44–24.13 s · Unknown 2**

*Voice caption* — A young adult masculine-coded speaker delivers a casual, self-deprecating remark in British English with a conversational, relaxed tone. The voice possesses a warm, balanced resonance with moderate pitch range and natural pacing. The delivery is lighthearted and mildly amused, concluding with a soft, breathy chuckle that blends seamlessly into the final word.

- **21.44–24.13 s** · *Director caption* — Admit self-deprecatingly with a wry, resigned cadence.
  <br>**Speech** — And also my drawing skill isn't that great. So yeah.

**22.40–23.36 s · Unknown 10**

*Voice caption* — A single young-adult to mature masculine-coded speaker delivers a brief, incomplete phrase in General American English with a calm, conversational, and slightly contemplative tone. The vocal timbre is grounded in a baritone register with balanced chest and oral resonance, moderate warmth, and a clean harmonic profile showing minimal roughness. The delivery is steady and unhurried at a standard conversational tempo, with clear articulation and natural phrasing that trails off slightly at the end. The emotional state is neutral to mildly reflective, showing low arousal and steady valence without noticeable tension or volatility. The recording is technically clean and close-mic'd with negligible background noise, presenting a highly genuine, unforced spoken fragment.

- **22.40–23.36 s** · **Speech** — dominant.

**23.85–26.86 s · Guest-B**

*Voice caption* — A single speaker with a young-adult feminine-coded voice speaks in a casual, conversational British English accent. The vocal delivery is natural, clear, and slightly playful, carrying an undercurrent of mild self-deprecating amusement and modest pride. The timbre is clean and balanced, featuring moderate oral and mask resonance with healthy harmonicity and minimal roughness. The tempo is steady and conversational, with smooth phrasing and clear articulation. A subtle, soft chuckle is naturally integrated into the pause before the final filler word, enhancing the spontaneous and genuine feel of the utterance. The recording is clean with very low background noise and good professional clarity.

- **23.85–26.86 s** · *Director caption* — Deliver with dry, deadpan sarcasm and a trailing hesitation.
  <br>**Speech** — well, as you can see, the quality of the work today is um.

**26.80–28.00 s · Unknown 1**

*Voice caption* — A single young-adult to mature masculine-coded speaker delivers a brief, highly positive evaluative statement in standard British English. The voice is warm, resonant, and balanced with clear oral and chest resonance, maintaining a smooth, fluent cadence without disfluencies. The delivery is conversational yet articulate, projecting genuine enthusiasm, optimism, and appreciative interest. Pitch and dynamic contours are moderately expressive, rising slightly on the superlative to emphasize strong approval before settling cleanly. The recording is studio-clean with virtually no background noise or room reverberation.

- **26.80–28.00 s** · **Speech** — I think it's outstandingly good.

**Predicted vocal bursts**

| Time | Assigned speaker | Burst caption |
| --- | --- | --- |
| 3.48–4.06 s | Unattributed | Low pitched, breathy vocalized groan of mild exasperation. |
| 8.58–9.86 s | Unknown 7 | Soft breathy giggle bubbling up during playful teasing speech. |
| 14.30–15.66 s | Unknown 2 | Soft, breathy giggle bubbling up in response to playful teasing. |
| 23.54–24.12 s | Unknown 2 | Brief, quiet chuckle blending smoothly into playful teasing speech. |
| 25.02–25.22 s | Unattributed | Brief, low-pitched affirmative grunt acknowledging partner's comment. |
| 25.42–25.44 s | Guest-B | Brief low pitched affirmative grunt acknowledging partner's comment. |

</details>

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
