import re
import torch
from .core import RATE, adaptive, audio, batches, chunks, turns

PROMPT = "Transcribe this audio with punctuation and capitalization. Include all spoken words and verbal fillers. Write numbers in their standard written form. Put speaker tags <spk:0> <spk:1> <spk:2> <spk:3> on the transcription."


class Transcriber:
    def __init__(self, cfg):
        from transformers import AutoProcessor, AutoModelForMultimodalLM

        self.proc = AutoProcessor.from_pretrained(
            cfg["nemotron"], local_files_only=True
        )
        self.model = AutoModelForMultimodalLM.from_pretrained(
            cfg["nemotron"],
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            local_files_only=True,
        ).eval()
        self.model.model.language_model.set_experts_implementation("grouped_mm")
        self.proc.tokenizer.padding_side = "left"

    @torch.inference_mode()
    def infer(self, group):
        p = self.proc
        d = p.apply_transcription_request(
            [v[-1] for v in group], prompt=PROMPT, processor_kwargs={"padding": True}
        ).to("cuda:0")
        o = self.model.generate(
            **d, max_new_tokens=1536, return_word_timestamp_logits=True, do_sample=False
        )
        out = []
        for i, (key, ix, offset, wave) in enumerate(group):
            seq = o.sequences[i, d.input_ids.shape[1] :]
            text = p.tokenizer.decode(seq, skip_special_tokens=False)
            spoken = re.sub(r"<(?:sty|ev):[^<>]*>", " ", text, flags=re.I)
            errors = []
            n = len(wave) / RATE
            if len(seq) >= 1536 and not (seq == p.tokenizer.eos_token_id).any():
                errors.append("token_limit")
            try:
                obj = p.align_word_timestamps(
                    [spoken],
                    o.word_timestamp_logits[i : i + 1],
                    d.input_features_mask[i : i + 1],
                    o.speaker_logits[i : i + 1],
                )[0]
            except ValueError as exc:
                obj = dict(chunks=[], diarization=[], failed_speakers=[])
                errors.append("alignment: " + str(exc))

            def times(pair):
                return [
                    round(offset / RATE + min(n, max(0.0, float(x))), 4) for x in pair
                ]

            words = []
            for w in obj["chunks"]:
                a, b = times(w["timestamp"])
                if b > a and w["text"].strip():
                    words.append(
                        dict(
                            text=w["text"],
                            start=a,
                            end=b,
                            channel=w.get("speaker"),
                            window=ix,
                        )
                    )
            mapping = obj.get("speaker_tag_to_diarization_speaker") or {}

            def channel(raw):
                pairs = (
                    mapping.items() if isinstance(mapping, dict) else enumerate(mapping)
                )
                return next(
                    (tag for tag, diar in pairs if diar == raw), -(int(raw) + 1)
                )

            diar = [
                dict(
                    channel=channel(v["speaker"]),
                    window=ix,
                    start=times(v["timestamp"])[0],
                    end=times(v["timestamp"])[1],
                )
                for v in obj["diarization"]
            ]
            if obj["failed_speakers"]:
                errors.append("unaligned speaker tags: " + str(obj["failed_speakers"]))
            out.append((key, ix, words, diar, errors))
        return out

    def process(self, rows, args):
        work = []
        data = {}
        for row in rows:
            x = audio(row["audio"])
            key = row["id"]
            data[key] = dict(
                duration=len(x) / RATE, words=[], diarization=[], warnings=[]
            )
            for i, (a, b) in enumerate(chunks(x, args.window)):
                work.append((key, i, a, x[a:b]))
        predictions = []
        for batch in batches(
            work, lambda v: len(v[-1]) / RATE, args.batch, args.batch_seconds
        ):
            predictions.extend(adaptive(self.infer, batch))
        for key, ix, words, diar, issues in sorted(
            predictions, key=lambda v: (v[0], v[1])
        ):
            out = data[key]
            out["words"] += words
            out["diarization"] += diar
            out["warnings"] += issues
        for out in data.values():
            out["turns"] = turns(out["words"], args.min_segment, out["diarization"])
        return data
