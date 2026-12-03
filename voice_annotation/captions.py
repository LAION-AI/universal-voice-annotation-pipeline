from collections import defaultdict
from io import BytesIO
import importlib.util
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from .core import RATE, adaptive, audio, batches, cache_file, load

GENERAL = "Write a concise English description of the audible voice in this turn. Describe timbre, apparent age and gender presentation where audible, emotion and speaking style. Use one or two sentences on the sound of the voice. Omit language identification, story, setting, and recording commentary."
DIRECTION = "Write one concise director-style sentence in English, six to twelve words. Describe the audible emotion and how to deliver the line through pace, pauses, emphasis or rhythm. Omit age, gender, timbre and quoted dialogue."
EXCLUDE = "male female masculine feminine woman man elderly teenage timbre baritone soprano".split()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


class Captioner:
    def __init__(self, cfg):
        full = Path(cfg["full"])
        sys.path[:0] = [str(full), str(full / "upstream")]
        api = module("voice_annotation_full_model", full / "inference.py")
        self.cap = api.Captioner(cfg["moss"], str(full), "cuda:0")
        # inputs() prepares features; collate on the host before a single transfer.
        self.cap.device = torch.device("cpu")
        self.model = self.cap.model
        for name in ("director", "burst"):
            self.model.load_adapter(cfg[name], adapter_name=name, is_trainable=False)
        from src.processing_moss_audio import MossAudioProcessor

        self.burst_processor = MossAudioProcessor(
            self.cap.tokenizer, enable_time_marker=True
        )
        self.burst_prompt = module(
            "voice_annotation_burst_prompt", Path(cfg["burst"]) / "inference.py"
        ).burst_concise_prompt
        self.tokenizer = self.cap.tokenizer
        self.no_think = [
            [self.tokenizer.convert_tokens_to_ids(v)] for v in ("<think>", "</think>")
        ]
        self.no_identity = [
            list(x)
            for x in sorted(
                {
                    tuple(self.tokenizer.encode(p + v, add_special_tokens=False))
                    for w in EXCLUDE
                    for v in (w, w.title())
                    for p in ("", " ")
                }
            )
            if x
        ]

    @torch.inference_mode()
    def infer(self, group):
        kind = group[0][0]
        items = []
        for _, _, _, wave, prompt in group:
            if kind == "full":
                f = BytesIO()
                sf.write(f, wave, RATE, format="WAV", subtype="PCM_16")
                f.seek(0)
                data = self.cap.inputs(f, prompt)
            else:
                proc = self.burst_processor if kind == "burst" else self.cap.processor
                data = proc(text=prompt, audios=[wave], return_tensors="pt")
                data["audio_input_mask"] = data["input_ids"] == proc.audio_token_id
            items.append(data)
        width = max(d["input_ids"].shape[-1] for d in items)
        frames = max(d["audio_data"].shape[-1] for d in items)
        pad = self.tokenizer.pad_token_id
        inputs = {}
        for field in ("input_ids", "attention_mask", "audio_input_mask"):
            inputs[field] = torch.cat(
                [
                    F.pad(
                        d[field].cpu(),
                        (width - d[field].shape[-1], 0),
                        value=pad if field == "input_ids" else 0,
                    )
                    for d in items
                ]
            ).cuda()
        inputs["audio_data"] = torch.cat(
            [
                F.pad(d["audio_data"].cpu(), (0, frames - d["audio_data"].shape[-1]))
                for d in items
            ]
        ).to("cuda", self.cap.dtype)
        inputs["audio_data_seqlens"] = torch.cat(
            [d["audio_data_seqlens"].cpu() for d in items]
        ).cuda()
        budget = 256 if kind == "full" else 64
        if width + budget > 8192:
            raise ValueError("Caption context exceeds 8192 tokens")
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        seq = self.model.base_model.model.generate(
            **inputs,
            max_new_tokens=budget,
            use_cache=True,
            do_sample=False,
            num_beams=1,
            eos_token_id=eos,
            pad_token_id=pad,
            bad_words_ids=self.no_think
            + (self.no_identity if kind == "director" else []),
        )
        out = []
        for ids in seq[:, width:].tolist():
            finished = eos in ids
            text = self.tokenizer.decode(
                ids[: ids.index(eos)] if finished else ids, skip_special_tokens=True
            ).strip()
            out.append(
                dict(
                    caption=text or None,
                    caption_status="ok"
                    if text and finished
                    else "empty"
                    if not text
                    else "token_limit",
                )
            )
        return out

    def process(self, rows, args):
        tasks = defaultdict(list)
        result = {}
        for row in rows:
            key = row["id"]
            x = audio(row["audio"])
            asr = load(cache_file(args.out, "asr", key))
            turns = asr["turns"]
            events = load(cache_file(args.out, "ears", key))
            result[key] = dict(turns=turns, events=events)
            for i, t in enumerate(turns):
                a, b = (round(t[k] * RATE) for k in ("start", "end"))
                if b - a < 1600:
                    t.update(caption=None, caption_status="too_short")
                else:
                    tasks["full"].append(("full", key, t, x[a:b], GENERAL))
                for j, s in enumerate(t["segments"]):
                    if s.get("caption_status") == "too_short":
                        continue
                    a, b = (round(s[k] * RATE) for k in ("start", "end"))
                    tasks["director"].append(("director", key, s, x[a:b], DIRECTION))
            for e in events:
                a, b = (round(e[k] * RATE) for k in ("start", "end"))
                lo, hi = (
                    (0, len(x))
                    if len(x) <= 30 * RATE
                    else (max(0, a - 4 * RATE), min(len(x), b + 4 * RATE))
                )
                e["context"] = [lo / RATE, hi / RATE]
                tasks["burst"].append(
                    (
                        "burst",
                        key,
                        e,
                        x[lo:hi],
                        self.burst_prompt((a - lo) / RATE, (b - lo) / RATE),
                    )
                )
        for kind, items in tasks.items():
            self.model.set_adapter("default" if kind == "full" else kind)
            for group in batches(
                items, lambda t: len(t[3]) / RATE, args.batch, args.batch_seconds
            ):
                predictions = adaptive(self.infer, group)
                for task, out in zip(group, predictions, strict=True):
                    task[2].update(out)
        return result
