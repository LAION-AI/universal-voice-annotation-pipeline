"""Stage 5: Acoustic Scene Graph (`laion/acoustic-scene-graph`) & Multi-Track Speaker Reconciliation.

Integrates LAION's 9.05B mono Acoustic Scene Graph model (`laion/acoustic-scene-graph`, native 32 kHz
`SpatialCueBranch`) with Stages 1–4 (`Nemotron-3.5 DoRA-128 v3 + EARS-Medium + PyAnnote 3.1 + Round-4 C4`):

  1. Grounded Scene-Graph Extraction (`run_acoustic_scene_graph`):
       - Passes Stage 1–4 globally diarized speech turns (`speech_turns`) directly into
         `laion/acoustic-scene-graph` (with `include_asr=False`) on the native high-sample-rate audio
         (preserving 8–16 kHz air-absorption & 20–80 Hz proximity cues for `SpatialCueBranch`).
       - Predicts timestamped `sfx`, `music`, and `speech` events with 4 physical/production
         `acoustic_regime` classes (`close`, `room`, `distant`, `non_diegetic`), radial `motion`
         (`stationary`, `approaching`, `receding`, `passing_by`, `n/a`), and directed semantic,
         causal, and relative-loudness (`-3..+3`) `relations`.
       - Supports local `transformers` (`bfloat16` GPU or `float32` CPU), remote SGLang/vLLM
         endpoints, or precomputed JSON (`--scene-graph-json`).

  2. Exact Temporal-Overlap Reconciliation (`reconcile_scene_graph_with_speech`):
       - Works seamlessly whether Acoustic Scene Graph received injected `speech_turns` OR ran
         completely standalone with its own coarse speaker IDs (`S1..S8`).
       - Matches every ASG `speech` event to authoritative Nemotron DoRA-128 v3 + C4 turns
         (`SPK_T000..`) or EARS-verified vocal bursts (`VB_000..`) via temporal overlap +
         inferred speaker-identity affinity.
       - Transfers physical `acoustic_regime` (distance/proximity) and radial `motion` onto the
         authoritative DoRA-v3 speech turns and speakers, while keeping DoRA-v3's verbatim words,
         word timestamps, `[FULL CAPTION]` speaker profiles, `[SEGMENT CAPTION]` directed captions,
         and EARS-verified `[VOCAL BURST]` tags as the single source of truth for speech.
       - Deduplicates short ASG `sfx` human-vocalization events (laughs, sighs, coughs, etc.) that
         duplicate EARS-verified vocal bursts, folding their spatial metadata & graph edges cleanly
         onto the corresponding `VB_*` node.
       - Preserves unmatched distant background speech / crowd murmurs as `BG_SPK_*` nodes so zero
         graph information is silently discarded.
       - Remaps all directed `relations` (`E<a> -> E<b>`) onto canonical unified track node IDs
         (`SPK_T*`, `VB_*`, `SFX_*`, `MUS_*`, `BG_SPK_*`) and resolves inline generic speaker tags
         (`S1`, `voice(S2)`) inside `relationship_caption` to global speaker labels (`Speaker 3`,
         or enrollment roster names like `Alice`), retaining `raw_relationship_caption` for auditability.
"""
from __future__ import annotations

import gc
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

DEFAULT_SCENE_GRAPH_MODEL = "laion/acoustic-scene-graph"

VALID_REGIMES = ("close", "room", "distant", "non_diegetic")
VALID_MOTIONS = ("stationary", "approaching", "receding", "passing_by", "n/a")

# Human non-speech vocalization keywords used to deduplicate ASG `sfx` vs EARS-verified `VB_*` bursts
HUMAN_VOCAL_SFX_RE = re.compile(
    r"\b("
    r"laugh\w*|chuckl\w*|giggl\w*|snicker\w*|cackl\w*|"
    r"sigh\w*|gasp\w*|pant\w*|exhal\w*|inhal\w*|breath\w*|"
    r"sob\w*|weep\w*|cry\w*|whimper\w*|sniffl?\w*|"
    r"cough\w*|sneez\w*|throat[\s-]*clear\w*|clear\w*\s+throat|"
    r"groan\w*|moan\w*|grunt\w*|yawn\w*|hum\w*|shriek\w*|scream\w*"
    r")\b",
    re.I,
)

# Phrases inside an ASG `relationship_caption` that explicitly assert temporal simultaneity/overlap.
# Used by Pass 3 temporal-consistency validation to filter rare ASG hallucinated overlap edges
# when reconciled source and target spans are separated by > `max_overlap_claim_gap_s`.
OVERLAP_CLAIM_RE = re.compile(
    r"\b(overlaps?\s+with|overlapping|briefly\s+overlaps?|partially\s+masks?|masks?|masking|"
    r"simultaneously|at\s+the\s+same\s+time|plays?\s+underneath|continues?\s+underneath)\b",
    re.I,
)

# Stale chunk-local event-ID boilerplate (`in E1`, `of E2`, `in Event A`) that ASG occasionally
# emits inside prose relationship captions (chunk-local `E1..En` loses meaning after global merging).
RAW_EVENT_REF_RE = re.compile(
    r"\s+(?:in|of|from)\s+(?:E\d+|Event\s+[AB])\b|\s*\(\s*(?:E\d+|Event\s+[AB])\s*\)",
    re.I,
)

# Standalone parsers matching `laion/acoustic-scene-graph` (`pipeline_tac.py`)
_ASG_EV_RE = re.compile(
    r"^(E\d+)\s+\[(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\]\s+"
    r"(sfx|music|voice(?:\(([^)]+)\))?|speech(?:\(([^)]+)\))?)\s*\|\s*regime\s*=\s*([a-z_-]+)"
    r"(?:\s*\(\s*([a-z_/-]+)\s*\))?\s*:\s*(.+)$",
    re.I,
)
_REL_LINE_RE = re.compile(
    r"^(E\d+)\s*->\s*(E\d+)\s*\(\s*loudness\s*=\s*([+-]?\d+|unknown)\s*\)\s*:\s*(.+)$",
    re.I,
)


def _norm_regime(raw: Optional[str]) -> str:
    s = (raw or "").strip().lower().replace("-", "_")
    if s in VALID_REGIMES:
        return s
    if s in ("near", "contact", "intimate", "foreground"):
        return "close"
    if s in ("mid", "indoor", "medium"):
        return "room"
    if s in ("far", "background", "outdoor"):
        return "distant"
    if s in ("overlay", "studio", "voiceover", "underscore", "2d"):
        return "non_diegetic"
    return "room"


def _norm_motion(raw: Optional[str], regime: str) -> str:
    if regime == "non_diegetic":
        return "n/a"
    s = (raw or "").strip().lower().replace("-", "_")
    if s in ("approaching", "receding", "passing_by", "stationary"):
        return s
    return "stationary"


def _norm_loudness(val: Any) -> Optional[int]:
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return max(-3, min(3, val))
    s = str(val).strip().lower()
    if s in ("", "unknown", "n/a", "none"):
        return None
    try:
        return max(-3, min(3, int(s)))
    except ValueError:
        return None


def parse_asg_raw_text(raw_text: str, duration_s: Optional[float] = None) -> Dict[str, Any]:
    """Parse raw `scene_graph` or `hierarchical` text output from `laion/acoustic-scene-graph`."""
    txt = raw_text.split("</think>", 1)[1].strip() if "</think>" in raw_text else raw_text.strip()
    scene = ""
    speakers: List[str] = []
    events: List[Dict[str, Any]] = []
    relations: List[Dict[str, Any]] = []

    section = "events"
    for ln in txt.splitlines():
        s = ln.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("scene:"):
            scene = s.split(":", 1)[1].strip()
            section = "scene"
            continue
        if low.startswith("speakers:"):
            section = "speakers"
            rest = s.split(":", 1)[1].strip()
            if rest and rest.lower() != "(none)":
                speakers.append(rest)
            continue
        if low.startswith("events:"):
            section = "events"
            continue
        if low.startswith("relations:"):
            section = "relations"
            continue
        if section == "speakers":
            sp = s.lstrip("- ").strip()
            if sp and sp.lower() != "(none)":
                speakers.append(sp)
            continue

        if section != "relations":
            m = _ASG_EV_RE.match(s)
            if m:
                eid = m.group(1).upper()
                st = float(m.group(2))
                en = float(m.group(3))
                if duration_s is not None and duration_s > 0:
                    st = max(0.0, min(duration_s, st))
                    en = max(st, min(duration_s, en))
                if en <= st + 0.02:
                    continue
                raw_cat = m.group(4).lower()
                is_sp = raw_cat.startswith(("voice", "speech"))
                sid = (m.group(5) or m.group(6) or "S1").strip()
                reg = _norm_regime(m.group(7))
                mot = _norm_motion(m.group(8), reg)
                cap = " ".join(m.group(9).strip().split())
                ev: Dict[str, Any] = {
                    "event_id": eid,
                    "start_time": round(st, 2),
                    "end_time": round(en, 2),
                    "category": "speech" if is_sp else raw_cat,
                    "acoustic_regime": reg,
                    "motion": mot,
                    "caption": cap,
                }
                if is_sp:
                    ev["speaker_id"] = sid
                events.append(ev)
        else:
            rm = _REL_LINE_RE.match(s)
            if rm:
                relations.append(
                    {
                        "event_a": rm.group(1).upper(),
                        "event_b": rm.group(2).upper(),
                        "relative_loudness": _norm_loudness(rm.group(3)),
                        "relationship_caption": " ".join(rm.group(4).strip().split()),
                    }
                )

    valid_ids = {e["event_id"] for e in events}
    relations = [r for r in relations if r["event_a"] in valid_ids and r["event_b"] in valid_ids and r["event_a"] != r["event_b"]]
    out: Dict[str, Any] = {
        "mode": "hierarchical" if scene else "scene_graph",
        "events": events,
        "relations": relations,
    }
    if scene:
        out["scene"] = scene
    if speakers:
        out["speakers"] = speakers
    return out


def build_asg_speech_turns(speech_annotation: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Convert Stage 1–4 globally diarized turns into `laion/acoustic-scene-graph` `speech_turns` context."""
    turns_out: List[Dict[str, Any]] = []
    for t in speech_annotation.get("turns") or []:
        s = float(t.get("start_s", t.get("start", 0.0)))
        e = float(t.get("end_s", t.get("end", s)))
        if e - s < 0.05:
            continue
        gid = int(t.get("speaker_id") or 0)
        spk = f"S{gid}" if gid > 0 else "S0"
        txt = " ".join(str(t.get("text") or "").strip().split())
        turns_out.append({"start": round(s, 2), "end": round(e, 2), "speaker": spk, "text": txt})
    turns_out.sort(key=lambda x: (x["start"], x["end"]))
    return turns_out


def _patch_moss_audio_config_compat() -> bool:
    """Compatibility shim if `laion/acoustic-scene-graph`'s `configuration_moss_audio.py` omits `MossAudioEncoderConfig`."""
    import sys
    from dataclasses import dataclass, field

    patched = False
    for mname, mod in list(sys.modules.items()):
        if not mname.endswith(".configuration_moss_audio") or mod is None:
            continue
        if hasattr(mod, "MossAudioEncoderConfig"):
            continue

        @dataclass
        class MossAudioEncoderConfig:
            d_model: int = 1280
            output_dim: int = 1280
            num_mel_bins: int = 128
            encoder_layers: int = 32
            encoder_attention_heads: int = 20
            encoder_ffn_dim: int = 5120
            downsample_rate: int = 8
            downsample_hidden_size: int = 480
            encoder_attention_window_size: int = 100
            max_source_positions: int = 1500
            dropout: float = 0.1
            attention_dropout: float = 0.1
            activation_dropout: float = 0.0
            activation_function: str = "gelu"
            layer_norm_eps: float = 1e-5
            _attn_implementation: str = "eager"
            pretrained_path: str = ""
            n_window: int = 200
            conv_chunksize: int = 64
            deepstack_encoder_layer_indexes: List[int] = field(default_factory=lambda: [8, 16, 24])

            @classmethod
            def from_dict(cls, config_dict: Optional[Dict[str, Any]]):
                if config_dict is None:
                    return cls()
                allowed = set(cls.__dataclass_fields__.keys())
                return cls(**{k: v for k, v in config_dict.items() if k in allowed})

            def to_dict(self) -> Dict[str, Any]:
                out = {k: getattr(self, k) for k in self.__dataclass_fields__}
                out["deepstack_encoder_layer_indexes"] = list(self.deepstack_encoder_layer_indexes or [])
                return out

        setattr(mod, "MossAudioEncoderConfig", MossAudioEncoderConfig)
        cfg_cls = getattr(mod, "MossAudioConfig", None)
        if cfg_cls is not None and not getattr(cfg_cls, "_uva_patched", False):
            orig_init = cfg_cls.__init__
            orig_to_dict = cfg_cls.to_dict

            def _wrapped_init(self, audio_config=None, *a, **kw):
                if isinstance(audio_config, dict):
                    audio_config = MossAudioEncoderConfig.from_dict(audio_config)
                elif audio_config is None:
                    audio_config = MossAudioEncoderConfig()
                orig_init(self, audio_config=audio_config, *a, **kw)

            def _wrapped_to_dict(self):
                out = orig_to_dict(self)
                if hasattr(self.audio_config, "to_dict"):
                    out["audio_config"] = self.audio_config.to_dict()
                if hasattr(self.language_config, "to_dict"):
                    out["language_config"] = self.language_config.to_dict()
                return out

            cfg_cls.__init__ = _wrapped_init
            cfg_cls.to_dict = _wrapped_to_dict
            cfg_cls._uva_patched = True
        patched = True
    return patched


def _patch_asg_model_tf5_compat(model: Any) -> None:
    """Handle `transformers >= 5.0` compatibility for `laion/acoustic-scene-graph` (`MossAudioModel`):
      1. Recompute non-persistent `SinusoidsPositionEmbedding.inv_timescales` (meta-device loading in
         `transformers >= 5.0` leaves `persistent=False` custom buffers uninitialized, causing random NaNs).
      2. `WhisperEncoderLayer.forward` returns a Tensor instead of a 1-tuple.
      3. `GenerationMixin._sample` signals decode steps via `past_key_values.get_seq_length() > 0`
         with `cache_position=None`, whereas `MossAudioModel.prepare_inputs_for_generation` only checks
         `cache_position is not None and cache_position[0] > 0`.
    """
    import math
    import torch

    enc = getattr(model, "audio_encoder", None)
    ep = getattr(enc, "embed_positions", None) if enc is not None else None
    if ep is not None and hasattr(ep, "inv_timescales"):
        half_dim = int(ep.inv_timescales.numel())
        if half_dim > 1:
            log_inc = math.log(10000.0) / (half_dim - 1)
            inv_ts = torch.exp(
                -log_inc * torch.arange(half_dim, device=ep.inv_timescales.device, dtype=torch.float32)
            ).to(dtype=ep.inv_timescales.dtype)
            ep.inv_timescales.copy_(inv_ts)

    layers = getattr(enc, "layers", None) if enc is not None else None
    if layers:
        for layer in layers:
            if getattr(layer, "_uva_tf5_wrapped", False):
                continue
            orig_fwd = layer.forward

            def _make_fwd(fn):
                def _fwd(*args, **kwargs):
                    out = fn(*args, **kwargs)
                    return out if isinstance(out, tuple) else (out,)

                return _fwd

            layer.forward = _make_fwd(orig_fwd)
            layer._uva_tf5_wrapped = True

    if hasattr(model, "prepare_inputs_for_generation") and not getattr(model, "_uva_tf5_prep_wrapped", False):
        orig_prep = model.prepare_inputs_for_generation

        def _prep(input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, cache_position=None, **kwargs):
            past_len = 0
            if past_key_values is not None and hasattr(past_key_values, "get_seq_length"):
                try:
                    past_len = int(past_key_values.get_seq_length())
                except Exception:
                    past_len = 0
            if cache_position is None and past_len > 0:
                cache_position = torch.arange(
                    past_len,
                    past_len + 1,
                    device=input_ids.device,
                    dtype=torch.long,
                )
            return orig_prep(
                input_ids,
                past_key_values=past_key_values,
                attention_mask=attention_mask,
                inputs_embeds=inputs_embeds,
                cache_position=cache_position,
                **kwargs,
            )

        model.prepare_inputs_for_generation = _prep
        model._uva_tf5_prep_wrapped = True


def run_acoustic_scene_graph(
    audio_path: Path,
    *,
    model_id: str = DEFAULT_SCENE_GRAPH_MODEL,
    mode: str = "scene_graph",
    speech_turns: Optional[Sequence[Dict[str, Any]]] = None,
    device: str = "cuda:0",
    endpoint: Optional[str] = None,
    api_key: Optional[str] = None,
    max_new_tokens: int = 2048,
    max_chunk_s: float = 45.0,
    target_chunk_s: float = 30.0,
) -> Dict[str, Any]:
    """Run `laion/acoustic-scene-graph` on native full-bandwidth audio (preserving 32 kHz spatial cues).

    Pass `speech_turns` from Stages 1–4 so the 9.05B scene-graph model conditions directly on
    globally stitched DoRA-128 v3 + C4 speakers instead of running built-in Whisper.
    """
    import importlib.util
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline as hf_pipeline

    # Digital-silence short-circuit: skip 9B inference on completely silent audio (< -100 dBFS peak)
    # so the model cannot hallucinate ambient rumble/static hiss on zero-amplitude files.
    try:
        w_chk, sr_chk = sf.read(str(audio_path), dtype="float32", always_2d=False)
        dur_chk = round(len(w_chk) / float(sr_chk), 2) if sr_chk else 0.0
        if w_chk.size == 0 or float(np.max(np.abs(w_chk))) < 1e-5:
            out_sil: Dict[str, Any] = {
                "duration": dur_chk,
                "mode": mode,
                "events": [],
                "speech_turns": list(speech_turns) if speech_turns is not None else [],
                "text": "",
                "raw_outputs": ["NONE"],
                "relations": [],
            }
            if mode == "hierarchical":
                out_sil["scene"] = ""
                out_sil["speakers"] = []
            return out_sil
    except Exception:
        pass

    if endpoint:
        # Load only `pipeline_tac.py` and use `.from_endpoint(...)` so remote serving never
        # downloads or loads the 18 GB local checkpoint weights.
        local_tac = Path(model_id) / "pipeline_tac.py"
        if local_tac.is_file():
            tac_py = local_tac
        else:
            from huggingface_hub import hf_hub_download

            tac_py = Path(hf_hub_download(model_id, "pipeline_tac.py"))
        spec = importlib.util.spec_from_file_location("_asg_pipeline_tac", tac_py)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load pipeline_tac.py from {tac_py}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        pipe = mod.TimestampedAudioCaptioningPipeline.from_endpoint(
            endpoint=endpoint,
            api_key=api_key,
            mode=mode,
            include_asr=False,
        )
    else:
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        eff_dev = device if use_cuda else "cpu"
        dtype = torch.bfloat16 if use_cuda else torch.float32
        model_kwargs: Dict[str, Any] = {"attn_implementation": "sdpa"} if use_cuda else {}
        from transformers import AutoConfig, AutoProcessor

        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        if _patch_moss_audio_config_compat() and isinstance(getattr(cfg, "audio_config", None), dict):
            cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        try:
            pipe = hf_pipeline(
                task="timestamped-audio-captioning",
                model=model_id,
                config=cfg,
                processor=proc,
                trust_remote_code=True,
                dtype=dtype,
                device=eff_dev,
                model_kwargs=dict(model_kwargs),
            )
        except ImportError as exc:
            if "MossAudioEncoderConfig" not in str(exc) or not _patch_moss_audio_config_compat():
                raise
            cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
            pipe = hf_pipeline(
                task="timestamped-audio-captioning",
                model=model_id,
                config=cfg,
                processor=proc,
                trust_remote_code=True,
                dtype=dtype,
                device=eff_dev,
                model_kwargs=dict(model_kwargs),
            )
        if getattr(pipe, "model", None) is not None:
            _patch_asg_model_tf5_compat(pipe.model)

    try:
        res = pipe(
            str(audio_path),
            mode=mode,
            include_asr=False,
            speech_turns=list(speech_turns) if speech_turns is not None else None,
            max_new_tokens=max_new_tokens,
            max_chunk_s=max_chunk_s,
            target_chunk_s=target_chunk_s,
        )
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return res


def _interval_metrics(s1: float, e1: float, s2: float, e2: float) -> Tuple[float, float, float, float]:
    """Return `(overlap_s, iou, cov_1, edge_gap_s)` between intervals `[s1, e1]` and `[s2, e2]`."""
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    d1 = max(1e-4, e1 - s1)
    d2 = max(1e-4, e2 - s2)
    union = max(1e-4, d1 + d2 - inter)
    iou = inter / union
    cov1 = inter / d1
    gap = 0.0 if inter > 0.0 else max(s1 - e2, s2 - e1, 0.0)
    return inter, iou, cov1, gap


def _extract_speaker_num(raw_spk: Any) -> Optional[int]:
    if raw_spk is None:
        return None
    if isinstance(raw_spk, int):
        return raw_spk if raw_spk > 0 else None
    m = re.search(r"(\d+)", str(raw_spk))
    return int(m.group(1)) if m else None


def _rewrite_relation_caption_speakers(
    caption: str,
    asg_spk_to_label: Dict[str, str],
    src_asg_spk: Optional[str],
    src_label: Optional[str],
    dst_asg_spk: Optional[str],
    dst_label: Optional[str],
) -> str:
    """Atomically replace coarse ASG speaker tags (`voice(S1)`, `S1`, `Speaker S1`) with global speaker labels."""
    if not caption:
        return caption
    mapping = dict(asg_spk_to_label)
    same_tag_pair: Optional[Tuple[str, str, str]] = None
    if src_asg_spk and dst_asg_spk and src_asg_spk.lower() == dst_asg_spk.lower() and src_label and dst_label and src_label != dst_label:
        # ASG merged two distinct DoRA-v3 speakers under the same coarse tag (e.g. both "S1"):
        # map occurrence #1 -> source speaker, occurrence #2 -> target speaker.
        same_tag_pair = (src_asg_spk.lower(), src_label, dst_label)
        mapping[src_asg_spk] = src_label
    else:
        if src_asg_spk and src_label:
            mapping[src_asg_spk] = src_label
        if dst_asg_spk and dst_label:
            mapping[dst_asg_spk] = dst_label
    if not mapping:
        return caption

    lower_map = {k.lower(): v for k, v in mapping.items()}
    # Longest tags first so e.g. `S10` is matched before `S1` in a single non-overlapping pass
    alt = "|".join(re.escape(k) for k in sorted(mapping.keys(), key=len, reverse=True))
    pat = re.compile(
        rf"(?:\b(?:voice|speech)\(\s*(?P<t1>{alt})\s*\)|\bSpeaker\s+(?P<t2>{alt})\b|\b(?P<t3>{alt})\b)",
        flags=re.I,
    )
    pair_hits = 0

    def _repl(m: re.Match) -> str:
        nonlocal pair_hits
        tag = (m.group("t1") or m.group("t2") or m.group("t3") or "").lower()
        if same_tag_pair is not None and tag == same_tag_pair[0]:
            pair_hits += 1
            return same_tag_pair[1] if pair_hits == 1 else same_tag_pair[2]
        return lower_map.get(tag, m.group(0))

    return " ".join(pat.sub(_repl, caption).split())


def format_unified_multitrack_script(
    annotation: Dict[str, Any],
    *,
    include_relations: bool = True,
) -> str:
    """Format a readable multi-track director script interleaving speech, bursts, SFX, music & relations."""
    lines: List[str] = []

    scene_summary = str(annotation.get("scene_summary") or "").strip()
    if scene_summary:
        lines.append(f"=== SCENE SUMMARY ===\n{scene_summary}")

    speakers = annotation.get("speakers") or []
    if speakers:
        sp_lines = ["=== SPEAKERS ==="]
        for sp in speakers:
            lbl = sp.get("label", f"Speaker {sp.get('speaker_id')}")
            reg = sp.get("dominant_acoustic_regime")
            reg_s = f" | regime={reg}" if reg else ""
            gen = str(sp.get("general_caption") or "").strip()
            tot_s = sp.get("total_speech_s")
            dur_s = f" | {tot_s:.1f}s" if isinstance(tot_s, (int, float)) else ""
            n_t = int(sp.get("n_turns", sp.get("n_refined_segments", 0)))
            turn_w = "turn" if n_t == 1 else "turns"
            meta = f" ({n_t} {turn_w}{dur_s}{reg_s})"
            sp_lines.append(f"- {lbl}{meta}" + (f": {gen}" if gen else ""))
        lines.append("\n".join(sp_lines))

    timeline = annotation.get("timeline") or []
    if timeline:
        tl_lines = ["=== MULTI-TRACK TIMELINE ==="]
        for item in timeline:
            tr = item["track"]
            nid = item["node_id"]
            s0, e0 = float(item["start_s"]), float(item["end_s"])
            reg = item.get("acoustic_regime")
            mot = item.get("motion")
            sp_tag = f" | regime={reg} ({mot})" if reg else ""

            if tr == "speech":
                hdr = f"[{nid}] {item['speaker']} <{s0:.2f}–{e0:.2f}>{sp_tag}"
                blk = [hdr]
                seg_caps = item.get("segment_captions") or []
                if seg_caps:
                    blk.append(f"  [EMOTION/DELIVERY: {' | '.join(seg_caps[:2])}]")
                for b in item.get("bursts") or []:
                    b_id = f"{b['node_id']} " if b.get("node_id") else ""
                    blk.append(f"  [VOCAL BURST {b_id}{b['start_s']:.2f}–{b['end_s']:.2f} | {b['description']}]")
                blk.append(f"  {item.get('text', '')}")
                tl_lines.append("\n".join(blk))
            elif tr == "vocal_burst":
                # Only print standalone vocal bursts not already nested inside a speech turn
                if item.get("turn_idx") is None:
                    tl_lines.append(
                        f"[{nid}] VOCAL BURST ({item.get('speaker', 'Unattributed')}) <{s0:.2f}–{e0:.2f}>{sp_tag}: "
                        f"{item.get('description', '')}"
                    )
            elif tr == "sfx":
                tl_lines.append(f"[{nid}] SFX <{s0:.2f}–{e0:.2f}>{sp_tag}: {item.get('caption', '')}")
            elif tr == "music":
                tl_lines.append(f"[{nid}] MUSIC <{s0:.2f}–{e0:.2f}>{sp_tag}: {item.get('caption', '')}")
            elif tr == "background_speech":
                tl_lines.append(
                    f"[{nid}] BG_SPEECH ({item.get('asg_speaker_id', 'S?')}) <{s0:.2f}–{e0:.2f}>{sp_tag}: "
                    f"{item.get('caption', '')}"
                )
        lines.append("\n\n".join(tl_lines))

    relations = annotation.get("relations") or []
    if include_relations and relations:
        rel_lines = ["=== ACOUSTIC & SEMANTIC RELATIONSHIPS ==="]
        for r in relations:
            ld = r.get("relative_loudness")
            ld_s = ("0" if ld == 0 else f"{ld:+d}") if isinstance(ld, int) else "unknown"
            sa = f" ({r['source_speaker']})" if r.get("source_speaker") else f" ({r['source_track']})"
            sb = f" ({r['target_speaker']})" if r.get("target_speaker") else f" ({r['target_track']})"
            rel_lines.append(
                f"{r['source_id']}{sa} -> {r['target_id']}{sb} [loudness={ld_s}]: {r['relationship_caption']}"
            )
        lines.append("\n".join(rel_lines))

    return "\n\n".join(lines)


def reconcile_scene_graph_with_speech(
    speech_annotation: Dict[str, Any],
    scene_graph: Optional[Dict[str, Any]],
    *,
    speech_overlap_min_s: float = 0.15,
    speech_proximity_tol_s: float = 0.35,
    burst_dedup_iou: float = 0.25,
    burst_dedup_contain: float = 0.50,
    filter_inconsistent_overlap_relations: bool = True,
    max_overlap_claim_gap_s: float = 1.0,
    scene_graph_model: str = DEFAULT_SCENE_GRAPH_MODEL,
) -> Dict[str, Any]:
    """Fuse Stage 1–4 speech annotation with Stage 5 Acoustic Scene Graph into one unified structure.

    Preserves 100% of `speech_annotation`'s top-level keys (`turns`, `words`, `events`, `speakers`,
    `refined_diarization`, `ears_gate_summary`, `inline`, `metadata`) for full backward compatibility,
    while adding unified multi-track `tracks`, chronological `timeline`, reconciled `relations`,
    `scene_summary`, `scene_graph_summary`, and per-turn/per-speaker `acoustic_regime` & `motion`.
    """
    result = dict(speech_annotation)
    raw_turns = [dict(t) for t in (speech_annotation.get("turns") or [])]
    raw_bursts = [dict(b) for b in (speech_annotation.get("events") or [])]
    raw_speakers = [dict(sp) for sp in (speech_annotation.get("speakers") or [])]

    # 1. Assign canonical node IDs to authoritative DoRA-v3 + C4 speech turns & EARS-verified bursts
    speech_nodes: List[Dict[str, Any]] = []
    turn_by_idx: Dict[int, Dict[str, Any]] = {}
    for i, t in enumerate(raw_turns):
        t_idx = int(t.get("turn_idx", i))
        nid = f"SPK_T{t_idx:03d}"
        node = dict(t)
        node["node_id"] = nid
        node["track"] = "speech"
        node["turn_idx"] = t_idx
        node["acoustic_regime"] = None
        node["motion"] = None
        node["asg_matched_event_ids"] = []
        node["asg_match_iou"] = None
        node["asg_delivery_captions"] = []
        speech_nodes.append(node)
        turn_by_idx[t_idx] = node

    burst_nodes: List[Dict[str, Any]] = []
    # Link each verified burst to its enclosing turn_idx (if present) and give canonical VB_NNN ID
    for bi, b in enumerate(raw_bursts):
        nid = f"VB_{bi:03d}"
        bn = dict(b)
        bn["node_id"] = nid
        bn["track"] = "vocal_burst"
        bn["acoustic_regime"] = None
        bn["motion"] = None
        bn["asg_matched_event_ids"] = []
        # Find matching turn_idx if nested inside a turn
        bn["turn_idx"] = None
        for t in speech_nodes:
            for tb in t.get("bursts") or []:
                if abs(float(tb["start_s"]) - float(bn["start_s"])) < 0.02 and abs(float(tb["end_s"]) - float(bn["end_s"])) < 0.02:
                    tb["node_id"] = nid
                    bn["turn_idx"] = t["turn_idx"]
                    break
            if bn["turn_idx"] is not None:
                break
        burst_nodes.append(bn)

    # Aggregate per-speaker general captions (`[FULL CAPTION]`) & speech durations from Stage 1–4
    spk_voice_caps: Dict[int, List[str]] = defaultdict(list)
    spk_para_caps: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    spk_turn_cnt: Counter = Counter()
    spk_burst_cnt: Counter = Counter()
    spk_dur_s: Dict[int, float] = defaultdict(float)
    for t in speech_nodes:
        gid = int(t.get("speaker_id") or 0)
        if gid > 0:
            spk_turn_cnt[gid] += 1
            spk_dur_s[gid] += max(0.0, float(t["end_s"]) - float(t["start_s"]))
            vc = str(t.get("voice_caption") or "").strip()
            if vc:
                if vc not in spk_voice_caps[gid]:
                    spk_voice_caps[gid].append(vc)
                if spk_para_caps[gid] and spk_para_caps[gid][-1]["caption"] == vc:
                    spk_para_caps[gid][-1]["end_s"] = max(spk_para_caps[gid][-1]["end_s"], float(t["end_s"]))
                else:
                    spk_para_caps[gid].append(
                        {"start_s": float(t["start_s"]), "end_s": float(t["end_s"]), "caption": vc}
                    )
    for b in burst_nodes:
        gid = int(b.get("speaker_id") or 0)
        if gid > 0:
            spk_burst_cnt[gid] += 1

    # Normalize raw scene_graph input (supports dict or raw string)
    if isinstance(scene_graph, str):
        asg = parse_asg_raw_text(scene_graph, duration_s=float(result.get("duration_s") or 0.0))
    elif isinstance(scene_graph, dict):
        asg = scene_graph
    else:
        asg = None

    sfx_nodes: List[Dict[str, Any]] = []
    music_nodes: List[Dict[str, Any]] = []
    bg_speech_nodes: List[Dict[str, Any]] = []
    reconciled_relations: List[Dict[str, Any]] = []
    asg_spk_to_label: Dict[str, str] = {}
    n_asg_speech_reconciled = 0
    n_asg_speech_to_burst = 0
    n_asg_sfx_deduped_to_burst = 0
    n_raw_asg_events = 0
    n_raw_asg_relations = 0
    n_relations_filtered_temporal = 0

    # Per-turn & per-burst overlap-weighted spatial regime/motion accumulators
    turn_regime_votes: Dict[str, Counter] = defaultdict(Counter)
    turn_motion_votes: Dict[str, Counter] = defaultdict(Counter)
    turn_best_iou: Dict[str, float] = defaultdict(float)

    if asg is not None:
        asg_events = list(asg.get("events") or [])
        asg_relations = list(asg.get("relations") or [])
        n_raw_asg_events = len(asg_events)
        n_raw_asg_relations = len(asg_relations)

        # Ensure every ASG event has a deterministic event_id
        for idx_e, ev in enumerate(asg_events, 1):
            if not ev.get("event_id"):
                ev["event_id"] = f"E{idx_e}"

        # Pass 1: Build global ASG speaker_id -> DoRA-v3 global speaker_id affinity via total temporal overlap!
        # This handles BOTH injected `S1..SK` AND standalone ASG where ASG's `S2` corresponds to DoRA's `Speaker 5`.
        asg_spk_overlap: Dict[str, Counter] = defaultdict(Counter)
        for ev in asg_events:
            if str(ev.get("category", "")).lower() != "speech":
                continue
            asg_sid = str(ev.get("speaker_id") or "").strip()
            if not asg_sid:
                continue
            es, ee = float(ev.get("start_time", ev.get("start_s", 0.0))), float(ev.get("end_time", ev.get("end_s", 0.0)))
            for t in speech_nodes:
                ov = max(0.0, min(ee, float(t["end_s"])) - max(es, float(t["start_s"])))
                if ov > 0.0 and int(t.get("speaker_id") or 0) > 0:
                    asg_spk_overlap[asg_sid][int(t["speaker_id"])] += ov

        gid_to_label = {int(sp["speaker_id"]): str(sp["label"]) for sp in raw_speakers if int(sp.get("speaker_id") or 0) > 0}
        for t in speech_nodes:
            gid = int(t.get("speaker_id") or 0)
            if gid > 0 and gid not in gid_to_label:
                gid_to_label[gid] = str(t.get("speaker") or f"Speaker {gid}")

        asg_spk_to_gid: Dict[str, int] = {}
        for asg_sid, ctr in asg_spk_overlap.items():
            best_gid, best_ov = ctr.most_common(1)[0]
            tot_ov = sum(ctr.values())
            # Require majority agreement so a coarse merged ASG speaker does not mis-rewrite captions
            if tot_ov > 0 and (best_ov / tot_ov) >= 0.55:
                asg_spk_to_gid[asg_sid] = best_gid
                asg_spk_to_label[asg_sid] = gid_to_label.get(best_gid, f"Speaker {best_gid}")

        # Pass 2: Reconcile EVERY ASG event (`speech`, `sfx`, `music`) onto canonical unified track nodes
        id_remap: Dict[str, str] = {}
        asg_ev_by_id: Dict[str, Dict[str, Any]] = {}

        for ev in asg_events:
            eid = str(ev["event_id"])
            asg_ev_by_id[eid] = ev
            es = round(float(ev.get("start_time", ev.get("start_s", 0.0))), 3)
            ee = round(float(ev.get("end_time", ev.get("end_s", es))), 3)
            dur_e = max(1e-3, ee - es)
            cat = str(ev.get("category") or "sfx").strip().lower()
            reg = _norm_regime(ev.get("acoustic_regime"))
            mot = _norm_motion(ev.get("motion"), reg)
            cap = " ".join(str(ev.get("caption") or "").strip().split())

            if cat in ("speech", "voice"):
                asg_sid = str(ev.get("speaker_id") or "").strip()
                mapped_gid = asg_spk_to_gid.get(asg_sid)
                asg_snum = _extract_speaker_num(asg_sid)

                # Score against every authoritative DoRA-v3 + C4 speech turn
                best_t: Optional[Dict[str, Any]] = None
                best_score = -1e9
                best_iou = 0.0
                best_prox_t: Optional[Dict[str, Any]] = None
                best_prox_score = -1e9
                matched_turns: List[Tuple[Dict[str, Any], float, float]] = []

                for t in speech_nodes:
                    ov, iou, cov_e, gap = _interval_metrics(es, ee, float(t["start_s"]), float(t["end_s"]))
                    t_gid = int(t.get("speaker_id") or 0)
                    spk_bonus = 0.0
                    if mapped_gid is not None and t_gid == mapped_gid:
                        spk_bonus = 0.25
                    elif mapped_gid is None and asg_snum is not None and t_gid == asg_snum:
                        spk_bonus = 0.10

                    if ov >= min(speech_overlap_min_s, 0.25 * dur_e) or cov_e >= 0.25:
                        matched_turns.append((t, ov, iou))
                        sc = ov + 0.15 * iou + spk_bonus
                        if sc > best_score:
                            best_score = sc
                            best_t = t
                            best_iou = iou
                    elif gap <= speech_proximity_tol_s and (
                        (mapped_gid is not None and t_gid == mapped_gid) or dur_e <= 0.65
                    ):
                        # Only allow zero-overlap proximity snapping for confirmed same-speaker drift
                        # or very short drifted utterances — never swallow long distinct background speech.
                        sc = -gap + 0.20 * spk_bonus
                        if sc > best_prox_score:
                            best_prox_score = sc
                            best_prox_t = t

                if best_t is None and best_prox_t is not None:
                    best_t = best_prox_t
                    best_iou = 0.0

                if best_t is not None:
                    primary_nid = best_t["node_id"]
                    primary_gid = int(best_t.get("speaker_id") or 0)
                    id_remap[eid] = primary_nid
                    n_asg_speech_reconciled += 1
                    # Transfer acoustic regime & motion to the primary turn and any other overlapping
                    # turns of the SAME global speaker (never bleeding across overlapping distinct speakers).
                    same_spk_matches = [
                        (t_obj, ov_w, iou_w)
                        for t_obj, ov_w, iou_w in matched_turns
                        if t_obj["node_id"] == primary_nid
                        or (primary_gid > 0 and int(t_obj.get("speaker_id") or 0) == primary_gid)
                    ]
                    targets_to_enrich = same_spk_matches if same_spk_matches else [(best_t, 0.25, best_iou)]
                    for t_obj, ov_w, iou_w in targets_to_enrich:
                        tnid = t_obj["node_id"]
                        turn_regime_votes[tnid][reg] += max(ov_w, 0.1)
                        turn_motion_votes[tnid][mot] += max(ov_w, 0.1)
                        turn_best_iou[tnid] = max(turn_best_iou[tnid], iou_w)
                        if eid not in t_obj["asg_matched_event_ids"]:
                            t_obj["asg_matched_event_ids"].append(eid)
                        if cap and cap not in t_obj["asg_delivery_captions"]:
                            t_obj["asg_delivery_captions"].append(cap)
                    continue

                # Fallback 1: Did ASG label an isolated EARS-verified vocal burst (laugh/sob/scream) as `speech`?
                best_b = None
                best_b_score = -1.0
                for bn in burst_nodes:
                    ov, iou, cov_e, gap = _interval_metrics(es, ee, float(bn["start_s"]), float(bn["end_s"]))
                    d_b = max(1e-3, float(bn["end_s"]) - float(bn["start_s"]))
                    contain = ov / min(dur_e, d_b)
                    if ov >= 0.08 and (iou >= 0.20 or contain >= 0.35):
                        sc = ov + 0.2 * iou
                        if sc > best_b_score:
                            best_b_score = sc
                            best_b = bn
                if best_b is not None:
                    id_remap[eid] = best_b["node_id"]
                    n_asg_speech_to_burst += 1
                    best_b["acoustic_regime"] = best_b["acoustic_regime"] or reg
                    best_b["motion"] = best_b["motion"] or mot
                    best_b["asg_matched_event_ids"].append(eid)
                    continue

                # Fallback 2: Unmatched distant/background speech -> preserve cleanly as BG_SPK_*
                bg_id = f"BG_SPK_{len(bg_speech_nodes):03d}"
                id_remap[eid] = bg_id
                bg_speech_nodes.append(
                    {
                        "node_id": bg_id,
                        "track": "background_speech",
                        "start_s": es,
                        "end_s": ee,
                        "category": "speech",
                        "asg_speaker_id": asg_sid or "S?",
                        "acoustic_regime": reg,
                        "motion": mot,
                        "caption": cap,
                        "transcript": str(ev.get("transcript") or "").strip(),
                        "asg_event_id": eid,
                        "source": "acoustic_scene_graph",
                    }
                )

            elif cat == "music":
                mid = f"MUS_{len(music_nodes):03d}"
                id_remap[eid] = mid
                music_nodes.append(
                    {
                        "node_id": mid,
                        "track": "music",
                        "start_s": es,
                        "end_s": ee,
                        "category": "music",
                        "acoustic_regime": reg,
                        "motion": mot,
                        "caption": cap,
                        "asg_event_id": eid,
                        "source": "acoustic_scene_graph",
                    }
                )

            else:
                # `sfx` (sound effect / ambient soundscape): check for duplicate EARS-verified human vocal burst!
                dedup_burst = None
                if HUMAN_VOCAL_SFX_RE.search(cap):
                    best_ov = 0.0
                    for bn in burst_nodes:
                        ov, iou, cov_e, _ = _interval_metrics(es, ee, float(bn["start_s"]), float(bn["end_s"]))
                        d_b = max(1e-3, float(bn["end_s"]) - float(bn["start_s"]))
                        contain = ov / min(dur_e, d_b)
                        if (iou >= burst_dedup_iou or contain >= burst_dedup_contain) and ov > best_ov:
                            best_ov = ov
                            dedup_burst = bn

                if dedup_burst is not None:
                    id_remap[eid] = dedup_burst["node_id"]
                    n_asg_sfx_deduped_to_burst += 1
                    dedup_burst["acoustic_regime"] = dedup_burst["acoustic_regime"] or reg
                    dedup_burst["motion"] = dedup_burst["motion"] or mot
                    dedup_burst["asg_matched_event_ids"].append(eid)
                else:
                    sid_n = f"SFX_{len(sfx_nodes):03d}"
                    id_remap[eid] = sid_n
                    sfx_nodes.append(
                        {
                            "node_id": sid_n,
                            "track": "sfx",
                            "start_s": es,
                            "end_s": ee,
                            "category": "sfx",
                            "acoustic_regime": reg,
                            "motion": mot,
                            "caption": cap,
                            "asg_event_id": eid,
                            "source": "acoustic_scene_graph",
                        }
                    )

        # Finalize overlap-voted spatial regime & motion on speech turns and propagate to nested bursts
        for t in speech_nodes:
            tnid = t["node_id"]
            if turn_regime_votes[tnid]:
                reg = turn_regime_votes[tnid].most_common(1)[0][0]
                mot = _norm_motion(turn_motion_votes[tnid].most_common(1)[0][0], reg)
                t["acoustic_regime"] = reg
                t["motion"] = mot
                t["asg_match_iou"] = round(turn_best_iou[tnid], 3)

        for bn in burst_nodes:
            if bn["acoustic_regime"] is None and bn["turn_idx"] is not None:
                parent = turn_by_idx.get(bn["turn_idx"])
                if parent and parent.get("acoustic_regime"):
                    bn["acoustic_regime"] = parent["acoustic_regime"]
                    bn["motion"] = parent["motion"]

        # Build fast node lookup for relationship resolution
        node_index: Dict[str, Dict[str, Any]] = {}
        for lst in (speech_nodes, burst_nodes, sfx_nodes, music_nodes, bg_speech_nodes):
            for n in lst:
                node_index[n["node_id"]] = n

        # Pass 3: Remap & enrich ALL Acoustic Scene Graph relationships onto reconciled canonical nodes!
        seen_edges: Dict[Tuple[str, str], int] = {}
        for rl in asg_relations:
            ea = str(rl.get("event_a") or "").upper()
            eb = str(rl.get("event_b") or "").upper()
            src_id = id_remap.get(ea)
            dst_id = id_remap.get(eb)
            if not src_id or not dst_id or src_id == dst_id:
                continue
            src_n = node_index[src_id]
            dst_n = node_index[dst_id]

            raw_cap = " ".join(str(rl.get("relationship_caption") or "").strip().split())
            src_asg_spk = str(asg_ev_by_id.get(ea, {}).get("speaker_id") or "").strip() or None
            dst_asg_spk = str(asg_ev_by_id.get(eb, {}).get("speaker_id") or "").strip() or None
            rewritten = _rewrite_relation_caption_speakers(
                raw_cap,
                asg_spk_to_label,
                src_asg_spk,
                src_n.get("speaker"),
                dst_asg_spk,
                dst_n.get("speaker"),
            )
            rewritten = " ".join(RAW_EVENT_REF_RE.sub("", rewritten).split())
            rewritten = re.sub(r"\s+([,.;:!?])", r"\1", rewritten)
            ld = _norm_loudness(rl.get("relative_loudness"))
            ov_rel, _, _, gap_rel = _interval_metrics(
                float(src_n["start_s"]),
                float(src_n["end_s"]),
                float(dst_n["start_s"]),
                float(dst_n["end_s"]),
            )
            if (
                filter_inconsistent_overlap_relations
                and gap_rel > max_overlap_claim_gap_s
                and OVERLAP_CLAIM_RE.search(rewritten)
            ):
                n_relations_filtered_temporal += 1
                continue

            rec = {
                "relation_id": f"R{len(reconciled_relations):03d}",
                "source_id": src_id,
                "source_track": src_n["track"],
                "source_speaker": src_n.get("speaker"),
                "source_span": [src_n["start_s"], src_n["end_s"]],
                "target_id": dst_id,
                "target_track": dst_n["track"],
                "target_speaker": dst_n.get("speaker"),
                "target_span": [dst_n["start_s"], dst_n["end_s"]],
                "temporal_relation": "overlapping" if ov_rel > 0.0 else "sequential",
                "gap_s": round(gap_rel, 3),
                "relative_loudness": ld,
                "relationship_caption": rewritten,
                "raw_relationship_caption": raw_cap,
                "raw_event_a": ea,
                "raw_event_b": eb,
            }
            edge_key = (src_id, dst_id)
            if edge_key in seen_edges:
                prev_i = seen_edges[edge_key]
                if len(rewritten) > len(reconciled_relations[prev_i]["relationship_caption"]):
                    rec["relation_id"] = reconciled_relations[prev_i]["relation_id"]
                    reconciled_relations[prev_i] = rec
            else:
                seen_edges[edge_key] = len(reconciled_relations)
                reconciled_relations.append(rec)

    # Enrich speaker profiles with general_caption + dominant acoustic regime across the recording
    spk_regimes: Dict[int, Counter] = defaultdict(Counter)
    for t in speech_nodes:
        gid = int(t.get("speaker_id") or 0)
        if gid > 0 and t.get("acoustic_regime"):
            spk_regimes[gid][t["acoustic_regime"]] += max(0.1, float(t["end_s"]) - float(t["start_s"]))

    enriched_speakers: List[Dict[str, Any]] = []
    for sp in raw_speakers:
        sp_e = dict(sp)
        gid = int(sp_e.get("speaker_id") or 0)
        vcaps = spk_voice_caps.get(gid, [])
        sp_e["general_caption"] = vcaps[0] if vcaps else ""
        sp_e["voice_captions"] = vcaps
        sp_e["paragraph_captions"] = spk_para_caps.get(gid, [])
        sp_e["n_turns"] = int(spk_turn_cnt.get(gid, 0))
        sp_e["n_verified_bursts"] = int(spk_burst_cnt.get(gid, 0))
        sp_e["total_speech_s"] = round(float(spk_dur_s.get(gid, 0.0)), 2)
        if spk_regimes[gid]:
            sp_e["dominant_acoustic_regime"] = spk_regimes[gid].most_common(1)[0][0]
            sp_e["acoustic_regime_seconds"] = {k: round(v, 2) for k, v in spk_regimes[gid].items()}
        else:
            sp_e["dominant_acoustic_regime"] = None
            sp_e["acoustic_regime_seconds"] = {}
        enriched_speakers.append(sp_e)

    # Build unified chronological multi-track timeline
    timeline: List[Dict[str, Any]] = []
    for lst in (speech_nodes, burst_nodes, sfx_nodes, music_nodes, bg_speech_nodes):
        timeline.extend(lst)
    timeline.sort(key=lambda x: (float(x["start_s"]), float(x["end_s"]), x["node_id"]))

    result["pipeline_version"] = (
        "v3-dora3-ears-pyaseg-c4-asg" if asg is not None else "v3-dora3-ears-pyaseg-c4"
    )
    result["speakers"] = enriched_speakers
    result["turns"] = speech_nodes
    result["events"] = burst_nodes
    result["tracks"] = {
        "speech": speech_nodes,
        "vocal_bursts": burst_nodes,
        "sfx": sfx_nodes,
        "music": music_nodes,
        "background_speech": bg_speech_nodes,
    }
    result["timeline"] = timeline
    result["relations"] = reconciled_relations
    result["scene_summary"] = str((asg or {}).get("scene") or "").strip()
    result["scene_graph_summary"] = {
        "enabled": asg is not None,
        "model": scene_graph_model if asg is not None else None,
        "mode": (asg or {}).get("mode") if asg is not None else None,
        "n_raw_asg_events": n_raw_asg_events,
        "n_speech_reconciled_to_turns": n_asg_speech_reconciled,
        "n_speech_reconciled_to_bursts": n_asg_speech_to_burst,
        "n_sfx_deduped_to_bursts": n_asg_sfx_deduped_to_burst,
        "n_background_speech": len(bg_speech_nodes),
        "n_sfx": len(sfx_nodes),
        "n_music": len(music_nodes),
        "n_relations_raw": n_raw_asg_relations,
        "n_relations_reconciled": len(reconciled_relations),
        "n_relations_filtered_temporal_mismatch": n_relations_filtered_temporal,
        "asg_speaker_mapping": asg_spk_to_label,
    }

    if asg is not None:
        if "inline_speech_only" not in result:
            result["inline_speech_only"] = result.get("inline", "")
        result["inline"] = format_unified_multitrack_script(result, include_relations=True)

    return result
