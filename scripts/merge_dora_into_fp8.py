#!/usr/bin/env python3
"""Merge Nemotron-3.5 DoRA-128 v3 (recommended default) or v2 into the official NVIDIA ModelOpt FP8 checkpoint.

Both `laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3` (GRPO-RLVR default) and
`laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2` share the exact same 24 attention
projection matrices (`q_proj`, `k_proj`, `v_proj`, `o_proj` across the 6 attention layers
[5, 12, 19, 26, 33, 42]) — ~0.5% of the 34B model. The remaining 99.5% of weights (all MoE
experts, Mamba-2 layers, FP8 audio encoder, MTP draft heads, CTC timestamp head, and calibrated
ModelOpt activation/KV-cache scales) are identical to `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8`.

Exact PEFT 0.22 DoRA merge formula (fan_in_fan_out=False):
    delta    = (lora_alpha / r) * (B.float() @ A.float())
    W_sum    = W_bf16.float() + delta
    W_merged = (mag.float().unsqueeze(1) / ||W_sum||_row) * W_sum

Usage:
    python scripts/merge_dora_into_fp8.py \
      --fp8-base-dir ./models/nemotron_30b_fp8_base \
      --bf16-base-st ./models/nemotron_30b_bf16/model.safetensors \
      --adapter-dir ./models/dora_128_v3 \
      --out-dir ./models/nemotron_30b_fp8_dora_v3 \
      --mode fp8_requant
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = 448.0
TARGET_PROJS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def compute_dora_merged_bf16_weights(
    bf16_base_st: Path,
    adapter_dir: Path,
) -> Dict[Tuple[int, str], Tuple[torch.Tensor, Dict[str, float]]]:
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    r = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scaling = alpha / r
    assert cfg.get("use_dora", False) is True, "Expected DoRA adapter (use_dora=true)"
    assert cfg.get("fan_in_fan_out", False) is False, "Expected fan_in_fan_out=false"

    adapter_st = adapter_dir / "adapter_model.safetensors"
    merged: Dict[Tuple[int, str], Tuple[torch.Tensor, Dict[str, float]]] = {}

    with safe_open(str(bf16_base_st), framework="pt", device="cpu") as f_base, \
         safe_open(str(adapter_st), framework="pt", device="cpu") as f_ad:
        ad_keys = set(f_ad.keys())
        base_keys = set(f_base.keys())

        discovered_layers = sorted({
            int(k.split(".layers.")[1].split(".")[0])
            for k in ad_keys if ".layers." in k
        })
        print(f"[merge_dora] Adapter r={r}, alpha={alpha}, scaling={scaling:.4f}, layers={discovered_layers}", flush=True)

        for layer_idx in discovered_layers:
            for proj in TARGET_PROJS:
                ad_pref = f"base_model.model.model.language_model.layers.{layer_idx}.mixer.{proj}"
                base_key = f"llm.model.layers.{layer_idx}.mixer.{proj}.weight"
                assert base_key in base_keys, f"Missing base key: {base_key}"
                assert f"{ad_pref}.lora_A.weight" in ad_keys, f"Missing lora_A for {ad_pref}"
                assert f"{ad_pref}.lora_B.weight" in ad_keys, f"Missing lora_B for {ad_pref}"
                assert f"{ad_pref}.lora_magnitude_vector" in ad_keys, f"Missing magnitude for {ad_pref}"

                W_base = f_base.get_tensor(base_key).to(torch.float32)
                A = f_ad.get_tensor(f"{ad_pref}.lora_A.weight").to(torch.float32)
                B = f_ad.get_tensor(f"{ad_pref}.lora_B.weight").to(torch.float32)
                mag = f_ad.get_tensor(f"{ad_pref}.lora_magnitude_vector").to(torch.float32)

                delta = scaling * (B @ A)
                assert delta.shape == W_base.shape, f"Shape mismatch: {delta.shape} vs {W_base.shape}"
                W_sum = W_base + delta
                w_norm = torch.linalg.norm(W_sum, dim=1, keepdim=True).clamp(min=1e-12)
                W_merged = (mag.unsqueeze(1) / w_norm) * W_sum

                assert torch.isfinite(W_merged).all(), f"Non-finite merged weight at layer {layer_idx}.{proj}"

                rel_delta = float(torch.linalg.norm(W_merged - W_base) / torch.linalg.norm(W_base).clamp(min=1e-12))
                base_rn = torch.linalg.norm(W_base, dim=1).mean().item()
                new_rn = torch.linalg.norm(W_merged, dim=1).mean().item()
                rn_ratio = new_rn / max(base_rn, 1e-12)

                merged[(layer_idx, proj)] = (
                    W_merged,
                    {"rel_delta": rel_delta, "row_norm_ratio": rn_ratio},
                )

    print(f"[merge_dora] Computed {len(merged)} exact FP32 DoRA-merged matrices.", flush=True)
    return merged


def quantize_fp8_per_tensor(w_fp32: torch.Tensor, scale_shape: Tuple[int, ...]) -> Tuple[torch.Tensor, torch.Tensor, float]:
    amax = w_fp32.abs().max().clamp(min=1e-12)
    scale_val = (amax / FP8_MAX).to(torch.float32)
    scale_t = scale_val.reshape(scale_shape) if scale_shape else scale_val.reshape(())
    w_fp8 = (w_fp32 / scale_val).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    w_rec = w_fp8.to(torch.float32) * scale_val
    sig_pow = float((w_fp32 ** 2).mean().item())
    err_pow = float(((w_fp32 - w_rec) ** 2).mean().item())
    snr_db = 10.0 * math.log10(max(sig_pow, 1e-18) / max(err_pow, 1e-18))
    return w_fp8, scale_t, snr_db


def main() -> None:
    ap = argparse.ArgumentParser(description="Surgically merge Nemotron-3.5 DoRA-128 v3 (or v2) into official NVIDIA FP8 weights.")
    ap.add_argument("--fp8-base-dir", type=Path, required=True, help="Local dir of nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8")
    ap.add_argument("--bf16-base-st", type=Path, required=True, help="Path to BF16 model.safetensors of nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B")
    ap.add_argument("--adapter-dir", type=Path, required=True, help="Local dir of laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3 (or v2)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for merged FP8 + DoRA checkpoint")
    ap.add_argument("--mode", choices=["fp8_requant", "bf16_dora_attn"], default="fp8_requant",
                    help="fp8_requant (recommended, preserves exact ModelOpt FP8 schema) or bf16_dora_attn")
    args = ap.parse_args()

    t0 = time.monotonic()
    merged = compute_dora_merged_bf16_weights(args.bf16_base_st, args.adapter_dir)

    idx_path = args.fp8_base_dir / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map: Dict[str, str] = idx["weight_map"]

    shard_to_targets: Dict[str, List[Tuple[int, str, str]]] = defaultdict(list)
    for (layer_idx, proj) in sorted(merged.keys()):
        fp8_w_key = f"backbone.layers.{layer_idx}.mixer.{proj}.weight"
        assert fp8_w_key in weight_map, f"Expected key {fp8_w_key} not in FP8 index!"
        shard_to_targets[weight_map[fp8_w_key]].append((layer_idx, proj, fp8_w_key))

    touched_shards = set(shard_to_targets.keys())
    print(f"[merge_dora] Touched FP8 shards ({len(touched_shards)}): {sorted(touched_shards)}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for item in args.fp8_base_dir.iterdir():
        if item.name.startswith("."):
            continue
        dst = args.out_dir / item.name
        if dst.exists() or dst.is_symlink():
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            else:
                dst.unlink()
        if item.name in touched_shards or item.name in {"config.json", "model.safetensors.index.json"}:
            continue
        os.symlink(str(item.resolve()), str(dst))

    new_weight_map = dict(weight_map)
    cfg = json.loads((args.fp8_base_dir / "config.json").read_text(encoding="utf-8"))
    ignore_additions: List[str] = []
    report_rows = []

    for shard_name in sorted(touched_shards):
        src_shard = args.fp8_base_dir / shard_name
        dst_shard = args.out_dir / shard_name
        print(f"[merge_dora] Loading & patching {shard_name} ...", flush=True)
        tensors: Dict[str, torch.Tensor] = {}
        with safe_open(str(src_shard), framework="pt", device="cpu") as f_sh:
            meta = f_sh.metadata() or {}
            for k in f_sh.keys():
                tensors[k] = f_sh.get_tensor(k)

        for layer_idx, proj, w_key in shard_to_targets[shard_name]:
            w_merged, diag = merged[(layer_idx, proj)]
            pref = f"backbone.layers.{layer_idx}.mixer.{proj}"
            ws_key = f"{pref}.weight_scale"
            is_key = f"{pref}.input_scale"

            old_w = tensors[w_key]
            assert tuple(old_w.shape) == tuple(w_merged.shape), f"FP8 shape mismatch for {w_key}: {old_w.shape} vs {w_merged.shape}"
            old_ws = float(tensors[ws_key].item()) if ws_key in tensors else float("nan")

            if args.mode == "fp8_requant":
                scale_shape = tuple(tensors[ws_key].shape) if ws_key in tensors else ()
                w_fp8, new_ws, snr_db = quantize_fp8_per_tensor(w_merged, scale_shape)
                tensors[w_key] = w_fp8
                tensors[ws_key] = new_ws
                new_ws_f = float(new_ws.item())
                print(
                    f"  L{layer_idx:02d}.{proj:6s} {list(w_merged.shape)} | relΔ={diag['rel_delta']:.4f} "
                    f"| row_norm_ratio={diag['row_norm_ratio']:.4f} | w_scale {old_ws:.6f}->{new_ws_f:.6f} | FP8 SNR={snr_db:.2f} dB",
                    flush=True,
                )
                report_rows.append({
                    "layer": layer_idx, "proj": proj, "mode": args.mode,
                    "rel_delta": diag["rel_delta"], "row_norm_ratio": diag["row_norm_ratio"],
                    "old_w_scale": old_ws, "new_w_scale": new_ws_f, "fp8_snr_db": snr_db,
                })
            else:
                tensors[w_key] = w_merged.to(torch.bfloat16)
                for drop_k in (ws_key, is_key):
                    if drop_k in tensors:
                        del tensors[drop_k]
                    new_weight_map.pop(drop_k, None)
                ignore_additions.append(pref)
                print(
                    f"  L{layer_idx:02d}.{proj:6s} {list(w_merged.shape)} | BF16 EXACT | relΔ={diag['rel_delta']:.4f} "
                    f"| row_norm_ratio={diag['row_norm_ratio']:.4f}",
                    flush=True,
                )
                report_rows.append({
                    "layer": layer_idx, "proj": proj, "mode": args.mode,
                    "rel_delta": diag["rel_delta"], "row_norm_ratio": diag["row_norm_ratio"],
                })

        tmp_dst = dst_shard.with_suffix(".safetensors.tmp")
        save_file(tensors, str(tmp_dst), metadata=meta if meta else None)
        tmp_dst.replace(dst_shard)
        del tensors

    if args.mode == "bf16_dora_attn" and ignore_additions:
        qcfg = cfg.get("quantization_config", {})
        ign = list(qcfg.get("ignore", []))
        for p in ignore_additions:
            if p not in ign:
                ign.append(p)
        qcfg["ignore"] = ign
        cfg["quantization_config"] = qcfg

    (args.out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    idx["weight_map"] = new_weight_map
    (args.out_dir / "model.safetensors.index.json").write_text(json.dumps(idx, indent=2), encoding="utf-8")
    receipt = {
        "mode": args.mode,
        "fp8_base_dir": str(args.fp8_base_dir),
        "bf16_base_st": str(args.bf16_base_st),
        "adapter_dir": str(args.adapter_dir),
        "n_patched_matrices": len(report_rows),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "matrices": report_rows,
    }
    (args.out_dir / "dora_fp8_merge_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"[merge_dora] DONE in {time.monotonic()-t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
