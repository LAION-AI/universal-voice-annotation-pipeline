#!/usr/bin/env python3
"""Cross-Chunk Long-Audio Speaker Stitching for `laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3` (and `v2`).

Implements the Round 4 SOTA Unknown-K clustering pipeline validated on LongDiarBench-30m-Expressive
(12x 30-min = 6.0 hr expressive voice-acting with overlapping speech + music/SFX/atmos):
  - `cluster_speakers_loobic_consensus()` [Round 4 SOTA — 88.4% Test AVG, 95.6% on 8-spk, 81.2% on 30-spk, K_err=0.7]:
      * Recording-level mean-centering + L2-normalization (removes track-wide music/room bias)
      * Hard Cannot-Link constraints from overlapping turns (>= 0.15s)
      * Clean Multi-View Spectral Consensus (binary, weighted, whitened, unsupervised per-recording S_W-whitened, family views)
      * Multi-Scale Normalized Laplacian (p=4, 8, 15) + Global Leave-One-Out vMF-BIC + Non-Conflicting Inter-Centroid Repulsion
      * Duration-weighted Multi-Branch Spherical EM + Hard Cannot-Link Polish
  - `cluster_speakers_consensus_nme()` [Round 3 reference — 86.8% Test AVG, backwards-compatible]

Supports two operating modes:
  1. `wespeaker_r34` (lightweight zero-config default, auto-downloads 26 MB pinned ONNX from HF)
  2. Multi-branch SOTA ensembles (recommended 4-model C4: `w2v` + `redim_b6` + `redim_m_vb2` + `sim100`, zero NeMo dependency!)
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import KMeans

SR = 16000
TURN_HDR_RE = re.compile(r"^Speaker\s+(\d+)(?:\s*\([^)]*\))?\s*<(\d+(?:\.\d+)?)[–\-](\d+(?:\.\d+)?)>", re.M)


def _l2_norm(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def _center_whiten_norm(x: np.ndarray, center: bool = True, whiten_reg: float = 0.0) -> np.ndarray:
    u = _l2_norm(x.astype(np.float64))
    if center and len(u) > 2:
        u = u - u.mean(axis=0, keepdims=True)
    if whiten_reg > 0.0 and len(u) > 4:
        cov = (u.T @ u) / max(1, len(u) - 1)
        vals, vecs = np.linalg.eigh(cov)
        u = (u @ vecs) * (1.0 / np.sqrt(np.maximum(vals, 0.0) + whiten_reg))[None, :]
    return _l2_norm(u).astype(np.float32)


def _build_sim(
    embs: Dict[str, np.ndarray],
    branches: List[str],
    weights: List[float],
    cl_mat: np.ndarray,
    whiten_reg: float = 0.0,
    aqe_k: int = 0,
) -> np.ndarray:
    n = len(next(iter(embs.values())))
    wsum = sum(weights)
    S = np.zeros((n, n), dtype=np.float32)
    U_map = {b: _center_whiten_norm(embs[b], center=True, whiten_reg=whiten_reg) for b in branches}
    for b, w in zip(branches, weights):
        S += (w / wsum) * (U_map[b] @ U_map[b].T)
    S = 0.5 * (S + S.T)
    if aqe_k > 0 and n > aqe_k + 1:
        S_pick = S.copy()
        S_pick[cl_mat] = -1e6
        np.fill_diagonal(S_pick, -1e6)
        S_qe = np.zeros_like(S)
        for b, w in zip(branches, weights):
            U = U_map[b]
            U_new = U.copy()
            for i in range(n):
                top = np.argpartition(S_pick[i], -aqe_k)[-aqe_k:]
                sims = np.maximum(0.0, S_pick[i, top])
                m = sims > 0.38
                if np.any(m):
                    wts = (sims[m] ** 2.0).astype(np.float32)
                    U_new[i] = U[i] + (wts[:, None] * U[top[m]]).sum(axis=0)
            U_new = _l2_norm(U_new)
            S_qe += (w / wsum) * (U_new @ U_new.T)
        S = 0.5 * (S_qe + S_qe.T)
    S[cl_mat] = -1.0
    np.fill_diagonal(S, 1.0)
    return S


def _nme_spectral(
    S: np.ndarray,
    weighted: bool = True,
    power: float = 1.5,
    k_min: int = 2,
    k_max: int = 45,
    p_values: Tuple[int, ...] = (3, 4, 5, 7, 10, 14, 20, 28),
) -> np.ndarray:
    n = len(S)
    if n <= 2:
        return np.zeros(n, dtype=int)
    S_pos = np.maximum(0.0, S.copy())
    np.fill_diagonal(S_pos, 0.0)
    best_ratio = 1e9
    best_k, best_V = 2, None
    for p in p_values:
        if p >= n - 1:
            continue
        A = np.zeros((n, n), dtype=np.float64)
        idx = np.argsort(S_pos, axis=1)[:, -p:]
        for i in range(n):
            A[i, idx[i]] = (np.where(S_pos[i, idx[i]] > 0, S_pos[i, idx[i]] ** power, 0.0) if weighted else 1.0)
        A = 0.5 * (A + A.T)
        deg = A.sum(axis=1)
        z = deg < 1e-8
        if np.any(z):
            A[z, z] = 1e-4
            deg = A.sum(axis=1)
        d_inv = 1.0 / np.sqrt(np.maximum(deg, 1e-8))
        L = np.eye(n) - (A * d_inv[:, None] * d_inv[None, :])
        evals, evecs = np.linalg.eigh(0.5 * (L + L.T))
        evals = np.clip(evals, 0.0, 2.0)
        hi = min(k_max, n - 2)
        gaps = np.diff(evals[: hi + 1])
        if len(gaps) <= k_min:
            continue
        k_star = int(np.argmax(gaps[k_min - 1 : hi])) + k_min
        ratio = (p / n) / max(float(gaps[k_star - 1]) / (float(evals[hi]) + 1e-8), 1e-6)
        if ratio < best_ratio:
            best_ratio, best_k, best_V = ratio, k_star, evecs[:, :k_star]
    if best_V is None:
        return np.zeros(n, dtype=int)
    return KMeans(n_clusters=best_k, n_init=20, random_state=42).fit_predict(_l2_norm(best_V)).astype(int)


def cluster_speakers_consensus_nme(
    embs: Dict[str, np.ndarray],
    starts: np.ndarray,
    ends: np.ndarray,
    crop_durs: Optional[np.ndarray] = None,
    branch_weights: Optional[Dict[str, float]] = None,
    merge_thr: float = 0.60,
    em_iters: int = 5,
) -> np.ndarray:
    """Cluster turn speaker embeddings with Unknown-K Multi-View Consensus NME-SC + Spherical EM + CL Repair.

    Args:
        embs: Dict mapping branch name (e.g. 'r34', 'r293', 'sim100', 'w2v', 'titanet') -> (N, D) float32.
        starts, ends: Turn start/end timestamps in seconds (used to build exact overlap Cannot-Link matrix).
        crop_durs: Optional uncontested crop durations in seconds for quality-weighted prototypes.
        branch_weights: Optional per-branch weights; defaults to Dev-calibrated weights.
        merge_thr: Conservative centroid cosine threshold to merge split clusters with 0 CL conflicts.
    Returns:
        (N,) int array of global speaker IDs ordered by first appearance (1..K).
    """
    branches = sorted(embs.keys())
    n = len(starts)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n == 1 or not branches:
        return np.ones(n, dtype=int)
    if crop_durs is None:
        crop_durs = np.maximum(0.5, ends - starts)

    default_w = {"r34": 0.7, "r293": 1.2, "sim100": 1.3, "w2v": 1.8, "titanet": 1.0, "ecapa": 0.5}
    weights = [float((branch_weights or {}).get(b, default_w.get(b, 1.0))) for b in branches]
    wsum = float(sum(weights))

    # Exact Cannot-Link matrix: overlapping turns (>= 0.15s) cannot share a speaker ID
    cl_mat = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if min(float(ends[i]), float(ends[j])) - max(float(starts[i]), float(starts[j])) >= 0.15:
                cl_mat[i, j] = cl_mat[j, i] = True

    if n == 2:
        R = {b: _l2_norm(embs[b].astype(np.float64)) for b in branches}
        raw_sim = sum((w / wsum) * float(R[b][0] @ R[b][1]) for b, w in zip(branches, weights))
        if cl_mat[0, 1] or raw_sim < 0.35:
            order = np.argsort(starts)
            out = np.zeros(2, dtype=int)
            out[order[0]] = 1
            out[order[1]] = 2
            return out
        return np.ones(2, dtype=int)

    if n == 3:
        R = {b: _l2_norm(embs[b].astype(np.float64)) for b in branches}
        S_r = sum((w / wsum) * (R[b] @ R[b].T) for b, w in zip(branches, weights))
        # Evaluate all 5 set partitions of 3 items respecting Cannot-Link
        partitions = [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [0, 1, 2]]
        best_sc, best_p = -1e9, [0, 1, 2]
        for part in partitions:
            p_arr = np.asarray(part, dtype=int)
            cl_viol = any(cl_mat[i, j] and p_arr[i] == p_arr[j] for i in range(3) for j in range(i + 1, 3))
            if cl_viol:
                continue
            sc = 0.0
            for i in range(3):
                for j in range(i + 1, 3):
                    sc += (float(S_r[i, j]) - 0.35) if p_arr[i] == p_arr[j] else (0.35 - float(S_r[i, j]))
            if sc > best_sc:
                best_sc, best_p = sc, part
        remap: Dict[int, int] = {}
        out = np.zeros(3, dtype=int)
        for i in np.argsort(starts):
            c = int(best_p[i])
            if c not in remap:
                remap[c] = len(remap) + 1
            out[i] = remap[c]
        return out

    # Build multi-view co-association consensus matrix
    views = [
        (_build_sim(embs, branches, weights, cl_mat), False, 1.0, 1.5),
        (_build_sim(embs, branches, weights, cl_mat), True, 1.5, 2.0),
        (_build_sim(embs, branches, weights, cl_mat, whiten_reg=0.12), True, 1.5, 1.5),
        (_build_sim(embs, branches, weights, cl_mat, aqe_k=4), True, 1.5, 1.5),
    ]
    if "w2v" in embs and len(branches) > 1:
        views.append((_build_sim(embs, ["w2v"], [1.0], cl_mat), True, 1.5, 1.0))
    if "sim100" in embs and "r293" in embs and len(branches) > 2:
        views.append((_build_sim(embs, ["sim100", "r293"], [1.0, 1.0], cl_mat), True, 1.5, 1.0))

    C = np.zeros((n, n), dtype=np.float64)
    wtot = 0.0
    for Sv, wt, pw, vw in views:
        lbl = _nme_spectral(Sv, weighted=wt, power=pw)
        C += vw * (lbl[:, None] == lbl[None, :]).astype(np.float64)
        wtot += vw
    C /= wtot

    S_raw = np.maximum(0.0, _build_sim(embs, branches, weights, cl_mat))
    S_cons = 0.75 * C + 0.25 * S_raw
    S_cons[cl_mat] = 0.0
    np.fill_diagonal(S_cons, 1.0)
    cur = _nme_spectral(S_cons.astype(np.float32), weighted=True, power=1.0)

    # Duration-weighted Spherical EM + Hard Cannot-Link Repair
    U_map = {b: _center_whiten_norm(embs[b], center=True) for b in branches}
    wsum = sum(weights)
    all_idx = np.arange(n)

    def _protos(lbls):
        cids = sorted(set(int(x) for x in lbls))
        ps = {}
        for b in branches:
            P = []
            for c in cids:
                m = np.where(lbls == c)[0]
                wm = np.sqrt(np.maximum(0.5, crop_durs[m]))
                P.append(_l2_norm((wm[:, None] * U_map[b][m]).sum(axis=0, keepdims=True))[0])
            ps[b] = np.stack(P, axis=0)
        return cids, ps

    for _ in range(em_iters):
        cids, ps = _protos(cur)
        if len(cids) <= 1:
            break
        sc = sum((w / wsum) * (U_map[b] @ ps[b].T) for b, w in zip(branches, weights))
        nxt = cur.copy()
        top2 = np.sort(sc, axis=1)[:, -2:]
        for i in np.argsort(top2[:, 1] - top2[:, 0])[::-1]:
            for pos in np.argsort(sc[i])[::-1]:
                cand = cids[pos]
                others = np.where((nxt == cand) & (all_idx != i))[0]
                if len(others) > 0 and np.any(cl_mat[i, others]):
                    continue
                nxt[i] = cand
                break
        if np.array_equal(nxt, cur):
            break
        cur = nxt

    # Conservative centroid merge (0 CL conflicts)
    while True:
        cids, ps = _protos(cur)
        if len(cids) <= 1:
            break
        P_sim = sum((w / wsum) * (ps[b] @ ps[b].T) for b, w in zip(branches, weights))
        np.fill_diagonal(P_sim, -1.0)
        best_pair, best_v = None, merge_thr
        for a in range(len(cids)):
            for b_i in range(a + 1, len(cids)):
                if P_sim[a, b_i] > best_v:
                    ma, mb = np.where(cur == cids[a])[0], np.where(cur == cids[b_i])[0]
                    if np.any(cl_mat[np.ix_(ma, mb)]):
                        continue
                    best_v, best_pair = float(P_sim[a, b_i]), (cids[a], cids[b_i])
        if best_pair is None:
            break
        cur[cur == best_pair[1]] = best_pair[0]

    # Relabel cleanly 1..K in chronological order of first appearance!
    remap: Dict[int, int] = {}
    out = np.zeros(n, dtype=int)
    for i in np.argsort(starts):
        c = int(cur[i])
        if c not in remap:
            remap[c] = len(remap) + 1
        out[i] = remap[c]
    return out


def _unsupervised_sw_whiten(E: np.ndarray, S_guide: np.ndarray, cl_mat: np.ndarray, top_k: int = 3, min_sim: float = 0.50, lam: float = 0.18) -> np.ndarray:
    """100% unsupervised per-recording within-class S_W whitening (estimates emotion+music covariance from mutual pairs)."""
    U = _center_whiten_norm(E, center=True).astype(np.float64)
    n, d = U.shape
    Sg = S_guide.copy()
    np.fill_diagonal(Sg, -1.0)
    Sg[cl_mat] = -1.0
    topk = [set(np.argsort(Sg[i])[-top_k:].tolist()) for i in range(n)]
    diffs, wts = [], []
    for i in range(n):
        for j in topk[i]:
            if j > i and (i in topk[j]) and Sg[i, j] >= min_sim:
                diffs.append(U[i] - U[j])
                wts.append(float(Sg[i, j]))
    if len(diffs) < 10:
        return U.astype(np.float32)
    D = np.stack(diffs, axis=0)
    w = np.asarray(wts, dtype=np.float64)
    w /= w.sum()
    Sw = (D * w[:, None]).T @ D
    tr = float(np.trace(Sw)) / max(d, 1)
    if tr < 1e-8:
        return U.astype(np.float32)
    evals, evecs = np.linalg.eigh(Sw / tr)
    U_w = (U @ evecs) * (1.0 / np.sqrt(np.maximum(evals, 0.0) + lam))[None, :] @ evecs.T
    U_w = _l2_norm(U_w)
    return _l2_norm(U_w - U_w.mean(axis=0, keepdims=True)).astype(np.float32)


def cluster_speakers_loobic_consensus(
    embs: Dict[str, np.ndarray],
    starts: np.ndarray,
    ends: np.ndarray,
    crop_durs: Optional[np.ndarray] = None,
    branch_weights: Optional[Dict[str, float]] = None,
    pen_k: float = 0.05,
    tau_rep: float = 0.55,
    gamma_rep: float = 4.0,
    sing_val: float = 0.25,
    k_max: int = 42,
    em_iters: int = 5,
) -> np.ndarray:
    """Round 4 SOTA Unknown-K Speaker Clustering:
    Clean Multi-View Consensus + Multi-Scale Spectral (p=4,8,15) + Global Leave-One-Out vMF-BIC
    with Non-Conflicting Inter-Centroid Repulsion + Duration-Weighted Spherical EM + Hard Cannot-Link.

    Achieves 88.4% Held-Out Test AVG (95.6% on 8-spk, 81.2% on 30-spk, K_err=0.7) on LongDiarBench-30m
    with the compact 4-model ensemble (`w2v`, `redim_b6`, `redim_m_vb2`, `sim100`).
    """
    branches = sorted(embs.keys())
    n = len(starts)
    if n == 0:
        return np.zeros(0, dtype=int)
    if n <= 3 or not branches:
        return cluster_speakers_consensus_nme(embs, starts, ends, crop_durs, branch_weights)
    if crop_durs is None:
        crop_durs = np.maximum(0.5, ends - starts)

    default_w = {
        "w2v": 2.00, "redim_b6": 1.36, "redim_b6_single": 1.36,
        "redim_m_vb2": 1.23, "redim_m_vb2_single": 1.23, "sim100": 1.23,
        "r293": 1.19, "r221": 1.10, "redim_b5": 1.03,
        "ecapa1024_lm": 1.00, "campplus_lm": 0.99, "titanet": 0.85, "r34": 0.70,
    }
    weights = [float((branch_weights or {}).get(b, default_w.get(b, 1.0))) for b in branches]
    wsum = float(sum(weights))

    cl_mat = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(i + 1, n):
            if min(float(ends[i]), float(ends[j])) - max(float(starts[i]), float(starts[j])) >= 0.15:
                cl_mat[i, j] = cl_mat[j, i] = True

    R_map = {b: _l2_norm(embs[b].astype(np.float64)) for b in branches}
    U_map = {b: _center_whiten_norm(embs[b], center=True) for b in branches}
    S_main = sum((w / wsum) * (U_map[b] @ U_map[b].T) for b, w in zip(branches, weights))
    S_main = 0.5 * (S_main + S_main.T)

    # Single-speaker (K=1) safeguard BEFORE mean-centering can destroy a solo speaker's identity:
    # Only triggers when ZERO overlap Cannot-Link conflicts exist AND uncentered embeddings form one
    # cohesive hyperspherical cluster whose 2-way split has high inter-centroid cosine and no LOO gain.
    if not np.any(cl_mat):
        S_raw = sum((w / wsum) * (R_map[b] @ R_map[b].T) for b, w in zip(branches, weights))
        tri_raw = S_raw[np.triu_indices(n, 1)]
        p10_raw = float(np.percentile(tri_raw, 10))
        if p10_raw >= 0.25:
            _, s_vecs = np.linalg.eigh(S_main.astype(np.float64))
            lbl2 = (s_vecs[:, -1] >= 0.0).astype(int)
            if len(set(lbl2.tolist())) == 2:
                m0, m1 = np.where(lbl2 == 0)[0], np.where(lbl2 == 1)[0]
                c2_raw = sum(
                    (w / wsum)
                    * float(
                        _l2_norm(R_map[b][m0].mean(axis=0, keepdims=True))[0]
                        @ _l2_norm(R_map[b][m1].mean(axis=0, keepdims=True))[0]
                    )
                    for b, w in zip(branches, weights)
                )
                loo1_raw = sum(
                    (w / wsum) * float(np.sum(R_map[b] * _l2_norm(R_map[b].sum(axis=0)[None, :] - R_map[b])))
                    for b, w in zip(branches, weights)
                )
                loo2_raw = 0.0
                for m_sub in (m0, m1):
                    if len(m_sub) >= 2:
                        loo2_raw += sum(
                            (w / wsum)
                            * float(np.sum(R_map[b][m_sub] * _l2_norm(R_map[b][m_sub].sum(axis=0)[None, :] - R_map[b][m_sub])))
                            for b, w in zip(branches, weights)
                        )
                if c2_raw >= 0.60 and loo1_raw >= loo2_raw - 0.10:
                    return np.ones(n, dtype=int)
            else:
                return np.ones(n, dtype=int)

    S_main_cl = S_main.copy()
    S_main_cl[cl_mat] = -1.0
    np.fill_diagonal(S_main_cl, 1.0)

    S_wh = _build_sim(embs, branches, weights, cl_mat, whiten_reg=0.12)
    U_sw = {b: _unsupervised_sw_whiten(embs[b], S_main, cl_mat, lam=0.18) for b in branches}
    S_sw = sum((w / wsum) * (U_sw[b] @ U_sw[b].T) for b, w in zip(branches, weights))
    S_sw[cl_mat] = -1.0
    np.fill_diagonal(S_sw, 1.0)

    views = [
        (S_main_cl, False, 1.0, 1.5),
        (S_main_cl, True, 1.5, 2.2),
        (S_wh, True, 1.5, 1.4),
        (S_sw, True, 1.5, 1.4),
    ]
    if "w2v" in embs and len(branches) > 1:
        views.append((_build_sim(embs, ["w2v"], [1.0], cl_mat), True, 1.5, 1.2))
    redims = [b for b in branches if b.startswith("redim_")]
    if redims and len(branches) > len(redims):
        views.append((_build_sim(embs, redims, [default_w.get(b, 1.0) for b in redims], cl_mat), True, 1.5, 1.3))
    cnns = [b for b in branches if b in ("sim100", "r293", "r221")]
    if cnns and len(branches) > len(cnns):
        views.append((_build_sim(embs, cnns, [1.0] * len(cnns), cl_mat), True, 1.5, 1.0))

    C = np.zeros((n, n), dtype=np.float64)
    wtot = 0.0
    for Sv, wt, pw, vw in views:
        lbl = _nme_spectral(Sv, weighted=wt, power=pw)
        C += vw * (lbl[:, None] == lbl[None, :]).astype(np.float64)
        wtot += vw
    C /= wtot

    S_cons = 0.72 * C + 0.28 * np.maximum(0.0, S_main_cl)
    S_cons[cl_mat] = 0.0
    np.fill_diagonal(S_cons, 1.0)

    # Multi-scale normalized Laplacian (p = 4, 8, 15) handles both small K and large K cleanly
    S_pos = np.maximum(0.0, S_cons.astype(np.float64))
    np.fill_diagonal(S_pos, 0.0)
    A = np.zeros((n, n), dtype=np.float64)
    for p, wp in ((4, 0.45), (8, 0.35), (15, 0.20)):
        pu = min(p, max(2, n - 2))
        Ap = np.zeros((n, n), dtype=np.float64)
        idx = np.argsort(S_pos, axis=1)[:, -pu:]
        for i in range(n):
            vals = S_pos[i, idx[i]]
            Ap[i, idx[i]] = np.where(vals > 0.0, vals ** 1.5, 0.0)
        Ap = 0.5 * (Ap + Ap.T)
        Ap /= max(Ap.mean(), 1e-8)
        A += wp * Ap
    d_inv = 1.0 / np.sqrt(np.maximum(A.sum(axis=1), 1e-6))
    L = np.eye(n) - (A * d_inv[:, None] * d_inv[None, :])
    _, evecs = np.linalg.eigh(0.5 * (L + L.T))

    all_idx = np.arange(n)

    def _polish(cur_l: np.ndarray) -> np.ndarray:
        cur = cur_l.copy()
        for _ in range(em_iters):
            cids = sorted(set(int(x) for x in cur))
            if len(cids) <= 1:
                break
            ps = {}
            for b in branches:
                U = U_map[b]
                ps[b] = np.stack([
                    _l2_norm((np.sqrt(np.maximum(0.5, crop_durs[cur == c]))[:, None] * U[cur == c]).sum(axis=0, keepdims=True))[0]
                    for c in cids
                ], axis=0)
            sc = sum((w / wsum) * (U_map[b] @ ps[b].T) for b, w in zip(branches, weights))
            nxt = cur.copy()
            top2 = np.sort(sc, axis=1)[:, -2:]
            for i in np.argsort(top2[:, 1] - top2[:, 0])[::-1]:
                for pos in np.argsort(sc[i])[::-1]:
                    cand = cids[pos]
                    others = np.where((nxt == cand) & (all_idx != i))[0]
                    if len(others) > 0 and np.any(cl_mat[i, others]):
                        continue
                    nxt[i] = cand
                    break
            if np.array_equal(nxt, cur):
                break
            cur = nxt
        return cur

    best_obj, best_lbl = -1e9, None
    hi_k = min(k_max, n - 1)
    # On short clips (N < 24 turns), disable the long-recording singleton reward and guard repulsion
    # with uncentered cosine so 2–4 speaker clips do not shatter into N-1 fake singletons while
    # leaving long recordings (N >= 24, e.g. LongDiarBench-30m) 100% bit-for-bit unchanged.
    short_clip = n < 24
    eff_sing_val = 0.0 if short_clip else sing_val
    for k in range(2, hi_k + 1):
        V = _l2_norm(evecs[:, :k])
        lbl = _polish(KMeans(n_clusters=k, n_init=12, random_state=42).fit_predict(V).astype(int))
        cids = sorted(set(int(x) for x in lbl))
        keff = len(cids)
        members = [np.where(lbl == c)[0] for c in cids]
        n_sing = sum(1 for m in members if len(m) == 1)
        n_cl = sum(int(cl_mat[np.ix_(m, m)].sum()) // 2 for m in members if len(m) >= 2)
        loo_ns = 0.0
        protos = {}
        protos_raw = {}
        for b, w in zip(branches, weights):
            U = U_map[b]
            R = R_map[b]
            p_list = []
            pr_list = []
            for m in members:
                p_list.append(_l2_norm(U[m].mean(axis=0, keepdims=True))[0])
                if short_clip:
                    pr_list.append(_l2_norm(R[m].mean(axis=0, keepdims=True))[0])
                if len(m) >= 2:
                    loo = _l2_norm(U[m].sum(axis=0)[None, :] - U[m])
                    loo_ns += (w / wsum) * float(np.sum(U[m] * loo))
            protos[b] = np.stack(p_list, axis=0)
            if short_clip:
                protos_raw[b] = np.stack(pr_list, axis=0)
        rep = 0.0
        if gamma_rep > 0.0 and keff > 1:
            P_sim = sum((w / wsum) * (protos[b] @ protos[b].T) for b, w in zip(branches, weights))
            if short_clip:
                P_sim_raw = sum((w / wsum) * (protos_raw[b] @ protos_raw[b].T) for b, w in zip(branches, weights))
                P_sim = np.maximum(P_sim, P_sim_raw)
            np.fill_diagonal(P_sim, -1.0)
            for a in range(keff):
                for b_i in range(a + 1, keff):
                    if np.any(cl_mat[np.ix_(members[a], members[b_i])]):
                        P_sim[a, b_i] = P_sim[b_i, a] = -1.0
            rep = float(np.sum(np.maximum(0.0, P_sim.max(axis=1) - tau_rep)))
        obj = loo_ns + eff_sing_val * n_sing - pen_k * keff - gamma_rep * rep - 3.0 * n_cl
        if obj > best_obj:
            best_obj, best_lbl = obj, lbl

    remap: Dict[int, int] = {}
    out = np.zeros(n, dtype=int)
    for i in np.argsort(starts):
        c = int(best_lbl[i])
        if c not in remap:
            remap[c] = len(remap) + 1
        out[i] = remap[c]
    return out


class LightweightR34Embedder:
    """Zero-config lightweight fallback embedder using pinned WeSpeaker VoxCeleb ResNet34-LM ONNX (26 MB)."""

    REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
    REV = "f0c48c298fd835726c27956a5d617bad7115627e"
    FILE = "voxceleb_resnet34_LM.onnx"

    def __init__(self, device: str = "cpu"):
        import kaldi_native_fbank as knf
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        onnx_p = hf_hub_download(self.REPO, self.FILE, revision=self.REV)
        self.fb = knf.FbankOptions()
        self.fb.mel_opts.num_bins = 80
        self.fb.frame_opts.dither = 0.0
        self.fb.frame_opts.window_type = "hamming"
        provs = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device.startswith("cuda") else ["CPUExecutionProvider"])
        self.sess = ort.InferenceSession(onnx_p, providers=provs)
        self.inp_name = self.sess.get_inputs()[0].name

    def embed(self, wav16: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf

        if len(wav16) < 1600:
            wav16 = np.pad(wav16, (0, 1600 - len(wav16)))
        fb = knf.OnlineFbank(self.fb)
        fb.accept_waveform(SR, (wav16.astype(np.float32) * 32768.0).tolist())
        fb.input_finished()
        f = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)
        f = (f - f.mean(axis=0, keepdims=True))[None]
        return self.sess.run(None, {self.inp_name: f})[0].reshape(-1).astype(np.float32)


def stitch_transcript_speakers(transcript: str, wav16: np.ndarray, embedder: Optional[LightweightR34Embedder] = None) -> Tuple[str, Dict[str, int]]:
    """Re-assign global Speaker 1..K IDs across a multi-chunk Nemotron-3.5 DoRA-v2 transcript."""
    matches = list(TURN_HDR_RE.finditer(transcript))
    if len(matches) <= 1:
        return transcript, {"n_turns": len(matches), "n_speakers_global": len(matches)}
    if embedder is None:
        embedder = LightweightR34Embedder()

    starts = np.array([float(m.group(2)) for m in matches], dtype=np.float32)
    ends = np.array([float(m.group(3)) for m in matches], dtype=np.float32)
    vecs, durs = [], []
    n_samples = len(wav16)
    for i in range(len(matches)):
        s0, e0 = float(starts[i]), float(ends[i])
        # Extract uncontested sole span where no other turn overlaps!
        others = sorted(
            (max(s0, float(starts[j])), min(e0, float(ends[j])))
            for j in range(len(matches))
            if j != i and float(ends[j]) > s0 and float(starts[j]) < e0
        )
        cur, sole = s0, []
        for os0, oe0 in others:
            if os0 > cur + 0.02:
                sole.append((cur, os0))
            cur = max(cur, oe0)
        if e0 > cur + 0.02:
            sole.append((cur, e0))
        lo, hi = max(sole, key=lambda x: x[1] - x[0]) if sole else (s0, e0)
        if hi - lo > 12.0:
            mid = 0.5 * (lo + hi)
            lo, hi = mid - 6.0, mid + 6.0
        crop = wav16[max(0, int(lo * SR)) : min(n_samples, int(hi * SR))]
        vecs.append(embedder.embed(crop))
        durs.append(max(0.2, len(crop) / float(SR)))

    global_ids = cluster_speakers_consensus_nme(
        {"r34": np.stack(vecs, axis=0)}, starts, ends, np.asarray(durs, dtype=np.float32)
    )
    # Rewrite Speaker N headers cleanly from end to start
    parts = list(transcript)
    for m, gid in reversed(list(zip(matches, global_ids))):
        s_i, e_i = m.span(1)
        parts[s_i:e_i] = list(str(int(gid)))
    return "".join(parts), {"n_turns": len(matches), "n_speakers_global": int(len(set(global_ids)))}


C4_WEIGHTS: Dict[str, float] = {
    "w2v": 2.00,
    "redim_b6": 1.36,
    "redim_m_vb2": 1.23,
    "sim100": 1.23,
}


class C4Embedder:
    """Frozen Round-4 SOTA 4-Model, 3-Family Speaker Embedder (zero NeMo dependency!).

    Branches:
      - `w2v`         : W2V-BERT 2.0 + Adapter MFA LM (SSL Transformer, weight 2.00)
      - `redim_b6`    : IDRnD ReDimNet-B6 vox2-ft_lm (2D-1D Reshaping, weight 1.36)
      - `redim_m_vb2` : IDRnD ReDimNet-M vb2+vox2+cnc (1.1M+ multilingual spks, weight 1.23)
      - `sim100`      : VoxBlink2 SimAM-ResNet100 FT (Deep 2D CNN, weight 1.23)

    Expects `models_dir` prepared by `scripts/fetch_models.py` (containing `sim100.onnx`,
    `w2v/` checkpoint, `wespeaker/` source, and optional local `w2v-bert-2.0` path).
    ReDimNet checkpoints are fetched automatically via `torch.hub.load('IDRnD/ReDimNet', ...)`.
    """

    def __init__(
        self,
        models_dir: Path,
        bert_model: str = "facebook/w2v-bert-2.0",
        device: str = "cuda:0",
    ):
        import sys
        import types
        import kaldi_native_fbank as knf
        import onnxruntime as ort
        import torch
        import yaml

        self.device = device
        root = Path(models_dir)
        spk_dir = (root / "speakers") if (root / "speakers").is_dir() else root
        self.models_dir = spk_dir
        if bert_model == "facebook/w2v-bert-2.0" and (spk_dir / "bert").is_dir():
            bert_model = str(spk_dir / "bert")
        dev_id = int(device.split(":")[1]) if ":" in device else 0

        self.fb_opts = knf.FbankOptions()
        self.fb_opts.mel_opts.num_bins = 80
        self.fb_opts.frame_opts.dither = 0.0
        self.fb_opts.frame_opts.window_type = "hamming"

        # 1. SimAM-ResNet100 ONNX
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        so.log_severity_level = 3
        provs = (
            [("CUDAExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"]
            if device.startswith("cuda")
            else ["CPUExecutionProvider"]
        )
        self.sim100 = ort.InferenceSession(str(self.models_dir / "sim100.onnx"), sess_options=so, providers=provs)
        self.sim100_in = self.sim100.get_inputs()[0].name

        # 2. W2V-BERT 2.0 Adapter MFA
        wes_src = root / "wespeaker-source" / "wespeaker"
        if not wes_src.is_dir():
            wes_src = self.models_dir / "wespeaker"
        if (wes_src / "wespeaker").is_dir():
            wes_src = wes_src / "wespeaker"
        for mname, path in [
            ("wespeaker", wes_src),
            ("wespeaker.models", wes_src / "models"),
            ("wespeaker.frontend", wes_src / "frontend"),
        ]:
            mod = types.ModuleType(mname)
            mod.__path__ = [str(path)]
            sys.modules[mname] = mod
        sys.modules["wespeaker"].models = sys.modules["wespeaker.models"]
        sys.modules["wespeaker"].frontend = sys.modules["wespeaker.frontend"]

        from wespeaker.frontend.w2vbert import W2VBertFrontend
        from wespeaker.models.w2vbert_adapter_mfa import W2VBert_Adapter_MFA

        w2v_dir = self.models_dir / "w2v"
        settings = yaml.safe_load((w2v_dir / "config.yaml").read_text(encoding="utf-8"))
        w2v = W2VBert_Adapter_MFA(**settings["model_args"])
        kw = dict(settings["dataset_args"]["w2vbert_args"], model_name=bert_model, download_dir=str(self.models_dir))
        if kw.get("model_config_file"):
            cand_bert_cfg = Path(bert_model) / "config.json" if Path(bert_model).is_dir() else None
            cand_w2v_cfg = w2v_dir / Path(kw["model_config_file"]).name
            if cand_bert_cfg is not None and cand_bert_cfg.is_file():
                kw["model_config_file"] = str(cand_bert_cfg)
            elif cand_w2v_cfg.is_file():
                kw["model_config_file"] = str(cand_w2v_cfg)
            else:
                kw["model_config_file"] = None
        w2v.add_module("frontend", W2VBertFrontend(**kw, sample_rate=SR))
        ckpt = torch.load(w2v_dir / "avg_model.pt", map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
        missing, unexpected = w2v.load_state_dict(state, strict=False)
        bad_keys = [k for k in (missing + unexpected) if "projection" not in k]
        if bad_keys:
            raise RuntimeError(f"WeSpeaker W2V-BERT checkpoint key mismatch: {bad_keys[:8]}")
        self.w2v = w2v.to(device).eval().requires_grad_(False)

        # 3 & 4. IDRnD ReDimNet-B6 + multilingual ReDimNet-M (vb2+vox2+cnc)
        self.redim_b6 = (
            torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="b6", train_type="ft_lm", dataset="vox2", trust_repo=True)
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.redim_m_vb2 = (
            torch.hub.load("IDRnD/ReDimNet", "ReDimNet", model_name="M", train_type="ft_mix", dataset="vb2+vox2+cnc", trust_repo=True)
            .to(device)
            .eval()
            .requires_grad_(False)
        )

    def _fbank(self, crop: np.ndarray) -> np.ndarray:
        import kaldi_native_fbank as knf

        fb = knf.OnlineFbank(self.fb_opts)
        fb.accept_waveform(SR, (crop.astype(np.float32) * 32768.0).tolist())
        fb.input_finished()
        f = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]).astype(np.float32)
        return (f - f.mean(axis=0, keepdims=True))[None]

    def embed_crop(self, crop: np.ndarray) -> Dict[str, np.ndarray]:
        import torch

        if len(crop) < 4000:
            crop = np.pad(crop, (0, 4000 - len(crop)))
        f = self._fbank(crop)
        e_sim = self.sim100.run(None, {self.sim100_in: f})[0].reshape(-1).astype(np.float32)
        wav_t = torch.from_numpy(crop.astype(np.float32))[None].to(self.device)
        wav_len = torch.tensor([len(crop)], dtype=torch.long, device=self.device)
        with torch.inference_mode():
            feats, _ = self.w2v.frontend(wav_t, wav_len)
            w_out = self.w2v(feats)
            if isinstance(w_out, (tuple, list)):
                w_out = w_out[-1]
            e_w2v = w_out.float().cpu().numpy().reshape(-1).astype(np.float32)
            e_b6 = self.redim_b6(wav_t).float().cpu().numpy().reshape(-1).astype(np.float32)
            e_mv = self.redim_m_vb2(wav_t).float().cpu().numpy().reshape(-1).astype(np.float32)
        return {"w2v": e_w2v, "redim_b6": e_b6, "redim_m_vb2": e_mv, "sim100": e_sim}


def match_clusters_to_roster(
    turn_embs: Dict[str, np.ndarray],
    global_ids: np.ndarray,
    crop_durs: np.ndarray,
    roster_embs: Dict[str, Dict[str, np.ndarray]],
    threshold: float = 0.36,
    margin: float = 0.05,
) -> Dict[int, Dict[str, object]]:
    """Optionally map discovered global speaker clusters (1..K) to enrolled roster aliases.

    Uses duration-weighted multi-branch cluster centroids with one-to-one Hungarian/greedy
    assignment. Clusters below `threshold` or within `margin` of the runner-up keep `Speaker N`.
    """
    branches = sorted(set(turn_embs.keys()) & set(next(iter(roster_embs.values())).keys())) if roster_embs else []
    unique_cids = sorted(set(int(x) for x in global_ids))
    if not branches or not roster_embs:
        return {cid: {"label": f"Speaker {cid}", "matched": False, "score": None} for cid in unique_cids}

    weights = [C4_WEIGHTS.get(b, 1.0) for b in branches]
    wsum = sum(weights)

    # Duration-weighted cluster centroids per branch
    centroids: Dict[int, Dict[str, np.ndarray]] = {}
    for cid in unique_cids:
        idx = np.where(global_ids == cid)[0]
        dw = np.sqrt(np.maximum(0.2, crop_durs[idx])).astype(np.float64)
        centroids[cid] = {}
        for b in branches:
            u = _l2_norm(turn_embs[b][idx].astype(np.float64))
            centroids[cid][b] = _l2_norm((dw[:, None] * u).sum(axis=0, keepdims=True))[0]

    aliases = sorted(roster_embs.keys())
    scores = np.zeros((len(unique_cids), len(aliases)), dtype=np.float64)
    for ci, cid in enumerate(unique_cids):
        for ai, alias in enumerate(aliases):
            s = 0.0
            for b, w in zip(branches, weights):
                rv = _l2_norm(roster_embs[alias][b].astype(np.float64).reshape(1, -1))[0]
                s += (w / wsum) * float(centroids[cid][b] @ rv)
            scores[ci, ai] = s

    out: Dict[int, Dict[str, object]] = {}
    used_aliases = set()
    # Assign highest-confidence clusters first
    order = sorted(range(len(unique_cids)), key=lambda ci: float(scores[ci].max()), reverse=True)
    for ci in order:
        cid = unique_cids[ci]
        row = scores[ci]
        ranked = sorted(range(len(aliases)), key=lambda ai: float(row[ai]), reverse=True)
        best_ai = ranked[0]
        best_s = float(row[best_ai])
        second_s = float(row[ranked[1]]) if len(ranked) > 1 else -1.0
        if aliases[best_ai] not in used_aliases and best_s >= threshold and (best_s - second_s) >= margin:
            used_aliases.add(aliases[best_ai])
            out[cid] = {"label": aliases[best_ai], "matched": True, "score": round(best_s, 4)}
        else:
            out[cid] = {"label": f"Speaker {cid}", "matched": False, "score": round(best_s, 4)}
    return out
