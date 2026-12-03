"""Portable four-branch speaker verification and cohort calibration."""

from collections import defaultdict
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

BRANCHES = ("r34", "r293", "sim100", "w2v")


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm < 1e-8):
        raise ValueError("Invalid speaker embedding")
    return x / norm


def features(refs, query, rd, qd, bank):
    r, q = unit(refs), unit(query)

    def cohort(v):
        top = np.sort(v @ bank.T, axis=1)[:, -20:]
        return top.mean(1), np.maximum(top.std(1), 1e-4)

    rm, rs = cohort(r)
    qm, qs = cohort(q)
    cosine = q @ r.T
    z = 0.5 * (
        (cosine - rm[None, :]) / rs[None, :] + (cosine - qm[:, None]) / qs[:, None]
    )

    def symmetric(a, b):
        lo, hi = np.minimum(a[None, :], b[:, None]), np.maximum(a[None, :], b[:, None])
        return [lo, hi, hi - lo, hi / np.maximum(np.abs(lo), 1e-3)]

    return np.stack(
        [z]
        + symmetric(np.asarray(rd), np.asarray(qd))
        + symmetric(np.linalg.norm(refs, axis=1), np.linalg.norm(query, axis=1))
        + symmetric(rm, qm),
        axis=-1,
    )


def fit_branch(episodes):
    grouped = defaultdict(list)
    for e in episodes:
        for person, v in zip(e["ref_people"], unit(e["refs"])):
            grouped[person].append(v)
    people = sorted(grouped)
    bank = unit(np.stack([np.mean(grouped[p], axis=0) for p in people]))
    xx = []
    yy = []
    for e in episodes:
        if not len(e["refs"]) or not len(e["query"]):
            continue
        omit = set(e["ref_people"]) | set(e["all_people"])
        cohort = bank[[p not in omit for p in people]]
        if len(cohort) < 20:
            raise ValueError(
                "Need at least 20 unrelated cohort speakers per fit episode"
            )
        xx.append(
            features(e["refs"], e["query"], e["rd"], e["qd"], cohort).reshape(-1, 13)
        )
        yy.extend(q == r for q in e["query_people"] for r in e["ref_people"])
    x = np.concatenate(xx)
    y = np.array(yy, dtype=bool)
    mu = x.mean(0)
    sd = x.std(0)
    sd[sd < 1e-8] = 1
    if not y.any() or y.all():
        raise ValueError("Need positive and negative fit trials")
    z = (x - mu) / sd
    sign = np.where(y, 1.0, -1.0)
    weights = np.where(y, 0.5 / sum(y), 0.5 / sum(~y))

    def loss(p):
        w, b = p[:-1], p[-1]
        a = z @ w + b
        d = -weights * sign * expit(-sign * a)
        return weights @ np.logaddexp(0.0, -sign * a) + (w @ w) / (2 * len(y)), np.r_[
            z.T @ d + w / len(y), d.sum()
        ]

    fit = minimize(
        loss, np.zeros(14), jac=True, method="L-BFGS-B", options={"maxiter": 500}
    )
    if not fit.success:
        raise RuntimeError(fit.message)
    return dict(bank=bank, mean=mu, std=sd, linear=fit.x)


def score(refs, query, rd, qd, backend):
    scores = []
    for branch in BRANCHES:
        r, q = refs[branch], query[branch]
        if backend is None:
            scores.append(unit(q) @ unit(r).T)
        else:
            c = {
                k: backend[branch + "_" + k] for k in ("mean", "std", "bank", "linear")
            }
            f = features(r, q, rd, qd, c["bank"])
            scores.append(
                ((f - c["mean"]) / c["std"]) @ c["linear"][:-1] + c["linear"][-1]
            )
    return np.mean(scores, axis=0)
