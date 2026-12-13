"""
Input-drift monitoring.

At training time `reference_profile()` stores, for every feature, the bin edges and
training distribution. In production the service logs each scored payload; running
`drift_report()` over recent payloads computes the Population Stability Index (PSI)
per feature:  PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant shift
(retrain / investigate). A large shift means the patients being seen no longer look
like the data the model learned from, so its accuracy can no longer be assumed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-4


def reference_profile(X: pd.DataFrame, numeric: list[str], categorical: list[str],
                      binary: list[str], n_bins: int = 10) -> dict:
    prof: dict = {"numeric": {}, "categorical": {}, "binary": {}, "n_rows": int(len(X))}
    for c in numeric:
        s = X[c].dropna().astype(float)
        edges = np.unique(np.quantile(s, np.linspace(0, 1, n_bins + 1))) if len(s) else np.array([0.0, 1.0])
        edges[0], edges[-1] = -np.inf, np.inf
        counts = np.histogram(s, bins=edges)[0]
        prof["numeric"][c] = {"edges": [float(e) for e in edges],
                              "dist": (counts / max(counts.sum(), 1)).tolist(),
                              "missing_rate": float(X[c].isna().mean())}
    for c in categorical:
        vc = X[c].fillna("__missing__").astype(str).value_counts(normalize=True)
        prof["categorical"][c] = vc.to_dict()
    for c in binary:
        prof["binary"][c] = float(X[c].fillna(0).astype(float).mean())
    return prof


def _psi(expected, actual) -> float:
    e = np.clip(np.asarray(expected, float), EPS, None)
    a = np.clip(np.asarray(actual, float), EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(profile: dict, X: pd.DataFrame, min_rows: int = 30) -> dict:
    if len(X) < min_rows:
        return {"status": "insufficient_data", "n_rows": int(len(X)), "min_rows": min_rows, "features": {}}
    feats = {}
    for c, ref in profile["numeric"].items():
        if c not in X:
            continue
        s = X[c].dropna().astype(float)
        counts = np.histogram(s, bins=np.array(ref["edges"]))[0]
        feats[c] = _psi(ref["dist"], counts / max(counts.sum(), 1)) if len(s) else None
    for c, ref in profile["categorical"].items():
        if c not in X:
            continue
        cur = X[c].fillna("__missing__").astype(str).value_counts(normalize=True)
        keys = sorted(set(ref) | set(cur.index))
        feats[c] = _psi([ref.get(k, 0) for k in keys], [cur.get(k, 0) for k in keys])
    for c, p in profile["binary"].items():
        if c not in X:
            continue
        q = float(X[c].fillna(0).astype(float).mean())
        feats[c] = _psi([1 - p, p], [1 - q, q])
    scored = {k: round(v, 4) for k, v in feats.items() if v is not None}
    worst = sorted(scored.items(), key=lambda kv: -kv[1])
    level = lambda v: "significant" if v > 0.25 else "moderate" if v > 0.1 else "stable"  # noqa: E731
    return {
        "status": level(worst[0][1]) if worst else "stable",
        "n_rows": int(len(X)),
        "significant": [k for k, v in worst if v > 0.25],
        "moderate": [k for k, v in worst if 0.1 < v <= 0.25],
        "top_features": dict(worst[:10]),
    }
