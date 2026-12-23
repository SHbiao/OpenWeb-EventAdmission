"""Surface-logit baselines, failure-state-aware fusion, and BGE-M3 linear encoder heads."""
from __future__ import annotations

import math
from typing import Dict, Tuple
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.layerprobe.probe import l2_normalize_rows


def _zscore_params(x: np.ndarray) -> Tuple[float, float]:
    valid = x[np.isfinite(x)]
    if len(valid) == 0:
        return 0.0, 1.0
    return float(np.mean(valid)), max(float(np.std(valid)), 1e-6)


def _select_fit_tau_d(y: np.ndarray, zd_masked: np.ndarray) -> float:
    """Select Direct DEV Fit operating cutoff maximizing (TP, -FP, thr) under FPR <= 20%."""
    n_neg = int(np.sum(y == 0))
    best = None
    for t in np.r_[np.inf, np.unique(zd_masked[np.isfinite(zd_masked)])]:
        hit = np.zeros(len(y), dtype=bool) if math.isinf(t) else (np.isfinite(zd_masked) & (zd_masked >= t))
        tp = int(np.sum(hit & (y == 1)))
        fp = int(np.sum(hit & (y == 0)))
        if 5 * fp <= n_neg:
            cand = (tp, -fp, float(t))
            if best is None or cand > best:
                best = cand
    return float(best[2]) if best is not None else 0.0


def fit_surface_fusion_heads(
    direct_logits: np.ndarray,
    validity_logits: np.ndarray,
    ext_states: np.ndarray,
    y_fit: np.ndarray,
    C: float = 1.0,
    margin_budget_q: float = 0.30,
) -> Dict:
    """Fit Direct, Mask-Fusion, State-Fusion heads and Margin-Router cutoff strictly on DEV Fit."""
    d = np.asarray(direct_logits, dtype=np.float64)
    v = np.asarray(validity_logits, dtype=np.float64)
    st = np.asarray(ext_states)
    y = np.asarray(y_fit, dtype=np.int8)

    mu_d, sd_d = _zscore_params(d)
    mu_v, sd_v = _zscore_params(v)

    zd = np.where(np.isfinite(d), (d - mu_d) / sd_d, 0.0)
    zv = np.where(np.isfinite(v), (v - mu_v) / sd_v, 0.0)
    ok = (st == "VALID_SCORE").astype(np.float64)
    empty = (st == "VALID_EMPTY").astype(np.float64)
    fail = (st == "TECH_FAILURE").astype(np.float64)

    def _fit(X: np.ndarray) -> list:
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(X, y)
        return [float(clf.intercept_[0])] + [float(c) for c in clf.coef_[0]]

    heads = {
        "Direct": _fit(zd[:, None]),
        "Mask_Fusion": _fit(np.column_stack([zd, zv * ok, ok])),
        "State_Fusion": _fit(np.column_stack([zd, zv * ok, empty, fail])),
    }
    tau_d = _select_fit_tau_d(y, np.where(np.isfinite(d), zd, np.nan))
    prio = -np.abs(zd - tau_d)
    prio[~np.isfinite(d)] = np.inf
    margin_cutoff = float(np.quantile(prio[np.isfinite(prio)], 1.0 - margin_budget_q))

    return {
        "scales": {"d": [mu_d, sd_d], "v": [mu_v, sd_v]},
        "heads": heads,
        "tau_d": tau_d,
        "margin_cutoff_30pct": margin_cutoff,
    }


def compute_oof_state_fusion_logits(
    direct_logits: np.ndarray,
    validity_logits: np.ndarray,
    ext_states: np.ndarray,
    y_fit: np.ndarray,
    n_splits: int = 5,
    seed: int = 20260928,
) -> np.ndarray:
    """Exact leak-free 5-fold OOF State-Fusion decision_function logits on DEV Fit."""
    d = np.asarray(direct_logits, dtype=np.float64)
    v = np.asarray(validity_logits, dtype=np.float64)
    st = np.asarray(ext_states)
    y = np.asarray(y_fit, dtype=np.int8)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(np.zeros(len(y)), y):
        dm, ds = float(np.nanmean(d[tr])), max(float(np.nanstd(d[tr])), 1e-6)
        vm, vs = float(np.nanmean(v[tr])), max(float(np.nanstd(v[tr])), 1e-6)

        def _mk(ix: np.ndarray) -> np.ndarray:
            zdi = np.where(np.isfinite(d[ix]), (d[ix] - dm) / ds, 0.0)
            zvi = np.where(np.isfinite(v[ix]), (v[ix] - vm) / vs, 0.0)
            return np.column_stack([
                zdi,
                zvi,
                (st[ix] == "VALID_EMPTY").astype(np.float64),
                (st[ix] == "TECH_FAILURE").astype(np.float64),
            ])

        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(_mk(tr), y[tr])
        oof[va] = clf.decision_function(_mk(va))
    return oof


def score_surface_fusion_heads(
    direct_logits: np.ndarray,
    validity_logits: np.ndarray,
    ext_states: np.ndarray,
    params: Dict,
) -> Dict[str, np.ndarray]:
    """Compute complete-stream scores for Direct, Extraction, Mask-Fusion, State-Fusion, and Margin-Router."""
    d = np.asarray(direct_logits, dtype=np.float64)
    v = np.asarray(validity_logits, dtype=np.float64)
    st = np.asarray(ext_states)

    mu_d, sd_d = params["scales"]["d"]
    mu_v, sd_v = params["scales"]["v"]
    zd = np.where(np.isfinite(d), (d - mu_d) / sd_d, 0.0)
    zv = np.where(np.isfinite(v), (v - mu_v) / sd_v, 0.0)
    ok = (st == "VALID_SCORE").astype(np.float64)
    empty = (st == "VALID_EMPTY").astype(np.float64)
    fail = (st == "TECH_FAILURE").astype(np.float64)

    def _apply(head: list, X: np.ndarray) -> np.ndarray:
        return expit(head[0] + np.sum(X * np.array(head[1:], dtype=np.float64), axis=1))

    p_direct = _apply(params["heads"]["Direct"], zd[:, None])
    p_direct[~np.isfinite(d)] = np.nan

    p_mask = _apply(params["heads"]["Mask_Fusion"], np.column_stack([zd, zv * ok, ok]))
    p_mask[~(np.isfinite(d) | np.isfinite(v))] = np.nan

    p_state = _apply(params["heads"]["State_Fusion"], np.column_stack([zd, zv * ok, empty, fail]))

    prio = -np.abs(zd - float(params["tau_d"]))
    prio[~np.isfinite(d)] = np.inf
    route_flag = prio >= float(params["margin_cutoff_30pct"])
    p_margin = np.where(route_flag, p_state, p_direct)

    return {
        "Direct": p_direct,
        "Extraction": v.copy(),
        "Mask_Fusion": p_mask,
        "State_Fusion": p_state,
        "Margin_Router": p_margin,
        "route_flag": route_flag.astype(np.int8),
        "zd": zd,
    }


def fit_bge_lr_head(X_fit_bge: np.ndarray, y_fit: np.ndarray, C: float = 0.01) -> Dict:
    """Fit standardized L2 logistic head over unit-normalized BGE-M3 embeddings (formal C=0.01)."""
    E = np.asarray(X_fit_bge, dtype=np.float64)
    scaler = StandardScaler().fit(E)
    clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(scaler.transform(E), np.asarray(y_fit, dtype=np.int8))
    return {
        "C": float(C),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "coef": clf.coef_[0].tolist(),
        "intercept": float(clf.intercept_[0]),
    }


def score_bge_lr_head(X_bge: np.ndarray, head: Dict) -> np.ndarray:
    """Compute continuous decision-function scores from a fitted BGE-M3 + LR head."""
    X = np.asarray(X_bge, dtype=np.float64)
    mean = np.asarray(head["mean"], dtype=np.float64)
    scale = np.asarray(head["scale"], dtype=np.float64)
    coef = np.asarray(head["coef"], dtype=np.float64)
    scores = ((X - mean) / scale) @ coef + float(head["intercept"])
    if not np.all(np.isfinite(scores)):
        raise ValueError("Non-finite BGE-M3 + LR scores detected.")
    return scores.astype(np.float64)


def compute_oof_bge_scores(
    X_fit_bge: np.ndarray,
    y_fit: np.ndarray,
    C: float = 0.01,
    n_splits: int = 5,
    seed: int = 20260928,
) -> np.ndarray:
    """Exact 5-fold OOF BGE-M3 + LR decision-function scores on DEV Fit (formal C=0.01)."""
    E = l2_normalize_rows(np.asarray(X_fit_bge, dtype=np.float32))
    y = np.asarray(y_fit, dtype=np.int8)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(E, y):
        sc = StandardScaler().fit(E[tr])
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(sc.transform(E[tr]), y[tr])
        oof[va] = clf.decision_function(sc.transform(E[va]))
    return oof
