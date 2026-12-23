"""ConfCascade: OOD-guarded, FPR-calibrated lightweight-to-LLM event admission cascade.

Matches the formal OOF fuser & 5-NN cosine OOD guard protocol:
  - DEV Fit 5-NN cosine distance excludes self via diagonal=-2.0; tau_OOD = 95th percentile.
  - Stage-2 2-feature logistic combiner (C=1.0) trained strictly on DEV Fit OOF scores.
  - tau_reject fixed on in-domain DEV Cal positives (midpoint of lowest two positive Stage-1 scores).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.layerprobe.probe import l2_normalize_rows


@dataclass
class OODGuard:
    """5-nearest-neighbor cosine-distance OOD detector anchored to DEV Fit BGE-M3 embeddings."""

    E_fit_l2: np.ndarray
    k: int = 5
    tau_ood: float = 0.47174084186553955

    @classmethod
    def fit(cls, X_fit_bge: np.ndarray, k: int = 5, percentile: float = 95.0) -> "OODGuard":
        E_fit = l2_normalize_rows(X_fit_bge)
        sim = E_fit @ E_fit.T
        np.fill_diagonal(sim, -2.0)
        topk = np.partition(sim, -k, axis=1)[:, -k:]
        dists = 1.0 - topk.mean(axis=1)
        tau = float(np.percentile(dists, percentile))
        return cls(E_fit_l2=E_fit, k=k, tau_ood=tau)

    def distance(self, X_query_bge: np.ndarray) -> np.ndarray:
        E_q = l2_normalize_rows(X_query_bge)
        sim = E_q @ self.E_fit_l2.T
        topk = np.partition(sim, -self.k, axis=1)[:, -self.k:]
        return (1.0 - topk.mean(axis=1)).astype(np.float64)

    def is_ood(self, X_query_bge: np.ndarray) -> np.ndarray:
        return (self.distance(X_query_bge) > self.tau_ood).astype(np.int8)


@dataclass
class ConfCascade:
    """Two-stage OOD-guarded cascade combining BGE-M3 + LR early rejection with a Stage-2 scorer."""

    ood_guard: OODGuard
    tau_reject: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float
    early_reject_score_scale: float = 0.05

    @classmethod
    def fit_from_oof(
        cls,
        bge_oof_fit: np.ndarray,
        stage2_oof_fit: np.ndarray,
        y_fit: np.ndarray,
        bge_cal_scores: np.ndarray,
        X_cal_bge: np.ndarray,
        y_cal: np.ndarray,
        ood_guard: OODGuard,
        C: float = 1.0,
        early_reject_score_scale: float = 0.05,
    ) -> "ConfCascade":
        """Fit Stage-2 combiner strictly on DEV Fit OOF scores and lock tau_reject on in-domain DEV Cal positives."""
        X_fit = np.column_stack([bge_oof_fit, stage2_oof_fit]).astype(np.float64)
        sc = StandardScaler().fit(X_fit)
        clf = LogisticRegression(C=C, max_iter=1000, solver="lbfgs").fit(sc.transform(X_fit), np.asarray(y_fit, dtype=np.int8))

        ood_cal = ood_guard.distance(X_cal_bge)
        in_dom_pos = np.sort(bge_cal_scores[(np.asarray(y_cal) == 1) & (ood_cal <= ood_guard.tau_ood)])
        tau_reject = float(0.5 * (in_dom_pos[0] + in_dom_pos[1])) if len(in_dom_pos) >= 2 else -1e9

        return cls(
            ood_guard=ood_guard,
            tau_reject=tau_reject,
            scaler_mean=sc.mean_.astype(np.float64),
            scaler_scale=sc.scale_.astype(np.float64),
            coef=clf.coef_[0].astype(np.float64),
            intercept=float(clf.intercept_[0]),
            early_reject_score_scale=early_reject_score_scale,
        )

    def route(self, bge_scores: np.ndarray, X_bge: np.ndarray) -> Dict[str, np.ndarray]:
        """Determine early rejection vs. Stage-2 escalation without inspecting Stage-2 outputs."""
        ood_dist = self.ood_guard.distance(X_bge)
        ood_flag = (ood_dist > self.ood_guard.tau_ood).astype(np.int8)
        escalate = ((bge_scores >= self.tau_reject) | (ood_dist > self.ood_guard.tau_ood)).astype(np.int8)
        early_reject = (1 - escalate).astype(np.int8)
        return {
            "ood_dist": ood_dist,
            "ood_flag": ood_flag,
            "escalate_flag": escalate,
            "early_reject_flag": early_reject,
        }

    def score(
        self,
        bge_scores: np.ndarray,
        stage2_scores: np.ndarray,
        escalate_flag: np.ndarray,
    ) -> np.ndarray:
        """Compute complete-stream cascade scores combining early-rejected and escalated items."""
        X = np.column_stack([bge_scores, stage2_scores]).astype(np.float64)
        Xs = (X - self.scaler_mean) / self.scaler_scale
        fused = expit(Xs @ self.coef + self.intercept)
        early = expit(bge_scores) * self.early_reject_score_scale
        out = np.where(escalate_flag.astype(bool), fused, early).astype(np.float64)
        if not np.all(np.isfinite(out)):
            raise ValueError("Non-finite ConfCascade scores detected.")
        return out

    def to_dict(self) -> Dict:
        return {
            "tau_reject": float(self.tau_reject),
            "tau_ood": float(self.ood_guard.tau_ood),
            "ood_k": int(self.ood_guard.k),
            "early_reject_score_scale": float(self.early_reject_score_scale),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, d: Dict, E_fit_l2: np.ndarray) -> "ConfCascade":
        guard = OODGuard(E_fit_l2=E_fit_l2, k=int(d["ood_k"]), tau_ood=float(d["tau_ood"]))
        return cls(
            ood_guard=guard,
            tau_reject=float(d["tau_reject"]),
            scaler_mean=np.asarray(d["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(d["scaler_scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
            early_reject_score_scale=float(d.get("early_reject_score_scale", 0.05)),
        )
