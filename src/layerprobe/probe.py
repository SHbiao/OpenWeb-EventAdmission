"""LayerProbe: Frozen intermediate-layer linear probe for complete-stream event admission.

Matches the formal 7-layer 5-fold stratified CV selection protocol:
  - Row-wise L2 normalization in float32 with strict finite-value validation.
  - Per-fold StandardScaler + LogisticRegression (L2, lbfgs, max_iter=1000).
  - Exact tie-breaking key: (round(cv_auroc, 6), -C, layer_num).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.evaluation.metrics import fast_auroc


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Row-wise L2 normalization in float32 with explicit finite-value verification."""
    arr = np.asarray(X, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            "Non-finite hidden-state activations detected; inspect model dtype (use float32 for Gemma3-12B)."
        )
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    out = arr / np.maximum(norms, eps)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values produced after L2 normalization.")
    return out


@dataclass
class LayerProbe:
    """Frozen intermediate-layer L2-regularized logistic regression probe."""

    layer: int
    C: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float
    fit_cv_auroc: float = float("nan")

    @classmethod
    def fit_with_cv(
        cls,
        layer_states: Dict[int, np.ndarray],
        y_fit: np.ndarray,
        C_grid: Sequence[float] = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),
        n_splits: int = 5,
        seed: int = 20260928,
    ) -> Tuple["LayerProbe", np.ndarray, List[Dict]]:
        """Select (layer, C) via 5-fold stratified CV AUROC on DEV Fit and refit on full DEV Fit.

        Returns:
            (fitted LayerProbe, oof_scores on DEV Fit, cv_records list)
        """
        y = np.asarray(y_fit, dtype=np.int8)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        cv_splits = list(skf.split(np.zeros(len(y)), y))

        records: List[Dict] = []
        best_cfg = None

        for layer_num in sorted(layer_states.keys()):
            X_raw = l2_normalize_rows(layer_states[layer_num])
            for C in C_grid:
                oof = np.zeros(len(y), dtype=np.float64)
                for tr, va in cv_splits:
                    sc = StandardScaler().fit(X_raw[tr])
                    Xtr = sc.transform(X_raw[tr])
                    Xva = sc.transform(X_raw[va])
                    clf = LogisticRegression(C=float(C), max_iter=1000, solver="lbfgs").fit(Xtr, y[tr])
                    oof[va] = clf.decision_function(Xva)
                auc = float(fast_auroc(y, oof))
                records.append({"layer": int(layer_num), "C": float(C), "cv_auroc": auc})
                # Exact formal tie-break: higher rounded AUROC, stronger regularization (-C), deeper layer (+layer_num)
                key = (round(auc, 6), -float(C), int(layer_num))
                if best_cfg is None or key > best_cfg[0]:
                    best_cfg = (key, int(layer_num), float(C), auc, oof.copy())

        assert best_cfg is not None
        _, sel_layer, sel_C, sel_auc, best_oof = best_cfg
        X_best = l2_normalize_rows(layer_states[sel_layer])
        sc_final = StandardScaler().fit(X_best)
        clf_final = LogisticRegression(C=sel_C, max_iter=1000, solver="lbfgs").fit(sc_final.transform(X_best), y)

        probe = cls(
            layer=sel_layer,
            C=sel_C,
            scaler_mean=sc_final.mean_.astype(np.float64),
            scaler_scale=sc_final.scale_.astype(np.float64),
            coef=clf_final.coef_[0].astype(np.float64),
            intercept=float(clf_final.intercept_[0]),
            fit_cv_auroc=sel_auc,
        )
        return probe, best_oof, records

    def score(self, X_hidden: np.ndarray) -> np.ndarray:
        """Compute continuous linear decision-function admission scores with finite checks."""
        X_norm = l2_normalize_rows(X_hidden).astype(np.float64)
        Xs = (X_norm - self.scaler_mean) / self.scaler_scale
        if not np.all(np.isfinite(Xs)):
            raise ValueError("Non-finite standardized features in LayerProbe.score.")
        scores = Xs @ self.coef + self.intercept
        if not np.all(np.isfinite(scores)):
            raise ValueError("Non-finite LayerProbe scores detected.")
        return scores.astype(np.float64)

    def to_dict(self) -> Dict:
        return {
            "layer": int(self.layer),
            "C": float(self.C),
            "fit_cv_auroc": float(self.fit_cv_auroc),
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "LayerProbe":
        return cls(
            layer=int(d["layer"]),
            C=float(d["C"]),
            scaler_mean=np.asarray(d["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(d["scaler_scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
            fit_cv_auroc=float(d.get("fit_cv_auroc", float("nan"))),
        )


@dataclass
class LayerProbePlusDirect:
    """Additive check combining DEV Fit OOF LayerProbe scores and standardized Direct logits."""

    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(cls, oof_lp: np.ndarray, zd_fit: np.ndarray, y_fit: np.ndarray) -> "LayerProbePlusDirect":
        X = np.column_stack([oof_lp, zd_fit]).astype(np.float64)
        sc = StandardScaler().fit(X)
        clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs").fit(sc.transform(X), np.asarray(y_fit, dtype=np.int8))
        return cls(
            scaler_mean=sc.mean_.astype(np.float64),
            scaler_scale=sc.scale_.astype(np.float64),
            coef=clf.coef_[0].astype(np.float64),
            intercept=float(clf.intercept_[0]),
        )

    def score(self, lp_scores: np.ndarray, zd: np.ndarray) -> np.ndarray:
        X = np.column_stack([lp_scores, zd]).astype(np.float64)
        Xs = (X - self.scaler_mean) / self.scaler_scale
        return expit(Xs @ self.coef + self.intercept).astype(np.float64)

    def to_dict(self) -> Dict:
        return {
            "scaler_mean": self.scaler_mean.tolist(),
            "scaler_scale": self.scaler_scale.tolist(),
            "coef": self.coef.tolist(),
            "intercept": float(self.intercept),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "LayerProbePlusDirect":
        return cls(
            scaler_mean=np.asarray(d["scaler_mean"], dtype=np.float64),
            scaler_scale=np.asarray(d["scaler_scale"], dtype=np.float64),
            coef=np.asarray(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
        )
