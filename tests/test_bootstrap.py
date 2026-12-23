"""Tests for stratified paired bootstrap, cluster bootstrap, and NaN-safe complete-stream AUROC."""
from pathlib import Path
import numpy as np

from src.evaluation.bootstrap import make_cluster_draws, make_stratified_draws, paired_macro_bootstrap

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_stratified_bootstrap_handles_nan_scores():
    core = np.load(REPO_ROOT / "results/predictions/core_eval_temporal_predictions.npz", allow_pickle=False)
    y = core["eval__y"]
    strata = core["eval__strata"]
    # Direct on Eval has 1 NaN (>4096 tokens); must not raise ValueError
    lp_s = core["eval__Qwen2_5_7B__LayerProbe__score"]
    lp_p = core["eval__Qwen2_5_7B__LayerProbe__Nom_pred"]
    dir_s = core["eval__Qwen2_5_7B__Direct__score"]
    dir_p = core["eval__Qwen2_5_7B__Direct__pred"]
    assert np.isnan(dir_s).sum() == 1

    draws, _, _ = make_stratified_draws(y, strata, n_boot=20, seed=20260928)
    res = paired_macro_bootstrap(y, draws, [lp_p], [lp_s], [dir_p], [dir_s])
    assert res["valid_B_AUROC"] == 20
    assert res["delta_AUROC"] > 0.0


def test_cluster_bootstrap_tracks_clusters():
    ext = np.load(REPO_ROOT / "results/predictions/external_360_predictions.npz", allow_pickle=False)
    mask = ext["datasets"] == "RumourEval2019_Reddit"
    y = ext["y"][mask]
    clusters = ext["clusters"][mask]
    draws, n_cl = make_cluster_draws(clusters, n_boot=50, seed=20260928)
    assert n_cl == 65
    lp_s = ext["Qwen2_5_7B__LayerProbe__score"][mask]
    lp_p = ext["Qwen2_5_7B__LayerProbe__Nom_pred"][mask]
    dir_s = ext["Qwen2_5_7B__Direct__score"][mask]
    dir_p = ext["Qwen2_5_7B__Direct__pred"][mask]
    res = paired_macro_bootstrap(y, draws, [lp_p], [lp_s], [dir_p], [dir_s])
    assert res["total_B"] == 50
    assert res["valid_B_FPR"] == 50
