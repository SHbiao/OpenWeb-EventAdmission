"""Regression tests for Level-B/C CLI flags, fit.py JSON vs legacy NPZ probe-bundle parity,
per-seed encoder checkpoint saving, and QLoRA adapter handoff interfaces.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import benchmark_latency as blat  # noqa: E402
from scripts import benchmark_unified_4model_gpu as bgpu  # noqa: E402
from scripts import prepare_data as pdata  # noqa: E402
from scripts import train_qlora_strict_cv as tq  # noqa: E402
from scripts import train_supervised_encoder as tse  # noqa: E402
from src.layerprobe.probe import LayerProbe  # noqa: E402


def _run_help(script_name: str) -> str:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / script_name), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout + "\n" + proc.stderr


@pytest.mark.parametrize(
    ("script_name", "required_flags"),
    [
        ("prepare_data.py", ["--verify-dir", "--out-dir", "--hydrate-bluesky", "--join-twitter-jsonl", "--join-crisislex", "--join-rumoureval"]),
        ("run_inference.py", ["--input-jsonl", "--cache-dir", "--split", "--backbone"]),
        ("fit.py", ["--mode", "--cache-dir", "--backbone", "--model-bundle", "--split", "--out-predictions"]),
        ("train_supervised_encoder.py", ["--model", "--protocol", "--data-dir", "--out-dir", "--save-checkpoints-dir"]),
        ("train_qlora_strict_cv.py", ["--hydrated-data-dir", "--manifest", "--model-name-or-path", "--output-dir"]),
        ("benchmark_latency.py", ["--mode", "--backbone", "--model-bundle", "--data-dir", "--out-json"]),
        (
            "benchmark_unified_4model_gpu.py",
            [
                "--hydrated-data-dir",
                "--roberta-ckpt",
                "--deberta-ckpt",
                "--qwen-base",
                "--qlora-adapter",
                "--probe-bundle",
                "--output-dir",
            ],
        ),
    ],
)
def test_cli_help_exposes_documented_flags(script_name: str, required_flags: list[str]) -> None:
    help_text = _run_help(script_name)
    for flag in required_flags:
        assert flag in help_text, f"{script_name} --help missing documented flag {flag}"


def test_reproduction_doc_has_no_stale_cli_flags() -> None:
    doc = (REPO_ROOT / "docs" / "reproduction.md").read_text(encoding="utf-8")
    stale_flags = [
        "--hidden-states-dir",
        "--bge-embeddings-dir",
        "--verify-only",
        "--hydrated-dir",
        "--output-dir <ENC_OUT>",
        "--output-dir <LAT_OUT>",
    ]
    for bad in stale_flags:
        assert bad not in doc, f"Stale flag still present in docs/reproduction.md: {bad}"
    for expected in [
        "prepare_data.py --join-twitter-jsonl",
        "prepare_data.py --verify-dir",
        "run_inference.py",
        "--input-jsonl",
        "--cache-dir",
        "fit.py",
        "--model-bundle",
        "train_supervised_encoder.py",
        "--protocol matched_scaling",
        "--out-dir",
        "--save-checkpoints-dir",
        "benchmark_latency.py",
        "--out-json",
        "benchmark_unified_4model_gpu.py",
        "--probe-bundle",
    ]:
        assert expected in doc, f"Expected CLI reference missing in docs/reproduction.md: {expected}"


def test_probe_bundle_json_and_legacy_npz_score_parity(tmp_path: Path) -> None:
    """Synthetic fixture verifying fit.py JSON bundle (primary) and legacy NPZ produce identical LayerProbe scores."""
    rng = np.random.default_rng(20260928)
    dim = 32
    X_fit = rng.normal(loc=0.0, scale=2.5, size=(60, dim)).astype(np.float32)
    y_fit = np.array([0] * 40 + [1] * 20, dtype=np.int8)
    X_fit[40:] += 1.2
    X_test = rng.normal(loc=0.2, scale=2.0, size=(15, dim)).astype(np.float32)

    lp, _, _ = LayerProbe.fit_with_cv({20: X_fit}, y_fit, C_grid=(0.01, 0.1), n_splits=3, seed=20260928)
    ref_scores = lp.score(X_test)

    # 1. Exact fit.py nested JSON bundle schema
    fit_bundle = {
        "backbone": "Qwen2.5-7B",
        "seed": 20260928,
        "alpha": 0.20,
        "delta": 0.15,
        "layerprobe": lp.to_dict(),
        "operating_points": {
            "LayerProbe_Nom": {"threshold": -1.310230985165115},
            "LayerProbe_CP": {"threshold": -1.310230985165115},
        },
    }
    json_path = tmp_path / "Qwen2_5_7B_bundle.json"
    json_path.write_text(json.dumps(fit_bundle, indent=2) + "\n", encoding="utf-8")

    # 2. Legacy flat NPZ bundle schema
    npz_path = tmp_path / "Qwen2_5_7B_probe_legacy.npz"
    np.savez(
        npz_path,
        layer_idx=np.array(lp.layer, dtype=np.int32),
        scaler_mean=lp.scaler_mean,
        scaler_scale=lp.scaler_scale,
        coef=lp.coef,
        intercept=np.array([lp.intercept], dtype=np.float64),
    )

    spec_json = bgpu.load_probe_bundle(json_path, expected_backbone="Qwen2.5-7B")
    spec_npz = bgpu.load_probe_bundle(npz_path, expected_backbone="Qwen2.5-7B")

    assert spec_json["format"] == "fit_json"
    assert spec_npz["format"] == "legacy_npz"
    assert spec_json["backbone"] == "Qwen2.5-7B"
    assert spec_json["layer_idx"] == spec_npz["layer_idx"] == 20
    assert spec_json["threshold_source"] == "bundle.operating_points"
    assert spec_npz["threshold_source"] == "configs/standalone_cp_thresholds.json"
    assert spec_json["threshold_cp"] == pytest.approx(spec_npz["threshold_cp"], abs=1e-12)
    assert spec_json["threshold_nom"] == pytest.approx(spec_npz["threshold_nom"], abs=1e-12)

    scores_json = bgpu.score_probe_hidden_states(X_test, spec_json)
    scores_npz = bgpu.score_probe_hidden_states(X_test, spec_npz)

    assert np.max(np.abs(scores_json - scores_npz)) <= 1e-12
    assert np.max(np.abs(scores_json - ref_scores)) <= 1e-12

    # Backbone mismatch must fail loudly
    wrong_bundle = dict(fit_bundle, backbone="Mistral-7B")
    wrong_path = tmp_path / "Mistral_7B_bundle.json"
    wrong_path.write_text(json.dumps(wrong_bundle) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="does not match expected"):
        bgpu.load_probe_bundle(wrong_path, expected_backbone="Qwen2.5-7B")


def test_train_supervised_encoder_checkpoint_saving_interface(tmp_path: Path) -> None:
    """Verify optional per-seed checkpoint/tokenizer saving and distinct protocol metadata."""
    parser = tse.build_parser()
    args = parser.parse_args(
        [
            "--model",
            "DeBERTa-v3-base-FT",
            "--data-dir",
            str(tmp_path / "hydrated"),
            "--out-dir",
            str(tmp_path / "out"),
            "--save-checkpoints-dir",
            str(tmp_path / "ckpts"),
        ]
    )
    assert args.out_dir == tmp_path / "out"
    assert args.save_checkpoints_dir == tmp_path / "ckpts"

    class _DummyArtifact:
        def __init__(self, marker: str) -> None:
            self.marker = marker

        def save_pretrained(self, out_dir: Path) -> None:
            (Path(out_dir) / f"{self.marker}.json").write_text(json.dumps({"ok": True}), encoding="utf-8")

    saved_dirs = []
    for seed in tse.DEFAULT_SEEDS:
        ckpt_dir = tse.checkpoint_dir_for_seed(tmp_path / "ckpts", "DeBERTa-v3-base-FT", seed)
        tse.save_encoder_checkpoint(
            _DummyArtifact("config"),
            _DummyArtifact("tokenizer_config"),
            ckpt_dir,
            {
                "model": "DeBERTa-v3-base-FT",
                "training_protocol": "full_data_reference_5fold_cv",
                "seed": seed,
            },
        )
        saved_dirs.append(ckpt_dir)

    assert len({d.name for d in saved_dirs}) == 3
    for d, seed in zip(saved_dirs, tse.DEFAULT_SEEDS):
        assert d.name == f"DeBERTa_v3_base_FT_fullref_N513_s{seed}"
        assert (d / "config.json").is_file()
        assert (d / "tokenizer_config.json").is_file()
        meta = json.loads((d / "checkpoint_metadata.json").read_text(encoding="utf-8"))
        assert meta["training_protocol"] == "full_data_reference_5fold_cv"
        assert meta["seed"] == seed

    # Verify matched_scaling protocol separation, formatting parity with benchmark_unified_4model_gpu, and batch schedule
    ms_args = parser.parse_args(
        [
            "--model",
            "RoBERTa-base-FT",
            "--protocol",
            "matched_scaling",
            "--data-dir",
            str(tmp_path / "hydrated"),
            "--out-dir",
            str(tmp_path / "out_ms"),
            "--save-checkpoints-dir",
            str(tmp_path / "ckpts"),
        ]
    )
    assert ms_args.protocol == "matched_scaling"
    ms_dir = tse.checkpoint_dir_for_seed(tmp_path / "ckpts", "RoBERTa-base-FT", 20260928, protocol="matched_scaling")
    assert ms_dir.name == "RoBERTa_base_FT_matched_scaling_N513_s20260928"
    assert tse.batch_schedule_for_protocol("RoBERTa-base-FT", "matched_scaling") == (8, 2)
    assert tse.batch_schedule_for_protocol("DeBERTa-v3-base-FT", "matched_scaling") == (4, 4)
    sample = {"text": "Local bridge collapsed.", "is_reply": False, "is_quote": True, "has_media": False}
    assert tse.format_encoder_input(
        sample["text"], sample["is_reply"], sample["is_quote"], sample["has_media"], protocol="matched_scaling"
    ) == bgpu.baseline_text(sample)


def test_strict_hydration_verification_rejects_null_tampered_or_reordered_data(tmp_path: Path) -> None:
    """Verify prepare_data --verify-dir exits non-zero on dehydrated data/ and load_hydrated_splits enforces strict checks."""
    # 1. Public dehydrated data/ MUST fail --verify-dir with non-zero exit code
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "prepare_data.py"), "--verify-dir", str(REPO_ROOT / "data")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, "prepare_data.py --verify-dir data must exit non-zero when texts are null"
    assert "[FAIL]" in proc.stdout

    # 2. Default strict load_hydrated_splits(data/) MUST reject null texts
    with pytest.raises(ValueError, match="missing or empty text"):
        tq.load_hydrated_splits(REPO_ROOT / "data")

    # 3. Synthetic 6-split fixture: valid passes, hash tamper fails, ID swap fails
    pub_dir = tmp_path / "pub"
    hyd_dir = tmp_path / "hyd"
    rel_paths = [
        "core/dev_fit.jsonl",
        "core/dev_cal.jsonl",
        "core/eval.jsonl",
        "core/temporal.jsonl",
        "external/crisislext26.jsonl",
        "external/rumoureval_reddit.jsonl",
    ]
    for si, rel in enumerate(rel_paths):
        p_pub = pub_dir / rel
        p_hyd = hyd_dir / rel
        p_pub.parent.mkdir(parents=True, exist_ok=True)
        p_hyd.parent.mkdir(parents=True, exist_ok=True)
        pub_recs, hyd_recs = [], []
        for j in range(2):
            txt = f"Event report {si}-{j} occurred today."
            base = {
                "id": f"EA-SYN-{si}-{j}",
                "admission_label": j,
                "text_sha256": pdata.canonical_text_sha256(txt),
                "published_utc": "2026-01-01T00:00:00Z",
                "is_reply": False,
                "is_quote": False,
                "has_media": bool(j),
            }
            pub_recs.append(dict(base, text=None))
            hyd_recs.append(dict(base, text=txt))
        pdata.save_jsonl(p_pub, pub_recs)
        pdata.save_jsonl(p_hyd, hyd_recs)

    assert pdata.verify_local_dir(hyd_dir, public_data_dir=pub_dir) is True
    loaded = tq.load_hydrated_splits(hyd_dir, public_data_dir=pub_dir)
    assert len(loaded) == 6

    # Tamper one text -> both verify_local_dir and load_hydrated_splits must fail
    eval_path = hyd_dir / "core/eval.jsonl"
    orig_eval = pdata.load_jsonl(eval_path)
    tampered = [dict(orig_eval[0], text="Tampered text"), orig_eval[1]]
    pdata.save_jsonl(eval_path, tampered)
    assert pdata.verify_local_dir(hyd_dir, public_data_dir=pub_dir) is False
    with pytest.raises(ValueError, match="text_sha256 mismatch"):
        tq.load_hydrated_splits(hyd_dir, public_data_dir=pub_dir)

    # Swap record order -> both must fail
    pdata.save_jsonl(eval_path, [orig_eval[1], orig_eval[0]])
    assert pdata.verify_local_dir(hyd_dir, public_data_dir=pub_dir) is False
    with pytest.raises(ValueError, match="ID/order mismatch"):
        tq.load_hydrated_splits(hyd_dir, public_data_dir=pub_dir)


def test_qlora_adapter_handoff_to_unified_gpu_benchmark(tmp_path: Path) -> None:
    """Verify train_qlora_strict_cv adapter output layout and CAUSAL_LM config pass unified benchmark validation."""
    adapter_dir = tmp_path / "qlora_N513_s20260928"
    adapter_dir.mkdir(parents=True)
    cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "r": tq.QLORA_LORA_R,
        "lora_alpha": tq.QLORA_LORA_ALPHA,
        "target_modules": tq.QLORA_TARGET_MODULES,
        "base_model_name_or_path": "Qwen/Qwen2.5-7B-Instruct",
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    loaded = bgpu.validate_qlora_adapter_dir(adapter_dir, expected_base_model="Qwen/Qwen2.5-7B-Instruct")
    assert loaded["task_type"] == "CAUSAL_LM"
    assert loaded["peft_type"] == "LORA"

    # Also accepts local directory path with identical model basename
    bgpu.validate_qlora_adapter_dir(adapter_dir, expected_base_model="/local/models/Qwen2.5-7B-Instruct")

    # Rejects incompatible task_type
    bad_dir = tmp_path / "bad_seqcls_adapter"
    bad_dir.mkdir(parents=True)
    (bad_dir / "adapter_config.json").write_text(
        json.dumps(dict(cfg, task_type="SEQ_CLS")),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="CAUSAL_LM"):
        bgpu.validate_qlora_adapter_dir(bad_dir, expected_base_model="Qwen/Qwen2.5-7B-Instruct")

    # Rejects mismatched base model
    with pytest.raises(ValueError, match="incompatible"):
        bgpu.validate_qlora_adapter_dir(adapter_dir, expected_base_model="mistralai/Mistral-7B-Instruct-v0.3")


def test_unified_gpu_parser_and_benchmark_latency_bundle_compat(tmp_path: Path) -> None:
    """Verify benchmark_unified_4model_gpu CLI parser and benchmark_latency fit.py bundle loader."""
    parser = bgpu.build_parser()
    args = parser.parse_args(
        [
            "--hydrated-data-dir",
            str(tmp_path / "hydrated"),
            "--roberta-ckpt",
            str(tmp_path / "rob"),
            "--deberta-ckpt",
            str(tmp_path / "deb"),
            "--qlora-adapter",
            str(tmp_path / "qlora_N513_s20260928"),
            "--probe-bundle",
            str(tmp_path / "Qwen2_5_7B_bundle.json"),
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert args.qwen_base == "Qwen/Qwen2.5-7B-Instruct"
    assert args.probe_bundle.suffix == ".json"

    # Verify benchmark_latency.load_model_bundle requires sibling .ood.npz alongside fit.py JSON
    bpath = tmp_path / "minimal.json"
    bpath.write_text(json.dumps({"backbone": "Qwen2.5-7B"}), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match=r"\.ood\.npz"):
        blat.load_model_bundle(bpath)
