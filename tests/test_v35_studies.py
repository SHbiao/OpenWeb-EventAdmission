"""Automated tests for INS V3.5 supplementary studies and strict admission_label verification."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_long_post_isolation import partition_by_length  # noqa: E402
from scripts.prepare_data import canonical_text_sha256, verify_local_dir  # noqa: E402
from scripts.reproduce_v35_studies import (  # noqa: E402
    verify_242_splits_and_replay,
    verify_eval_subsets_and_non_qwen,
    verify_long_post_isolation,
)
from scripts.train_qlora_strict_cv import SPLIT_SPECS, load_hydrated_splits  # noqa: E402
from scripts.train_supervised_encoder import load_verified_jsonl  # noqa: E402


def _make_valid_synthetic_hydrated_tree(tmp_path: Path) -> tuple[Path, Path]:
    """Create a minimal 6-split canonical manifest tree and matching hydrated local tree."""
    pub_dir = tmp_path / "pub_data"
    loc_dir = tmp_path / "loc_data"
    for sp, _, rel in SPLIT_SPECS:
        (pub_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        (loc_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        txt = f"Concrete incident report on {sp}"
        sha = canonical_text_sha256(txt)
        pub_rec = {
            "id": f"EA-SYN-{sp.upper()}-001",
            "published_utc": "2026-10-01T00:00:00Z",
            "is_reply": False,
            "is_quote": False,
            "has_media": False,
            "text_sha256": sha,
            "admission_label": 1,
            "text": None,
        }
        loc_rec = dict(pub_rec, text=txt)
        (pub_dir / rel).write_text(json.dumps(pub_rec) + "\n", encoding="utf-8")
        (loc_dir / rel).write_text(json.dumps(loc_rec) + "\n", encoding="utf-8")
    return pub_dir, loc_dir


def test_prepare_data_rejects_wrong_admission_label(tmp_path: Path) -> None:
    pub_dir, loc_dir = _make_valid_synthetic_hydrated_tree(tmp_path)
    assert verify_local_dir(loc_dir, public_data_dir=pub_dir) is True

    # Flip admission_label 1 -> 0 in eval.jsonl: must fail verification
    eval_path = loc_dir / "core/eval.jsonl"
    rec = json.loads(eval_path.read_text(encoding="utf-8").strip())
    rec["admission_label"] = 0
    eval_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert verify_local_dir(loc_dir, public_data_dir=pub_dir) is False

    # Boolean label (True) instead of integer 1: must also fail
    rec["admission_label"] = True
    eval_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert verify_local_dir(loc_dir, public_data_dir=pub_dir) is False

    # Missing admission_label key: must also fail
    rec.pop("admission_label")
    eval_path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    assert verify_local_dir(loc_dir, public_data_dir=pub_dir) is False


def test_qlora_load_hydrated_splits_rejects_wrong_admission_label(tmp_path: Path) -> None:
    pub_dir, loc_dir = _make_valid_synthetic_hydrated_tree(tmp_path)
    splits = load_hydrated_splits(loc_dir, verify_texts=True, public_data_dir=pub_dir)
    assert len(splits["eval"]) == 1

    # Flip label on dev_fit.jsonl -> must raise ValueError
    p = loc_dir / "core/dev_fit.jsonl"
    rec = json.loads(p.read_text(encoding="utf-8").strip())
    rec["admission_label"] = 0
    p.write_text(json.dumps(rec) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="admission_label mismatch"):
        load_hydrated_splits(loc_dir, verify_texts=True, public_data_dir=pub_dir)


def test_supervised_encoder_load_verified_jsonl_rejects_wrong_admission_label(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.jsonl"
    local = tmp_path / "local.jsonl"
    sha = canonical_text_sha256("Earthquake shakes northern coast")
    base = {
        "id": "EA-1",
        "text_sha256": sha,
        "published_utc": "2026-10-01T00:00:00Z",
        "is_reply": False,
        "is_quote": False,
        "has_media": False,
        "admission_label": 1,
    }
    manifest.write_text(json.dumps(dict(base, text=None)) + "\n", encoding="utf-8")
    local.write_text(json.dumps(dict(base, text="Earthquake shakes northern coast")) + "\n", encoding="utf-8")
    assert len(load_verified_jsonl(local, manifest, research_mode=False)) == 1

    # Flipped admission_label -> must raise ValueError
    local.write_text(json.dumps(dict(base, text="Earthquake shakes northern coast", admission_label=0)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="admission_label mismatch"):
        load_verified_jsonl(local, manifest, research_mode=False)

    # Boolean admission_label -> must raise ValueError
    local.write_text(json.dumps(dict(base, text="Earthquake shakes northern coast", admission_label=True)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="admission_label mismatch"):
        load_verified_jsonl(local, manifest, research_mode=False)


def test_v35_level_a_reproduction_all_studies() -> None:
    r_expA = verify_242_splits_and_replay(full_bootstrap=False)
    assert r_expA["summary_rows"] == 36
    assert r_expA["holm_rows"] == 48
    assert verify_long_post_isolation() == 12
    n_ev, n_nq = verify_eval_subsets_and_non_qwen()
    assert n_ev >= 48 and n_nq == 4


def test_long_post_partition_preserves_order_and_drops_nothing() -> None:
    seqs = [[0] * 300, [0] * 513, [0] * 512, [0] * 1024, [0] * 100]
    short_idx, long_idx = partition_by_length(seqs, threshold=512)
    assert short_idx == [0, 2, 4]
    assert long_idx == [1, 3]
    assert sorted(short_idx + long_idx) == list(range(len(seqs)))


def test_v35_cli_help_parses() -> None:
    for script in ("scripts/reproduce_v35_studies.py", "scripts/benchmark_long_post_isolation.py"):
        out = subprocess.run([sys.executable, str(REPO_ROOT / script), "--help"], capture_output=True, text=True, check=True)
        assert "usage:" in out.stdout.lower()


def test_v35_artifacts_contain_no_local_paths_or_raw_text() -> None:
    v35_dir = REPO_ROOT / "results" / "v35_supplementary"
    forbidden = ("D:\\", "C:\\", "/mnt/d/", "C:/Users/", "D:/")
    for p in sorted(v35_dir.rglob("*")):
        if p.suffix in (".csv", ".json", ".md", ".txt"):
            txt = p.read_text(encoding="utf-8")
            for bad in forbidden:
                assert bad not in txt, f"Forbidden local path {bad!r} found in {p.name}"
