"""Public integrity tests for OpenWeb-EventAdmission benchmark metadata and schema."""
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"

EXPECTED_SPLITS = [
    ("core/dev_fit.jsonl", 513, 123),
    ("core/dev_cal.jsonl", 178, 60),
    ("core/eval.jsonl", 564, 185),
    ("core/temporal.jsonl", 329, 16),
    ("external/crisislext26.jsonl", 180, 105),
    ("external/rumoureval_reddit.jsonl", 180, 10),
]


def test_split_counts_labels_and_null_text():
    seen_ids = set()
    total_n = 0
    for rel, exp_n, exp_pos in EXPECTED_SPLITS:
        rows = [json.loads(l) for l in (DATA_DIR / rel).read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(rows) == exp_n
        assert sum(int(r["admission_label"]) == 1 for r in rows) == exp_pos
        for r in rows:
            assert r["id"] not in seen_ids
            seen_ids.add(r["id"])
            assert r["admission_label"] in (0, 1)
            assert r["source_id"]
            assert len(r["text_sha256"]) == 64
            assert r["text"] is None
        total_n += len(rows)
    assert total_n == 1944
    assert len(seen_ids) == 1944
