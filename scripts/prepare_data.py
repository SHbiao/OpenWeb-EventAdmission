#!/usr/bin/env python3
"""Benchmark inspection, order-independent multi-platform hydration, and official corpus joining.

Key guarantees:
  - Unified canonical text hash: SHA-256 of UTF-8 whitespace-collapsed lowercased text.
  - Platform-isolated, idempotent merging: hydrating Bluesky never overwrites already-verified Twitter/X text.
  - Strict mode (default): hash-mismatched text is rejected (not written into formal reproduction files).
  - Optional --research-mode: retains modified live text flagged with text_verified=False for exploratory use.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from typing import Dict, List

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def canonical_text_sha256(text: str) -> str:
    """Unified canonical SHA-256: strip, collapse whitespace to single spaces, lowercase, UTF-8."""
    norm = re.sub(r"\s+", " ", (text or "").strip()).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, records: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _load_merge_base(rel_path: str, out_dir: Path) -> List[Dict]:
    """Load existing local merged file if present (preserving verified other-platform texts), else public data/."""
    pub_rows = load_jsonl(DATA_DIR / rel_path)
    out_path = out_dir / rel_path
    if not out_path.exists():
        return pub_rows
    existing = {r["id"]: r for r in load_jsonl(out_path)}
    merged = []
    for pr in pub_rows:
        rec = dict(pr)
        ex = existing.get(pr["id"])
        if ex and ex.get("text") is not None:
            # Preserve existing verified text (or research-mode text) without altering gold/metadata
            rec["text"] = ex["text"]
            if "text_verified" in ex:
                rec["text_verified"] = ex["text_verified"]
        merged.append(rec)
    return merged


def _apply_candidate_text(rec: Dict, candidate_text: str | None, strict: bool, stats: Counter) -> None:
    """Apply a candidate text with strict hash verification, preserving already-verified records."""
    if rec.get("text") is not None and canonical_text_sha256(rec["text"]) == rec.get("text_sha256"):
        rec["text_verified"] = True
        stats["already_verified_preserved"] += 1
        return
    if candidate_text is None:
        stats["missing_or_deleted"] += 1
        return
    expected = rec.get("text_sha256")
    actual = canonical_text_sha256(candidate_text)
    if expected and actual == expected:
        rec["text"] = candidate_text
        rec["text_verified"] = True
        stats["newly_verified"] += 1
    else:
        stats["hash_mismatch"] += 1
        if not strict:
            rec["text"] = candidate_text
            rec["text_verified"] = False


def print_stats() -> None:
    print("=== OpenWeb-EventAdmission Benchmark Summary ===")
    total_n = total_pos = 0
    for rel in [
        "core/dev_fit.jsonl",
        "core/dev_cal.jsonl",
        "core/eval.jsonl",
        "core/temporal.jsonl",
        "external/crisislext26.jsonl",
        "external/rumoureval_reddit.jsonl",
    ]:
        rows = load_jsonl(DATA_DIR / rel)
        n = len(rows)
        pos = sum(int(r["admission_label"]) == 1 for r in rows)
        neg = n - pos
        plats = Counter(r["platform"] for r in rows)
        plat_str = ", ".join(f"{k}:{v}" for k, v in sorted(plats.items()))
        print(f"  {rel:<34s} n={n:4d}  pos={pos:3d} ({100*pos/n:5.2f}%)  neg={neg:4d}  [{plat_str}]")
        total_n += n
        total_pos += pos
    print(f"  {'TOTAL':<34s} n={total_n:4d}  pos={total_pos:3d} ({100*total_pos/total_n:5.2f}%)  neg={total_n-total_pos:4d}")


def hydrate_bluesky(out_dir: Path, strict: bool = True, batch_size: int = 25, delay_s: float = 0.25) -> None:
    """Fetch public Bluesky posts by AT-URI without overwriting already-verified Twitter/X records."""
    splits = ["dev_fit", "dev_cal", "eval", "temporal"]
    split_rows = {sp: _load_merge_base(f"core/{sp}.jsonl", out_dir) for sp in splits}

    uris_needed: List[str] = []
    for rows in split_rows.values():
        for r in rows:
            if r["platform"] == "Bluesky":
                if r.get("text") is not None and canonical_text_sha256(r["text"]) == r.get("text_sha256"):
                    continue
                uris_needed.append(r["source_id"])

    uri_to_text: Dict[str, str] = {}
    base_url = "https://public.api.bsky.app/xrpc/app.bsky.feed.getPosts"
    for i in range(0, len(uris_needed), batch_size):
        batch = uris_needed[i : i + batch_size]
        qs = urllib.parse.urlencode([("uris", u) for u in batch])
        req = urllib.request.Request(f"{base_url}?{qs}", headers={"User-Agent": "OpenWeb-EventAdmission/2.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        for post in payload.get("posts", []):
            uri = post.get("uri")
            text = (post.get("record") or {}).get("text")
            if uri and text is not None:
                uri_to_text[uri] = text
        time.sleep(delay_s)

    stats: Counter = Counter()
    for sp, rows in split_rows.items():
        for r in rows:
            if r["platform"] == "Bluesky":
                _apply_candidate_text(r, uri_to_text.get(r["source_id"]), strict=strict, stats=stats)
        save_jsonl(out_dir / f"core/{sp}.jsonl", rows)
    mode_lbl = "strict" if strict else "research"
    print(f"[Bluesky | {mode_lbl}] stats={dict(stats)} -> {out_dir / 'core'}")


def join_local_core_jsonl(source_jsonl: Path, platform_filter: str, out_dir: Path, strict: bool = True) -> None:
    """Join locally hydrated Twitter/X or Bluesky JSONL (source_id/tweet_id/original_source_id + text) onto core splits."""
    src_map: Dict[str, str] = {}
    for r in load_jsonl(source_jsonl):
        sid = str(r.get("original_source_id") or r.get("source_id") or r.get("tweet_id") or r.get("id") or "").strip()
        txt = r.get("text")
        if sid and txt is not None:
            src_map[sid] = txt

    stats: Counter = Counter()
    for sp in ["dev_fit", "dev_cal", "eval", "temporal"]:
        rows = _load_merge_base(f"core/{sp}.jsonl", out_dir)
        for r in rows:
            if platform_filter == "all" or r["platform"] == platform_filter:
                _apply_candidate_text(r, src_map.get(r["source_id"]), strict=strict, stats=stats)
        save_jsonl(out_dir / f"core/{sp}.jsonl", rows)
    mode_lbl = "strict" if strict else "research"
    print(f"[Core Join ({platform_filter}) | {mode_lbl}] stats={dict(stats)} -> {out_dir / 'core'}")


def join_crisislex(crisislex_root: Path, out_dir: Path, strict: bool = True) -> None:
    """Join official local CrisisLexT26 CSV files onto data/external/crisislext26.jsonl."""
    rows = _load_merge_base("external/crisislext26.jsonl", out_dir)
    needed = {(r["cluster_id"], str(r["source_id"])) for r in rows}
    found: Dict[tuple, str] = {}

    for csv_path in crisislex_root.rglob("*-tweets_labeled.csv"):
        cluster = csv_path.parent.name
        with csv_path.open(encoding="utf-8-sig", errors="replace") as f:
            reader = csv.DictReader(f)
            fields = {c.strip(): c for c in (reader.fieldnames or [])}
            id_col = fields.get("Tweet ID")
            txt_col = fields.get("Tweet Text")
            if not id_col or not txt_col:
                continue
            for row in reader:
                key = (cluster, str(row[id_col]).strip())
                if key in needed:
                    found[key] = row[txt_col]

    stats: Counter = Counter()
    for r in rows:
        key = (r["cluster_id"], str(r["source_id"]))
        _apply_candidate_text(r, found.get(key), strict=strict, stats=stats)
    out_path = out_dir / "external/crisislext26.jsonl"
    save_jsonl(out_path, rows)
    mode_lbl = "strict" if strict else "research"
    print(f"[CrisisLexT26 | {mode_lbl}] stats={dict(stats)} -> {out_path}")


def _extract_reddit_text(obj: Dict, item_role: str) -> str:
    if item_role == "source_submission":
        d = obj["data"]["children"][0]["data"] if "children" in obj.get("data", {}) else obj.get("data", {})
        title = (d.get("title") or "").strip()
        selftext = (d.get("selftext") or "").strip()
        return f"{title}\n{selftext}".strip() if selftext else title
    d = obj.get("data", obj)
    return (d.get("body") or "").strip()


def join_rumoureval(rumoureval_root: Path, out_dir: Path, strict: bool = True) -> None:
    """Join official local RumourEval 2019 Reddit JSON files (and nested .zip archives)."""
    rows = _load_merge_base("external/rumoureval_reddit.jsonl", out_dir)
    needed = {(r["source_split"], r["cluster_id"], str(r["source_id"]), r["item_role"]) for r in rows}
    valid_splits = ("reddit-training-data", "reddit-dev-data", "reddit-test-data")
    found: Dict[tuple, str] = {}

    def _try_register(parts: tuple, stem: str, raw_loader) -> None:
        split_name = next((p for p in parts if p in valid_splits), None)
        if not split_name:
            return
        if "source-tweet" in parts:
            idx = parts.index("source-tweet")
            key = (split_name, parts[idx - 1], stem, "source_submission")
            if key in needed and key not in found:
                found[key] = _extract_reddit_text(json.loads(raw_loader()), "source_submission")
        elif "replies" in parts:
            idx = parts.index("replies")
            key = (split_name, parts[idx - 1], stem, "reply_comment")
            if key in needed and key not in found:
                found[key] = _extract_reddit_text(json.loads(raw_loader()), "reply_comment")

    for json_path in rumoureval_root.rglob("*.json"):
        _try_register(json_path.parts, json_path.stem, lambda p=json_path: p.read_text(encoding="utf-8", errors="replace"))
    for zip_path in rumoureval_root.rglob("*.zip"):
        with zipfile.ZipFile(zip_path, "r") as zf:
            for info in zf.infolist():
                if info.filename.endswith(".json"):
                    _try_register(Path(info.filename).parts, Path(info.filename).stem, lambda z=zf, n=info.filename: z.read(n).decode("utf-8", errors="replace"))

    stats: Counter = Counter()
    for r in rows:
        key = (r["source_split"], r["cluster_id"], str(r["source_id"]), r["item_role"])
        _apply_candidate_text(r, found.get(key), strict=strict, stats=stats)
    out_path = out_dir / "external/rumoureval_reddit.jsonl"
    save_jsonl(out_path, rows)
    mode_lbl = "strict" if strict else "research"
    print(f"[RumourEval2019_Reddit | {mode_lbl}] stats={dict(stats)} -> {out_path}")


def verify_local_dir(local_dir: Path, public_data_dir: Path = DATA_DIR) -> bool:
    """Strictly verify all 6 reconstructed splits against canonical public data/ manifests.

    Checks file presence, exact row count, unique IDs, canonical split ordering,
    canonical admission_label parity, non-empty text, recomputed canonical
    text_sha256, and structural metadata.
    Returns True iff all 1,944/1,944 records pass with zero discrepancies.
    """
    print(f"=== Verifying Local Reconstructed Data: {local_dir} ===")
    all_ok = True
    total_verified = 0
    total_expected = 0
    for rel in [
        "core/dev_fit.jsonl",
        "core/dev_cal.jsonl",
        "core/eval.jsonl",
        "core/temporal.jsonl",
        "external/crisislext26.jsonl",
        "external/rumoureval_reddit.jsonl",
    ]:
        pub_rows = load_jsonl(public_data_dir / rel)
        total_expected += len(pub_rows)
        p = local_dir / rel
        if not p.exists():
            print(f"  {rel:<34s} NOT PRESENT (expected {len(pub_rows)})")
            all_ok = False
            continue
        rows = load_jsonl(p)
        if len(rows) != len(pub_rows):
            print(f"  {rel:<34s} LENGTH MISMATCH (got {len(rows)}, expected {len(pub_rows)})")
            all_ok = False
            continue

        verified = missing = hash_mismatch = id_mismatch = label_mismatch = meta_mismatch = 0
        seen_ids = set()
        for rec, pub in zip(rows, pub_rows):
            rid = str(rec.get("id", ""))
            if rid != str(pub["id"]) or rid in seen_ids:
                id_mismatch += 1
                continue
            seen_ids.add(rid)

            lbl = rec.get("admission_label")
            if isinstance(lbl, bool) or not isinstance(lbl, int) or lbl != int(pub["admission_label"]):
                label_mismatch += 1
                continue

            txt = rec.get("text")
            if not isinstance(txt, str) or not txt:
                missing += 1
                continue
            if canonical_text_sha256(txt) != pub["text_sha256"]:
                hash_mismatch += 1
                continue

            m_bad = False
            if str(rec.get("published_utc", "")) != str(pub["published_utc"]):
                m_bad = True
            for flag in ("is_reply", "is_quote", "has_media"):
                if flag not in rec or not isinstance(rec[flag], bool) or rec[flag] != bool(pub[flag]):
                    m_bad = True
            if m_bad:
                meta_mismatch += 1
                continue
            verified += 1

        total_verified += verified
        split_ok = (
            (verified == len(pub_rows))
            and (missing == hash_mismatch == id_mismatch == label_mismatch == meta_mismatch == 0)
        )
        if not split_ok:
            all_ok = False
        print(
            f"  {rel:<34s} verified={verified:4d}/{len(pub_rows):4d}  "
            f"missing={missing:4d}  hash_mismatch={hash_mismatch:4d}  "
            f"id_order_mismatch={id_mismatch:4d}  label_mismatch={label_mismatch:4d}  "
            f"meta_mismatch={meta_mismatch:4d}"
        )

    if all_ok:
        print(f"[PASS] Verified all {total_verified}/{total_expected} records across 6 splits.")
    else:
        print(f"[FAIL] Verification failed ({total_verified}/{total_expected} records verified).")
    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect and locally reconstruct OpenWeb-EventAdmission text.")
    parser.add_argument("--stats", action="store_true", help="Print dataset split and label statistics.")
    parser.add_argument("--hydrate-bluesky", action="store_true", help="Hydrate Bluesky posts via public AT Protocol API.")
    parser.add_argument("--join-twitter-jsonl", type=Path, help="Local JSONL of hydrated Twitter/X tweets (tweet_id/source_id, text).")
    parser.add_argument("--join-core-jsonl", type=Path, help="Local JSONL of hydrated Bluesky and/or Twitter/X posts.")
    parser.add_argument("--join-crisislex", type=Path, help="Path to local extracted CrisisLexT26 directory.")
    parser.add_argument("--join-rumoureval", type=Path, help="Path to local extracted RumourEval 2019 directory.")
    parser.add_argument("--verify-dir", type=Path, help="Verify canonical text_sha256 integrity of a reconstructed directory.")
    parser.add_argument("--research-mode", action="store_true", help="Non-strict mode: keep hash-mismatched live text flagged with text_verified=False.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "local_data", help="Output directory (gitignored) for reconstructed JSONLs.")
    args = parser.parse_args()

    strict = not args.research_mode
    any_action = any([
        args.stats, args.hydrate_bluesky, args.join_twitter_jsonl,
        args.join_core_jsonl, args.join_crisislex, args.join_rumoureval, args.verify_dir,
    ])
    if args.stats or not any_action:
        print_stats()
    if args.hydrate_bluesky:
        hydrate_bluesky(args.out_dir, strict=strict)
    if args.join_twitter_jsonl:
        join_local_core_jsonl(args.join_twitter_jsonl, "Twitter/X", args.out_dir, strict=strict)
    if args.join_core_jsonl:
        join_local_core_jsonl(args.join_core_jsonl, "all", args.out_dir, strict=strict)
    if args.join_crisislex:
        join_crisislex(args.join_crisislex, args.out_dir, strict=strict)
    if args.join_rumoureval:
        join_rumoureval(args.join_rumoureval, args.out_dir, strict=strict)
    if args.verify_dir:
        if not verify_local_dir(args.verify_dir):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
