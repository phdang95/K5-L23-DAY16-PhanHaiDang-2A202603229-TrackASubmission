"""Validate Day 16 Track A submission folder against template schema rules."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

REQUIRED_MANIFEST_COLS = [
    "sample_id", "source_name", "source_url", "source_version", "source_item_id",
    "access_date", "license_ref", "rights_status", "approved_use", "rights_checked_on",
    "rights_checked_by", "share_allowed", "transformations", "checksum", "role", "group_id",
]
REQUIRED_SELECTED_COLS = ["method", "rank", "sample_id", "verified", "reference"]


def validate(repo_dir: Path) -> list[str]:
    errors: list[str] = []

    sub_path = repo_dir / "submission.json"
    manifest_path = repo_dir / "data_manifest.csv"
    selected_path = repo_dir / "evidence" / "selected.csv"
    readme_path = repo_dir / "README.md"

    for p in [sub_path, manifest_path, selected_path, readme_path]:
        if not p.exists():
            errors.append(f"Missing required file: {p}")
    if errors:
        return errors

    with open(sub_path, "r", encoding="utf-8") as f:
        sub = json.load(f)

    if sub.get("schema") != "day16-codex-v1":
        errors.append(f"Invalid schema: {sub.get('schema')}")
    if sub.get("track") != "A":
        errors.append(f"Invalid track: {sub.get('track')}")
    if not sub.get("group_id"):
        errors.append("Empty group_id in submission.json")
    if sub.get("status") not in {"completed", "partial"}:
        errors.append(f"Status is '{sub.get('status')}' (must be 'completed' or 'partial' before final submit)")

    with open(manifest_path, "r", encoding="utf-8") as f:
        m_reader = csv.DictReader(f)
        if m_reader.fieldnames != REQUIRED_MANIFEST_COLS:
            errors.append(f"data_manifest.csv header mismatch: {m_reader.fieldnames}")
        manifest_rows = {r["sample_id"]: r for r in m_reader}

    if not manifest_rows:
        errors.append("data_manifest.csv has 0 data rows (run Colab notebook first)")

    with open(selected_path, "r", encoding="utf-8") as f:
        s_reader = csv.DictReader(f)
        if s_reader.fieldnames != REQUIRED_SELECTED_COLS:
            errors.append(f"evidence/selected.csv header mismatch: {s_reader.fieldnames}")
        sel_rows = list(s_reader)

    if not sel_rows:
        errors.append("evidence/selected.csv has 0 data rows (run Colab notebook first)")

    for row in sel_rows:
        sid = row["sample_id"]
        if row["method"] not in {"baseline", "proposed"}:
            errors.append(f"Invalid method '{row['method']}' for {sid}")
        if row["verified"] not in {"true", "false"}:
            errors.append(f"Invalid verified flag '{row['verified']}' for {sid}")
        if sid not in manifest_rows:
            errors.append(f"sample_id '{sid}' in selected.csv missing from data_manifest.csv")
        elif manifest_rows[sid]["role"] != "pool":
            errors.append(f"sample_id '{sid}' has role='{manifest_rows[sid]['role']}' (must be 'pool')")

    figs = list((repo_dir / "evidence").glob("fig_*.png"))
    if len(figs) < 3:
        errors.append(f"Found {len(figs)} evidence figures; need at least 3 (fig_01..03.png)")

    return errors


if __name__ == "__main__":
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    errs = validate(root.resolve())
    if errs:
        print("[FAIL] Validation errors:")
        for e in errs:
            print(f"  - {e}")
        sys.exit(1)
    print("[PASS] All Day 16 Track A submission checks passed!")
