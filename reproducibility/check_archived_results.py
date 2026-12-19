#!/usr/bin/env python3
"""Verify integrity and summarize frozen SD-HBF experimental CSVs and Stage II confirmation records."""
import csv
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
FROZEN_DIR = BASE / "frozen_sdhbf" / "SD_HBF_LOCKED_EXPERIMENT_PACKAGE_2026-09-15"
SHA_FILE = FROZEN_DIR / "docs" / "SHA256SUMS.txt"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sha256sums() -> int:
    mismatches = 0
    checked = 0
    for line in SHA_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split(None, 1)
        target = (FROZEN_DIR / rel) if (FROZEN_DIR / rel).is_file() else (BASE.parent / rel)
        if not target.is_file():
            print(f"MISSING: {rel}")
            mismatches += 1
            continue
        actual = sha256(target)
        checked += 1
        if actual != expected:
            print(f"MISMATCH: {rel} expected={expected} actual={actual}")
            mismatches += 1
    print(f"Verified {checked} frozen files against SHA256SUMS.txt; mismatches={mismatches}")
    return mismatches


def summarize_tables() -> None:
    tables_dir = FROZEN_DIR / "tables"
    for csv_path in sorted(tables_dir.glob("*.csv")):
        with csv_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"\n[{csv_path.name}] ({len(rows)} rows, sha256={sha256(csv_path)[:16]}...)")
        for r in rows:
            print(" ", json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    rc = verify_sha256sums()
    summarize_tables()
    raise SystemExit(1 if rc else 0)
