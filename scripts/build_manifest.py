"""Build data/MANIFEST.json: provenance and checksums for the shipped data.

Every file under data/processed that ships with the repository gets an entry
with role, row count, byte size, sha256 and (for labelled csv files) the
per-class counts.  The JD splits exist locally but are not redistributed, so
they are listed under "not_shipped" with the reason.

Usage:
    python scripts/build_manifest.py
    python scripts/build_manifest.py --check    # compare with the stored file

Pure ASCII source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUT = ROOT / "data" / "MANIFEST.json"

# (file name, role, source dataset)
SHIPPED = [
    ("split_train.csv", "main train split (80%)", "online_shopping_10_cats"),
    ("split_dev.csv", "main dev split (10%, model selection)", "online_shopping_10_cats"),
    ("split_test.csv", "main test split (10%, evaluated once per model)", "online_shopping_10_cats"),
    ("cross_heldout_waimai.csv", "cross-domain test", "waimai_10k"),
    ("cross_heldout_chsenticorp.csv", "near-domain test (train overlap removed)", "ChnSentiCorp_htl_all"),
    ("vocab_char.json", "character vocabulary", "built from split_train.csv"),
    ("vocab_word.json", "word vocabulary (jieba, min_freq=3)", "built from split_train.csv"),
    ("vocab_word_jd.json", "word vocabulary for the JD 3-class task", "built from jd_train.csv"),
    ("w2v_100d.txt", "100-d word2vec, words with len>=2", "trained on split_train.csv only"),
    ("stats.json", "cleaning / dedup / split statistics", "scripts/prepare_data.py"),
]

NOT_SHIPPED = [
    ("jd_train.csv", "JD_review", "course-only licence; not redistributed"),
    ("jd_dev.csv", "JD_review", "course-only licence; not redistributed"),
    ("jd_test.csv", "JD_review", "course-only licence; not redistributed"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_meta(path: Path) -> dict:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    info = {"rows": int(len(frame)), "columns": [str(c) for c in frame.columns]}
    for column in ("label", "label3"):
        if column in frame.columns:
            counts = frame[column].value_counts().sort_index()
            info["labels"] = {str(k): int(v) for k, v in counts.items()}
            break
    return info


def build() -> dict:
    stats = json.loads((DATA / "stats.json").read_text(encoding="utf-8"))
    files = []
    for name, role, source in SHIPPED:
        path = DATA / name
        if not path.is_file():
            raise SystemExit("missing data file: %s" % path)
        entry = {
            "path": "data/processed/" + name,
            "role": role,
            "source": source,
            "bytes": int(path.stat().st_size),
            "sha256": sha256(path),
        }
        if name.endswith(".csv"):
            entry.update(csv_meta(path))
        files.append(entry)

    missing = [name for name, _, _ in NOT_SHIPPED if not (DATA / name).is_file()]
    payload = {
        "schema_version": 1,
        "generated_by": "scripts/build_manifest.py",
        "seed": stats.get("seed"),
        "split_ratio": stats.get("split_ratio"),
        "max_len": stats.get("max_len"),
        "files": files,
        "not_shipped": [
            {"path": "data/processed/" + name, "source": source, "reason": reason}
            for name, source, reason in NOT_SHIPPED
        ],
        "not_shipped_present_locally": not missing,
        "checks": stats.get("checks", {}),
    }
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="compare the stored manifest with the files on disk")
    args = parser.parse_args(argv)

    payload = build()
    if args.check:
        if not OUT.is_file():
            print("[manifest] FAIL missing %s" % OUT)
            return 1
        stored = json.loads(OUT.read_text(encoding="utf-8"))
        stored_by_path = {item["path"]: item for item in stored.get("files", [])}
        bad = 0
        for item in payload["files"]:
            old = stored_by_path.get(item["path"])
            if old is None:
                print("[manifest] missing entry %s" % item["path"])
                bad += 1
            elif old.get("sha256") != item["sha256"] or old.get("bytes") != item["bytes"]:
                print("[manifest] MISMATCH %s" % item["path"])
                bad += 1
            else:
                print("[manifest] ok %-42s %8d rows %9d bytes"
                      % (item["path"], item.get("rows", 0), item["bytes"]))
        print("[manifest] %s (%d files)" % ("PASS" if bad == 0 else "FAIL", len(payload["files"])))
        return 0 if bad == 0 else 1

    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total = sum(item["bytes"] for item in payload["files"])
    print("[manifest] wrote %s" % OUT)
    print("[manifest] %d files, %.1f MB" % (len(payload["files"]), total / 1e6))
    for item in payload["files"]:
        print("  %-46s %8s rows  %9d bytes  %s"
              % (item["path"], item.get("rows", "-"), item["bytes"], item["sha256"][:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
