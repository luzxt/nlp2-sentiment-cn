"""Verify the shipped artifacts against their manifests.

Checks, in order:
  1. data/MANIFEST.json: every file exists, byte size, sha256, row count
  2. weights/registry.json: byte size, sha256, parameter count vs the state dict
  3. weights/<stem>.config.json: matches the registry and the embedding rows
  4. results/compare.csv: numbers agree with runs/<run>/test_metrics.json
  5. results/experiments.md: lists every directory under runs/

Usage:
    python scripts/verify_artifacts.py

Exit code 0 only when every check passes.  Pure ASCII source.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


class Checker:
    def __init__(self):
        self.total = 0
        self.bad = 0

    def ok(self, label: str, condition: bool, detail: str = "") -> None:
        self.total += 1
        if condition:
            print("[ok]   %s" % label)
        else:
            self.bad += 1
            print("[FAIL] %s %s" % (label, detail))

    def close(self) -> int:
        state = "PASS" if self.bad == 0 else "FAIL"
        print("[verify] %d checks, %d failed -> %s" % (self.total, self.bad, state))
        return 0 if self.bad == 0 else 1


def check_manifest(check: Checker) -> None:
    manifest = read_json(ROOT / "data" / "MANIFEST.json")
    check.ok("manifest schema", manifest.get("schema_version") == 1)
    for item in manifest["files"]:
        path = ROOT / item["path"]
        exists = path.is_file()
        check.ok("manifest exists %s" % item["path"], exists)
        if not exists:
            continue
        check.ok("manifest bytes %s" % item["path"], path.stat().st_size == item["bytes"])
        check.ok("manifest sha256 %s" % item["path"], sha256(path) == item["sha256"])
        if item["path"].endswith(".csv"):
            rows = int(len(pd.read_csv(path, dtype=str, keep_default_na=False)))
            check.ok("manifest rows %s" % item["path"], rows == item["rows"],
                     "(disk %d vs manifest %d)" % (rows, item["rows"]))


def check_registry(check: Checker) -> None:
    registry = read_json(ROOT / "weights" / "registry.json")
    check.ok("registry schema", registry.get("schema_version") == 1)
    check.ok("registry default", registry.get("default") in
             {entry["id"] for entry in registry["models"]})
    for entry in registry["models"]:
        weight = ROOT / entry["file"]
        check.ok("registry exists %s" % entry["file"], weight.is_file())
        if not weight.is_file():
            continue
        check.ok("registry bytes %s" % entry["file"],
                 weight.stat().st_size == entry["bytes"])
        check.ok("registry sha256 %s" % entry["file"],
                 sha256(weight) == entry["sha256"])
        state = torch.load(weight, map_location="cpu", weights_only=False)["state_dict"]
        params = int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
        check.ok("registry params %s" % entry["file"], params == entry["params"],
                 "(state %d vs registry %d)" % (params, entry["params"]))
        sidecar = read_json(ROOT / entry["sidecar"])
        check.ok("sidecar labels %s" % entry["id"],
                 sidecar.get("labels") == entry["labels"])
        check.ok("sidecar max_len %s" % entry["id"],
                 sidecar.get("max_len") == entry["max_len"])
        check.ok("sidecar vocab rows %s" % entry["id"],
                 len(read_json(ROOT / sidecar["vocab_file"])["itos"]) == entry["vocab"]["size"])
        check.ok("sidecar sha256 %s" % entry["id"], sidecar.get("sha256") == entry["sha256"])
        metrics = read_json(ROOT / entry["provenance"]["run"] / "test_metrics.json")
        check.ok("registry metrics %s" % entry["id"],
                 abs(metrics["macro_f1"] - entry["metrics"]["test_macro_f1"]) < 5e-5)


def check_compare(check: Checker) -> None:
    with open(ROOT / "results" / "compare.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    check.ok("compare.csv rows", len(rows) >= 16, "(got %d)" % len(rows))
    for row in rows:
        name = row["run_name"]
        metrics_path = ROOT / "runs" / name / "test_metrics.json"
        check.ok("compare run exists %s" % name, metrics_path.is_file())
        if not metrics_path.is_file():
            continue
        metrics = read_json(metrics_path)
        check.ok("compare macro_f1 %s" % name,
                 abs(float(row["test_macroF1"]) - metrics["macro_f1"]) <= 1e-4,
                 "(csv %s vs json %s)" % (row["test_macroF1"], metrics["macro_f1"]))
        check.ok("compare acc %s" % name,
                 abs(float(row["test_acc"]) - metrics["acc"]) <= 1e-4,
                 "(csv %s vs json %s)" % (row["test_acc"], metrics["acc"]))


def check_index(check: Checker) -> None:
    text = (ROOT / "results" / "experiments.md").read_text(encoding="utf-8")
    for run_dir in sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir()):
        check.ok("index lists %s" % run_dir.name, run_dir.name in text)


def main() -> int:
    check = Checker()
    check_manifest(check)
    check_registry(check)
    check_compare(check)
    check_index(check)
    return check.close()


if __name__ == "__main__":
    raise SystemExit(main())
