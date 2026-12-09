"""One-command reproduction driver for the whole project.

Each step is a plain subprocess call, so the commands you see here are exactly
the commands in README.md.  Steps whose output files already exist are skipped
unless --force is given; that makes a second run cheap.

Usage:
    python scripts/run_all.py --list
    python scripts/run_all.py --dry-run          # print the plan, run nothing
    python scripts/run_all.py                    # full reproduction (~8 min on a 4060)
    python scripts/run_all.py --only train-main,verify
    python scripts/run_all.py --skip ablation --force

Pure ASCII source.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = [
    {
        "name": "data",
        "desc": "clean / dedupe / stratified split -> data/processed + stats.json",
        "cmd": [PY, "scripts/prepare_data.py"],
        "outputs": ["data/processed/split_train.csv", "data/processed/stats.json"],
    },
    {
        "name": "baseline",
        "desc": "TF-IDF char 1-3gram + logistic regression",
        "cmd": [PY, "scripts/baseline_tfidf.py"],
        "outputs": ["results/baseline_tfidf.json"],
    },
    {
        "name": "train-main",
        "desc": "mainline word BiLSTM + w2v (seed 42)",
        "cmd": [PY, "-m", "src.train", "--model", "bilstm", "--vocab", "word",
                "--pretrained", "data/processed/w2v_100d.txt", "--max_len", "256",
                "--seed", "42", "--run_name", "word_bilstm_w2v_s42"],
        "outputs": ["runs/word_bilstm_w2v_s42/test_metrics.json"],
    },
    {
        "name": "cross-domain",
        "desc": "cross-domain evaluation + length buckets",
        "cmd": [PY, "scripts/cross_eval.py"],
        "outputs": ["results/cross_domain.json"],
    },
    {
        "name": "ablation",
        "desc": "four single-factor ablations (trains 3 extra runs)",
        "cmd": [PY, "scripts/ablation.py"],
        "outputs": ["results/ablation.csv"],
    },
    {
        "name": "stats",
        "desc": "McNemar exact test + paired bootstrap vs the baseline",
        "cmd": [PY, "scripts/stats_test.py"],
        "outputs": ["results/stats_test.json"],
    },
    {
        "name": "attention-figs",
        "desc": "12 attention figures -> reports/figs",
        "cmd": [PY, "scripts/viz_attention.py"],
        "outputs": ["reports/figs/attn_report.md"],
    },
    {
        "name": "jd-3class",
        "desc": "JD 3-class runs + neutral threshold sweep (needs jd_*.csv)",
        "cmd": [PY, "scripts/jd_threshold.py"],
        "outputs": ["results/jd_threshold.json"],
        "requires": ["data/processed/jd_train.csv"],
    },
    {
        "name": "manifest",
        "desc": "rebuild data/MANIFEST.json",
        "cmd": [PY, "scripts/build_manifest.py"],
        "outputs": ["data/MANIFEST.json"],
    },
    {
        "name": "registry",
        "desc": "rebuild weights/registry.json + per-weight sidecars",
        "cmd": [PY, "scripts/build_registry.py"],
        "outputs": ["weights/registry.json"],
    },
    {
        "name": "index",
        "desc": "rebuild results/experiments.md",
        "cmd": [PY, "scripts/build_index.py"],
        "outputs": ["results/experiments.md"],
    },
    {
        "name": "verify",
        "desc": "check every hash / row count / metric against its manifest",
        "cmd": [PY, "scripts/verify_artifacts.py"],
        "outputs": [],
    },
]


def select(names, skip) -> list:
    chosen = []
    for step in STEPS:
        if names and step["name"] not in names:
            continue
        if step["name"] in skip:
            continue
        chosen.append(step)
    unknown = (set(names) | set(skip)) - {step["name"] for step in STEPS}
    if unknown:
        raise SystemExit("unknown step(s): %s" % ", ".join(sorted(unknown)))
    return chosen


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the steps")
    parser.add_argument("--dry-run", action="store_true", help="print commands only")
    parser.add_argument("--only", default="", help="comma separated step names")
    parser.add_argument("--skip", default="", help="comma separated step names")
    parser.add_argument("--force", action="store_true", help="rerun even if outputs exist")
    args = parser.parse_args(argv)

    if args.list:
        for step in STEPS:
            print("%-16s %s" % (step["name"], step["desc"]))
        return 0

    names = {part.strip() for part in args.only.split(",") if part.strip()}
    skip = {part.strip() for part in args.skip.split(",") if part.strip()}
    steps = select(names, skip)

    for step in steps:
        missing_requires = [path for path in step.get("requires", [])
                            if not (ROOT / path).is_file()]
        if missing_requires:
            print("[skip] %-16s missing %s" % (step["name"], ", ".join(missing_requires)))
            continue
        done = all((ROOT / path).is_file() for path in step["outputs"])
        if done and not args.force and step["name"] != "verify":
            print("[skip] %-16s outputs already exist (use --force to rerun)" % step["name"])
            continue
        print("[run]  %-16s %s" % (step["name"], step["desc"]))
        print("       " + " ".join(step["cmd"]))
        if args.dry_run:
            continue
        result = subprocess.run(step["cmd"], cwd=str(ROOT))
        if result.returncode != 0:
            print("[fail] %s exited with %d" % (step["name"], result.returncode))
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
