"""Aggregate the 3-seed x 3-config runs into two result tables.

Reads results/compare.csv (append-only log written by src.train), keeps only the
9 runs of this round, writes:
    results/runs_detail.csv     one row per run (same columns as compare.csv)
    results/compare_multi.csv   one row per config with mean/std over the seeds

std uses the sample standard deviation (ddof=1).

Pure ASCII source.
"""

from __future__ import annotations

import csv
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "results" / "compare.csv"
DETAIL = ROOT / "results" / "runs_detail.csv"
MULTI = ROOT / "results" / "compare_multi.csv"
LOG = ROOT / "_scratch" / "seeds_run.log"

COLUMNS = ["run_name", "model", "vocab", "pretrained", "seed", "best_epoch",
           "dev_macroF1", "dev_last3_mean", "test_acc", "test_macroF1",
           "params", "train_sec"]

FLOAT_COLS = {"dev_macroF1", "dev_last3_mean", "test_acc", "test_macroF1"}
INT_COLS = {"seed", "best_epoch", "params"}

# run_name prefix -> config name
CONFIGS = [
    ("word_cnn_rand", "word_cnn_rand"),
    ("word_cnn_w2v", "word_cnn_w2v"),
    ("word_bilstm_w2v", "word_bilstm_w2v"),
]
SEEDS = [42, 43, 44]
BASELINE_TEST = 0.9360


def expected_runs():
    names = {}
    for prefix, config in CONFIGS:
        for seed in SEEDS:
            names["%s_s%d" % (prefix, seed)] = (config, seed)
    return names


def load_rows():
    # utf-8-sig: PowerShell Set-Content writes a BOM, which would otherwise
    # turn the first header into '\ufeffrun_name'.
    with open(COMPARE, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    wanted = expected_runs()
    picked = {}
    for row in rows:
        name = row["run_name"]
        if name in wanted:
            if name in picked:
                raise SystemExit("[fatal] duplicate compare row for %s" % name)
            picked[name] = row
    missing = [n for n in wanted if n not in picked]
    if missing:
        raise SystemExit("[fatal] missing runs: %s" % ", ".join(sorted(missing)))
    ordered = []
    for prefix, _config in CONFIGS:
        for seed in SEEDS:
            ordered.append(picked["%s_s%d" % (prefix, seed)])
    return ordered


def cast(row):
    out = {}
    for column in COLUMNS:
        value = row[column]
        if column in FLOAT_COLS:
            out[column] = float(value)
        elif column in INT_COLS:
            out[column] = int(float(value))
        else:
            out[column] = value
    return out


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("[write] %s (%d rows)" % (path.relative_to(ROOT), len(rows)))


def _read_log_lines(path):
    """Read the tee'd log; PowerShell 5.1 Tee-Object may emit UTF-16LE."""
    raw = path.read_bytes()
    encoding = "utf-16" if raw[:400].count(b"\x00") > 40 else "utf-8"
    return raw.decode(encoding, "replace").splitlines()


def parse_confusions():
    """Optional: average test confusion matrices out of the run log."""
    if not LOG.exists():
        return {}
    pattern = re.compile(r"^\[test\] acc ([\d.]+) macro_f1 ([\d.]+) confusion "
                         r"\[\[(\d+), (\d+)\], \[(\d+), (\d+)\]\]")
    found = {}
    current = None
    if True:
        for line in _read_log_lines(LOG):
            line = line.strip()
            if line.startswith("[setup] run_name"):
                parts = line.split()
                current = parts[2] if len(parts) > 2 else None
            match = pattern.match(line)
            if match and current:
                found[current] = [int(match.group(i)) for i in range(3, 7)]
    return found


REPRO_COLUMNS = ["model", "vocab", "pretrained", "seed", "best_epoch",
                 "dev_macroF1", "dev_last3_mean", "test_acc", "test_macroF1",
                 "params"]


def check_reproducible(rows):
    """seed 42 of this round must equal the historical single-seed rows."""
    with open(COMPARE, "r", encoding="utf-8-sig", newline="") as handle:
        history = {row["run_name"]: row for row in csv.DictReader(handle)}
    lines = []
    for prefix, config in CONFIGS:
        old = history.get(prefix)
        new = history.get("%s_s42" % prefix)
        if old is None or new is None:
            lines.append("[repro] %s skipped (history row missing)" % config)
            continue
        diffs = []
        for column in REPRO_COLUMNS:
            if str(old[column]).strip() != str(new[column]).strip():
                diffs.append("%s %s -> %s" % (column, old[column], new[column]))
        if diffs:
            lines.append("[repro] %s MISMATCH: %s" % (config, "; ".join(diffs)))
        else:
            lines.append("[repro] %s seed42 identical on %d columns "
                         "(train_sec %.1f -> %.1f, wall clock only)"
                         % (config, len(REPRO_COLUMNS),
                            float(old["train_sec"]), float(new["train_sec"])))
    return lines


def main():
    rows = [cast(row) for row in load_rows()]
    write_csv(DETAIL, COLUMNS, rows)

    grouped = {}
    for row in rows:
        config, _seed = expected_runs()[row["run_name"]]
        grouped.setdefault(config, []).append(row)

    multi_rows = []
    stats = {}
    for _prefix, config in CONFIGS:
        items = grouped[config]
        test_f1 = [item["test_macroF1"] for item in items]
        test_acc = [item["test_acc"] for item in items]
        dev_f1 = [item["dev_macroF1"] for item in items]
        entry = {
            "config": config,
            "model": items[0]["model"],
            "dev_macroF1_mean": round(statistics.mean(dev_f1), 4),
            "dev_macroF1_std": round(statistics.stdev(dev_f1), 4),
            "test_acc_mean": round(statistics.mean(test_acc), 4),
            "test_acc_std": round(statistics.stdev(test_acc), 4),
            "test_macroF1_mean": round(statistics.mean(test_f1), 4),
            "test_macroF1_std": round(statistics.stdev(test_f1), 4),
            "n_seeds": len(items),
        }
        stats[config] = dict(
            test_f1=test_f1,
            test_acc=test_acc,
            dev_f1=dev_f1,
            mean=statistics.mean(test_f1),
            std=statistics.stdev(test_f1),
            mean_acc=statistics.mean(test_acc),
            std_acc=statistics.stdev(test_acc),
        )
        multi_rows.append(entry)

    write_csv(MULTI, ["config", "model", "dev_macroF1_mean", "dev_macroF1_std",
                      "test_acc_mean", "test_acc_std", "test_macroF1_mean",
                      "test_macroF1_std", "n_seeds"], multi_rows)

    print("")
    print("[verdict] baseline_test_macroF1 %.4f" % BASELINE_TEST)
    for _prefix, config in CONFIGS:
        entry = stats[config]
        low = entry["mean"] - entry["std"]
        high = entry["mean"] + entry["std"]
        diff_pp = (entry["mean"] - BASELINE_TEST) * 100.0
        if diff_pp > 0.0:
            relation = "above baseline"
        elif diff_pp < 0.0:
            relation = "below baseline"
        else:
            relation = "equal to baseline"
        print("[verdict] %s test %.4f +- %.4f (acc %.4f +- %.4f)  -> %s, "
              "diff %+.2f pp" % (config, entry["mean"], entry["std"],
                                 entry["mean_acc"], entry["std_acc"],
                                 relation, diff_pp))
        inside = "yes" if low <= BASELINE_TEST <= high else "no"
        print("[verdict] baseline within %s mean+-1std [%.4f, %.4f]: %s"
              % (config, low, high, inside))
        if entry["std"] > 0.010:
            print("[warn] %s test std %.4f > 0.010 -> training unstable"
                  % (config, entry["std"]))
        print("[verdict] %s per-seed test_macroF1 %s" %
              (config, ", ".join("%.4f" % v for v in entry["test_f1"])))

    repro = check_reproducible(rows)
    if repro:
        print("")
        for line in repro:
            print(line)

    confusions = parse_confusions()
    if confusions:
        print("")
        for _prefix, config in CONFIGS:
            mats = [confusions["%s_s%d" % (config, seed)] for seed in SEEDS
                    if "%s_s%d" % (config, seed) in confusions]
            if len(mats) != len(SEEDS):
                continue
            means = [sum(matrix[index] for matrix in mats) / float(len(mats))
                     for index in range(4)]
            print("[confusion] %s mean TN %.1f FP %.1f FN %.1f TP %.1f"
                  % (config, means[0], means[1], means[2], means[3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
