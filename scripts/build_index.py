"""Write results/experiments.md: one table for every directory under runs/.

The csv files in results/ are for scripts; this file is for humans.  It lists
every run that actually exists on disk (including the ablation and JD runs
that never made it into compare.csv), and links each row to its per-run
metadata.

Usage:
    python scripts/build_index.py
    python scripts/build_index.py --check

Pure ASCII source (Chinese text is stored as unicode escapes).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
OUT = ROOT / "results" / "experiments.md"

ZH = {
    "title": "\u5b9e\u9a8c\u7d22\u5f15\uff08\u6bcf\u6b21\u8bad\u7ec3\u4e00\u884c\uff09",
    "note": "\u672c\u6587\u4ef6\u7531 `scripts/build_index.py` \u6839\u636e `runs/*/config.json` \u4e0e `runs/*/test_metrics.json` \u751f\u6210\uff0c\u8bf7\u52ff\u624b\u6539\uff1b\u6539\u811a\u672c\u540e\u91cd\u8dd1\u3002",
    "how": "\u4e00\u884c\u5bf9\u5e94 `runs/<\u540d\u5b57>/` \u4e00\u6b21\u771f\u5b9e\u8bad\u7ec3\u3002test \u5217\u53ea\u8bc4\u4e00\u6b21\uff0c\u4e0d\u53c2\u4e0e\u9009\u70b9\uff1b\u9009\u70b9\u770b dev\u3002",
    "cols": ["\u8fd0\u884c", "\u6a21\u578b", "\u8bcd\u8868", "\u9884\u8bad\u7ec3", "seed", "best epoch", "dev macro-F1", "test acc", "test macro-F1", "\u53c2\u6570\u91cf", "\u8bad\u7ec3\u79d2", "\u8be6\u60c5"],
    "groups": [
        ("main", "\u4e3b\u7ebf\uff08word_bilstm_w2v \u53ca\u5176\u79cd\u5b50\u91cd\u590d\uff09"),
        ("attention", "\u52a0\u6027 Attention \u5bf9\u7167"),
        ("ablation", "\u5355\u56e0\u7d20\u6d88\u878d\uff08\u76f8\u5bf9\u4e3b\u7ebf\uff09"),
        ("jd", "JD \u4e09\u5206\u7c7b\u62d3\u5c55"),
        ("char", "\u5b57\u7b26\u7ea7 TextCNN \u9996\u7248\u57fa\u7ebf"),
    ],
    "agg_title": "3 \u4e2a seed \u7684\u5747\u503c \u00b1 \u6807\u51c6\u5dee",
    "agg_cols": ["\u914d\u7f6e", "\u6a21\u578b", "dev macro-F1", "test acc", "test macro-F1", "seed \u6570"],
    "agg_note": "\u76f4\u63a5\u8bfb `results/compare_multi.csv`\uff1b\u5355\u6b21\u79cd\u5b50\u7ed3\u679c\u89c1\u4e0a\u8868\u3002",
    "dup_note": "\u5e26 `\uff08\u65e7\u540d\uff09` \u7684\u884c\u4e0e\u540e\u6765\u7684 `_s42` \u884c\u8d85\u53c2\u3001\u6570\u636e\u3001\u7ed3\u679c\u5b8c\u5168\u4e00\u81f4\uff0c\u662f\u65e9\u671f\u547d\u540d\u9057\u7559\uff1b\u62a5\u544a\u53ea\u5f15\u7528 `_s42` \u90a3\u4e00\u884c\u3002",
    "missing": "\u6ca1\u6709\u51fa\u73b0\u5728 `results/compare.csv` \u7684\u8fd0\u884c\uff08\u6d88\u878d\u3001JD\u3001\u5b57\u7b26\u7ea7\u9996\u7248\uff09\u5728\u4e0a\u8868\u91cc\u4ecd\u7136\u5217\u51fa\uff0c\u56e0\u4e3a\u6587\u4ef6\u90fd\u5728\u3002",
}

GROUPS = {
    "textcnn_char_s42": "char",
    "bilstm_attn_s42": "attention",
    "bilstm_attn_s43": "attention",
    "jd_bilstm_3c": "jd",
    "jd_bilstm_3c_weighted": "jd",
}
LEGACY = {"word_cnn_rand", "word_cnn_w2v", "word_bilstm_w2v"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def classify(name: str) -> str:
    if name in GROUPS:
        return GROUPS[name]
    if name.startswith("abl_"):
        return "ablation"
    return "main"


def collect():
    rows = []
    for run_dir in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        config = run_dir / "config.json"
        metrics = run_dir / "test_metrics.json"
        if not config.is_file():
            continue
        cfg = read_json(config)
        met = read_json(metrics) if metrics.is_file() else {}
        name = run_dir.name
        rows.append({
            "name": name,
            "group": classify(name),
            "legacy": name in LEGACY,
            "model": cfg.get("model", "?"),
            "vocab": str(cfg.get("vocab", "?")).replace("data\\processed\\", "").replace("data/processed/", ""),
            "pretrained": "yes" if cfg.get("pretrained") else "no",
            "seed": cfg.get("seed", "?"),
            "best_epoch": cfg.get("best_epoch", "?"),
            "dev": cfg.get("dev_macro_f1", "?"),
            "acc": met.get("acc", "?"),
            "f1": met.get("macro_f1", "?"),
            "params": cfg.get("params", "?"),
            "sec": cfg.get("total_sec", "?"),
        })
    return rows


def fmt(value) -> str:
    if isinstance(value, float):
        return "%.4f" % value
    return str(value)


def fmt_sec(value) -> str:
    if isinstance(value, (int, float)):
        return "%.1f" % float(value)
    return str(value)


def table(rows, cols) -> list:
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join(["---"] * len(cols)) + " |"]
    for row in rows:
        name = row["name"] + (" \uff08\u65e7\u540d\uff09" if row["legacy"] else "")
        lines.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | [json](runs/%s/test_metrics.json) |"
                     % (name, row["model"], row["vocab"], row["pretrained"], row["seed"],
                        row["best_epoch"], fmt(row["dev"]), fmt(row["acc"]), fmt(row["f1"]),
                        row["params"], fmt_sec(row["sec"]), row["name"]))
    return lines


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true",
                        help="only verify that every run appears in the stored file")
    args = parser.parse_args(argv)

    rows = collect()
    if args.check:
        if not OUT.is_file():
            print("[index] FAIL missing %s" % OUT)
            return 1
        text = OUT.read_text(encoding="utf-8")
        missing = [row["name"] for row in rows if row["name"] not in text]
        print("[index] %s (%d runs, %d missing)"
              % ("PASS" if not missing else "FAIL", len(rows), len(missing)))
        for name in missing:
            print("  missing %s" % name)
        return 0 if not missing else 1

    lines = ["# " + ZH["title"], "",
             "> " + ZH["note"], "",
             ZH["how"], "",
             ZH["missing"], ""]
    for key, heading in ZH["groups"]:
        subset = [row for row in rows if row["group"] == key]
        if not subset:
            continue
        lines += ["## " + heading, ""]
        lines += table(subset, ZH["cols"])
        lines.append("")
    if any(row["legacy"] for row in rows):
        lines += ["> " + ZH["dup_note"], ""]

    agg_path = ROOT / "results" / "compare_multi.csv"
    if agg_path.is_file():
        import csv
        with open(agg_path, encoding="utf-8-sig", newline="") as handle:
            agg = list(csv.DictReader(handle))
        lines += ["## " + ZH["agg_title"], "",
                  "| " + " | ".join(ZH["agg_cols"]) + " |",
                  "| " + " | ".join(["---"] * len(ZH["agg_cols"])) + " |"]
        for row in agg:
            lines.append("| %s | %s | %s \u00b1 %s | %s \u00b1 %s | %s \u00b1 %s | %s |"
                         % (row["config"], row["model"], row["dev_macroF1_mean"],
                            row["dev_macroF1_std"], row["test_acc_mean"], row["test_acc_std"],
                            row["test_macroF1_mean"], row["test_macroF1_std"], row["n_seeds"]))
        lines += ["", "> " + ZH["agg_note"], ""]

    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[index] wrote %s (%d runs)" % (OUT, len(rows)))
    for row in rows:
        print("  %-24s %-10s dev=%s test=%s" % (row["name"], row["group"], fmt(row["dev"]), fmt(row["f1"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
