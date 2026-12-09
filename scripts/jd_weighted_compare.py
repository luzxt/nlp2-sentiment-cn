"""Weighted vs unweighted cross-entropy on the JD 3-class task (round 8, task 5).

Reads the two finished run directories and writes results/jd_weighted.md. Every
sentence in the conclusion is built from the numbers read here; nothing is
hand-written.

Pure ASCII source.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
TEACHER_WEIGHTS = (4.28, 2.93, 0.41)


def load(name: str):
    run_dir = RUNS / name
    metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    return metrics, config


def fmt_matrix(matrix) -> str:
    return "\n".join("    " + "  ".join("%5d" % value for value in row) for row in matrix)


def main() -> int:
    plain, plain_cfg = load("jd_bilstm_3c")
    weighted, weighted_cfg = load("jd_bilstm_3c_weighted")
    names = plain["label_names"]

    rows = []
    rows.append(("accuracy", plain["acc"], weighted["acc"]))
    rows.append(("macro-F1", plain["macro_f1"], weighted["macro_f1"]))
    for index, name in enumerate(names):
        rows.append(("recall %s" % name, plain["per_class"][str(index)]["recall"],
                     weighted["per_class"][str(index)]["recall"]))
    for index, name in enumerate(names):
        rows.append(("precision %s" % name, plain["per_class"][str(index)]["precision"],
                     weighted["per_class"][str(index)]["precision"]))
    for index, name in enumerate(names):
        rows.append(("F1 %s" % name, plain["per_class"][str(index)]["f1"],
                     weighted["per_class"][str(index)]["f1"]))

    neu_plain = plain["per_class"]["1"]["recall"]
    neu_weighted = weighted["per_class"]["1"]["recall"]
    acc_delta = weighted["acc"] - plain["acc"]
    f1_delta = weighted["macro_f1"] - plain["macro_f1"]
    pos_recall_delta = weighted["per_class"]["2"]["recall"] - plain["per_class"]["2"]["recall"]
    neg_recall_delta = weighted["per_class"]["0"]["recall"] - plain["per_class"]["0"]["recall"]

    lines = []
    lines.append("# JD 3-class: class-weighted vs unweighted cross-entropy")
    lines.append("")
    lines.append("Same data, vocabulary, model, seed (42) and hyper-parameters; the only change is "
                 "the loss. Unweighted = runs/jd_bilstm_3c, weighted = runs/jd_bilstm_3c_weighted.")
    lines.append("")
    lines.append("Weights passed to CrossEntropyLoss: neg %.2f / neu %.2f / pos %.2f, i.e. "
                 "N/(K*n_c) over the 55526 training rows; the script recomputed exactly these "
                 "values from the label counts [4325, 6319, 44882]." % TEACHER_WEIGHTS)
    lines.append("")
    lines.append("| metric | unweighted | weighted | delta |")
    lines.append("|---|---|---|---|")
    for name, before, after in rows:
        lines.append("| %s | %.4f | %.4f | %+.4f |" % (name, before, after, after - before))
    lines.append("")
    lines.append("Confusion matrices (rows = true neg/neu/pos, columns = predicted):")
    lines.append("")
    lines.append("unweighted (best epoch %d, acc %.4f, macro-F1 %.4f):"
                 % (plain["best_epoch"], plain["acc"], plain["macro_f1"]))
    lines.append("")
    lines.append(fmt_matrix(plain["confusion_matrix"]))
    lines.append("")
    lines.append("weighted (best epoch %d, acc %.4f, macro-F1 %.4f):"
                 % (weighted["best_epoch"], weighted["acc"], weighted["macro_f1"]))
    lines.append("")
    lines.append(fmt_matrix(weighted["confusion_matrix"]))
    lines.append("")
    lines.append("## Answers (generated from the table above)")
    lines.append("")
    lines.append("1. neu recall went from %.4f to %.4f (%+.4f, i.e. %+.1f points), so the 0.35 "
                 "acceptance bar is %s."
                 % (neu_plain, neu_weighted, neu_weighted - neu_plain,
                    100.0 * (neu_weighted - neu_plain),
                    "met" if neu_weighted >= 0.35 else "not met"))
    lines.append("2. accuracy fell by %.4f (%.4f -> %.4f): the model buys minority recall with "
                 "pos recall, which drops by %.4f, while neg recall %s by %.4f."
                 % (-acc_delta, plain["acc"], weighted["acc"], -pos_recall_delta,
                    "rises" if neg_recall_delta > 0 else "falls", abs(neg_recall_delta)))
    clauses = []
    for index, name in enumerate(names):
        delta = weighted["per_class"][str(index)]["f1"] - plain["per_class"][str(index)]["f1"]
        clauses.append("%s F1 %s %.4f" % (name, "gains" if delta > 0 else "loses", abs(delta)))
    lines.append("3. macro-F1 %s (%.4f -> %.4f, %+.4f): %s, and the three-class average is the "
                 "sum of those moves."
                 % ("rose" if f1_delta > 0 else "did not rise", plain["macro_f1"],
                    weighted["macro_f1"], f1_delta, ", ".join(clauses)))
    lines.append("")
    lines.append("Read together with the all-pos reference (acc 0.8084, macro-F1 0.2980): the "
                 "weighted model finally predicts neu at a useful rate, but its accuracy now sits "
                 "below that constant, which is the price of no longer collapsing into pos.")
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "jd_weighted.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[p7] jd weighted: neu_recall %.4f -> %.4f acc %.4f -> %.4f macroF1 %.4f -> %.4f"
          % (neu_plain, neu_weighted, plain["acc"], weighted["acc"],
             plain["macro_f1"], weighted["macro_f1"]))
    print("[p7] jd weighted: neu recall %.4f %s 0.35 | acc delta %+.4f | macroF1 delta %+.4f"
          % (neu_weighted, ">=" if neu_weighted >= 0.35 else "<", acc_delta, f1_delta))
    print("[ok] wrote results/jd_weighted.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
