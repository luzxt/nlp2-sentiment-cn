"""Neutral-class threshold sweep + PR curve for runs/jd_bilstm_3c (round 9).

Rule (neg/pos stay argmax, only neu is gated):

    pred = neu                if p_neu > tau
    pred = argmax(neg, pos)   otherwise

Outputs:
    results/jd_threshold.md        19-row table + script-generated conclusion
    results/jd_threshold.json      same numbers, machine readable
    reports/figs/jd_neu_threshold.png   macro-F1 and neu F1 vs tau
    reports/figs/jd_neu_pr.png          PR curve of neu (score = p_neu) + AP

Pure ASCII source; the Chinese strings written to the report are unicode escapes.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.predict import SentimentPredictor  # noqa: E402

WEIGHTS = ROOT / "runs" / "jd_bilstm_3c" / "best.pt"
TEST_CSV = ROOT / "data" / "processed" / "jd_test.csv"
OUT_MD = ROOT / "results" / "jd_threshold.md"
OUT_JSON = ROOT / "results" / "jd_threshold.json"
FIG_TAU = ROOT / "reports" / "figs" / "jd_neu_threshold.png"
FIG_PR = ROOT / "reports" / "figs" / "jd_neu_pr.png"

TAUS = [round(0.05 * i, 2) for i in range(1, 20)]

# Chinese fragments kept as escapes so this source stays pure ASCII.
ZH_TITLE = "# JD \u4e09\u5206\u7c7b\u4e2d\u6027\u7c7b\u9608\u503c\u626b\u63cf"
ZH_SUB = ("\u6a21\u578b runs/jd_bilstm_3c/best.pt\uff08\u4e0d\u52a0\u6743\u7248\uff09"
          "\uff0c\u6570\u636e data/processed/jd_test.csv\uff0cn={n}\u3002")
ZH_RULE = ("\u89c4\u5219\uff1apred = neu if p_neu > tau else argmax(neg, pos)\uff0c"
           "neg/pos \u59cb\u7ec8\u8d70 argmax\u3002")
ZH_TABLE = "## \u626b\u63cf\u8868\uff0819 \u884c\uff09"
ZH_CONC = "## \u7ed3\u8bba"
ZH_CURVE = "## \u56fe"
ZH_PRAUC = ("neu \u7c7b PR \u66f2\u7ebf\u4e0b\u9762\u79ef AP = {ap:.4f}"
            "\uff08\u6b63\u4f8b n={pos}\uff0c\u8d1f\u4f8b n={neg}\uff09\u3002")
ZH_BEST_NOTE = ("\u6ce8\uff1a\u6700\u4f18 tau \u843d\u5728\u626b\u63cf\u4e0b\u754c 0.05\uff0c"
                "\u8bf4\u660e\u8fd8\u53ef\u4ee5\u66f4\u4f4e\u3002")
ZH_ROCAUC = ("neu \u7c7b ROC \u66f2\u7ebf\u4e0b\u9762\u79ef AUC = {auc:.4f}"
             "\uff08\u540c\u4e00\u6279\u5206\u6570 p_neu\uff09\u3002")
ZH_ARGMAX = ("\u53c2\u8003\uff1a\u4e09\u7c7b\u76f4\u63a5 argmax \u7684 acc = {acc:.4f}\uff0c"
             "macro-F1 = {f1:.4f}\uff0cneu F1 = {neu:.4f}\u3002")


def load_test():
    texts, labels = [], []
    with open(TEST_CSV, "r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            texts.append(row["text"])
            labels.append(int(row["label3"]))
    return texts, np.asarray(labels, dtype=np.int64)


def decide(probs: np.ndarray, tau: float) -> np.ndarray:
    """Gate neu by tau; otherwise argmax over the two polar classes."""
    polar = np.where(probs[:, 0] >= probs[:, 2], 0, 2)
    return np.where(probs[:, 1] > tau, 1, polar)


def main() -> int:
    texts, gold = load_test()
    predictor = SentimentPredictor(WEIGHTS, device="cpu")
    rows = predictor.predict(texts)
    probs = np.asarray([row["probs"] for row in rows], dtype=np.float64)
    assert probs.shape == (len(gold), 3), probs.shape
    score_neu = probs[:, 1]

    labels3 = [0, 1, 2]
    table = []
    for tau in TAUS:
        pred = decide(probs, tau)
        acc = accuracy_score(gold, pred)
        macro = f1_score(gold, pred, labels=labels3, average="macro", zero_division=0)
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold, pred, labels=labels3, zero_division=0)
        table.append({"tau": tau, "acc": float(acc), "macro_f1": float(macro),
                      "neu_p": float(precision[1]), "neu_r": float(recall[1]),
                      "neu_f1": float(f1[1])})

    base = next(row for row in table if abs(row["tau"] - 0.5) < 1e-9)
    best = max(table, key=lambda row: (row["macro_f1"], row["neu_f1"], -row["tau"]))

    if best["neu_f1"] <= base["neu_f1"]:
        raise SystemExit("[fail] best neu F1 %.4f is not above tau=0.5 value %.4f"
                         % (best["neu_f1"], base["neu_f1"]))

    # --- PR curve -----------------------------------------------------------
    precision_c, recall_c, _ = precision_recall_curve(gold == 1, score_neu)
    ap = average_precision_score(gold == 1, score_neu)
    roc_auc = roc_auc_score(gold == 1, score_neu)

    # --- argmax reference ---------------------------------------------------
    argmax_pred = probs.argmax(axis=1)
    argmax_acc = accuracy_score(gold, argmax_pred)
    argmax_f1 = f1_score(gold, argmax_pred, labels=labels3, average="macro",
                         zero_division=0)
    argmax_neu = precision_recall_fscore_support(
        gold, argmax_pred, labels=labels3, zero_division=0)[2][1]

    # --- figure 1: thresholds ----------------------------------------------
    taus = [row["tau"] for row in table]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    ax.plot(taus, [row["macro_f1"] for row in table], "-o", ms=3.5,
            color="#1f77b4", label="macro-F1 (3 classes)")
    ax.plot(taus, [row["neu_f1"] for row in table], "-s", ms=3.5,
            color="#d62728", label="neu F1")
    ax.axvline(best["tau"], color="#555555", ls="--", lw=1.0,
               label="best tau=%.2f" % best["tau"])
    ax.axvline(0.5, color="#999999", ls=":", lw=1.0, label="tau=0.5")
    ax.set_xlabel("tau (neutral threshold)")
    ax.set_ylabel("score")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("JD 3-class: neu gating threshold sweep (n=%d)" % len(gold), fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_TAU)
    plt.close(fig)

    # --- figure 2: PR -------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.6, 4.2), dpi=150)
    ax.plot(recall_c, precision_c, color="#2ca02c", lw=1.6,
            label="neu PR (AP=%.4f)" % ap)
    neu_share = float((gold == 1).mean())
    ax.axhline(neu_share, color="#999999", ls=":", lw=1.0,
               label="prevalence %.4f" % neu_share)
    ax.set_xlabel("recall (neu)")
    ax.set_ylabel("precision (neu)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("JD 3-class: precision-recall of neu (score = p_neu)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG_PR)
    plt.close(fig)

    # --- markdown -----------------------------------------------------------
    lines = [ZH_TITLE, "",
             ZH_SUB.format(n=len(gold)), "",
             ZH_RULE, "",
             ZH_TABLE, "",
             "| tau | acc | macro-F1 | neu P | neu R | neu F1 |",
             "|---:|---:|---:|---:|---:|---:|"]
    for row in table:
        mark = "**" if row is best else ""
        lines.append("| %s%.2f%s | %s%.4f%s | %s%.4f%s | %s%.4f%s | %s%.4f%s | %s%.4f%s |"
                     % (mark, row["tau"], mark, mark, row["acc"], mark,
                        mark, row["macro_f1"], mark, mark, row["neu_p"], mark,
                        mark, row["neu_r"], mark, mark, row["neu_f1"], mark))
    lines += ["", ZH_CONC, ""]
    delta = best["neu_f1"] - base["neu_f1"]
    direction = "\u63d0\u5347" if delta >= 0 else "\u4e0b\u964d"
    sentence = ("\u6700\u4f18 tau=%.2f \u65f6 neu F1=%.3f\uff0cmacro-F1=%.3f\uff0c"
                "\u76f8\u6bd4 tau=0.5 %s %.3f\uff08neu F1 %.3f -> %.3f\uff09\u3002"
                % (best["tau"], best["neu_f1"], best["macro_f1"], direction,
                   abs(delta), base["neu_f1"], best["neu_f1"]))
    lines.append(sentence)
    lines.append("")
    if abs(best["tau"] - TAUS[0]) < 1e-9:
        lines.append(ZH_BEST_NOTE)
        lines.append("")
    lines.append(ZH_ARGMAX.format(acc=argmax_acc, f1=argmax_f1, neu=argmax_neu))
    lines.append("")
    lines.append(ZH_PRAUC.format(ap=ap, pos=int((gold == 1).sum()),
                                 neg=int((gold != 1).sum())))
    lines.append("")
    lines.append(ZH_ROCAUC.format(auc=roc_auc))
    lines.append("")
    lines.append(ZH_CURVE + ":")
    lines.append("")
    lines.append("- reports/figs/jd_neu_threshold.png")
    lines.append("- reports/figs/jd_neu_pr.png")
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")

    payload = {"weights": str(WEIGHTS.relative_to(ROOT)), "n": int(len(gold)),
               "taus": table, "best": best, "base": base, "ap_neu": float(ap),
               "roc_auc_neu": float(roc_auc),
               "argmax": {"acc": float(argmax_acc), "macro_f1": float(argmax_f1),
                          "neu_f1": float(argmax_neu)}}
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")

    print("[sweep] n=%d  taus=%d  AP=%.4f  ROC_AUC=%.4f"
          % (len(gold), len(table), ap, roc_auc))
    for row in table:
        print("[sweep] tau=%.2f  acc=%.4f  macroF1=%.4f  neu P/R/F1=%.4f/%.4f/%.4f"
              % (row["tau"], row["acc"], row["macro_f1"], row["neu_p"],
                 row["neu_r"], row["neu_f1"]))
    print("[sweep] best tau=%.2f  neuF1=%.4f  macroF1=%.4f  (tau=0.5: %.4f / %.4f)"
          % (best["tau"], best["neu_f1"], best["macro_f1"], base["neu_f1"],
             base["macro_f1"]))
    print("[sweep] argmax ref: acc=%.4f macroF1=%.4f neuF1=%.4f"
          % (argmax_acc, argmax_f1, argmax_neu))
    print("[sweep] wrote %s" % OUT_MD)
    print("[sweep] wrote %s" % OUT_JSON)
    for path in (FIG_TAU, FIG_PR):
        print("[sweep] wrote %s  %d bytes" % (path, path.stat().st_size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
