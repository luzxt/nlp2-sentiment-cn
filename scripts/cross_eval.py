"""Cross-domain evaluation and length-bucket analysis (round 7, tasks 1-2).

No training of the mainline model: weights/sentiment_bilstm.pt is loaded and
used as-is. The TF-IDF control is refit here (char 1-3gram, C=4) on
split_train.csv, exactly like the frozen baseline, because sklearn models
cannot be reloaded without their vectorizer.

Outputs:
    results/cross_domain.json
    results/cross_domain.md

Pure ASCII source.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

import jieba
jieba.setLogLevel(logging.ERROR)

import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import make_loader, read_split
from src.models import build_model
from src.train import evaluate
from src.vocab import CharVocab

PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
WEIGHTS = ROOT / "weights" / "sentiment_bilstm.pt"
FINAL_YAML = ROOT / "configs" / "final.yaml"
JD_RUN = ROOT / "runs" / "jd_bilstm_3c"

DOMAINS = [("waimai", PROC / "cross_heldout_waimai.csv"),
           ("chsenticorp", PROC / "cross_heldout_chsenticorp.csv")]
BUCKETS = [("<20", 0, 20), ("20-49", 20, 50), ("50-99", 50, 100), (">=100", 100, 10 ** 9)]
DOMAIN_NOTES = {
    "waimai": "0.18% of its rows overlapped split_train, so it is a genuinely unseen domain",
    "chsenticorp": "70.87% of the original 7765 rows overlapped split_train and were removed, but the "
                   "remaining rows are the same hotel-review genre, i.e. same domain as a training class",
}
MIN_BUCKET_N = 100
TFIDF_ARGS = dict(analyzer="char", ngram_range=(1, 3), min_df=3,
                  max_features=300000, sublinear_tf=True, norm="l2")
TFIDF_C = 4


def bucket_of(length: int) -> str:
    for name, low, high in BUCKETS:
        if low <= length < high:
            return name
    return BUCKETS[-1][0]


def metrics(y_true, y_pred, labels=(0, 1)) -> dict:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return {
        "n": int(len(y_true)),
        "acc": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=list(labels))), 4),
        "per_class": {
            str(label): {"precision": round(float(prec[i]), 4),
                         "recall": round(float(rec[i]), 4),
                         "f1": round(float(f1[i]), 4),
                         "support": int(sup[i])}
            for i, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).astype(int).tolist(),
    }


def bucket_table(texts, y_true, y_pred) -> list:
    lengths = np.array([len(t) for t in texts])
    names = np.array([bucket_of(int(length)) for length in lengths])
    rows = []
    for name, _, _ in BUCKETS:
        mask = names == name
        n = int(mask.sum())
        entry = {"bucket": name, "n": n, "share": round(float(n) / len(texts), 4)}
        if n >= MIN_BUCKET_N:
            entry["macro_f1"] = round(float(f1_score(y_true[mask], y_pred[mask],
                                                     average="macro", labels=[0, 1])), 4)
            entry["acc"] = round(float(accuracy_score(y_true[mask], y_pred[mask])), 4)
        else:
            entry["macro_f1"] = None
            entry["acc"] = None
            entry["note"] = "n < %d, F1 not reported" % MIN_BUCKET_N
        rows.append(entry)
    if sum(row["n"] for row in rows) != len(texts):
        raise SystemExit("[fatal] bucket counts %d != %d" % (sum(r["n"] for r in rows), len(texts)))
    return rows


def load_mainline():
    config = yaml.safe_load(FINAL_YAML.read_text(encoding="utf-8"))
    vocab_path = ROOT / config["vocab"]["path"]
    pretrained = ROOT / config["embedding"]["pretrained"]
    max_len = int(config["train"]["max_len"])
    batch_size = int(config["train"]["batch_size"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = CharVocab.load(vocab_path)
    model = build_model(config["model"]["name"], len(vocab), num_classes=2,
                        vocab=vocab, pretrained_path=pretrained).to(device)
    checkpoint = torch.load(WEIGHTS, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    print("[bilstm] loaded %s  vocab %d  max_len %d  device %s"
          % (WEIGHTS.name, len(vocab), max_len, device))
    return model, vocab, max_len, batch_size, device


def predict_bilstm(model, vocab, max_len, batch_size, device, csv_path, label_col="label"):
    loader = make_loader(csv_path, vocab, max_len, batch_size, shuffle=False,
                         num_workers=0, label_col=label_col)
    result = evaluate(model, loader, device, num_classes=2)
    return result["targets"], result["preds"]


def fit_tfidf(train_csv, label_col="label"):
    texts, labels = read_split(train_csv, label_col=label_col)
    vectorizer = TfidfVectorizer(**TFIDF_ARGS)
    t0 = time.perf_counter()
    x_train = vectorizer.fit_transform(texts)
    model = LogisticRegression(solver="liblinear", max_iter=2000, C=TFIDF_C)
    model.fit(x_train, np.asarray(labels))
    print("[tfidf] fit on %d rows / %d features in %.1fs (C=%d)"
          % (len(texts), x_train.shape[1], time.perf_counter() - t0, TFIDF_C))
    return vectorizer, model


def predict_tfidf(vectorizer, model, csv_path, label_col="label"):
    texts, labels = read_split(csv_path, label_col=label_col)
    x = vectorizer.transform(texts)
    return np.asarray(labels), model.predict(x)


def main() -> int:
    t_all = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)
    if not WEIGHTS.exists():
        raise SystemExit("[fatal] missing %s" % WEIGHTS)

    model, vocab, max_len, batch_size, device = load_mainline()
    vectorizer, tfidf = fit_tfidf(PROC / "split_train.csv")

    payload = {"generated_by": "scripts/cross_eval.py",
               "checkpoint": str(WEIGHTS.relative_to(ROOT)).replace("\\", "/"),
               "tfidf": {"view": "char_13", "C": TFIDF_C, "args": TFIDF_ARGS},
               "bucket_rules": [name for name, _, _ in BUCKETS],
               "min_bucket_n": MIN_BUCKET_N,
               "in_domain": {}, "cross": []}

    # in-domain reference: same code path, so the deltas below are self-consistent
    texts_in, y_in = read_split(PROC / "split_test.csv")
    yb, pb = predict_bilstm(model, vocab, max_len, batch_size, device, PROC / "split_test.csv")
    yt, pt = predict_tfidf(vectorizer, tfidf, PROC / "split_test.csv")
    if not (yb == y_in).all() or not (yt == y_in).all():
        raise SystemExit("[fatal] in-domain labels drifted from split_test.csv")
    payload["in_domain"]["bilstm"] = dict(metrics(yb, pb), buckets=bucket_table(texts_in, yb, pb))
    payload["in_domain"]["tfidf"] = dict(metrics(yt, pt), buckets=bucket_table(texts_in, yt, pt))
    print("[in-domain] bilstm macroF1 %.4f | tfidf macroF1 %.4f"
          % (payload["in_domain"]["bilstm"]["macro_f1"], payload["in_domain"]["tfidf"]["macro_f1"]))

    for domain, path in DOMAINS:
        if not path.exists():
            raise SystemExit("[fatal] missing %s" % path)
        texts, y_true = read_split(path)
        yb2, pb2 = predict_bilstm(model, vocab, max_len, batch_size, device, path)
        yt2, pt2 = predict_tfidf(vectorizer, tfidf, path)
        if not (yb2 == y_true).all() or not (yt2 == y_true).all():
            raise SystemExit("[fatal] %s labels drifted" % domain)
        for name, y_pred in (("bilstm", pb2), ("tfidf", pt2)):
            entry = dict(metrics(yb2, y_pred), model=name, domain=domain,
                         buckets=bucket_table(texts, yb2, y_pred))
            base = payload["in_domain"][name]["macro_f1"]
            entry["delta_vs_in_domain"] = round(entry["macro_f1"] - base, 4)
            payload["cross"].append(entry)
            print("[cross] %-11s %-6s n %5d acc %.4f macroF1 %.4f delta %+.4f"
                  % (domain, name, entry["n"], entry["acc"], entry["macro_f1"],
                     entry["delta_vs_in_domain"]))

    # JD 3-class summary comes from the finished run, not from this script
    jd = {}
    jd_metrics = JD_RUN / "test_metrics.json"
    if jd_metrics.exists():
        report = json.loads(jd_metrics.read_text(encoding="utf-8"))
        # All-pos reference computed from the class supports, not hard-coded.
        acc_pos = report["per_class"]["2"]["support"] / float(report["n"])
        macro_pos = (2.0 * acc_pos / (acc_pos + 1.0)) / len(report["label_names"])
        jd = {"run": "jd_bilstm_3c", "n": report["n"], "acc": report["acc"],
              "macro_f1": report["macro_f1"], "per_class": report["per_class"],
              "confusion_matrix": report["confusion_matrix"],
              "label_names": report["label_names"], "best_epoch": report["best_epoch"],
              "dev_macro_f1": report["dev_macro_f1"],
              "all_pos_baseline_acc": round(acc_pos, 4),
              "all_pos_baseline_macro_f1": round(macro_pos, 4)}
        payload["jd3class"] = jd
        neu = jd["per_class"]["1"]["recall"]
        print("[cross] jd_3class: acc %.4f macroF1 %.4f neu_recall %.4f"
              % (jd["acc"], jd["macro_f1"], neu))
    else:
        print("[warn] %s missing, JD section skipped" % jd_metrics)

    payload["runtime_sec"] = round(time.perf_counter() - t_all, 1)
    (RES / "cross_domain.json").write_text(json.dumps(payload, indent=2, ensure_ascii=True),
                                           encoding="utf-8")
    (RES / "cross_domain.md").write_text(render_markdown(payload), encoding="utf-8")
    print("[ok] wrote cross_domain.json and cross_domain.md (%.1fs)" % payload["runtime_sec"])
    return 0


def render_markdown(payload: dict) -> str:
    lines = ["# Cross-domain evaluation and failure shape", "",
             "Mainline checkpoint `weights/sentiment_bilstm.pt` (word BiLSTM + w2v, seed 42).",
             "Control: TF-IDF char 1-3gram + LR, C=4, refit on split_train.csv.",
             "Both cross sets are evaluated as-is (no filtering, no resampling); both are class-skewed, so macro-F1 is the headline metric.", ""]

    lines += ["## Table A: in-domain vs cross-domain", "",
              "| model | domain | n | acc | macro-F1 | F1 neg | F1 pos | delta vs same-domain |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ("bilstm", "tfidf"):
        entry = payload["in_domain"][name]
        lines.append("| %s | 10cats test (in-domain) | %d | %.4f | %.4f | %.4f | %.4f | - |"
                     % (name, entry["n"], entry["acc"], entry["macro_f1"],
                        entry["per_class"]["0"]["f1"], entry["per_class"]["1"]["f1"]))
    for entry in payload["cross"]:
        lines.append("| %s | %s (cross) | %d | %.4f | %.4f | %.4f | %.4f | %+.4f |"
                     % (entry["model"], entry["domain"], entry["n"], entry["acc"],
                        entry["macro_f1"], entry["per_class"]["0"]["f1"],
                        entry["per_class"]["1"]["f1"], entry["delta_vs_in_domain"]))
    lines.append("")

    lines += ["### Per-class detail and confusion matrices", ""]
    for name in ("bilstm", "tfidf"):
        for label, entry in (("in-domain", payload["in_domain"][name]),
                             *[(e["domain"], e) for e in payload["cross"] if e["model"] == name]):
            cells = " / ".join("%s P %.4f R %.4f F1 %.4f (n=%d)"
                               % (key, entry["per_class"][key]["precision"],
                                  entry["per_class"][key]["recall"],
                                  entry["per_class"][key]["f1"],
                                  entry["per_class"][key]["support"])
                               for key in ("0", "1"))
            lines.append("- **%s / %s** - %s; confusion (rows=true neg,pos) %s"
                         % (name, label, cells, entry["confusion_matrix"]))
    lines.append("")

    lines += ["## Table B: macro-F1 by character length", "",
              "| model | domain | <20 (n) | 20-49 (n) | 50-99 (n) | >=100 (n) |",
              "|---|---|---|---|---|---|"]

    def bucket_cells(entry):
        cells = []
        for row in entry["buckets"]:
            if row["macro_f1"] is None:
                cells.append("n=%d" % row["n"])
            else:
                cells.append("%.4f (n=%d)" % (row["macro_f1"], row["n"]))
        return " | ".join(cells)

    for name in ("bilstm", "tfidf"):
        lines.append("| %s | 10cats test | %s |" % (name, bucket_cells(payload["in_domain"][name])))
    for entry in payload["cross"]:
        lines.append("| %s | %s | %s |" % (entry["model"], entry["domain"], bucket_cells(entry)))
    lines.append("")

    jd = payload.get("jd3class")
    if jd:
        lines += ["## Table C: JD 3-class (bilstm, random embedding)", "",
                  "| class | precision | recall | F1 | support |",
                  "|---|---|---|---|---|"]
        for index, label in enumerate(jd["label_names"]):
            cell = jd["per_class"][str(index)]
            lines.append("| %s | %.4f | %.4f | %.4f | %d |"
                         % (label, cell["precision"], cell["recall"], cell["f1"], cell["support"]))
        lines += ["",
                  "acc **%.4f**, macro-F1 **%.4f**, best_epoch %d (dev macro-F1 %.4f)."
                  % (jd["acc"], jd["macro_f1"], jd["best_epoch"], jd["dev_macro_f1"]),
                  "",
                  "Confusion matrix (rows = true neg/neu/pos, columns = predicted):", "",
                  "```",
                  *["  ".join("%6d" % value for value in row) for row in jd["confusion_matrix"]],
                  "```", "",
                  "All-pos reference: acc %.4f, macro-F1 %.4f."
                  % (jd["all_pos_baseline_acc"], jd["all_pos_baseline_macro_f1"]), ""]

    lines += ["## Conclusions", "",
              conclusion_q1(payload), "",
              conclusion_q2(payload), ""]
    return "\n".join(lines)


def delta_by_bucket(entry_bilstm: dict, entry_tfidf: dict) -> dict:
    left = {row["bucket"]: row["macro_f1"] for row in entry_bilstm["buckets"]}
    right = {row["bucket"]: row["macro_f1"] for row in entry_tfidf["buckets"]}
    return {key: left[key] - right[key] for key in left
            if left[key] is not None and right[key] is not None}


def conclusion_q1(payload: dict) -> str:
    rows = {(entry["model"], entry["domain"]): entry for entry in payload["cross"]}
    w_b, w_t = rows[("bilstm", "waimai")], rows[("tfidf", "waimai")]
    c_b, c_t = rows[("bilstm", "chsenticorp")], rows[("tfidf", "chsenticorp")]
    w_bucket = delta_by_bucket(w_b, w_t)
    c_bucket = delta_by_bucket(c_b, c_t)
    w_delta = w_b["macro_f1"] - w_t["macro_f1"]
    c_delta = c_b["macro_f1"] - c_t["macro_f1"]
    in_delta = payload["in_domain"]["bilstm"]["macro_f1"] - payload["in_domain"]["tfidf"]["macro_f1"]
    sentence_1 = ("**Q1 (does the DL model overtake TF-IDF once the domain changes?).** "
                  "On the only truly unseen domain the answer is no: on waimai BiLSTM reaches %.4f "
                  "macro-F1 against %.4f for TF-IDF (delta %+.4f), the same magnitude as the %+.4f "
                  "in-domain gap." % (w_b["macro_f1"], w_t["macro_f1"], w_delta, in_delta))
    sentence_2 = ("The single place where BiLSTM leads is chsenticorp (%.4f vs %.4f, delta %+.4f), and even "
                  "there the lead comes from the long-text bucket alone (%+.4f at >=100 chars against %+.4f "
                  "at 20-49 and %+.4f at 50-99) - a set that shares its genre with the training hotel class "
                  "(%s), so it is not an unseen domain." 
                  % (c_b["macro_f1"], c_t["macro_f1"], c_delta,
                     c_bucket.get(">=100", 0.0), c_bucket.get("20-49", 0.0), c_bucket.get("50-99", 0.0),
                     DOMAIN_NOTES["chsenticorp"]))
    sentence_3 = ("Domain shift dominates the comparison: both systems lose %.1fpp on waimai and %.1f/%.1fpp "
                  "on chsenticorp, an order of magnitude more than the %.2fpp that separates them on "
                  "waimai (the >=100 bucket is the only one where BiLSTM is clearly ahead there, %+.4f)."
                  % (-100.0 * w_b["delta_vs_in_domain"], -100.0 * c_b["delta_vs_in_domain"],
                     -100.0 * c_t["delta_vs_in_domain"], 100.0 * abs(w_delta) + 0.0,
                     w_bucket.get(">=100", 0.0)))
    return " ".join([sentence_1, sentence_2, sentence_3])


def conclusion_q2(payload: dict) -> str:
    jd = payload.get("jd3class")
    if not jd:
        return "**Q2 (can the model separate the neutral class?).** JD run missing."
    neu = jd["per_class"]["1"]
    neg = jd["per_class"]["0"]
    pos = jd["per_class"]["2"]
    flipped = jd["confusion_matrix"][1][2] + jd["confusion_matrix"][1][0]
    return ("**Q2 (can the model separate the neutral class?).** Barely: neutral recall is only %.4f "
            "(%d of %d neutral rows wander off, %d of them straight to pos), against neg %.4f and pos %.4f, "
            "so the single headline accuracy %.4f mostly reflects the 80.8%% all-pos majority "
            "(macro-F1 %.4f is the honest number). Neutral is therefore not learned - it is absorbed by "
            "the dominant class rather than separated from it."
            % (neu["recall"], flipped, neu["support"], jd["confusion_matrix"][1][2],
               neg["recall"], pos["recall"], jd["acc"], jd["macro_f1"]))


if __name__ == "__main__":
    raise SystemExit(main())
