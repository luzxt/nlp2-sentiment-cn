"""TF-IDF + LogisticRegression baseline (the control group of the report).

Trains on data/processed/split_train.csv only, picks C on split_dev.csv, then
evaluates split_test.csv exactly once with the selected C. Two feature views:
char 1-3 grams, and jieba word 1-2 grams.

Pure ASCII source: PowerShell 5.1 on this box reads files as GBK.

Usage:
    python scripts\baseline_tfidf.py
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
C_GRID = [1, 2, 4, 8]
MAX_CHARS = 256

VIEWS = {
    "char_13": {
        "desc": "char 1-3 grams",
        "tokenized": False,
        "args": dict(analyzer="char", ngram_range=(1, 3), min_df=3,
                     max_features=300000, sublinear_tf=True, norm="l2"),
    },
    "word_12": {
        "desc": "jieba word 1-2 grams",
        "tokenized": True,
        "args": dict(analyzer="word", token_pattern=r"(?u)\S+", ngram_range=(1, 2),
                     min_df=2, max_features=200000, sublinear_tf=True),
    },
}


def load_split(name: str) -> pd.DataFrame:
    frame = pd.read_csv(PROC / ("split_%s.csv" % name), dtype=str, encoding="utf-8")
    frame["label"] = frame["label"].astype(int)
    return frame


def tokenize(texts):
    return [" ".join(jieba.lcut(t)) for t in texts]


def evaluate(y_true, y_pred, labels=(0, 1)) -> dict:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(labels), zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=list(labels))), 4),
        "per_class": {
            str(lab): {
                "precision": round(float(prec[i]), 4),
                "recall": round(float(rec[i]), 4),
                "f1": round(float(f1[i]), 4),
                "support": int(sup[i]),
            }
            for i, lab in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(labels)).astype(int).tolist(),
    }


def fit_and_search(features, y_train, y_dev):
    """Pick C by dev macro-F1. Returns (best_C, best_model, dev_scores)."""
    scores = {}
    best_c, best_f1, best_model = None, -1.0, None
    for c in C_GRID:
        model = LogisticRegression(solver="liblinear", max_iter=2000, C=c)
        model.fit(features["train"], y_train)
        pred = model.predict(features["dev"])
        f1 = float(f1_score(y_dev, pred, average="macro"))
        scores[str(c)] = round(f1, 4)
        print("    C=%-3s dev macro-F1 %.4f" % (c, f1))
        if f1 > best_f1:
            best_c, best_f1, best_model = c, f1, model
    return best_c, best_model, scores


def data_health():
    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")
    lens = train["text"].str.len()
    p50, p90, p99 = (int(v) for v in np.percentile(lens, [50, 90, 99]))
    counts = train["label"].value_counts().sort_index()
    total = int(counts.sum())
    print("[health] split_train rows %d  labels %s  ratio %s"
          % (total, json.dumps({str(int(k)): int(v) for k, v in counts.items()}),
             json.dumps({str(int(k)): round(float(v) / total, 4) for k, v in counts.items()})))
    print("[health] split_train char len p50=%d p90=%d p99=%d max=%d"
          % (p50, p90, p99, int(lens.max())))
    over = int((lens > MAX_CHARS).sum())
    print("[health] split_train chars>%d: %d rows (%.2f%%)  <- basis for max_len"
          % (MAX_CHARS, over, 100.0 * over / total))
    for part, frame in (("dev", dev), ("test", test)):
        c = frame["label"].value_counts().sort_index()
        print("[health] split_%s rows %d labels %s"
              % (part, len(frame), json.dumps({str(int(k)): int(v) for k, v in c.items()})))
    for name in ("cross_heldout_chsenticorp", "cross_heldout_waimai"):
        path = PROC / ("%s.csv" % name)
        if not path.exists():
            print("[health] %s missing" % name)
            continue
        frame = pd.read_csv(path, dtype=str, encoding="utf-8")
        c = frame["label"].value_counts().sort_index()
        print("[health] %s rows %d labels %s"
              % (name, len(frame), json.dumps({str(int(k)): int(v) for k, v in c.items()})))


PREDS_CHAR13 = RES / "preds_baseline_char13.csv"
PREDS_TOL = 0.00005


def save_test_preds() -> int:
    """Refit char_13 with the already-selected C and dump per-row test preds.

    Writes results/preds_baseline_char13.csv with row_idx,y_true,prob_pos,y_pred
    where row_idx is the 0-based row number in split_test.csv (file order).
    Then re-reads the file and asserts the recomputed macro-F1 still equals the
    reported 0.9360, so the dump and the metric provably come from one fit.
    """
    t_all = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)
    jieba.setLogLevel(logging.ERROR)

    best_c = 4
    json_path = RES / "baseline_tfidf.json"
    if json_path.exists():
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        best_c = int(previous["char_13"]["best_C"])
        reported = float(previous["char_13"]["test"]["macro_f1"])
    else:
        reported = 0.9360
    spec = VIEWS["char_13"]
    print("=" * 78)
    print("dumping char_13 test predictions")
    print("[vectorizer] %s" % json.dumps(spec["args"], sort_keys=True))
    print("[fit] C=%s  solver=liblinear  max_iter=2000" % best_c)
    print("=" * 78)

    train = load_split("train")
    test = load_split("test")
    y_train, y_test = train["label"].to_numpy(), test["label"].to_numpy()

    vectorizer = TfidfVectorizer(**spec["args"])
    x_train = vectorizer.fit_transform(train["text"].tolist())
    x_test = vectorizer.transform(test["text"].tolist())
    model = LogisticRegression(solver="liblinear", max_iter=2000, C=best_c)
    t_fit = time.perf_counter()
    model.fit(x_train, y_train)
    fit_sec = time.perf_counter() - t_fit
    prob = model.predict_proba(x_test)[:, 1]
    pred = model.predict(x_test)
    print("[fit] train %d rows / %d features in %.1fs" % (len(y_train), x_train.shape[1], fit_sec))
    print("[test] %d rows predicted" % len(y_test))

    with open(PREDS_CHAR13, "w", encoding="utf-8", newline="") as handle:
        handle.write("row_idx,y_true,prob_pos,y_pred\n")
        for index in range(len(y_test)):
            handle.write("%d,%d,%.6f,%d\n"
                         % (index, int(y_test[index]), float(prob[index]), int(pred[index])))

    frame = pd.read_csv(PREDS_CHAR13, encoding="utf-8")
    if list(frame.columns) != ["row_idx", "y_true", "prob_pos", "y_pred"]:
        raise SystemExit("[fatal] unexpected columns %s" % list(frame.columns))
    if len(frame) != len(y_test):
        raise SystemExit("[fatal] row count %d != %d" % (len(frame), len(y_test)))
    if not (frame["row_idx"].to_numpy() == np.arange(len(y_test))).all():
        raise SystemExit("[fatal] row_idx is not 0..n-1 in file order")
    if not (frame["y_true"].to_numpy() == y_test).all():
        raise SystemExit("[fatal] y_true drifted from split_test.csv")
    recalc = float(f1_score(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy(),
                            average="macro", labels=[0, 1]))
    acc = float(accuracy_score(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()))
    print("[check] rows %d  recomputed acc %.6f  macro-F1 %.6f  reported %.6f  diff %.8f"
          % (len(frame), acc, recalc, reported, abs(recalc - reported)))
    if abs(recalc - 0.9360) > PREDS_TOL:
        raise SystemExit("[fatal] recomputed macro-F1 %.6f != 0.9360" % recalc)
    if abs(recalc - reported) > PREDS_TOL:
        raise SystemExit("[fatal] recomputed macro-F1 %.6f != json %.6f" % (recalc, reported))
    print("[ok] %s (%.1fs)" % (PREDS_CHAR13.name, time.perf_counter() - t_all))
    return 0


def main() -> int:
    t_all = time.perf_counter()
    RES.mkdir(parents=True, exist_ok=True)
    jieba.setLogLevel(logging.ERROR)

    train = load_split("train")
    dev = load_split("dev")
    test = load_split("test")
    y_train, y_dev, y_test = train["label"].to_numpy(), dev["label"].to_numpy(), test["label"].to_numpy()
    print("=" * 78)
    print("TF-IDF + LR baseline   train %d / dev %d / test %d" % (len(train), len(dev), len(test)))
    print("=" * 78)

    t2 = time.perf_counter()
    word_train, word_dev, word_test = tokenize(train["text"]), tokenize(dev["text"]), tokenize(test["text"])
    print("[tokenize] jieba on %d docs in %.1fs" % (len(train) + len(dev) + len(test), time.perf_counter() - t2))

    corpus = {
        "char_13": (train["text"].tolist(), dev["text"].tolist(), test["text"].tolist()),
        "word_12": (word_train, word_dev, word_test),
    }

    report = {}
    runtime = {}
    for view, spec in VIEWS.items():
        t_view = time.perf_counter()
        print("-" * 78)
        print("[view] %s  (%s)" % (view, spec["desc"]))
        texts_train, texts_dev, texts_test = corpus[view]
        vectorizer = TfidfVectorizer(**spec["args"])
        t0 = time.perf_counter()
        x_train = vectorizer.fit_transform(texts_train)
        x_dev = vectorizer.transform(texts_dev)
        vec_sec = time.perf_counter() - t0
        print("    vocab %d, nnz/train %d, vectorize %.1fs"
              % (len(vectorizer.vocabulary_), x_train.nnz, vec_sec))

        t1 = time.perf_counter()
        best_c, model, dev_scores = fit_and_search({"train": x_train, "dev": x_dev}, y_train, y_dev)
        fit_sec = time.perf_counter() - t1
        print("    best C=%s (dev macro-F1 %.4f)" % (best_c, dev_scores[str(best_c)]))

        # test is transformed and predicted exactly once, with the C chosen above.
        x_test = vectorizer.transform(texts_test)
        test_pred = model.predict(x_test)
        dev_pred = model.predict(x_dev)
        report[view] = {
            "best_C": best_c,
            "dev": evaluate(y_dev, dev_pred),
            "test": evaluate(y_test, test_pred),
            "dev_macro_f1_by_C": dev_scores,
            "n_features": int(len(vectorizer.vocabulary_)),
        }
        runtime[view] = {"vectorize_sec": round(vec_sec, 1), "search_fit_sec": round(fit_sec, 1),
                         "total_sec": round(time.perf_counter() - t_view, 1)}
        print("    dev  acc %.4f  macro-F1 %.4f" % (report[view]["dev"]["accuracy"], report[view]["dev"]["macro_f1"]))
        print("    test acc %.4f  macro-F1 %.4f" % (report[view]["test"]["accuracy"], report[view]["test"]["macro_f1"]))
        print("    test confusion %s" % report[view]["test"]["confusion_matrix"])

    runtime["total"] = round(time.perf_counter() - t_all, 1)
    out_json = RES / "baseline_tfidf.json"
    out_json.write_text(json.dumps({**report, "runtime_sec": runtime}, indent=2, ensure_ascii=True),
                        encoding="utf-8")
    print("[done] \u4efb\u52a1 2 \u8017\u65f6 %.1f \u79d2" % (time.perf_counter() - t_all))

    t3 = time.perf_counter()
    rows = ["| view | best_C | dev_acc | dev_macroF1 | test_acc | test_macroF1 | train_sec |",
            "|---|---|---|---|---|---|---|"]
    for view in VIEWS:
        r = report[view]
        rows.append("| %s | %s | %.4f | %.4f | %.4f | %.4f | %.1f |"
                    % (view, r["best_C"], r["dev"]["accuracy"], r["dev"]["macro_f1"],
                       r["test"]["accuracy"], r["test"]["macro_f1"], runtime[view]["total_sec"]))
    md = ["# TF-IDF + LogisticRegression baseline", "",
          "Trained on split_train.csv, C chosen on split_dev.csv, test evaluated once.", "",
          "\n".join(rows), "",
          "Runtime: %s" % json.dumps(runtime), ""]
    (RES / "baseline_tfidf.md").write_text("\n".join(md), encoding="utf-8")
    print("-" * 78)
    data_health()
    print("[done] \u4efb\u52a1 3 \u8017\u65f6 %.1f \u79d2" % (time.perf_counter() - t3))
    print("[ok] wrote %s and %s" % ((RES / "baseline_tfidf.json").name, (RES / "baseline_tfidf.md").name))
    return 0


def cli() -> int:
    parser = argparse.ArgumentParser(description="TF-IDF + LR baseline")
    parser.add_argument("--save-preds", action="store_true",
                        help="only refit char_13 with the selected C and dump test predictions")
    args = parser.parse_args()
    if args.save_preds:
        return save_test_preds()
    return main()


if __name__ == "__main__":
    sys.exit(cli())
