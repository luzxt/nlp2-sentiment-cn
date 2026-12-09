"""Paired significance tests: TF-IDF baseline vs the neural runs.

Reports, per comparison:
  (a) McNemar exact test (two-sided binomial on discordant pairs),
  (b) paired bootstrap over test rows for delta macro-F1,
  (c) accuracy / macro-F1 of both systems and the delta point estimate.

Inputs (all 6254-row dumps of the same split_test.csv, in file order):
  results/preds_baseline_char13.csv
  runs/<run>/test_preds.csv

Outputs:
  results/stats_test.json
  results/stats_test.md

Pure ASCII source.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BASELINE_PREDS = RES / "preds_baseline_char13.csv"
COMPARISONS = [
    ("baseline vs bilstm_s42", "word_bilstm_w2v_s42"),
    ("baseline vs cnn_w2v_s42", "word_cnn_w2v_s42"),
]
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 42
ALPHA = 0.05
HEADER = ["row_idx", "y_true", "prob_pos", "y_pred"]


def load_preds(path):
    with open(path, "r", encoding="utf-8", newline="") as handle:
        header = handle.readline().strip().split(",")
        rows = [line.rstrip().split(",") for line in handle if line.strip()]
    if header != HEADER:
        raise SystemExit("[fatal] %s unexpected header %s" % (path, header))
    index = np.array([int(r[0]) for r in rows], dtype=np.int64)
    true = np.array([int(r[1]) for r in rows], dtype=np.int64)
    pred = np.array([int(r[3]) for r in rows], dtype=np.int64)
    if not (index == np.arange(len(index))).all():
        raise SystemExit("[fatal] %s row_idx is not 0..n-1" % path)
    return true, pred


def f1_from_counts(tn, fp, fn, tp):
    """Macro-F1 over the two classes, from a 2x2 cell count."""
    denom_pos = 2.0 * tp + fp + fn
    denom_neg = 2.0 * tn + fn + fp
    f1_pos = 2.0 * tp / denom_pos if denom_pos > 0.0 else 0.0
    f1_neg = 2.0 * tn / denom_neg if denom_neg > 0.0 else 0.0
    return 0.5 * (f1_pos + f1_neg)


def macro_f1(y_true, y_pred):
    tn, fp, fn, tp = np.bincount(y_true * 2 + y_pred, minlength=4)
    return f1_from_counts(float(tn), float(fp), float(fn), float(tp))


def accuracy(y_true, y_pred):
    return float((y_true == y_pred).mean())


def mcnemar_exact(y_true, pred_a, pred_b):
    """Two-sided exact binomial test on the discordant pairs (p = 0.5)."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1))
        p_value = min(1.0, 2.0 * tail / float(2 ** n))
    return {"b": b, "c": c, "discordant": n, "p_value": p_value}


def paired_bootstrap(y_true, pred_base, pred_model, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    """Resample test rows with replacement; the same indices go to both systems."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    codes_base = y_true * 2 + pred_base
    codes_model = y_true * 2 + pred_model
    deltas = np.empty(n_boot, dtype=np.float64)
    base_scores = np.empty(n_boot, dtype=np.float64)
    model_scores = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        tb, fpb, fnb, tpb = np.bincount(codes_base[idx], minlength=4).astype(np.float64)
        tm, fpm, fnm, tpm = np.bincount(codes_model[idx], minlength=4).astype(np.float64)
        f1_base = f1_from_counts(tb, fpb, fnb, tpb)
        f1_model = f1_from_counts(tm, fpm, fnm, tpm)
        base_scores[i] = f1_base
        model_scores[i] = f1_model
        deltas[i] = f1_model - f1_base
    low, high = np.percentile(deltas, [100.0 * ALPHA / 2.0, 100.0 * (1.0 - ALPHA / 2.0)])
    return {
        "delta_mean": float(deltas.mean()),
        "delta_ci_low": float(low),
        "delta_ci_high": float(high),
        "delta_std": float(deltas.std(ddof=1)),
        "baseline_f1_mean": float(base_scores.mean()),
        "model_f1_mean": float(model_scores.mean()),
        "p_delta_ge_0": float((deltas >= 0.0).mean()),
    }


def main():
    y_base, pred_base = load_preds(BASELINE_PREDS)
    print("[load] %s rows %d" % (BASELINE_PREDS.name, len(y_base)))

    results = []
    for label, run in COMPARISONS:
        pred_path = ROOT / "runs" / run / "test_preds.csv"
        if not pred_path.exists():
            raise SystemExit("[fatal] missing %s" % pred_path)
        y_model, pred_model = load_preds(pred_path)
        if len(y_model) != len(y_base):
            raise SystemExit("[fatal] %s has %d rows, baseline %d" % (run, len(y_model), len(y_base)))
        if not (y_model == y_base).all():
            raise SystemExit("[fatal] %s y_true differs from the baseline dump" % run)

        base_f1 = macro_f1(y_base, pred_base)
        model_f1 = macro_f1(y_model, pred_model)
        mcnemar = mcnemar_exact(y_base, pred_base, pred_model)
        boot = paired_bootstrap(y_base, pred_base, pred_model)
        entry = {
            "comparison": label,
            "run": run,
            "n_test": int(len(y_base)),
            "baseline": {"acc": accuracy(y_base, pred_base), "macro_f1": base_f1},
            "model": {"acc": accuracy(y_model, pred_model), "macro_f1": model_f1},
            "delta_macro_f1": model_f1 - base_f1,
            "mcnemar": mcnemar,
            "bootstrap": dict({"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED}, **boot),
        }
        results.append(entry)
        print("[stats] baseline %.4f vs %s %.4f | b=%d c=%d discordant=%d mcnemar_p=%.6g | delta=%+.4f CI[%+.4f,%+.4f]"
              % (base_f1, run, model_f1, mcnemar["b"], mcnemar["c"], mcnemar["discordant"],
                 mcnemar["p_value"], entry["delta_macro_f1"], boot["delta_ci_low"], boot["delta_ci_high"]))

    payload = {
        "n_test": int(len(y_base)),
        "bootstrap": {"n": BOOTSTRAP_N, "seed": BOOTSTRAP_SEED, "ci": "percentile 95%"},
        "mcnemar": "two-sided exact binomial on discordant pairs, p=0.5",
        "baseline_preds": BASELINE_PREDS.name,
        "comparisons": results,
    }
    (RES / "stats_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    rows = [
        "| comparison | acc base | acc model | F1 base | F1 model | delta F1 | b | c | discordant | McNemar p | boot delta mean | 95% CI |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for entry in results:
        boot = entry["bootstrap"]
        rows.append("| %s | %.4f | %.4f | %.4f | %.4f | %+.4f | %d | %d | %d | %.6g | %+.4f | [%+.4f, %+.4f] |"
                    % (entry["comparison"], entry["baseline"]["acc"], entry["model"]["acc"],
                       entry["baseline"]["macro_f1"], entry["model"]["macro_f1"],
                       entry["delta_macro_f1"], entry["mcnemar"]["b"], entry["mcnemar"]["c"],
                       entry["mcnemar"]["discordant"], entry["mcnemar"]["p_value"],
                       boot["delta_mean"], boot["delta_ci_low"], boot["delta_ci_high"]))
    lines = [
        "# Paired significance tests: TF-IDF baseline vs neural models",
        "",
        "All predictions come from the same 6254-row split_test.csv, in file order.",
        "McNemar: two-sided exact binomial test on the discordant pairs (p = 0.5); no chi-square approximation.",
        "Bootstrap: %d paired resamples of the test rows, numpy default_rng(seed=%d), percentile 95%% CI."
        % (BOOTSTRAP_N, BOOTSTRAP_SEED),
        "",
        "\n".join(rows),
        "",
        "b = baseline right and model wrong; c = baseline wrong and model right.",
        "",
    ]
    (RES / "stats_test.md").write_text("\n".join(lines), encoding="utf-8")
    print("[ok] wrote stats_test.json and stats_test.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
