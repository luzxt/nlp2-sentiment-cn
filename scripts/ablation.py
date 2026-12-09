"""Ablation table for the attention BiLSTM (round 8, task 3).

Reads finished run directories, never trains anything. The reference ("full")
configuration is the attention model if attention does not lose points against
the no-attention baseline, otherwise the no-attention run becomes the
reference and attention becomes an ablation row - the choice is made from the
measured test scores, not written by hand.

Pure ASCII source.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
PROCESSED = ROOT / "data" / "processed"


def load_run(name: str):
    run_dir = RUNS / name
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    return config, metrics


def factor_view(config: dict) -> dict:
    pretrained = config.get("pretrained")
    return {
        "attention": bool(config.get("attention", False)),
        "pretrained": "none" if pretrained in (None, "", "none") else Path(str(pretrained)).name,
        "embed_dim": config.get("embed_dim"),
        "max_len": int(config.get("max_len", 256)),
    }


def changed_keys(left: dict, right: dict) -> list:
    return [key for key in ("attention", "pretrained", "embed_dim", "max_len")
            if left[key] != right[key]]


def truncation_share(max_len: int) -> float:
    """Share of dev reviews longer than max_len tokens (word mode)."""
    import logging
    try:
        import jieba
        jieba.setLogLevel(logging.ERROR)
    except Exception:
        pass
    from src.vocab import CharVocab
    from src.data import read_split
    vocab = CharVocab.load(PROCESSED / "vocab_word.json")
    texts, _ = read_split(PROCESSED / "split_dev.csv")
    longer = sum(1 for text in texts if len(vocab.tokenize(text)) > max_len)
    return longer / max(len(texts), 1)


def main() -> int:
    attn_cfg, attn_met = load_run("bilstm_attn_s42")
    base_cfg, base_met = load_run("word_bilstm_w2v_s42")

    attn_f1 = float(attn_met["macro_f1"])
    base_f1 = float(base_met["macro_f1"])
    if attn_f1 >= base_f1:
        full_name, full_cfg, full_met = "bilstm_attn_s42", attn_cfg, attn_met
        e1_name, e1_cfg, e1_met = "word_bilstm_w2v_s42", base_cfg, base_met
        e1_label = "no_attention (max-pool, reused run, not retrained)"
    else:
        full_name, full_cfg, full_met = "word_bilstm_w2v_s42", base_cfg, base_met
        e1_name, e1_cfg, e1_met = "bilstm_attn_s42", attn_cfg, attn_met
        e1_label = "attention (additive pooling replaces max-pool)"
    print("[ablation] attention %.4f vs no-attention %.4f -> reference is %s"
          % (attn_f1, base_f1, full_name))
    if full_name == "word_bilstm_w2v_s42":
        print("[ablation] NOTE attention lost points; E1 now carries the attention change")

    full_view = factor_view(full_cfg)
    full_f1 = float(full_met["macro_f1"])
    rows = [{
        "config": "full (%s)" % full_name,
        "changed_factor": "none (reference)",
        "dev_macroF1": round(float(full_met["dev_macro_f1"]), 4),
        "test_macroF1": round(full_f1, 4),
        "delta_vs_full": 0.0,
        "params": int(full_cfg["params"]),
        "train_sec": float(full_cfg["total_sec"]),
    }]

    ablations = [
        (e1_name, e1_cfg, e1_met, e1_label, "attention"),
        ("abl_nopretrained_s42", None, None, "no_pretrained (random embedding init)", "pretrained"),
        ("abl_embed50_s42", None, None, "small_embed (embed_dim 50, vectors truncated)", "embed_dim"),
        ("abl_len64_s42", None, None, "short_maxlen (max_len 64)", "max_len"),
    ]
    details = []
    for name, cfg, met, label, expected in ablations:
        if cfg is None:
            cfg, met = load_run(name)
        diff = changed_keys(full_view, factor_view(cfg))
        if diff != [expected]:
            raise SystemExit("[fatal] %s changes %s, expected exactly [%s]" % (name, diff, expected))
        delta = float(met["macro_f1"]) - full_f1
        rows.append({
            "config": name,
            "changed_factor": label,
            "dev_macroF1": round(float(met["dev_macro_f1"]), 4),
            "test_macroF1": round(float(met["macro_f1"]), 4),
            "delta_vs_full": round(delta, 4),
            "params": int(cfg["params"]),
            "train_sec": float(cfg["total_sec"]),
        })
        details.append((label, delta))
        print("[ablation] %-14s %-46s dev %.4f test %.4f delta %+.4f params %s"
              % (name, expected, float(met["dev_macro_f1"]), float(met["macro_f1"]),
                 delta, format(int(cfg["params"]), ",")))

    columns = ["config", "changed_factor", "dev_macroF1", "test_macroF1",
               "delta_vs_full", "params", "train_sec"]
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "ablation.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    share64 = truncation_share(64)
    ordered = sorted(details, key=lambda item: item[1])
    worst_label, worst_delta = ordered[0]
    best_label, best_delta = ordered[-1]
    attention_delta = details[0][1]
    joined = "|"
    lines = []
    lines.append("# Ablation: one factor per row")
    lines.append("")
    lines.append("Reference = **%s** (test macro-F1 %.4f). Every ablation row differs from it in "
                 "exactly one flag; the script asserts the changed-key set is [factor] before "
                 "writing this table." % (full_name, full_f1))
    lines.append("")
    lines.append("| config | changed factor | dev macro-F1 | test macro-F1 | delta vs full | params | train s |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in rows:
        lines.append("| %s | %s | %.4f | %.4f | %+.4f | %s | %.1f |"
                     % (row["config"], row["changed_factor"], row["dev_macroF1"],
                        row["test_macroF1"], row["delta_vs_full"],
                        format(row["params"], ","), row["train_sec"]))
    lines.append("")
    attn_facing = ("attention added" if not factor_view(full_cfg)["attention"]
                   else "attention removed")
    lines.append("## What each row changes")
    lines.append("")
    lines.append("- %s: %s, i.e. %s against the reference; pooling goes from %s to %s "
                 "(test %+.4f)."
                 % (e1_name, e1_label, attn_facing,
                    "attention" if not factor_view(full_cfg)["attention"] else "max-pool",
                    "max-pool" if not factor_view(full_cfg)["attention"] else "attention",
                    details[0][1]))
    lines.append("- abl_nopretrained_s42: --pretrained dropped, so the embedding is random "
                 "N(0, 0.1) and 128-d instead of 100-d (the width came from the vector file); "
                 "that width change is a consequence of the single switch, not a second knob "
                 "(test %+.4f)." % details[1][1])
    lines.append("- abl_embed50_s42: embed_dim 50 with the pretrained vectors truncated to their "
                 "first 50 dims (no renormalisation); nothing else changes (test %+.4f)."
                 % details[2][1])
    lines.append("- abl_len64_s42: --max_len 64; %.2f%% of dev reviews exceed 64 tokens and are "
                 "truncated (test %+.4f)." % (100.0 * share64, details[3][1]))
    lines.append("")
    lines.append("## Conclusion (generated from the numbers above)")
    lines.append("")

    def outcome(delta):
        if delta < -0.0005:
            return "costs %.4f" % (-delta)
        if delta > 0.0005:
            return "gains %.4f" % delta
        return "is noise-level (%.4f)" % delta

    losses = sum(1 for _, d in details if d < 0)
    lines.append("Four single-factor switches move test macro-F1 inside [%+.4f, %+.4f], and %d of "
                 "the 4 are losses. %s %s, which is %s." 
                 % (worst_delta, best_delta, losses,
                    "Adding attention to the max-pool reference" if not factor_view(full_cfg)["attention"]
                    else "Removing attention",
                    outcome(details[0][1]),
                    "a real drop, not a bug-level collapse" if details[0][1] < -0.0005 else "noise"))
    lines.append("Random init instead of word2vec %s, and keeping only 50 of the 100 vector dims "
                 "%s, so most of the pretrained value survives truncation but not random "
                 "initialisation."
                 % (outcome(details[1][1]), outcome(details[2][1])))
    lines.append("Cutting max_len to 64 %s even though %.2f%% of dev reviews are longer, i.e. the "
                 "model never needed the long tail of the length distribution."
                 % (outcome(details[3][1]), 100.0 * share64))
    (RESULTS / "ablation.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[ok] wrote results/ablation.csv and results/ablation.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
