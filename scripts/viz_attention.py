"""Attention visualisation for six fixed samples (round 8, task 4).

The six reviews are hard-coded as ASCII unicode escapes (so this file itself
stays pure ASCII)
so the figures are byte-reproducible: four in-domain reviews from split_test.csv
where the model is right, and two cross-domain failures of the mainline model
found by _scratch/viz_probe.py. Every figure is drawn from the attention
weights of runs/bilstm_attn_s42/best.pt.

Run:
    python scripts\viz_attention.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import build_model
from src.vocab import VARIANTS, CharVocab

# Chinese labels need an explicit font or every glyph becomes a box.
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

PROCESSED = ROOT / "data" / "processed"
RUN_DIR = ROOT / "runs" / "bilstm_attn_s42"
FIG_DIR = ROOT / "reports" / "figs"
REPORT = FIG_DIR / "attn_report.md"
LABELS = {0: "neg", 1: "pos"}
TOP_N = 20
MIN_BYTES = 20 * 1024
SUM_TOL = 1e-4

SAMPLES = [
    {"id": 0, "source": "data/processed/split_test.csv", "note": "in-domain, model right, true=pos", "label": 1,
     "text": "\u5f88\u751c,\u5f88\u8106,\u5f88\u597d\u5403\u3002\u5403\u5b8c\u518d\u6765\u4e70\u3002\u9001\u8d27\u592a\u5feb\u4e86,\u8d5e\u4e00\u4e2a"},
    {"id": 1, "source": "data/processed/split_test.csv", "note": "in-domain, model right, true=pos", "label": 1,
     "text": "\u603b\u4f53 \u4e0a\u633a\u4e0d\u9519\u7684 !\u73af\u5883\u5f88\u597d ,\u670d\u52a1 \u4e5f\u4e0d\u9519 \u3002"},
    {"id": 2, "source": "data/processed/split_test.csv", "note": "in-domain, model right, true=neg", "label": 0,
     "text": "\u65e0\u826f\u4f01\u4e1a,\u62d2\u7edd\u80af\u5fb7\u57fa,\u62d2\u7edd\u53cc\u6c47,\u62d2\u7edd\u8499\u725b\u3002"},
    {"id": 3, "source": "data/processed/split_test.csv", "note": "in-domain, model right, true=neg", "label": 0,
     "text": "\u4e00\u80a1\u6cb9\u6f06\u5473,\u9762\u6599\u5f88\u5dee,\u751f\u786c\u4e0d\u900f\u6c14\u3002\u4e0d\u5efa\u8bae\u8d2d\u4e70\u3002"},
    {"id": 4, "source": "data/processed/cross_heldout_chsenticorp.csv", "note": "cross-domain failure, true=pos", "label": 1,
     "text": "\u8bbe\u65bd\u592a\u65e7\u4e86,\u670d\u52a1\u4e5f\u4e0d\u884c,\u6253\u7535\u8bdd\u8981\u4e2a\u63d2\u5ea7\u90fd\u63a8\u6765\u63a8\u53bb,\u7ed9\u56db\u661f\u592a\u52c9\u5f3a\u4e86."},
    {"id": 5, "source": "data/processed/cross_heldout_waimai.csv", "note": "cross-domain failure, true=pos", "label": 1,
     "text": "\u914d\u9001\u7684\u592a\u592a\u592a\u6162\u4e86,\u50ac\u5355\u6839\u672c\u6ca1\u7528,\u9910\u5385\u7535\u8bdd\u6253\u4e0d\u901a!"},
]


def blend(base, strength: float):
    """Mix a base colour with white; strength 0 -> white, 1 -> base."""
    strength = max(0.0, min(1.0, float(strength)))
    return tuple(1.0 - (1.0 - channel) * strength for channel in base)


def load_attention_model():
    config = json.loads((RUN_DIR / "config.json").read_text(encoding="utf-8"))
    vocab_arg = config.get("vocab", "word")
    vocab_path = (PROCESSED / VARIANTS[vocab_arg]["file"]) if vocab_arg in VARIANTS \
        else Path(vocab_arg)
    vocab = CharVocab.load(vocab_path)
    pretrained = config.get("pretrained")
    pretrained_path = None
    if pretrained not in (None, "", "none"):
        pretrained_path = Path(pretrained)
        if not pretrained_path.exists():
            pretrained_path = ROOT / str(pretrained)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model("bilstm", len(vocab), num_classes=2, vocab=vocab,
                        pretrained_path=pretrained_path, attention=True).to(device)
    checkpoint = torch.load(RUN_DIR / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, vocab, device, config


def bar_plot(sample, tokens, weights, pred, conf, path):
    order = np.argsort(weights)[-TOP_N:][::-1]
    labels = [tokens[i] for i in order]
    values = weights[order]
    base = (0.86, 0.20, 0.20) if pred == 1 else (0.20, 0.35, 0.86)
    top = float(values.max()) if len(values) else 1.0
    colors = [blend(base, 0.30 + 0.70 * (float(v) / (top + 1e-12))) for v in values]
    height = 0.34 * len(order) + 1.9
    fig, ax = plt.subplots(figsize=(9.0, height), dpi=150)
    ypos = np.arange(len(order))
    ax.barh(ypos, values, color=colors, edgecolor="none")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("attention weight", fontsize=11)
    ax.set_title("sample %d | %s | true=%s pred=%s conf=%.3f"
                 % (sample["id"], sample["source"].split("/")[-1],
                    LABELS[sample["label"]], LABELS[pred], conf), fontsize=10)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def highlight_plot(sample, tokens, weights, pred, path):
    base = (0.86, 0.20, 0.20) if pred == 1 else (0.20, 0.35, 0.86)
    top = float(weights.max()) if len(weights) else 1.0
    low = float(weights.min()) if len(weights) else 0.0
    fig = plt.figure(figsize=(10.0, 3.8), dpi=150)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")
    x, y = 0.02, 0.78
    for token, weight in zip(tokens, weights):
        ratio = (float(weight) - low) / (top - low + 1e-12)
        face = blend(base, 0.18 + 0.82 * ratio)
        ax.text(x, y, token, fontsize=13, ha="left", va="center",
                color="white" if ratio > 0.62 else "black",
                bbox=dict(boxstyle="round,pad=0.22", facecolor=face, edgecolor="none"))
        # 13pt on a 10in figure: one CJK glyph is 13/72/10 = 0.0181 of the width,
        # an ASCII glyph about half of that, plus the box padding.
        advance = sum(0.0181 if ord(ch) > 127 else 0.0095 for ch in token) + 0.009
        if x + advance > 0.97:
            x = 0.02
            y -= 0.115
            if y < 0.05:
                break
        x += advance
        if x > 0.94:
            x = 0.02
            y -= 0.115
            if y < 0.05:
                break
    fig.text(0.02, 0.93, "sample %d | true=%s pred=%s | %s"
             % (sample["id"], LABELS[sample["label"]], LABELS[pred], sample["note"]),
             fontsize=11)
    fig.text(0.02, 0.035, "attention weight: darker = higher (red = predicted pos, blue = predicted neg)",
             fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    model, vocab, device, config = load_attention_model()
    rows = []
    for sample in SAMPLES:
        tokens = vocab.tokenize(sample["text"])[:256]
        ids = vocab.encode_tokens(tokens, 256, pad=False)
        tensor = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.no_grad():
            logits, attn = model(tensor, return_attn=True)
            probs = torch.softmax(logits.float(), dim=1)[0]
        pred = int(probs.argmax())
        conf = float(probs[pred])
        weights = attn[0, : len(tokens)].detach().cpu().numpy()
        total = float(weights.sum())
        if abs(total - 1.0) > SUM_TOL:
            raise SystemExit("[fatal] sample %d attention sums to %.6f (not 1)"
                             % (sample["id"], total))
        bar_path = FIG_DIR / ("attn_%d.png" % sample["id"])
        hi_path = FIG_DIR / ("attn_highlight_%d.png" % sample["id"])
        bar_plot(sample, tokens, weights, pred, conf, bar_path)
        highlight_plot(sample, tokens, weights, pred, hi_path)
        for path in (bar_path, hi_path):
            size = path.stat().st_size
            if size < MIN_BYTES:
                raise SystemExit("[fatal] %s is only %d bytes (blank figure?)" % (path.name, size))

        order = np.argsort(weights)[::-1][:5]
        top5 = [(tokens[i], float(weights[i])) for i in order]
        escaped = " ".join(
            "%s:%.4f" % (tok.encode("unicode_escape").decode("ascii"), wt) for tok, wt in top5)
        print("[sample %d] true=%s pred=%s conf=%.4f attn_sum=%.6f ntok=%d files=%s,%s"
              % (sample["id"], LABELS[sample["label"]], LABELS[pred], conf, total,
                 len(tokens), bar_path.name, hi_path.name))
        print("           top5 %s" % escaped)
        rows.append({"id": sample["id"], "sample": sample, "pred": pred, "conf": conf,
                     "top5": top5, "bar": bar_path.name, "highlight": hi_path.name,
                     "ntok": len(tokens)})

    lines = ["# Attention samples", "",
             "Checkpoint: runs/bilstm_attn_s42/best.pt (additive attention, +257 params).",
             "Red bars/boxes = predicted positive, blue = predicted negative; darker = larger weight.", ""]
    for row in rows:
        sample = row["sample"]
        lines.append("## Sample %d - %s" % (row["id"], sample["note"]))
        lines.append("")
        lines.append("- text: %s" % sample["text"])
        lines.append("- source: %s | true %s | predicted %s (conf %.4f) | %d tokens"
                     % (sample["source"], LABELS[sample["label"]], LABELS[row["pred"]],
                        row["conf"], row["ntok"]))
        lines.append("- top-5 tokens: %s" % ", ".join("%s %.4f" % (tok, wt) for tok, wt in row["top5"]))
        lines.append("- figures: %s , %s" % (row["bar"], row["highlight"]))
        lines.append("")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[ok] wrote %d figures to %s and %s" % (2 * len(rows), FIG_DIR, REPORT.name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
