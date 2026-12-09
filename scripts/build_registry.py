"""Build weights/registry.json and one <stem>.config.json per checkpoint.

The registry is the single place that binds a weight file to everything a
reader needs: architecture, parameter count, labels, vocabulary, the run that
produced it, its metrics and its sha256.  The sidecar next to each checkpoint
carries the same inference-time metadata, so src/predict.py can recover the
model without guessing from the folder layout.

Usage:
    python scripts/build_registry.py
    python scripts/build_registry.py --check

Pure ASCII source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights"
OUT = WEIGHTS / "registry.json"

# artifact stem -> (run directory, role in the project)
PROVENANCE = {
    "sentiment_bilstm": ("runs/word_bilstm_w2v_s42",
                         "default demo model and report mainline"),
    "sentiment_bilstm_attn": ("runs/bilstm_attn_s42",
                              "attention weights for the evidence view"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def describe(weight: Path) -> dict:
    checkpoint = torch.load(weight, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    meta = checkpoint.get("meta") or {}
    family = str(meta.get("model_name") or (
        "bilstm" if any(k.startswith("lstm.") for k in state) else "textcnn"))
    params = int(sum(v.numel() for v in state.values() if hasattr(v, "numel")))
    vocab_size = int(state["embedding.weight"].shape[0])
    embed_dim = int(state["embedding.weight"].shape[1])
    attention = "attn.weight" in state
    num_classes = int(meta.get("num_classes") or state["fc.bias"].numel())
    labels = list(meta.get("label_names") or
                  (["neg", "neu", "pos"] if num_classes == 3 else ["neg", "pos"]))
    max_len = int(meta.get("max_len") or 256)

    run_rel, role = PROVENANCE.get(weight.stem, ("", "unregistered checkpoint"))
    run_dir = ROOT / run_rel if run_rel else None
    run_config = read_json(run_dir / "config.json") if run_dir else {}
    metrics = read_json(run_dir / "test_metrics.json") if run_dir else {}

    vocab = run_config.get("vocab")
    vocab_file = None
    if isinstance(vocab, str) and vocab in ("char", "word"):
        vocab_file = "data/processed/vocab_%s.json" % vocab
    elif isinstance(vocab, str):
        vocab_file = vocab.replace("\\", "/")
    if vocab_file:
        vocab_path = ROOT / vocab_file
        actual = len(read_json(vocab_path)["itos"]) if vocab_path.is_file() else None
        if actual is not None and actual != vocab_size:
            raise SystemExit("vocab %s has %d entries but %s embeds %d rows"
                             % (vocab_file, actual, weight.name, vocab_size))

    tokenizer = "character" if vocab == "char" else "jieba word"
    entry = {
        "id": weight.stem,
        "file": "weights/" + weight.name,
        "bytes": int(weight.stat().st_size),
        "sha256": sha256(weight),
        "task": "binary sentiment (neg/pos)" if num_classes == 2 else "3-class sentiment",
        "architecture": family,
        "params": params,
        "labels": labels,
        "max_len": max_len,
        "embed_dim": embed_dim,
        "attention": attention,
        "vocab": {
            "path": vocab_file,
            "size": vocab_size,
            "min_freq": read_json(ROOT / vocab_file).get("min_freq") if vocab_file else None,
        },
        "preprocessing": {
            "tokenizer": tokenizer,
            "truncation": "head (keep first max_len tokens)",
            "padding": "post, id 0",
            "max_len": max_len,
        },
        "provenance": {
            "run": run_rel,
            "config": (run_rel + "/config.json") if run_rel else None,
            "best_epoch": run_config.get("best_epoch"),
            "frozen_on": "2026-11-27",
        },
        "metrics": {
            "test_acc": metrics.get("acc"),
            "test_macro_f1": metrics.get("macro_f1"),
            "n_test": metrics.get("n"),
            "dev_macro_f1": metrics.get("dev_macro_f1"),
        },
        "role": role,
        "sidecar": "weights/" + weight.stem + ".config.json",
    }
    return entry


def sidecar_for(entry: dict) -> dict:
    return {
        "artifact": entry["id"],
        "model": entry["architecture"],
        "num_classes": len(entry["labels"]),
        "labels": entry["labels"],
        "max_len": entry["max_len"],
        "embed_dim": entry["embed_dim"],
        "attention": entry["attention"],
        "vocab": entry["vocab"]["path"].replace("data/processed/vocab_", "").replace(".json", "")
        if entry["vocab"]["path"] and entry["vocab"]["path"].startswith("data/processed/vocab_")
        else entry["vocab"]["path"],
        "vocab_file": entry["vocab"]["path"],
        "vocab_size": entry["vocab"]["size"],
        "preprocessing": entry["preprocessing"],
        "params": entry["params"],
        "run": entry["provenance"]["run"],
        "sha256": entry["sha256"],
    }


def build() -> dict:
    weights = sorted(WEIGHTS.glob("*.pt"))
    if not weights:
        raise SystemExit("no checkpoints under %s" % WEIGHTS)
    models = [describe(weight) for weight in weights]
    return {
        "schema_version": 1,
        "generated_by": "scripts/build_registry.py",
        "default": "sentiment_bilstm",
        "models": models,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)

    payload = build()
    if args.check:
        stored = read_json(OUT) if OUT.is_file() else {"models": []}
        old = {item["id"]: item for item in stored.get("models", [])}
        bad = 0
        for entry in payload["models"]:
            prev = old.get(entry["id"])
            if prev is None:
                print("[registry] MISSING %s" % entry["id"])
                bad += 1
            elif prev.get("sha256") != entry["sha256"] or prev.get("params") != entry["params"]:
                print("[registry] MISMATCH %s" % entry["id"])
                bad += 1
            else:
                print("[registry] ok %-24s %d params  %s"
                      % (entry["id"], entry["params"], entry["sha256"][:16]))
        print("[registry] %s (%d models)" % ("PASS" if bad == 0 else "FAIL", len(payload["models"])))
        return 0 if bad == 0 else 1

    for entry in payload["models"]:
        sidecar_path = ROOT / entry["sidecar"]
        sidecar_path.write_text(
            json.dumps(sidecar_for(entry), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        print("[registry] wrote %s" % sidecar_path)
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[registry] wrote %s (%d models)" % (OUT, len(payload["models"])))
    for entry in payload["models"]:
        print("  %-24s %-6s %8d params  acc=%s  f1=%s  sha=%s"
              % (entry["id"], entry["architecture"], entry["params"],
                 entry["metrics"]["test_acc"], entry["metrics"]["test_macro_f1"],
                 entry["sha256"][:16]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
