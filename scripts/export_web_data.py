# -*- coding: utf-8 -*-
"""Export the released artifacts as one JSON bundle for the static workbench.

Reads only published files (data/MANIFEST.json, data/processed/stats.json,
weights/registry.json, results/compare.csv, runs/word_bilstm_w2v_s42/*),
writes docs/data/bundle.json (UTF-8, no BOM).  Pure ASCII source.
"""
import csv, json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "bundle.json"

ROLE_CN = {
    "main train split (80%)": "\u8bad\u7ec3\u96c6",
    "main dev split (10%, model selection)": "\u9a8c\u8bc1\u96c6\uff08\u9009\u6a21\u578b\uff09",
    "main test split (10%, evaluated once per model)": "\u6d4b\u8bd5\u96c6",
    "cross-domain test": "\u8de8\u57df\u6d4b\u8bd5",
    "near-domain test (train overlap removed)": "\u8fd1\u57df\u6d4b\u8bd5\uff08\u5df2\u53bb\u91cd\uff09",
    "character vocabulary": "\u5b57\u7ea7\u8bcd\u8868",
    "word vocabulary (jieba, min_freq=3)": "\u8bcd\u7ea7\u8bcd\u8868\uff08jieba\uff0c\u8bcd\u9891\u22653\uff09",
    "word vocabulary for the JD 3-class task": "\u4eac\u4e1c\u4e09\u7c7b\u4efb\u52a1\u8bcd\u8868",
    "100-d word2vec, words with len>=2": "\u8bcd\u5411\u91cf 100 \u7ef4\uff08\u957f\u5ea6\u22652\uff09",
    "cleaning / dedup / split statistics": "\u6e05\u6d17\u3001\u53bb\u91cd\u4e0e\u5207\u5206\u7edf\u8ba1",
}

DS_CN = {
    "online_shopping_10_cats": "\u5341\u7c7b\u5546\u54c1\u8bc4\u8bba\uff08\u4e3b\u7ebf\uff09",
    "ChnSentiCorp_htl_all": "\u9152\u5e97\u8bc4\u8bba\uff08\u8fd1\u57df\uff09",
    "waimai_10k": "\u5916\u5356\u8bc4\u8bba\uff08\u8de8\u57df\uff09",
    "JD_review": "\u4eac\u4e1c\u8bc4\u8bba\uff08\u4e09\u7c7b\u62d3\u5c55\uff09",
}


def kb(n):
    if n is None:
        return "-"
    if n >= 1048576:
        return "%.1f MB" % (n / 1048576.0)
    return "%.1f KB" % (n / 1024.0)


def main():
    man = json.loads((ROOT / "data" / "MANIFEST.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "data" / "processed" / "stats.json").read_text(encoding="utf-8"))
    reg = json.loads((ROOT / "weights" / "registry.json").read_text(encoding="utf-8"))

    files = []
    for f in man["files"]:
        name = f["path"].split("/")[-1]
        files.append({
            "name": name,
            "role": ROLE_CN.get(f["role"], f["role"]),
            "rows": f.get("rows"),
            "size": kb(f["bytes"]),
            "bytes": f["bytes"],
            "sha": f["sha256"][:12],
        })

    ds = stats["datasets"]
    main_ds = ds["online_shopping_10_cats"]
    splits = []
    for key, cn in (("train", "\u8bad\u7ec3\u96c6"), ("dev", "\u9a8c\u8bc1\u96c6"), ("test", "\u6d4b\u8bd5\u96c6")):
        d = main_ds["split_detail"][key]
        splits.append({
            "name": cn, "rows": d["rows"],
            "neg": d["labels"]["counts"]["0"], "pos": d["labels"]["counts"]["1"],
            "p50": d["char_len"]["p50"], "p90": d["char_len"]["p90"], "max": d["char_len"]["max"],
            "trunc": "%.2f%%" % (100.0 * d["trunc_rate_char"]),
        })

    datasets = []
    for key, cn in DS_CN.items():
        if key not in ds:
            continue
        d = ds[key]
        datasets.append({
            "name": cn,
            "raw": d.get("raw_rows"),
            "kept": d.get("kept_rows"),
            "dup": d.get("dedupe_removed"),
            "tpl": d.get("template_removed"),
            "null": d.get("dropped_null"),
        })

    weights = []
    for m in reg["models"]:
        mt = m.get("metrics") or {}
        weights.append({
            "id": m["id"], "file": m["file"].split("/")[-1], "arch": m["architecture"],
            "params": m["params"], "acc": mt.get("test_acc"), "f1": mt.get("test_macro_f1"),
            "dev": mt.get("dev_macro_f1"), "n": mt.get("n_test"),
            "attn": m["attention"], "vocab": m["vocab"]["size"], "dim": m["embed_dim"],
            "max_len": m["max_len"], "run": m["provenance"]["run"], "bytes": kb(m["bytes"]),
            "sha": m["sha256"][:16],
        })

    rows = []
    with (ROOT / "results" / "compare.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            rows.append({
                "run": r["run_name"], "model": r["model"], "vocab": r["vocab"],
                "pretrained": r["pretrained"], "seed": r["seed"], "best": r["best_epoch"],
                "dev": float(r["dev_macroF1"]), "test": float(r["test_macroF1"]),
                "acc": float(r["test_acc"]), "params": int(r["params"]),
                "sec": float(r["train_sec"]), "dataset": r.get("dataset", "main"),
            })

    run_dir = ROOT / "runs" / "word_bilstm_w2v_s42"
    tm = json.loads((run_dir / "test_metrics.json").read_text(encoding="utf-8"))
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    epochs = []
    with (run_dir / "metrics.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            epochs.append({
                "epoch": int(float(r["epoch"])), "loss": float(r["train_loss"]),
                "dev_acc": float(r["dev_acc"]), "dev_f1": float(r["dev_macro_f1"]),
                "sec": float(r["epoch_sec"]), "best": r.get("best", "").strip() in ("1", "True", "true"),
            })

    bundle = {
        "generated": "2026-12-09",
        "source": "docs/data/bundle.json from published artifacts",
        "files": files,
        "splits": splits,
        "datasets": datasets,
        "checks": {
            "train_dev": man["checks"]["split_overlap"]["train_dev"]["count"],
            "train_test": man["checks"]["split_overlap"]["train_test"]["count"],
            "dev_test": man["checks"]["split_overlap"]["dev_test"]["count"],
        },
        "weights": weights,
        "compare": rows,
        "main_run": {
            "name": "word_bilstm_w2v_s42",
            "test": tm,
            "config": {k: cfg.get(k) for k in ("model", "vocab", "pretrained", "embed_dim",
                                              "hidden_dim", "num_classes", "max_len",
                                              "batch_size", "lr", "epochs", "seed",
                                              "weight_decay", "attention")},
            "epochs": epochs,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(bundle, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[bundle]", OUT, OUT.stat().st_size, "bytes")
    print("[bundle] files", len(files), "compare", len(rows), "epochs", len(epochs))


if __name__ == "__main__":
    main()
