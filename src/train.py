"""Training entry point: char-level TextCNN / BiLSTM on the review splits.

Command used this round:
    python -m src.train --model textcnn --epochs 15 ^
        --seed 42 --run_name textcnn_char_s42

test is evaluated exactly once, at the very end, with the best dev checkpoint.

Pure ASCII source.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

# jieba prints "Building prefix dict..." to stderr on first use, which
# PowerShell 5.1 turns into a NativeCommandError (exit code 1). Silence it
# before anything imports jieba.
import logging
try:
    import jieba as _jieba
    _jieba.setLogLevel(logging.ERROR)
except Exception:
    pass

import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)

from src.data import make_dataset, make_loader
from src.models import build_model
from src.vocab import VARIANTS, CharVocab

PROCESSED = _ROOT / "data" / "processed"
RUNS = _ROOT / "runs"
LABEL_NAMES = ["neg", "pos"]
CLIP_NORM = 5.0
COMPARE_COLUMNS = ["run_name", "model", "vocab", "pretrained", "seed", "best_epoch",
                   "dev_macroF1", "dev_last3_mean", "test_acc", "test_macroF1",
                   "params", "train_sec", "dataset"]


class Tee:
    """Mirror stdout into train.log so the run directory is self-contained."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = open(path, "w", encoding="utf-8")

    def log(self, message: str) -> None:
        print(message, flush=True)
        self.handle.write(message + "\n")
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def format_lr(value: float) -> str:
    mantissa, exponent = ("%.0e" % value).split("e")
    return "%se%d" % (mantissa, int(exponent))


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a char-level sentiment classifier")
    parser.add_argument("--model", default="textcnn", choices=["textcnn", "bilstm"])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--vocab", default="char",
                        help='"char", "word", or an explicit vocab .json path')
    parser.add_argument("--pretrained", default=None,
                        help='path to a "word v1 v2 ..." embedding text file')
    parser.add_argument("--freeze_embed", action="store_true")
    parser.add_argument("--infer", action="store_true",
                        help="no training: reload runs/<run_name>/best.pt and dump test predictions")
    # multiclass / alternative-dataset support (defaults reproduce the mainline run)
    parser.add_argument("--label_names", default="neg,pos",
                        help='comma separated, e.g. "neg,pos" or "neg,neu,pos"')
    parser.add_argument("--label_col", default="label",
                        help='label column in the csv ("label" or "label3")')
    parser.add_argument("--train_csv", default=None)
    parser.add_argument("--dev_csv", default=None)
    parser.add_argument("--test_csv", default=None)
    parser.add_argument("--dataset", default="main",
                        help="tag written to results/compare.csv, e.g. main or jd_3class")
    # additive attention / ablation switches
    parser.add_argument("--attention", action=argparse.BooleanOptionalAction, default=False,
                        help="additive attention pooling in bilstm (off = legacy max-pool)")
    parser.add_argument("--embed_dim", type=int, default=None,
                        help="embedding width; with --pretrained the vectors are truncated")
    parser.add_argument("--class_weight", default=None,
                        help='"balanced" or a comma list such as "4.28,2.93,0.41"')
    parser.add_argument("--skip_compare", action="store_true",
                        help="do not append this run to results/compare.csv (ablation runs)")
    return parser.parse_args(argv)


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int = 2) -> dict:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss, seen = 0.0, 0
    probs, preds, targets = [], [], []
    for ids, labels in loader:
        ids = ids.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(ids)
            loss = criterion(logits, labels)
        total_loss += float(loss.item()) * labels.size(0)
        seen += labels.size(0)
        prob = torch.softmax(logits.float(), dim=1)
        probs.append(prob.cpu())
        preds.append(prob.argmax(dim=1).cpu())
        targets.append(labels.cpu())
    prob = torch.cat(probs).numpy()
    pred = torch.cat(preds).numpy()
    true = torch.cat(targets).numpy()
    return {
        "loss": total_loss / max(seen, 1),
        "accuracy": float(accuracy_score(true, pred)),
        "macro_f1": float(f1_score(true, pred, average="macro", labels=list(range(num_classes)))),
        "probs": prob,
        "preds": pred,
        "targets": true,
    }


def classification_report_dict(true, pred, num_classes: int = 2) -> dict:
    prec, rec, f1, sup = precision_recall_fscore_support(
        true, pred, labels=list(range(num_classes)), zero_division=0)
    return {
        str(i): {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }
        for i in range(num_classes)
    }


INFER_TOL = 0.00005
PRED_COLUMNS = ["row_idx", "y_true", "prob_pos", "y_pred"]


def append_compare(row: dict) -> Path:
    """Append one finished run to results/compare.csv.

    The 12-column layout predates the JD 3-class round. If the file still has
    it, every old row gets dataset=main appended at the end, so all existing
    values stay byte-identical and only a new column appears.
    """
    path = _ROOT / "results" / "compare.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    existed = path.exists()
    if existed:
        lines = path.read_text(encoding="utf-8").splitlines()
        old_header = ",".join(COMPARE_COLUMNS[:-1])
        if lines and lines[0].strip() == old_header:
            migrated = [",".join(COMPARE_COLUMNS)]
            migrated.extend(line + ",main" for line in lines[1:] if line.strip())
            path.write_text("\n".join(migrated) + "\n", encoding="utf-8", newline="")
            print("[compare] migrated %d rows to %d columns (dataset=main)"
                  % (len(migrated) - 1, len(COMPARE_COLUMNS)), flush=True)
    with open(path, "a", encoding="utf-8", newline="") as handle:
        if not existed:
            handle.write(",".join(COMPARE_COLUMNS) + "\n")
        handle.write(",".join(str(row[column]) for column in COMPARE_COLUMNS) + "\n")
    return path


def write_test_preds(args) -> int:
    """Reload a finished run and dump per-row test predictions. No training."""
    run_name = args.run_name
    if not run_name:
        raise SystemExit("[fatal] --infer requires --run_name")
    run_dir = RUNS / run_name
    config_path = run_dir / "config.json"
    metrics_path = run_dir / "test_metrics.json"
    checkpoint_path = run_dir / "best.pt"
    for path in (config_path, metrics_path, checkpoint_path):
        if not path.exists():
            raise SystemExit("[fatal] missing %s" % path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_name = config["model"]
    max_len = int(config["max_len"])
    batch_size = int(config.get("batch_size", args.batch_size))
    vocab_arg = config["vocab"]
    pretrained = config.get("pretrained")

    if pretrained in (None, "", "none"):
        pretrained_path = None
    else:
        pretrained_path = Path(pretrained)
        if not pretrained_path.exists():
            pretrained_path = _ROOT / pretrained
        if not pretrained_path.exists():
            raise SystemExit("[fatal] pretrained file missing: %s" % pretrained)

    if vocab_arg in VARIANTS:
        vocab_path = PROCESSED / VARIANTS[vocab_arg]["file"]
    else:
        vocab_path = Path(vocab_arg)
    if not vocab_path.exists():
        raise SystemExit("[fatal] vocab file missing: %s" % vocab_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = CharVocab.load(vocab_path)
    num_classes = int(config.get("num_classes", 2))
    model = build_model(model_name, len(vocab), num_classes=num_classes, vocab=vocab,
                        pretrained_path=pretrained_path,
                        attention=bool(config.get("attention", False)),
                        embed_dim=int(config["embed_dim"]) if config.get("embed_dim") else None
                        ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()

    loader = make_loader(PROCESSED / "split_test.csv", vocab, max_len, batch_size,
                         shuffle=False, num_workers=0)
    result = evaluate(model, loader, device, num_classes=num_classes)
    prob_pos = result["probs"][:, 1]
    out_path = run_dir / "test_preds.csv"
    with open(out_path, "w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(PRED_COLUMNS) + "\n")
        for index in range(len(result["targets"])):
            handle.write("%d,%d,%.6f,%d\n"
                         % (index, int(result["targets"][index]),
                            float(prob_pos[index]), int(result["preds"][index])))

    frame = pd.read_csv(out_path, encoding="utf-8")
    if list(frame.columns) != PRED_COLUMNS:
        raise SystemExit("[fatal] %s columns %s" % (run_name, list(frame.columns)))
    if not (frame["row_idx"].to_numpy() == np.arange(len(frame))).all():
        raise SystemExit("[fatal] %s row_idx is not 0..n-1" % run_name)
    recalc = float(f1_score(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy(),
                            average="macro", labels=[0, 1]))
    recalc_acc = float(accuracy_score(frame["y_true"].to_numpy(), frame["y_pred"].to_numpy()))
    reported = json.loads(metrics_path.read_text(encoding="utf-8"))
    reported_f1 = float(reported["macro_f1"])
    print("[infer] %s rows %d  acc %.6f  recomputed macroF1 %.6f  reported %.6f  diff %.8f  %s"
          % (run_name, len(frame), recalc_acc, recalc, reported_f1,
             abs(recalc - reported_f1), "OK" if abs(recalc - reported_f1) <= INFER_TOL else "MISMATCH"))
    if abs(recalc - reported_f1) > INFER_TOL:
        raise SystemExit("[fatal] %s recomputed macroF1 %.6f != reported %.6f"
                         % (run_name, recalc, reported_f1))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.infer:
        return write_test_preds(args)
    label_names = [name.strip() for name in args.label_names.split(",") if name.strip()]
    num_classes = len(label_names)
    train_csv = Path(args.train_csv) if args.train_csv else PROCESSED / "split_train.csv"
    dev_csv = Path(args.dev_csv) if args.dev_csv else PROCESSED / "split_dev.csv"
    test_csv = Path(args.test_csv) if args.test_csv else PROCESSED / "split_test.csv"
    for path in (train_csv, dev_csv, test_csv):
        if not path.exists():
            raise SystemExit("[fatal] missing csv %s" % path)
    run_name = args.run_name or ("%s_char_s%d_%d" % (args.model, args.seed, int(time.time())))
    run_dir = RUNS / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Tee(run_dir / "train.log")
    started = time.time()
    try:
        seed_all(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log.log("[setup] run_name %s  device %s  torch %s" % (run_name, device, torch.__version__))
        log.log("[setup] dataset %s  classes %d %s  label_col %s"
                % (args.dataset, num_classes, label_names, args.label_col))
        log.log("[setup] csv train %s / dev %s / test %s"
                % (train_csv.name, dev_csv.name, test_csv.name))

        if args.vocab in VARIANTS:
            vocab_mode = args.vocab
            vocab_path = PROCESSED / VARIANTS[vocab_mode]["file"]
        else:
            vocab_mode = None
            vocab_path = Path(args.vocab)
        if vocab_path.exists():
            vocab = CharVocab.load(vocab_path)
            log.log("[setup] vocab loaded from %s (size %d, mode %s)"
                    % (vocab_path.name, len(vocab), vocab.mode))
        else:
            from src.data import read_split
            texts, _ = read_split(train_csv, label_col=args.label_col)
            mode = vocab_mode or "char"
            vocab = CharVocab.build(texts, min_freq=VARIANTS[mode]["min_freq"], mode=mode)
            vocab.save(vocab_path)
            log.log("[setup] vocab built from train (size %d, mode %s)" % (len(vocab), vocab.mode))

        train_loader = make_loader(train_csv, vocab, args.max_len,
                                   args.batch_size, shuffle=True, num_workers=0,
                                   label_col=args.label_col)
        dev_loader = make_loader(dev_csv, vocab, args.max_len,
                                 args.batch_size, shuffle=False, num_workers=0,
                                 label_col=args.label_col)
        log.log("[setup] train %d batches / dev %d batches (batch_size %d, max_len %d)"
                % (len(train_loader), len(dev_loader), args.batch_size, args.max_len))

        probe = min(50, len(train_loader))
        t_probe = time.perf_counter()
        for index, _ in enumerate(train_loader):
            if index + 1 >= probe:
                break
        probe_sec = time.perf_counter() - t_probe
        log.log("[probe] data pipeline only: %d batches in %.2fs (%.1f ms/batch)"
                % (probe, probe_sec, 1000.0 * probe_sec / probe))

        model = build_model(args.model, len(vocab), num_classes=num_classes, vocab=vocab,
                            pretrained_path=args.pretrained,
                            freeze_embed=args.freeze_embed,
                            attention=args.attention,
                            embed_dim=args.embed_dim).to(device)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log.log("[setup] model %s  params %s" % (args.model, format(params, ",")))

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                      weight_decay=args.weight_decay)
        class_weights = None
        if args.class_weight:
            from src.data import read_split
            _, train_labels = read_split(train_csv, label_col=args.label_col)
            counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes)
            if args.class_weight == "balanced":
                weights = [len(train_labels) / (num_classes * float(c)) if c else 0.0
                           for c in counts]
            else:
                weights = [float(x) for x in args.class_weight.split(",")]
                if len(weights) != num_classes:
                    raise SystemExit("[fatal] --class_weight needs %d values" % num_classes)
            class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
            log.log("[weight] counts %s  weights %s"
                    % (counts.tolist(), ["%.4f" % w for w in weights]))
        criterion = nn.CrossEntropyLoss(label_smoothing=0.0, weight=class_weights)
        use_amp = bool(args.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        log.log("[setup] amp %s  lr %s  wd %s  clip %s"
                % (use_amp, format_lr(args.lr), args.weight_decay, CLIP_NORM))

        torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None

        metrics_path = run_dir / "metrics.csv"
        with open(metrics_path, "w", encoding="utf-8", newline="") as handle:
            handle.write("epoch,train_loss,dev_acc,dev_macro_f1,lr,epoch_sec,best\n")

        best_f1, best_epoch, best_state = -1.0, 0, None
        stale = 0
        history = []
        meta = {
            "vocab_size": len(vocab),
            "max_len": args.max_len,
            "model_name": args.model,
            "num_classes": num_classes,
            "label_names": label_names,
            "attention": bool(args.attention),
            "embed_dim": int(model.embedding.embedding_dim),
        }

        for epoch in range(1, args.epochs + 1):
            model.train()
            t_epoch = time.perf_counter()
            running, seen = 0.0, 0
            for ids, labels in train_loader:
                ids = ids.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(ids)
                    loss = criterion(logits, labels)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                scaler.step(optimizer)
                scaler.update()
                running += float(loss.item()) * labels.size(0)
                seen += labels.size(0)
            train_loss = running / max(seen, 1)

            dev = evaluate(model, dev_loader, device, num_classes=num_classes)
            epoch_sec = time.perf_counter() - t_epoch
            current_lr = optimizer.param_groups[0]["lr"]

            improved = dev["macro_f1"] > best_f1
            if improved:
                best_f1, best_epoch = dev["macro_f1"], epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"state_dict": best_state, "meta": meta}, run_dir / "best.pt")
                stale = 0
            else:
                stale += 1

            log.log("[epoch %d] train_loss %.4f dev_acc %.4f dev_macroF1 %.4f lr %s %.1fs%s"
                    % (epoch, train_loss, dev["accuracy"], dev["macro_f1"],
                       format_lr(current_lr), epoch_sec, "" if improved else ""))
            history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                            "dev_acc": round(dev["accuracy"], 4),
                            "dev_macro_f1": round(dev["macro_f1"], 4),
                            "lr": current_lr, "epoch_sec": round(epoch_sec, 1),
                            "best": int(improved)})
            with open(metrics_path, "a", encoding="utf-8", newline="") as handle:
                handle.write("%d,%.4f,%.4f,%.4f,%s,%.1f,%d\n"
                             % (epoch, train_loss, dev["accuracy"], dev["macro_f1"],
                                format_lr(current_lr), epoch_sec, int(improved)))

            if epoch_sec > 90.0:
                log.log("[warn] epoch took %.1fs (> 90s); data-only probe was %.1f ms/batch"
                        % (epoch_sec, 1000.0 * probe_sec / probe))
            if stale >= args.patience:
                log.log("[early-stop] no dev improvement for %d epochs, best epoch %d (dev_macroF1 %.4f)"
                        % (stale, best_epoch, best_f1))
                break

        # restore the best dev checkpoint
        checkpoint = torch.load(run_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["state_dict"])
        log.log("[best] epoch %d dev_macroF1 %.4f" % (best_epoch, best_f1))
        window = [h["dev_macro_f1"] for h in history[max(0, best_epoch - 3):best_epoch]]
        dev_last3_mean = round(sum(window) / len(window), 4) if window else round(best_f1, 4)
        log.log("[stable] dev_last3_mean %.4f (epochs %d-%d, reference only)"
                % (dev_last3_mean, max(1, best_epoch - 2), best_epoch))
        if device.type == "cuda":
            log.log("[mem] peak %.0f MiB" % (torch.cuda.max_memory_allocated(device) / 2 ** 20))

        # the single evaluation of split_test.csv in this whole run
        test_loader = make_loader(test_csv, vocab, args.max_len,
                                  args.batch_size, shuffle=False, num_workers=0,
                                  label_col=args.label_col)
        result = evaluate(model, test_loader, device, num_classes=num_classes)
        report = {
            "run_name": run_name,
            "model": args.model,
            "best_epoch": best_epoch,
            "dev_macro_f1": round(best_f1, 4),
            "acc": round(result["accuracy"], 4),
            "macro_f1": round(result["macro_f1"], 4),
            "n": int(len(result["targets"])),
            "per_class": classification_report_dict(result["targets"], result["preds"],
                                                   num_classes=num_classes),
            "confusion_matrix": confusion_matrix(result["targets"], result["preds"],
                                                 labels=list(range(num_classes))).astype(int).tolist(),
            "label_names": label_names,
            "dataset": args.dataset,
        }
        (run_dir / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.log("[test] acc %.4f macro_f1 %.4f confusion %s"
                % (report["acc"], report["macro_f1"], report["confusion_matrix"]))

        wrong = np.where(result["preds"] != result["targets"])[0]
        confidence = result["probs"][wrong, result["preds"][wrong]]
        order = np.argsort(-confidence)[:20]
        from src.data import read_split
        texts, _ = read_split(test_csv, label_col=args.label_col)
        rows = [{"text": texts[wrong[i]], "true": int(result["targets"][wrong[i]]),
                 "pred": int(result["preds"][wrong[i]]), "prob": round(float(confidence[i]), 4)}
                for i in order]
        pd.DataFrame(rows).to_csv(run_dir / "errors_test.csv", index=False, encoding="utf-8")
        log.log("[errors] wrote %d rows (sorted by confidence desc)" % len(rows))

        compare_row = {
            "run_name": run_name,
            "model": args.model,
            "vocab": vocab.mode,
            "pretrained": Path(args.pretrained).name if args.pretrained else "none",
            "seed": args.seed,
            "best_epoch": best_epoch,
            "dev_macroF1": round(best_f1, 4),
            "dev_last3_mean": dev_last3_mean,
            "test_acc": report["acc"],
            "test_macroF1": report["macro_f1"],
            "params": params,
            "train_sec": round(time.time() - started, 1),
            "dataset": args.dataset,
        }
        if args.skip_compare:
            log.log("[compare] skipped (--skip_compare)")
        else:
            append_compare(compare_row)
            log.log("[compare] %s" % ",".join(str(compare_row[c]) for c in COMPARE_COLUMNS))

        config = dict(vars(args))
        config.update({"run_name": run_name, "vocab_size": len(vocab), "device": str(device),
                       "torch": torch.__version__, "params": params, "best_epoch": best_epoch,
                       "dev_macro_f1": round(best_f1, 4), "total_sec": round(time.time() - started, 1),
                       "history": history})
        (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        log.log("[done] total %.1fs -> %s" % (time.time() - started, run_dir))
        return 0
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
