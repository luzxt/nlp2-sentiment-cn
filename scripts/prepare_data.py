"""Prepare NLP-2 sentiment datasets. Data only, no model training.

Per corpus: load -> clean -> drop null/blank rows -> drop template reviews ->
normalised-hash de-duplication (keep first occurrence) -> stratified split ->
write CSV. Splits are then checked for zero overlap; a non-zero overlap aborts.

The source is pure ASCII on purpose: this project runs PowerShell 5.1 on a GBK
code page, so non-ASCII bytes inside .py files risk mojibake. The Chinese
template-review phrases below are therefore stored as \\uXXXX escapes.

Usage:
    python scripts\\prepare_data.py
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "processed"

SEED = 42
MAX_LEN = 256
DEV_RATIO = 0.1
TEST_RATIO = 0.1

# Template / bot reviews, dropped before any splitting. U0001F447
SPAM_TEMPLATES = [
    "\u6b64\u7528\u6237\u672a\u586b\u5199\u8bc4\u4ef7",
    "\u6b64\u7528\u6237\u672a\u586b\u5199\u8bc4\u4ef7\u5185\u5bb9",
    "\u6b64\u7528\u6237\u6ca1\u6709\u586b\u5199\u8bc4\u4ef7",
    "\u6b64\u7528\u6237\u6ca1\u6709\u586b\u5199\u8bc4\u4ef7\u5185\u5bb9",
    "\u7cfb\u7edf\u9ed8\u8ba4\u597d\u8bc4",
    "\u9ed8\u8ba4\u597d\u8bc4",
    "\u8bc4\u4ef7\u65b9\u672a\u53ca\u65f6\u505a\u51fa\u8bc4\u4ef7",
    "\u8be5\u7528\u6237\u672a\u586b\u5199\u8bc4\u4ef7",
]

HTML_RE = re.compile(r"<[^>]{1,200}>")
URL_RE = re.compile(r"(?:https?://|https?:(?=[A-Za-z0-9])|www\.)[^\s\u3000-\u303f\u4e00-\u9fff]+",
                      re.IGNORECASE)
WS_RE = re.compile(r"\s+")
KEY_STRIP_RE = re.compile(r"[\s\u3000-\u303f\uff01-\uff5e!-/:-@\[-\x60{-~]+")


def _build_fullwidth_table():
    table = {}
    for code in range(0xFF01, 0xFF5F):
        table[code] = code - 0xFEE0
    table[0x3000] = 0x20
    return table


FW_TABLE = _build_fullwidth_table()


def clean_text(value) -> str:
    if value is None or pd.isna(value):
        return ""
    text = str(value)
    # Order matters: unescape and full-width folding run first, otherwise tags
    # written with full-width angle brackets, or as &lt;b&gt;, survive the tag regex.
    text = text.replace("\ufeff", "")
    text = html.unescape(text)
    text = text.translate(FW_TABLE)
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = WS_RE.sub(" ", text)
    return text.strip()


def dedup_key(text: str) -> str:
    return hashlib.sha1(KEY_STRIP_RE.sub("", text).lower().encode("utf-8")).hexdigest()


def length_stats(values) -> dict:
    arr = np.asarray(list(values), dtype=np.int64)
    if arr.size == 0:
        return {}
    out = {("p%d" % p): int(np.percentile(arr, p)) for p in (50, 90, 95, 99)}
    out["max"] = int(arr.max())
    out["mean"] = round(float(arr.mean()), 1)
    return out


def trunc_rate(values, max_len: int = MAX_LEN) -> float:
    arr = np.asarray(list(values), dtype=np.int64)
    return round(float((arr > max_len).mean()), 4) if arr.size else 0.0


def drop_templates(frame, text_col):
    mask = pd.Series(False, index=frame.index)
    hits = {}
    for phrase in SPAM_TEMPLATES:
        hit = frame[text_col].str.contains(phrase, regex=False, na=False)
        hits[phrase] = int(hit.sum())
        mask = mask | hit
    return frame[~mask].reset_index(drop=True), hits, int(mask.sum())


def stratified_split(frame, label_col):
    rng = np.random.default_rng(SEED)
    buckets = {"train": [], "dev": [], "test": []}
    for label in sorted(frame[label_col].unique().tolist()):
        idx = frame.index[frame[label_col] == label].to_numpy()
        idx = idx[rng.permutation(idx.size)]
        n = idx.size
        n_dev = int(round(n * DEV_RATIO))
        n_test = int(round(n * TEST_RATIO))
        n_train = n - n_dev - n_test
        buckets["train"].append(idx[:n_train])
        buckets["dev"].append(idx[n_train:n_train + n_dev])
        buckets["test"].append(idx[n_train + n_dev:])
    parts = {}
    for part, chunks in buckets.items():
        sel = np.concatenate(chunks)
        parts[part] = frame.loc[sel].sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    return parts


def overlap(a_texts, b_texts):
    sa = {dedup_key(t) for t in a_texts}
    sb = {dedup_key(t) for t in b_texts}
    inter = len(sa & sb)
    denom = min(len(sa), len(sb)) or 1
    return inter, round(inter / denom, 6)


def write_csv(frame, columns, filename: str) -> Path:
    path = OUT_DIR / filename
    frame[columns].to_csv(path, index=False, encoding="utf-8")
    return path


def label_breakdown(frame, label_col) -> dict:
    counts = frame[label_col].value_counts().sort_index()
    total = int(counts.sum()) or 1
    return {
        "counts": {str(int(k)): int(v) for k, v in counts.items()},
        "ratio": {str(int(k)): round(float(v) / total, 4) for k, v in counts.items()},
    }


def load_and_clean(path: Path, text_col: str):
    frame = pd.read_csv(path, dtype=str, encoding="utf-8-sig")
    report = {"file": str(path.relative_to(ROOT)).replace("\\", "/"), "raw_rows": int(len(frame))}
    null_mask = frame[text_col].isna()
    frame = frame.assign(text=frame[text_col].map(clean_text).astype("str"))
    blank_mask = (~null_mask) & (frame["text"].str.len() == 0)
    report["dropped_null"] = int(null_mask.sum())
    report["dropped_blank"] = int(blank_mask.sum())
    frame = frame[~(null_mask | blank_mask)].reset_index(drop=True)
    frame, hits, removed = drop_templates(frame, "text")
    report["template_hits"] = hits
    report["template_removed"] = removed
    return frame, report


def dedupe(frame):
    before = len(frame)
    keys = frame["text"].map(dedup_key)
    frame = frame[~keys.duplicated(keep="first")].reset_index(drop=True)
    return frame, before - len(frame)


def add_token_col(frame, enabled: bool):
    if not enabled:
        return frame
    import jieba

    jieba.setLogLevel(logging.ERROR)
    ntok = [len(jieba.lcut(t)) for t in frame["text"]]
    return frame.assign(_ntok=np.asarray(ntok, dtype=np.int64))


def describe(frame, label_col) -> dict:
    chars = frame["text"].str.len().tolist()
    info = {
        "rows": int(len(frame)),
        "labels": label_breakdown(frame, label_col),
        "char_len": length_stats(chars),
        "trunc_rate_char": trunc_rate(chars),
    }
    if "_ntok" in frame.columns:
        info["token_len"] = length_stats(frame["_ntok"].tolist())
        info["trunc_rate_token"] = trunc_rate(frame["_ntok"].tolist())
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Build data/processed splits and stats.json")
    parser.add_argument("--skip-token-stats", action="store_true", help="skip jieba tokenisation")
    parser.add_argument("--keep-overlap", action="store_true",
                        help="legacy mode: write only the full cross_*.csv, no cross_heldout_*.csv")
    args = parser.parse_args()

    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    use_tokens = not args.skip_token_stats
    stats = {
        "generator": "scripts/prepare_data.py",
        "seed": SEED,
        "max_len": MAX_LEN,
        "split_ratio": {"train": round(1 - DEV_RATIO - TEST_RATIO, 2), "dev": DEV_RATIO, "test": TEST_RATIO},
        "datasets": {},
        "files": {},
        "checks": {},
    }
    print("=" * 78)
    print("NLP-2 prepare_data   seed=%d  max_len=%d  token_stats=%s" % (SEED, MAX_LEN, use_tokens))
    print("=" * 78)

    # ----------------------------------------------------------- main: 10_cats
    frame, rep = load_and_clean(RAW_DIR / "online_shopping_10_cats" / "online_shopping_10_cats.csv", "review")
    frame, dup_removed = dedupe(frame)
    rep["dedupe_removed"] = dup_removed
    frame = frame.assign(label=frame["label"].astype(int), source="10cats")
    frame = add_token_col(frame, use_tokens)
    parts = stratified_split(frame, "label")
    for part in ("train", "dev", "test"):
        write_csv(parts[part], ["source", "text", "label"], "split_%s.csv" % part)
    train_keys = {dedup_key(t) for t in parts["train"]["text"]}
    rep["kept_rows"] = int(len(frame))
    rep["labels"] = label_breakdown(frame, "label")
    rep["split_sizes"] = {p: int(len(c)) for p, c in parts.items()}
    rep["split_detail"] = {p: describe(c, "label") for p, c in parts.items()}
    stats["datasets"]["online_shopping_10_cats"] = rep
    print("[10cats] raw %d | null %d | blank %d | template %d | dup %d | kept %d"
          % (rep["raw_rows"], rep["dropped_null"], rep["dropped_blank"],
             rep["template_removed"], rep["dedupe_removed"], rep["kept_rows"]))

    # -------------------------------------------------------- cross-domain sets
    cross = {}
    heldout = {}
    for name, sub, out_name in [
        ("chsenticorp", "ChnSentiCorp_htl_all", "cross_chsenticorp.csv"),
        ("waimai", "waimai_10k", "cross_waimai.csv"),
    ]:
        frame_x, rep_x = load_and_clean(RAW_DIR / sub / ("%s.csv" % sub), "review")
        frame_x = add_token_col(frame_x, use_tokens)
        dup_present = len(frame_x) - len(frame_x.assign(_k=frame_x["text"].map(dedup_key))
                                              .drop_duplicates(subset=["_k"]))
        rep_x["dedupe_removed"] = 0
        rep_x["duplicates_present"] = int(dup_present)
        rep_x["dedupe_note"] = "full copy kept as-is for reference; the heldout copy is the one to evaluate on"
        frame_x = frame_x.assign(label=frame_x["label"].astype(int), source=name)
        write_csv(frame_x, ["source", "text", "label"], out_name)
        print("[%s] raw %d | null %d | blank %d | template %d | kept %d | dups kept %d"
              % (name, rep_x["raw_rows"], rep_x["dropped_null"], rep_x["dropped_blank"],
                 rep_x["template_removed"], len(frame_x), dup_present))
        rep_x.update(describe(frame_x, "label"))
        if not args.keep_overlap:
            # Evaluation copy: drop train-overlapping rows first, then internal duplicates.
            no_overlap = frame_x[~frame_x["text"].map(dedup_key).isin(train_keys)]
            held, dup_in_held = dedupe(no_overlap)
            held_path = OUT_DIR / out_name.replace("cross_", "cross_heldout_")
            held[["source", "text", "label"]].to_csv(held_path, index=False, encoding="utf-8")
            rep_x["heldout"] = {
                "rows": int(len(held)),
                "dropped_train_overlap": int(len(frame_x) - len(no_overlap)),
                "dropped_internal_dups": int(dup_in_held),
                "labels": label_breakdown(held, "label"),
            }
            heldout[name] = held
            print("          heldout %d rows (-%d train overlap, -%d internal dup) -> %s"
                  % (len(held), rep_x["heldout"]["dropped_train_overlap"], dup_in_held, held_path.name))
        stats["datasets"][sub] = rep_x
        cross[name] = frame_x

    # --------------------------------------------------------- star rating: JD
    jd, rep_jd = load_and_clean(RAW_DIR / "JD_review" / "JD_review.csv", "comment")
    jd, dup_jd = dedupe(jd)
    rep_jd["dedupe_removed"] = dup_jd
    jd = jd.assign(rating=pd.to_numeric(jd["rating"], errors="coerce"))
    bad = int(jd["rating"].isna().sum())
    jd = jd[jd["rating"].notna()].copy()
    jd["rating"] = jd["rating"].astype(int)
    jd["label3"] = np.select([jd["rating"] <= 2, jd["rating"] == 3, jd["rating"] >= 4],
                             [0, 1, 2], default=-1).astype(int)
    jd = jd[jd["label3"] >= 0].assign(source="jd").reset_index(drop=True)
    jd = add_token_col(jd, use_tokens)
    rep_jd["dropped_bad_rating"] = bad
    parts_jd = stratified_split(jd, "label3")
    for part in ("train", "dev", "test"):
        write_csv(parts_jd[part], ["source", "text", "label3", "rating"], "jd_%s.csv" % part)
    rep_jd["kept_rows"] = int(len(jd))
    rep_jd["labels"] = label_breakdown(jd, "label3")
    rep_jd["rating_dist"] = {str(int(k)): int(v) for k, v in jd["rating"].value_counts().sort_index().items()}
    rep_jd["split_sizes"] = {p: int(len(c)) for p, c in parts_jd.items()}
    rep_jd["split_detail"] = {p: describe(c, "label3") for p, c in parts_jd.items()}
    stats["datasets"]["JD_review"] = rep_jd
    print("[jd]     raw %d | null %d | blank %d | template %d | dup %d | bad_rating %d | kept %d"
          % (rep_jd["raw_rows"], rep_jd["dropped_null"], rep_jd["dropped_blank"],
             rep_jd["template_removed"], rep_jd["dedupe_removed"], bad, rep_jd["kept_rows"]))

    # ------------------------------------------------------------------ checks
    print("-" * 78)
    worst = 0.0
    stats["checks"]["split_overlap"] = {}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        count, rate = overlap(parts[a]["text"], parts[b]["text"])
        stats["checks"]["split_overlap"]["%s_%s" % (a, b)] = {"count": count, "rate": rate}
        worst = max(worst, rate)
        print("[check] %s/%s overlap %d  rate %.6f" % (a, b, count, rate))
    for name, frame_x in cross.items():
        count, rate = overlap(parts["train"]["text"], frame_x["text"])
        stats["checks"]["%s_vs_train" % name] = {"count": count, "rate": rate}
        print("[check] %s (full copy) vs train overlap %d  rate %.6f" % (name, count, rate))

    stats["checks"]["cross_heldout"] = {}
    expected = {"chsenticorp": (2202, 2322), "waimai": (11750, 12050)}
    for name, held in heldout.items():
        hcount, _ = overlap(parts["train"]["text"], held["text"])
        stats["checks"]["cross_heldout"][name] = {
            "file": "cross_heldout_%s.csv" % name,
            "rows": int(len(held)),
            "overlap_with_train": hcount,
        }
        lo, hi = expected.get(name, (0, 10 ** 9))
        ok_rows = lo <= len(held) <= hi
        ok_overlap = hcount == 0
        print("[assert] cross_heldout_%s rows %d in [%d, %d] ... %s"
              % (name, len(held), lo, hi, "OK" if ok_rows else "FAIL"))
        print("[assert] cross_heldout_%s vs split_train overlap %d ... %s"
              % (name, hcount, "OK" if ok_overlap else "FAIL"))
        if not (ok_rows and ok_overlap):
            print("[FATAL] cross_heldout check failed for %s" % name, file=sys.stderr)
            raise SystemExit(1)
    if args.keep_overlap:
        print("[info]  --keep-overlap: no cross_heldout_*.csv written, row/overlap asserts skipped")

    if worst > 0:
        print("[FATAL] split overlap not zero (worst rate %.6f); aborting" % worst, file=sys.stderr)
        raise SystemExit(1)

    print("-" * 78)
    for part in ("train", "dev", "test"):
        d = rep["split_detail"][part]
        print("[split] %-5s %5d rows  label %s  trunc(token) %.2f%%"
              % (part, d["rows"], d["labels"]["counts"],
                 (d.get("trunc_rate_token") or 0.0) * 100))
    for part in ("train", "dev", "test"):
        d = rep_jd["split_detail"][part]
        print("[jd]    %-5s %5d rows  label3 %s" % (part, d["rows"], d["labels"]["counts"]))

    for p in sorted(OUT_DIR.glob("*")):
        if p.name != "stats.json":
            stats["files"][p.name] = {"bytes": p.stat().st_size}
    out_json = OUT_DIR / "stats.json"
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=True), encoding="utf-8")
    stats["files"][out_json.name] = {"bytes": out_json.stat().st_size}
    out_json.write_text(json.dumps(stats, indent=2, ensure_ascii=True), encoding="utf-8")
    print("-" * 78)
    print("[ok] splits disjoint, max rate %.6f" % worst)
    print("[ok] stats -> %s" % out_json.relative_to(ROOT))
    print("[ok] %d files in %s" % (len(stats["files"]), OUT_DIR.relative_to(ROOT)))
    print("[done] \u4efb\u52a1 1 \u8017\u65f6 %.1f \u79d2" % (time.perf_counter() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
