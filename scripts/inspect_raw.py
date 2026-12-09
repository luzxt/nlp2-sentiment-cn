# -*- coding: utf-8 -*-
"""
inspect_raw.py —— 原始数据体检(只读数,不写 processed)

输出:
    控制台: ASCII 摘要(行数/列名/标签分布/长度分位数/重复率)
    data/raw/INSPECT.md: UTF-8 报告,含每份数据的前 5 条样本原文
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

FILES = [
    ("online_shopping_10_cats", "online_shopping_10_cats.csv",
     dict(label="label", text="review", cat="cat")),
    ("ChnSentiCorp_htl_all", "ChnSentiCorp_htl_all.csv", None),
    ("waimai_10k", "waimai_10k.csv", None),
    ("JD_review", "JD_review.csv", dict(label="rating", text="comment", cat="itemID")),
]

ENCODINGS = ["utf-8-sig", "utf-8", "gb18030", "gbk"]


def load(path: str) -> pd.DataFrame:
    last = None
    for enc in ENCODINGS:
        try:
            df = pd.read_csv(path, encoding=enc)
            print("    encoding=%s" % enc)
            return df
        except UnicodeDecodeError as e:
            last = e
            continue
    raise last  # type: ignore[misc]


def guess_cols(df: pd.DataFrame):
    """猜标签列/文本列/分组列:列名优先,再按取值特征兜底。"""
    cols = list(df.columns)
    lab = next((c for c in cols if str(c).lower() in
                ("label", "sentiment", "score", "star", "stars", "rating")), None)
    txt = next((c for c in cols if str(c).lower() in
                ("review", "text", "content", "comment")), None)
    if txt is None:  # 取平均字符长度最长的文本列
        best, best_len = None, -1
        for c in cols:
            if not pd.api.types.is_numeric_dtype(df[c]):
                m = df[c].astype(str).str.len().mean()
                if m > best_len:
                    best, best_len = c, m
        txt = best
    cat = next((c for c in cols if str(c).lower() in ("cat", "category", "class")), None)
    return lab, txt, cat


def main() -> None:
    out = ["# 原始数据体检报告", ""]
    for name, fname, hint in FILES:
        path = os.path.join(RAW, name, fname)
        print("\n== %s (%.2f MB)" % (name, os.path.getsize(path) / 1048576))
        df = load(path)
        lab, txt, cat = guess_cols(df)
        if hint:
            lab = hint.get("label", lab)
            txt = hint.get("text", txt)
            cat = hint.get("cat", cat)
        print("    shape=%s cols=%s" % (df.shape, list(df.columns)))
        print("    label_col=%s text_col=%s cat_col=%s" % (lab, txt, cat))

        out += ["## %s" % name, "",
                "- 文件: `data/raw/%s/%s`" % (name, fname),
                "- 规模: %d 行 × %d 列" % df.shape,
                "- 列: %s" % ", ".join(map(str, df.columns)),
                "- 标签列: `%s`  文本列: `%s`" % (lab, txt)]

        if lab is not None:
            vc = df[lab].value_counts(dropna=False).sort_index()
            print("    label dist: %s" % dict(vc))
            out += ["- 标签分布: %s" % ", ".join("%s=%d" % (k, v) for k, v in vc.items())]
            if len(vc) > 2:  # 星级 → 三分类映射(>=4 正 / ==3 中 / <=2 负)
                num = pd.to_numeric(df[lab], errors="coerce")
                trio = pd.cut(num, [0, 2, 3, 5], labels=["neg(1-2)", "neu(3)", "pos(4-5)"]).value_counts().sort_index()
                print("    3-class map: %s" % dict(trio))
                out += ["- 三分类映射(1-2 负 / 3 中 / 4-5 正): %s" % ", ".join("%s=%d" % (k, v) for k, v in trio.items())]

        s = df[txt].astype(str) if txt else pd.Series([], dtype=str)
        if len(s):
            L = s.str.len()
            q = L.quantile([0.5, 0.9, 0.99]).round(0).astype(int).to_dict()
            print("    len P50/P90/P99 = %s / %s / %s  max=%d" % (q[0.5], q[0.9], q[0.99], L.max()))
            out += ["- 文本长度 P50/P90/P99/max: %d / %d / %d / %d" % (q[0.5], q[0.9], q[0.99], L.max())]

        dup = int(df.duplicated(subset=[txt]).sum()) if txt else -1
        empty = int((s.str.strip() == "").sum()) if len(s) else -1
        null = int(df.isna().sum().sum())
        print("    exact-dup(text)=%d  empty=%d  null-cells=%d" % (dup, empty, null))
        out += ["- 完全重复文本: %d 条;空文本: %d 条;空值单元: %d 个" % (dup, empty, null)]

        if cat is not None and df[cat].nunique() > 1:
            g = df[cat].value_counts()
            print("    %s: %d 类, top5 %s" % (cat, len(g), dict(g.head(5))))
            out += ["- `%s` 分组: %d 类 (最大 %d 条 / 最小 %d 条)" % (cat, len(g), g.iloc[0], g.iloc[-1])]

        out += [""]
        if len(df):
            out += ["前 5 条样本:", "", "```"]
            for _, r in df.head(5).iterrows():
                out.append(" | ".join("%s=%s" % (c, str(r[c])[:70]) for c in df.columns))
            out += ["```", ""]

    with open(os.path.join(RAW, "INSPECT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    print("\nreport -> data/raw/INSPECT.md")


if __name__ == "__main__":
    main()
