# -*- coding: utf-8 -*-
"""
fetch_data.py —— 数据集下载器(只做取数,不做清洗/建模)

背景:
    GitHub 直连在这台机器上不可用(443 超时 + schannel 凭证错误),
    HuggingFace 主站也不可达,因此统一走国内镜像 hf-mirror.com。

用法:
    python scripts/fetch_data.py            # 下载全部
    python scripts/fetch_data.py --check    # 只检查本地已有文件

产物:
    data/raw/<数据集名>/<原始文件>
    data/raw/SOURCES.md                     # 来源、URL、大小、sha256 台账
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
import time
import urllib.request

MIRROR = "https://hf-mirror.com/datasets"

# (数据集名, 仓库内路径, 本地文件名, 一句话说明)
SOURCES = [
    (
        "online_shopping_10_cats",
        "dirtycomputer/online_shopping_10_cats/resolve/main/online_shopping_10_cats.csv",
        "online_shopping_10_cats.csv",
        "中文电商评论 10 品类,二分类情感(1 正 / 0 负),约 6.3 万条",
    ),
    (
        "ChnSentiCorp_htl_all",
        "dirtycomputer/ChnSentiCorp_htl_all/resolve/main/ChnSentiCorp_htl_all.csv",
        "ChnSentiCorp_htl_all.csv",
        "谭松波酒店评论(ChnSentiCorp),二分类,约 7.8 千条",
    ),
    (
        "waimai_10k",
        "dirtycomputer/waimai_10k/resolve/main/waimai_10k.csv",
        "waimai_10k.csv",
        "外卖平台评价,二分类,约 1.2 万条,短文本",
    ),
    (
        "JD_review",
        "dirtycomputer/JD_review/resolve/main/JD_review.csv",
        "JD_review.csv",
        "京东商品评论(疑似带星级),用于五星细粒度拓展,字段待体检确认",
    ),
]

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
CHUNK = 1 << 16


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(CHUNK), b""):
            h.update(blk)
    return h.hexdigest()


def download(url: str, dest: str) -> int:
    """流式下载,先写 .part 再改名,避免中断留下半截文件。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        last = 0.0
        while True:
            blk = r.read(CHUNK)
            if not blk:
                break
            f.write(blk)
            got += len(blk)
            if time.time() - last > 1.0:
                last = time.time()
                pct = (got / total * 100) if total else 0.0
                print("    %.1f%%  %.2f/%.2f MB" % (pct, got / 1048576, total / 1048576))
    os.replace(tmp, dest)
    print("    done in %.1fs" % (time.time() - t0))
    return got


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只检查本地文件,不下载")
    args = ap.parse_args()

    rows = []
    for name, repo_path, fname, desc in SOURCES:
        d = os.path.join(RAW, name)
        dest = os.path.join(d, fname)
        url = "%s/%s" % (MIRROR, repo_path)
        print("[%s]" % name)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            size = os.path.getsize(dest)
            print("    exists, %.2f MB" % (size / 1048576))
        elif args.check:
            print("    MISSING")
            rows.append((name, fname, desc, url, "-", "-"))
            continue
        else:
            try:
                size = download(url, dest)
            except Exception as e:  # 网络问题不静默,记录后继续下一个
                print("    FAILED: %s: %s" % (type(e).__name__, e))
                rows.append((name, fname, desc, url, "FAILED", "-"))
                continue
        rows.append((name, fname, desc, url, "%.2f MB" % (size / 1048576), sha256_of(dest)[:16]))

    if not args.check:
        lines = [
            "# 数据来源台账",
            "",
            "下载方式: `python scripts/fetch_data.py`(经 hf-mirror.com 镜像;GitHub/HuggingFace 主站本机不可达)",
            "",
            "| 数据集 | 文件 | 说明 | 大小 | sha256(前16位) |",
            "|---|---|---|---|---|",
        ]
        for name, fname, desc, url, size, h in rows:
            lines.append("| %s | %s | %s | %s | %s |" % (name, fname, desc, size, h))
        lines += ["", "## 原始 URL", ""]
        for name, fname, desc, url, size, h in rows:
            lines.append("- %s: %s" % (name, url))
        with open(os.path.join(RAW, "SOURCES.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print("\nledger -> data/raw/SOURCES.md")

    print("\nsummary:")
    for name, fname, desc, url, size, h in rows:
        print("  %-26s %-10s %s" % (name, size, h))
    return 0


if __name__ == "__main__":
    sys.exit(main())
