"""Train word2vec on split_train.csv only (no dev/test leakage).

gensim 4.3.3 is ABI-incompatible with numpy 2.x, so this script runs against the
isolated interpreter libs in _pylibs (numpy 1.26.4 + gensim 4.3.3). That is why
it reads the csv with the stdlib instead of pandas: pandas 3.1.1 is built for
numpy 2 and would not import next to numpy 1.26.

Saves the gensim model and a plain-text vector file ("word v1 v2 ...") that
src/models.py can load without gensim.

Pure ASCII source.

Usage:
    python scripts\train_word2vec.py
"""

from __future__ import annotations

import csv
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PYLIBS = ROOT / "_pylibs"
if _PYLIBS.is_dir() and str(_PYLIBS) not in sys.path:
    sys.path.insert(0, str(_PYLIBS))

import numpy as np

PROCESSED = ROOT / "data" / "processed"
OUT_MODEL = PROCESSED / "w2v_100d.model"
OUT_TEXT = PROCESSED / "w2v_100d.txt"
MIN_TOKEN_LEN = 2
VOCAB_MIN_FREQ = 3

PARAMS = dict(vector_size=100, window=5, min_count=3, sg=1, negative=5,
              epochs=8, workers=4, seed=42)


def read_texts(path):
    texts = []
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = row.get("text")
            if text:
                texts.append(text)
    return texts


def main() -> int:
    import gensim
    from gensim.models import Word2Vec
    import jieba

    jieba.setLogLevel(logging.ERROR)
    print("[env] numpy %s  gensim %s  (%s)" % (np.__version__, gensim.__version__, _PYLIBS.name))
    started = time.time()

    texts = read_texts(PROCESSED / "split_train.csv")
    corpus = []
    for text in texts:
        corpus.append([tok for tok in jieba.lcut(text) if len(tok) >= MIN_TOKEN_LEN])
    n_tokens = sum(len(s) for s in corpus)
    print("[corpus] %d train docs, %d tokens (len>=%d) in %.1fs"
          % (len(corpus), n_tokens, MIN_TOKEN_LEN, time.time() - started))

    t0 = time.time()
    model = Word2Vec(corpus, **PARAMS)
    train_sec = time.time() - t0
    print("[w2v] params %s" % json.dumps(PARAMS, sort_keys=True))
    print("[w2v] trained %d vectors in %.1fs" % (len(model.wv), train_sec))

    model.save(str(OUT_MODEL))
    keys = list(model.wv.index_to_key)
    with open(OUT_TEXT, "w", encoding="utf-8", newline="\n") as handle:
        for word in keys:
            vec = model.wv[word]
            handle.write(word + " " + " ".join("%.6f" % float(x) for x in vec) + "\n")
    print("[w2v] saved %s (%.1f MB) and %s (%.1f MB)"
          % (OUT_MODEL.name, OUT_MODEL.stat().st_size / 2 ** 20,
             OUT_TEXT.name, OUT_TEXT.stat().st_size / 2 ** 20))

    counts = {}
    for sent in corpus:
        for tok in sent:
            counts[tok] = counts.get(tok, 0) + 1
    vocab = {tok for tok, c in counts.items() if c >= VOCAB_MIN_FREQ}
    hit = vocab & set(keys)
    print("[cover] train vocab(min_freq=%d) %d  w2v vocab %d  intersection %d (%.1f%%)"
          % (VOCAB_MIN_FREQ, len(vocab), len(keys), len(hit), 100.0 * len(hit) / max(len(vocab), 1)))
    print("[cover] missing examples %s" % json.dumps(sorted(vocab - set(keys))[:5], ensure_ascii=True))
    print("[done] task 1 total %.1fs" % (time.time() - started))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
