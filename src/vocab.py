"""Vocabulary for the review classifier: char mode (default) and word mode.

Built from split_train.csv only (no dev/test leakage). Special ids:
<pad>=0, <unk>=1. Saved as JSON: {"itos": [...], "min_freq": N, "mode": "char"}.

char mode is the original behaviour and is kept byte-for-byte equivalent.
word mode tokenises with jieba.lcut and uses min_freq=3 by default.

Pure ASCII source.

Usage:
    python -m src.vocab --mode char
    python -m src.vocab --mode word
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_ID = 0
UNK_ID = 1

_ROOT = Path(__file__).resolve().parents[1]

VARIANTS = {
    "char": {"min_freq": 2, "file": "vocab_char.json"},
    "word": {"min_freq": 3, "file": "vocab_word.json"},
}


def chars(text: str) -> list:
    """Split a string into characters (the token unit of the char model)."""
    return list(str(text))


def words(text: str) -> list:
    """Split a string into jieba words (the token unit of the word model)."""
    import jieba

    return jieba.lcut(str(text))


class CharVocab:
    """Token vocabulary: index 0 is <pad>, index 1 is <unk>.

    mode="char" -> one token per character (original behaviour)
    mode="word" -> one token per jieba word
    """

    def __init__(self, itos, min_freq: int = 2, mode: str = "char"):
        self.itos = list(itos)
        self.min_freq = int(min_freq)
        self.mode = str(mode)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, tok: str) -> bool:
        return tok in self.stoi

    def tokenize(self, text: str) -> list:
        """Split one text into tokens according to this vocabulary's mode."""
        if self.mode == "word":
            return words(text)
        return chars(text)

    @classmethod
    def build(cls, texts, min_freq: int = 2, mode: str = "char") -> "CharVocab":
        """Count tokens over the given texts, keep those with freq >= min_freq."""
        split = words if mode == "word" else chars
        counts = {}
        for text in texts:
            for tok in split(text):
                counts[tok] = counts.get(tok, 0) + 1
        kept = [(tok, n) for tok, n in counts.items() if n >= min_freq]
        kept.sort(key=lambda item: (-item[1], item[0]))
        itos = [PAD_TOKEN, UNK_TOKEN] + [tok for tok, _ in kept]
        return cls(itos, min_freq=min_freq, mode=mode)

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"itos": self.itos, "min_freq": self.min_freq, "mode": self.mode}
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path) -> "CharVocab":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload["itos"], min_freq=payload.get("min_freq", 2),
                   mode=payload.get("mode", "char"))

    def encode_tokens(self, tokens, max_len: int, pad: bool = True) -> list:
        """Map an already tokenised sequence to ids, truncating to max_len."""
        ids = [self.stoi.get(tok, UNK_ID) for tok in list(tokens)[:max_len]]
        if pad:
            ids = ids + [PAD_ID] * (max_len - len(ids))
        return ids

    def encode(self, text: str, max_len: int, pad: bool = True) -> list:
        """Map text to ids, truncating to max_len.

        pad=True  -> exactly max_len ids (padding with PAD_ID)
        pad=False -> variable length ids; the caller pads per batch in collate_fn
        """
        return self.encode_tokens(self.tokenize(text), max_len, pad=pad)

    def oov_rate(self, texts) -> float:
        """Fraction of tokens that fall back to <unk>."""
        total = hit = 0
        for text in texts:
            for tok in self.tokenize(text):
                total += 1
                if tok not in self.stoi:
                    hit += 1
        return hit / total if total else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a vocabulary from split_train.csv")
    parser.add_argument("--mode", default="char", choices=sorted(VARIANTS))
    parser.add_argument("--train", default=str(_ROOT / "data" / "processed" / "split_train.csv"))
    parser.add_argument("--dev", default=str(_ROOT / "data" / "processed" / "split_dev.csv"))
    parser.add_argument("--test", default=str(_ROOT / "data" / "processed" / "split_test.csv"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--min_freq", type=int, default=None)
    args = parser.parse_args()

    import pandas as pd

    default = VARIANTS[args.mode]
    out = Path(args.out) if args.out else (_ROOT / "data" / "processed" / default["file"])
    min_freq = default["min_freq"] if args.min_freq is None else args.min_freq

    train = pd.read_csv(args.train, dtype=str, encoding="utf-8")["text"].tolist()
    dev = pd.read_csv(args.dev, dtype=str, encoding="utf-8")["text"].tolist()
    test = pd.read_csv(args.test, dtype=str, encoding="utf-8")["text"].tolist()

    vocab = CharVocab.build(train, min_freq=min_freq, mode=args.mode)
    path = vocab.save(out)
    print("[vocab] mode %s built from %d train docs, min_freq=%d"
          % (args.mode, len(train), min_freq))
    print("[vocab] size %d  (pad=0, unk=1, tokens=%d)" % (len(vocab), len(vocab) - 2))
    print("[vocab] oov dev %.4f  test %.4f  (by token)"
          % (vocab.oov_rate(dev), vocab.oov_rate(test)))
    print("[vocab] saved %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
