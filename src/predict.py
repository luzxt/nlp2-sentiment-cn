"""Inference wrapper for the trained sentiment checkpoints (round 9).

The model structure is recovered from the checkpoint itself, not from
caller arguments:

    - state_dict shapes give model family, embed_dim, hidden_dim, attention
    - the embedded meta gives num_classes / max_len / label_names
    - <stem>.config.json next to the checkpoint (weights/*.config.json, written by
      scripts/build_registry.py) or runs/<name>/config.json names the vocab
    - otherwise the vocab is matched by exact size under data/processed/

Contract:

    predictor = SentimentPredictor("weights/sentiment_bilstm.pt")
    rows = predictor.predict(["good", "bad"])        # list[dict], batch 1..32+

Each row is {text, label, label_name, confidence, probs, tokens, weights}.
weights is None when the checkpoint has no attention block.

CLI (one ASCII-safe JSON line per input):

    python -m src.predict ^
        --weights weights\sentiment_bilstm.pt --text "good"

Pure ASCII source.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import logging  # noqa: E402

try:  # keep stderr clean when jieba builds its dictionary
    import jieba as _jieba

    _jieba.setLogLevel(logging.ERROR)
except Exception:  # jieba is only needed for word-level vocabularies
    pass

import torch  # noqa: E402

from src.models import BiLSTM, TextCNN  # noqa: E402
from src.vocab import VARIANTS, CharVocab  # noqa: E402

DEFAULT_MAX_LEN = 256
MAX_BATCH = 32
DEFAULT_LABELS = {2: ["neg", "pos"], 3: ["neg", "neu", "pos"]}


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _split_labels(value, num_classes):
    """meta stores label_names as a list; configs store a 'neg,pos' string."""
    if isinstance(value, str):
        names = [part.strip() for part in value.split(",") if part.strip()]
        if names:
            return names
    if isinstance(value, (list, tuple)) and len(value) == num_classes:
        return [str(v) for v in value]
    if num_classes in DEFAULT_LABELS:
        return list(DEFAULT_LABELS[num_classes])
    return ["class%d" % i for i in range(num_classes)]


def _resolve_config(weights_path: Path):
    """Return (config dict, path) from a sidecar, the folder, or its parent.

    Order: <stem>.config.json next to the checkpoint (shipped with weights/),
    then config.json in the same folder (runs/<name>/config.json), then one
    level up.
    """
    sidecar = weights_path.with_name(weights_path.stem + ".config.json")
    if sidecar.is_file():
        return _read_json(sidecar), sidecar
    for folder in (weights_path.parent, weights_path.parent.parent):
        candidate = folder / "config.json"
        if candidate.is_file():
            return _read_json(candidate), candidate
    return {}, None


def _resolve_vocab(weights_path: Path, config: dict, vocab_size: int, num_classes: int):
    """Find the vocab whose size equals the embedding rows of the checkpoint."""
    raw = config.get("vocab")
    tried = []
    if raw:
        name = str(raw)
        if name in VARIANTS:
            path = _ROOT / "data" / "processed" / VARIANTS[name]["file"]
        else:
            path = Path(name.replace("\\", "/"))
            if not path.is_absolute():
                path = _ROOT / path
        tried.append(str(path))
        if path.is_file():
            vocab = CharVocab.load(path)
            if len(vocab) != vocab_size:
                raise ValueError(
                    "vocab %s has size %d but checkpoint embedding has %d rows"
                    % (path, len(vocab), vocab_size))
            return vocab, path

    matches = []
    for path in sorted((_ROOT / "data" / "processed").glob("vocab_*.json")):
        vocab = CharVocab.load(path)
        if len(vocab) == vocab_size:
            matches.append((path, vocab))
    if len(matches) == 1:
        return matches[0][1], matches[0][0]
    if not matches:
        raise ValueError(
            "no vocab under data/processed matches size %d (config %s tried %s)"
            % (vocab_size, weights_path, tried))
    preferred = "vocab_word_jd.json" if num_classes == 3 else "vocab_word.json"
    for path, vocab in matches:
        if path.name == preferred:
            return vocab, path
    return matches[0][1], matches[0][0]


class SentimentPredictor:
    """Load one checkpoint and run batched inference on raw texts."""

    def __init__(self, weights_path, device: str = "auto"):
        self.weights_path = Path(weights_path)
        if not self.weights_path.is_file():
            raise FileNotFoundError("checkpoint not found: %s" % self.weights_path)

        checkpoint = torch.load(self.weights_path, map_location="cpu",
                                weights_only=False)
        if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
            raise ValueError("checkpoint must be a dict with a 'state_dict' key")
        state = checkpoint["state_dict"]
        meta = checkpoint.get("meta") or {}
        config, config_path = _resolve_config(self.weights_path)

        self.meta = dict(meta)
        self.config_path = config_path
        self.model_name = str(meta.get("model_name") or (
            "bilstm" if any(k.startswith("lstm.") for k in state) else "textcnn"))
        self.num_classes = int(meta.get("num_classes") or state["fc.bias"].numel())
        self.max_len = int(meta.get("max_len") or config.get("max_len") or DEFAULT_MAX_LEN)
        self.attention = "attn.weight" in state
        self.embed_dim = int(state["embedding.weight"].shape[1])
        vocab_size = int(state["embedding.weight"].shape[0])
        self.labels = _split_labels(meta.get("label_names"), self.num_classes)

        self.vocab, self.vocab_path = _resolve_vocab(
            self.weights_path, config, vocab_size, self.num_classes)

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if self.model_name == "bilstm":
            hidden_dim = int(state["lstm.weight_hh_l0"].shape[1])
            self.model = BiLSTM(vocab_size, num_classes=self.num_classes,
                                embed_dim=self.embed_dim, hidden_dim=hidden_dim,
                                attention=self.attention)
        elif self.model_name == "textcnn":
            kernels = tuple(int(state["convs.%d.weight" % i].shape[2])
                            for i in range(sum(1 for k in state if k.startswith("convs.") and k.endswith(".weight"))))
            filters = int(state["convs.0.weight"].shape[0])
            self.model = TextCNN(vocab_size, num_classes=self.num_classes,
                                 embed_dim=self.embed_dim, num_filters=filters,
                                 kernels=kernels)
        else:
            raise ValueError("unsupported model family %r" % self.model_name)

        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    # ---------------------------------------------------------------- helpers
    def _encode(self, texts):
        rows = [self.vocab.encode(text, self.max_len) for text in texts]
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def info(self) -> dict:
        return {
            "weights": str(self.weights_path),
            "model": self.model_name,
            "num_classes": self.num_classes,
            "labels": list(self.labels),
            "max_len": self.max_len,
            "attention": self.attention,
            "embed_dim": self.embed_dim,
            "vocab": str(self.vocab_path),
            "vocab_size": len(self.vocab),
            "device": str(self.device),
        }

    # ---------------------------------------------------------------- predict
    @torch.inference_mode()
    def predict(self, texts) -> list:
        """Predict a list of raw strings; batches internally to MAX_BATCH."""
        if isinstance(texts, str):
            texts = [texts]
        texts = ["" if t is None else str(t) for t in texts]
        if not texts:
            return []

        rows = []
        for start in range(0, len(texts), MAX_BATCH):
            chunk = texts[start:start + MAX_BATCH]
            ids = self._encode(chunk)
            if self.attention:
                logits, attn = self.model(ids, return_attn=True)
            else:
                logits, attn = self.model(ids), None
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            weights = None if attn is None else attn.float().cpu()

            for offset, text in enumerate(chunk):
                tokens = self.vocab.tokenize(text)[: self.max_len]
                prob_row = [float(v) for v in probs[offset]]
                label = int(max(range(self.num_classes), key=lambda i: prob_row[i]))
                row = {
                    "text": text,
                    "label": label,
                    "label_name": self.labels[label],
                    "confidence": round(prob_row[label], 6),
                    "probs": [round(v, 6) for v in prob_row],
                    "tokens": tokens,
                    "weights": None,
                }
                if weights is not None:
                    row["weights"] = [round(float(v), 6)
                                      for v in weights[offset, : len(tokens)]]
                rows.append(row)
        return rows

    def predict_one(self, text: str) -> dict:
        return self.predict([text])[0]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Batch/one-shot inference for a saved sentiment checkpoint")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--text", action="append", default=None,
                        help="text to score; repeat the flag for several texts")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--show-info", action="store_true")
    args = parser.parse_args(argv)

    predictor = SentimentPredictor(args.weights, device=args.device)
    if args.show_info:
        print(json.dumps(predictor.info(), ensure_ascii=True))
        return 0

    texts = args.text
    if not texts:
        texts = [line.strip() for line in sys.stdin if line.strip()]
    for row in predictor.predict(texts):
        print(json.dumps(row, ensure_ascii=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
