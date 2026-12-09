"""Datasets, dynamic-padding collate_fn and DataLoader helpers.

Batches are padded to the longest sequence **inside the batch**, never to
max_len, so short batches stay cheap.

Pure ASCII source.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

PAD_ID = 0


def read_split(path, label_col: str = "label"):
    """Read a processed split csv -> (texts, labels).

    label_col defaults to "label" (the 10-cats binary splits); the JD 3-class
    splits carry their label in "label3", so the column name is a parameter.
    """
    frame = pd.read_csv(path, dtype={"source": str, "text": str}, encoding="utf-8")
    frame = frame.dropna(subset=["text"])
    texts = frame["text"].astype(str).tolist()
    labels = frame[label_col].astype(int).tolist()
    return texts, labels


class ReviewDataset(Dataset):
    """Holds encoded id sequences; padding happens in collate_fn."""

    def __init__(self, texts, labels, vocab, max_len: int = 256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.max_len = int(max_len)
        # word mode: jieba once per text, not once per epoch
        self.cache = None
        if getattr(vocab, "mode", "char") == "word":
            self.cache = [vocab.tokenize(t) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index):
        if self.cache is not None:
            ids = self.vocab.encode_tokens(self.cache[index], self.max_len, pad=False)
        else:
            ids = self.vocab.encode(self.texts[index], self.max_len, pad=False)
        if not ids:  # empty review -> a single <pad> keeps Conv1d happy
            ids = [PAD_ID]
        return torch.tensor(ids, dtype=torch.long), int(self.labels[index])


def collate_fn(batch):
    """Pad to the longest sequence in this batch."""
    seqs, labels = zip(*batch)
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for row, seq in enumerate(seqs):
        ids[row, : len(seq)] = seq
    return ids, torch.tensor(labels, dtype=torch.long)


def make_dataset(csv_path, vocab, max_len: int = 256, label_col: str = "label") -> ReviewDataset:
    texts, labels = read_split(csv_path, label_col=label_col)
    return ReviewDataset(texts, labels, vocab, max_len=max_len)


def make_loader(csv_path, vocab, max_len: int = 256, batch_size: int = 64,
                shuffle: bool = False, num_workers: int = 0,
                label_col: str = "label") -> DataLoader:
    dataset = make_dataset(csv_path, vocab, max_len=max_len, label_col=label_col)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,   # Windows: must stay 0
        collate_fn=collate_fn,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
