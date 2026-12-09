"""Model zoo: TextCNN and BiLSTM, with optional pretrained embeddings.

Unified entry point:
    build_model(name, vocab_size, num_classes=2, vocab=None,
                pretrained_path=None, freeze_embed=False,
                attention=False, embed_dim=None)

Pure ASCII source.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
EMBED_DIM = 128


class TextCNN(nn.Module):
    """Embedding -> 3 parallel Conv1d (k=3/4/5) -> global max-pool -> concat -> FC."""

    def __init__(self, vocab_size: int, num_classes: int = 2, embed_dim: int = EMBED_DIM,
                 num_filters: int = 100, kernels=(3, 4, 5), dropout: float = 0.2,
                 padding_idx: int = PAD_ID):
        super().__init__()
        self.kernels = tuple(kernels)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        with torch.no_grad():
            self.embedding.weight[padding_idx].fill_(0.0)
        self.embed_dropout = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embed_dim, num_filters, kernel_size=k) for k in self.kernels]
        )
        for conv in self.convs:
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(num_filters * len(self.kernels), num_classes)

    def forward(self, ids):
        # ids: (B, L)
        x = self.embed_dropout(self.embedding(ids))          # (B, L, E)
        x = x.transpose(1, 2)                                 # (B, E, L)
        shortest = min(self.kernels)
        if x.size(2) < shortest:                              # pad very short batches
            x = F.pad(x, (0, shortest - x.size(2)))
        feats = [torch.relu(conv(x)).max(dim=2).values for conv in self.convs]
        hidden = torch.cat(feats, dim=1)                      # (B, 3*F)
        return self.fc(self.dropout(hidden))


class BiLSTM(nn.Module):
    """Bidirectional LSTM: last hidden states concat with pooling -> FC.

    Pooling is max-over-time by default (attention=False, byte-identical to the
    pre-attention release), or additive attention when attention=True:

        score_t = v^T tanh(h_t) + b,   a_t = softmax_t(score_t) over real tokens
        pooled  = sum_t a_t * h_t

    The projection W is fixed to the identity so the block costs exactly
    2*hidden + 1 parameters (257 at hidden=128); a free W would add (2H)^2.

    forward output = [h_last_fwd ; h_last_bwd ; pooled]  -> (B, 4H)
    """

    def __init__(self, vocab_size: int, num_classes: int = 2, embed_dim: int = EMBED_DIM,
                 hidden_dim: int = 128, num_layers: int = 1, dropout: float = 0.2,
                 padding_idx: int = PAD_ID, attention: bool = False):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.attention = bool(attention)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=padding_idx)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.1)
        with torch.no_grad():
            self.embedding.weight[padding_idx].fill_(0.0)
        self.embed_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(hidden_dim * 4, num_classes)
        self.attn = None
        if self.attention:
            self.attn = nn.Linear(hidden_dim * 2, 1, bias=True)
        self.attn_params = (sum(p.numel() for p in self.attn.parameters())
                            if self.attention else 0)

    def forward(self, ids, lengths=None, return_attn: bool = False):
        if return_attn and not self.attention:
            raise ValueError("return_attn=True requires attention=True")
        x = self.embed_dropout(self.embedding(ids))
        out, _ = self.lstm(x)                                 # (B, L, 2H)
        attn = None
        if not self.attention:
            pooled = out.max(dim=1).values                    # (B, 2H) legacy path
        else:
            scores = self.attn(torch.tanh(out)).squeeze(-1)   # (B, L)
            mask = ids.ne(PAD_ID)                             # (B, L) True = real token
            scores = scores.masked_fill(~mask, float("-inf"))
            empty = ~mask.any(dim=1)
            if bool(empty.any()):
                scores = torch.where(empty.unsqueeze(1), torch.zeros_like(scores), scores)
            attn = torch.softmax(scores, dim=1)
            pooled = torch.bmm(attn.unsqueeze(1), out).squeeze(1)   # (B, 2H)
        last = torch.cat([out[:, -1, : self.hidden_dim], out[:, 0, self.hidden_dim:]], dim=1)
        hidden = torch.cat([last, pooled], dim=1)             # (B, 4H)
        logits = self.fc(self.dropout(hidden))
        if return_attn:
            return logits, attn
        return logits


_MODELS = {"textcnn": TextCNN, "bilstm": BiLSTM}


def load_pretrained(path):
    """Read 'word v1 v2 ...' text file -> ({word: list of floats}, dim)."""
    vectors, dim = {}, None
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            parts = line.rstrip("\n").split(" ")
            if len(parts) < 3:
                continue
            values = [float(x) for x in parts[1:]]
            if dim is None:
                dim = len(values)
            if len(values) != dim:
                continue
            vectors[parts[0]] = values
    if dim is None:
        raise ValueError("no vectors parsed from %s" % path)
    return vectors, dim


def init_embedding(model, vocab, vectors, embed_dim: int, freeze: bool = False) -> int:
    """Copy pretrained rows into model.embedding; misses keep N(0, 0.1). Returns hits."""
    hits = 0
    weight = model.embedding.weight
    with torch.no_grad():
        weight.normal_(mean=0.0, std=0.1)
        for index, token in enumerate(vocab.itos):
            vec = vectors.get(token)
            if vec is None:
                continue
            weight[index] = torch.tensor(vec, dtype=weight.dtype)
            hits += 1
        weight[PAD_ID].fill_(0.0)
    if freeze:
        model.embedding.weight.requires_grad_(False)
    return hits


def build_model(name: str, vocab_size: int, num_classes: int = 2, vocab=None,
                pretrained_path=None, freeze_embed: bool = False,
                attention: bool = False, embed_dim: int = None) -> nn.Module:
    key = name.lower()
    if key not in _MODELS:
        raise ValueError("unknown model %r, expected one of %s" % (name, sorted(_MODELS)))
    target_dim = int(embed_dim) if embed_dim else EMBED_DIM
    vectors = None
    if pretrained_path:
        vectors, file_dim = load_pretrained(pretrained_path)
        target_dim = int(embed_dim) if embed_dim else file_dim
        if target_dim > file_dim:
            raise ValueError("embed_dim %d exceeds pretrained dim %d" % (target_dim, file_dim))
        if target_dim < file_dim:
            vectors = {word: vec[:target_dim] for word, vec in vectors.items()}
            print("[embed] truncate pretrained %d -> %d dims" % (file_dim, target_dim))
    kwargs = {"attention": bool(attention)} if key == "bilstm" else {}
    model = _MODELS[key](vocab_size=vocab_size, num_classes=num_classes,
                         embed_dim=target_dim, **kwargs)
    if vectors is not None:
        hits = init_embedding(model, vocab, vectors, target_dim, freeze=freeze_embed)
        print("[embed] pretrained %s dim %d  hit %d / vocab %d = %.1f%%  freeze %s"
              % (pretrained_path, target_dim, hits, len(vocab),
                 100.0 * hits / max(len(vocab), 1), freeze_embed))
    if key == "bilstm" and model.attention:
        print("[attn] additive attention +%d params (v %d + bias 1, W fixed to identity)"
              % (model.attn_params, 2 * model.hidden_dim))
    return model
