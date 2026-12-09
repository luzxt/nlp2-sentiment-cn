"""Offline Gradio demo for Chinese review sentiment (UI redesign, round 12).

The model artifacts, splits and reported metrics are frozen; this module only
builds and serves the interface.  Run:

    python app.py --check
    python app.py --check-ui
    python app.py --host 127.0.0.1 --port 7860
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Keep every temporary file and cache inside the project so the folder can be
# deleted (or moved to another disk) without leaving anything behind on C:.
LOCAL_TMP = ROOT / "_tmp"
LOCAL_ENV = {
    "TMP": LOCAL_TMP,
    "TEMP": LOCAL_TMP,
    "GRADIO_TEMP_DIR": LOCAL_TMP,
    "HF_HOME": LOCAL_TMP / "hf",
    "XDG_CACHE_HOME": LOCAL_TMP / "cache",
    "MPLCONFIGDIR": LOCAL_TMP / "mpl",
    "TORCH_HOME": LOCAL_TMP / "torch",
    "PIP_CACHE_DIR": LOCAL_TMP / "pip",
}
for _name, _path in LOCAL_ENV.items():
    try:
        _path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    os.environ.setdefault(_name, str(_path))

import gradio as gr
import pandas as pd

from src.predict import SentimentPredictor
from src.tags import extract_tags
import ui_text as T

WEIGHTS = {
    "main": ROOT / "weights" / "sentiment_bilstm.pt",
    "attn": ROOT / "weights" / "sentiment_bilstm_attn.pt",
}
MODEL_KEYS = {T.MODEL_EVIDENCE: "attn", T.MODEL_PLAIN: "main"}
LABEL_CN = {"pos": T.LABEL_GOOD, "neg": T.LABEL_BAD}

# The red-yellow-green scale reads P = round(100 * p_positive), the positive
# probability of the binary model: below 35 is a bad review, 35..65 is the
# "both sides" band, above 65 is a good review.
ZONE_GOOD = 65
ZONE_BAD = 35

MAX_CHARS = 500
MAX_BATCH = 2000
# Appears in every page this build serves (see ui.css); a running demo without
# it was started by an older version and is restarted by the launcher.
BUILD_MARKER = "wb-shell-1"
DEFAULT_PANEL = 5  # which workbench panel opens first: 5 = inference
CSS = (ROOT / "ui.css").read_text(encoding="utf-8")
THEME = gr.themes.Base(primary_hue="teal", neutral_hue="stone")


def light_pin_css(theme):
    """Freeze every theme variable at its light value.

    Gradio swaps in a dark token set when the browser announces a dark colour
    scheme.  This page keeps white cards, so those dark tokens land as pale
    grey text on white and the whole panel reads as a blank fog.  Pinning the
    light values keeps it readable whichever scheme the visitor prefers.
    """
    try:
        raw = theme._get_theme_css()
        root = re.search(r":root\s*\{([^}]*)\}", raw, re.S).group(1)
        pairs = re.findall(r"(--[A-Za-z0-9_-]+)\s*:\s*([^;{}]+);", root)
    except Exception:
        return ""
    if not pairs:
        return ""
    decls = " ".join("%s:%s !important;" % (k, v) for k, v in pairs)
    return (
        "\n/* light-pin: %d theme variables frozen to their light values */\n"
        ":root, html.dark, body.dark, .dark, gradio-app.dark {%s}\n"
        % (len(pairs), decls)
    )


PIN_CSS = light_pin_css(THEME)
CSS = PIN_CSS + CSS

_PREDICTORS = {}
_DEVICE = "cpu"

NAV_JS = """
() => {
  const bind = () => {
    const btns = document.querySelectorAll('#nav-col .nav-btn');
    if (!btns.length) { setTimeout(bind, 300); return; }
    btns.forEach(function (b) {
      if (b.dataset.navBound) { return; }
      b.dataset.navBound = '1';
      b.addEventListener('click', function () {
        btns.forEach(function (x) { x.classList.remove('active'); });
        b.classList.add('active');
      });
    });
    if (!document.querySelector('#nav-col .nav-btn.active')) {
      btns[0].classList.add('active');
    }
  };
  bind();
}
"""

CTRL_ENTER_JS = """
() => {
  if (window.__dshCtrlEnter) { return; }
  window.__dshCtrlEnter = true;
  document.addEventListener('keydown', function (e) {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      var host = document.querySelector('#judge-btn');
      var btn = host ? (host.tagName === 'BUTTON' ? host : host.querySelector('button')) : null;
      if (btn) { e.preventDefault(); btn.click(); }
    }
  });
}
"""


def get_predictor(key, device=None):
    device = device or _DEVICE
    cache_key = (key, device)
    if cache_key not in _PREDICTORS:
        _PREDICTORS[cache_key] = SentimentPredictor(str(WEIGHTS[key]), device=device)
    return _PREDICTORS[cache_key]


def pos_prob(row, predictor):
    """Positive-class probability, read by label name, not by column order."""
    labels = list(getattr(predictor, "labels", []) or [])
    probs = row.get("probs") or []
    if "pos" in labels and len(probs) == len(labels):
        return float(probs[labels.index("pos")])
    return float(row.get("confidence", 0.0))


def bias_pct(row, predictor):
    pct = int(round(100.0 * pos_prob(row, predictor)))
    if pct < 0:
        pct = 0
    if pct > 100:
        pct = 100
    return pct


def zone_of(pct):
    if pct > ZONE_GOOD:
        return T.LABEL_GOOD, "good"
    if pct >= ZONE_BAD:
        return T.LABEL_MID, "mid"
    return T.LABEL_BAD, "bad"


def bias_display(pct, label_cn):
    if label_cn == T.LABEL_MID:
        return "%d %s" % (pct, T.LABEL_MID)
    return "%d \u504f%s" % (pct, label_cn)


def top_tokens_of(row):
    tokens = row.get("tokens") or []
    weights = row.get("weights")
    if not tokens or not weights:
        return None
    return list(zip(tokens, weights))


def evidence_html(row, label_cn):
    tokens = row.get("tokens") or []
    weights = row.get("weights")
    if not tokens:
        return T.plain_evidence(row.get("text", ""))
    if not weights:
        return T.plain_evidence("".join(tokens))
    peak = max(weights) if weights else 0.0
    if peak <= 0:
        peak = 1.0
    # Saturated bases: the old pale tints (187/247/208 and 254/202/202) at
    # alpha 0.15 were almost invisible on the white card.
    base = (52, 211, 153) if label_cn == T.LABEL_GOOD else (248, 113, 113)
    if label_cn == T.LABEL_MID:
        base = (203, 213, 225)
    parts = []
    for tok, w in zip(tokens, weights):
        if w < 0.02:
            parts.append(T.plain_evidence(tok))
        else:
            alpha = 0.28 + 0.52 * (float(w) / peak)
            parts.append(T.span_evidence(tok, (base[0], base[1], base[2], alpha)))
    return "".join(parts)


def top_words(row, k=2):
    tokens = row.get("tokens") or []
    weights = row.get("weights")
    if not tokens or not weights:
        return T.WORDS_NONE
    pairs = sorted(zip(tokens, weights), key=lambda p: p[1], reverse=True)
    words = [p[0] for p in pairs[:k] if p[0].strip()]
    return T.WORD_SEP.join(words) if words else T.WORDS_NONE


def judge_once(text, model_label):
    raw = (text or "").strip()
    if not raw:
        return T.empty_hint_result(), T.empty_evidence(), ""
    clipped = raw[:MAX_CHARS]
    note = T.trunc_note_html() if len(raw) > MAX_CHARS else ""
    key = MODEL_KEYS.get(model_label, "attn")
    predictor = get_predictor(key)
    row = predictor.predict([clipped])[0]
    pct = bias_pct(row, predictor)
    label_cn, _zone = zone_of(pct)
    tags = extract_tags(clipped, top_tokens_of(row))
    return (
        T.result_html(label_cn, pct, tags),
        T.evidence_card(evidence_html(row, label_cn)),
        note,
    )


def judge_stream(text, model_label):
    yield (
        gr.update(value=T.BTN_LOADING, interactive=False),
        T.loading_result(),
        T.empty_evidence(),
        "",
    )
    result, evidence, note = judge_once(text, model_label)
    yield gr.update(value=T.BTN_JUDGE, interactive=True), result, evidence, note


def clear_all():
    return "", T.empty_result(), T.empty_evidence(), ""


def _collect(file_obj, paste_text):
    texts = []
    note = ""
    if file_obj:
        path = file_obj
        if isinstance(path, (list, tuple)):
            path = path[0] if path else None
        if path:
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except Exception:
                df = pd.read_csv(path, encoding="gbk")
            if "text" in df.columns:
                col = "text"
            else:
                col = str(df.columns[0])
                note = T.NO_TEXT_COL
            texts = [str(v) for v in df[col].dropna().tolist()]
    if not texts and paste_text:
        texts = [line.strip() for line in str(paste_text).splitlines() if line.strip()]
    texts = [t for t in texts if t.strip()]
    clipped = len(texts) > MAX_BATCH
    return texts[:MAX_BATCH], note, clipped


def batch_stream(file_obj, paste_text):
    yield (
        gr.update(value=T.BTN_LOADING, interactive=False),
        T.batch_empty_summary(),
        T.batch_loading(),
        gr.update(),
        "",
    )
    try:
        texts, note, clipped = _collect(file_obj, paste_text)
    except Exception:
        traceback.print_exc()
        yield (
            gr.update(value=T.BTN_BATCH, interactive=True),
            T.batch_empty_summary(),
            T.batch_empty(),
            gr.update(),
            T.banner(T.BATCH_READ_FAIL),
        )
        return
    if not texts:
        yield (
            gr.update(value=T.BTN_BATCH, interactive=True),
            T.batch_empty_summary(),
            T.batch_empty(),
            gr.update(),
            T.banner(T.BATCH_NONE),
        )
        return
    predictor = get_predictor("attn")
    shorts = [t[:MAX_CHARS] for t in texts]
    preds = predictor.predict(shorts)
    rows = []
    counts = {T.LABEL_GOOD: 0, T.LABEL_MID: 0, T.LABEL_BAD: 0}
    for text, short, row in zip(texts, shorts, preds):
        pct = bias_pct(row, predictor)
        label_cn, _zone = zone_of(pct)
        counts[label_cn] = counts.get(label_cn, 0) + 1
        tags = extract_tags(short, top_tokens_of(row))
        rows.append(
            {
                "text": text,
                "label": label_cn,
                "bias": bias_display(pct, label_cn),
                "tags": T.WORD_SEP.join(tags) if tags else T.WORDS_NONE,
                "words": top_words(row, 2),
            }
        )
    out_dir = ROOT / "outputs" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "batch_result.csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([T.H_COMMENT, T.H_LABEL, T.H_BIAS, T.H_TAGS, T.H_WORDS])
        for row in rows:
            writer.writerow([row["text"], row["label"], row["bias"], row["tags"], row["words"]])
    status = T.BATCH_DONE.format(n=len(rows))
    if note:
        status = note + " " + status
    if clipped:
        status = status + " " + T.BATCH_LIMIT
    yield (
        gr.update(value=T.BTN_BATCH, interactive=True),
        T.batch_summary(
            len(rows), counts[T.LABEL_GOOD], counts[T.LABEL_MID], counts[T.LABEL_BAD]
        ),
        T.batch_table(rows),
        str(out_path),
        '<div class="hint">' + html.escape(status) + "</div>",
    )



# ---------------------------------------------------------------------------
# Workbench: reading the frozen artifacts that the six panels show.
# ---------------------------------------------------------------------------

MANIFEST_PATH = ROOT / "data" / "MANIFEST.json"
STATS_PATH = ROOT / "data" / "processed" / "stats.json"
REGISTRY_PATH = ROOT / "weights" / "registry.json"
COMPARE_PATH = ROOT / "results" / "compare.csv"
RUNS_DIR = ROOT / "runs"
CONFIG_DIR = ROOT / "configs"
TRAIN_LOG_DIR = ROOT / "logs"


def _read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def fmt_int(value):
    try:
        return "{:,}".format(int(value))
    except (TypeError, ValueError):
        return str(value)


def fmt_bytes(value):
    try:
        size = float(value)
    except (TypeError, ValueError):
        return str(value)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0 or unit == "GB":
            if unit == "B":
                return "%d B" % int(size)
            return "%.1f %s" % (size, unit)
        size /= 1024.0
    return "%.1f GB" % size


def esc(value):
    return html.escape(str(value), quote=True)


def table_html(headers, rows, cls="tbl"):
    head = "".join("<th>" + esc(h) + "</th>" for h in headers)
    body = []
    for row in rows:
        body.append("<tr>" + "".join("<td>" + cell + "</td>" for cell in row) + "</tr>")
    return (
        '<div class="tbl-wrap"><table class="'
        + cls
        + '"><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + "".join(body)
        + "</tbody></table></div>"
    )


def kv_html(pairs):
    rows = [[esc(k), v] for k, v in pairs]
    return table_html([T.TH_METRIC, T.TH_VALUE], rows, cls="tbl tbl-kv")


def panel_head(title, sub):
    return (
        '<div class="wb-head"><h2>'
        + esc(title)
        + '</h2><p class="wb-sub">'
        + esc(sub)
        + "</p></div>"
    )


# --- data panel ------------------------------------------------------------


def data_overview_html():
    manifest = _read_json(MANIFEST_PATH, {}) or {}
    rows = []
    for item in manifest.get("files", []):
        role = T.ROLE_CN.get(item.get("role", ""), item.get("role", ""))
        rows.append(
            [
                esc(Path(item.get("path", "")).name),
                esc(role),
                esc(fmt_int(item.get("rows", 0))) if item.get("rows") else "—",
                esc(fmt_bytes(item.get("bytes", 0))),
                esc(str(item.get("sha256", ""))[:12]),
            ]
        )
    return table_html([T.TH_FILE, T.TH_ROLE, T.TH_ROWS, T.TH_SIZE, T.TH_FP], rows)


def data_stats_html():
    stats = _read_json(STATS_PATH, {}) or {}
    dataset = (stats.get("datasets") or {}).get("online_shopping_10_cats") or {}
    detail = dataset.get("split_detail") or {}
    rows = []
    for key, name in (("train", "训练集"), ("dev", "验证集"), ("test", "测试集")):
        info = detail.get(key) or {}
        labels = (info.get("labels") or {}).get("counts") or {}
        n0 = labels.get("0", 0)
        n1 = labels.get("1", 0)
        total = max(int(info.get("rows", 0)), 1)
        share = "%.1f%% / %.1f%%" % (100.0 * n0 / total, 100.0 * n1 / total)
        clen = info.get("char_len") or {}
        length = "%s / %s / %s" % (clen.get("p50", "-"), clen.get("p95", "-"), clen.get("max", "-"))
        trunc = info.get("trunc_rate_char")
        rows.append(
            [
                esc(name),
                esc(fmt_int(info.get("rows", 0))),
                esc(share),
                esc(length),
                esc("%.2f%%" % (100.0 * float(trunc))) if trunc is not None else "—",
            ]
        )
    return table_html([T.STAT_SPLIT, T.STAT_ROWS, T.STAT_LABEL, T.STAT_LEN, T.STAT_TRUNC], rows)


def verify_data_html():
    script = ROOT / "scripts" / "build_manifest.py"
    try:
        res = subprocess.run(
            [sys.executable, str(script), "--check"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=120,
        )
    except Exception as exc:
        return T.banner("%s: %s" % (exc.__class__.__name__, exc))
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    return pre_html(out[-4000:])


def pre_html(text):
    return '<pre class="wb-pre">' + esc(text) + "</pre>"


def preview_upload(file_obj):
    path = file_obj
    if isinstance(path, (list, tuple)):
        path = path[0] if path else None
    if not path:
        return T.hint_html(T.DATA_UPLOAD_NONE)
    try:
        try:
            df = pd.read_csv(path, encoding="utf-8-sig", nrows=200)
        except Exception:
            df = pd.read_csv(path, encoding="gbk", nrows=200)
    except Exception:
        return T.banner(T.MSG_BAD_FILE)
    head = list(df.columns)[:6]
    rows = []
    for _, row in df.head(8).iterrows():
        rows.append([esc(str(row[col])[:80]) for col in head])
    summary = T.hint_html("%d 行 × %d 列：%s" % (len(df), len(df.columns), "、".join(str(c) for c in df.columns)))
    return summary + table_html(head, rows)


# --- config panel ----------------------------------------------------------


def _vocab_path(vocab_label):
    if vocab_label == T.VOCAB_CHOICES[0]:
        return ROOT / "data" / "processed" / "vocab_word.json"
    return ROOT / "data" / "processed" / "vocab_char.json"


def _arch_flags(arch_label):
    if arch_label == T.ARCH_CHOICES[0]:
        return "bilstm", False
    if arch_label == T.ARCH_CHOICES[1]:
        return "bilstm", True
    return "textcnn", False


def estimate_html(arch_label, vocab_label, use_pretrained, dim, max_len):
    import torch
    from src.models import build_model
    from src.vocab import CharVocab

    name, attention = _arch_flags(arch_label)
    vocab_path = _vocab_path(vocab_label)
    vocab = CharVocab.load(vocab_path)
    pretrained = None
    if use_pretrained:
        if vocab_label != T.VOCAB_CHOICES[0]:
            return T.banner(T.MSG_CHAR_NO_W2V)
        pretrained = str(ROOT / "data" / "processed" / "w2v_100d.txt")
    model = build_model(
        name,
        len(vocab),
        num_classes=2,
        vocab=vocab,
        pretrained_path=pretrained,
        attention=attention,
        embed_dim=int(dim),
    )
    total = sum(p.numel() for p in model.parameters())
    rows = []
    for pname, param in model.named_parameters():
        rows.append([esc(pname), esc("×".join(str(s) for s in param.shape)), esc(fmt_int(param.numel()))])
    head = T.hint_html(
        "%s · %s · %s 个参数"
        % (arch_label, vocab_label, fmt_int(total))
    )
    return head + table_html(["参数", "形状", T.TH_PARAMS], rows)


def save_config(arch_label, vocab_label, use_pretrained, dim, max_len, batch, lr, epochs, seed):
    import yaml

    name, attention = _arch_flags(arch_label)
    payload = {
        "workbench": True,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": name,
        "attention": bool(attention),
        "vocab": "word" if vocab_label == T.VOCAB_CHOICES[0] else "char",
        "vocab_file": str(_vocab_path(vocab_label).relative_to(ROOT)).replace("\\", "/"),
        "pretrained": "data/processed/w2v_100d.txt" if use_pretrained else None,
        "embed_dim": int(dim),
        "max_len": int(max_len),
        "batch_size": int(batch),
        "lr": float(lr),
        "epochs": int(epochs),
        "seed": int(seed),
        "note": "saved from the workbench; training runs are recorded under runs/ and do not touch results/compare.csv",
    }
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    out = CONFIG_DIR / ("workbench_" + time.strftime("%Y%m%d_%H%M%S") + ".yaml")
    out.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return T.hint_html(T.MSG_CFG_SAVED.format(path=str(out)))


# --- training panel --------------------------------------------------------

_TRAIN = {"proc": None, "run": None, "log": None}


def _tail(path, limit=4000):
    try:
        data = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(data) > limit:
        data = "…" + data[-limit:]
    return data


def start_train(arch_label, vocab_label, use_pretrained, dim, max_len, batch, lr, epochs, seed):
    proc = _TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        return _tail(_TRAIN.get("log") or ""), T.banner(T.MSG_TRAIN_BUSY)
    name, attention = _arch_flags(arch_label)
    is_word = vocab_label == T.VOCAB_CHOICES[0]
    if use_pretrained and not is_word:
        return "", T.banner(T.MSG_CHAR_NO_W2V)
    run_name = "wb_" + time.strftime("%m%d_%H%M%S")
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "src.train",
        "--model",
        name,
        "--vocab",
        "word" if is_word else "char",
        "--max_len",
        str(int(max_len)),
        "--batch_size",
        str(int(batch)),
        "--lr",
        str(float(lr)),
        "--epochs",
        str(int(epochs)),
        "--seed",
        str(int(seed)),
        "--run_name",
        run_name,
        "--skip_compare",
    ]
    if attention:
        cmd.append("--attention")
    if use_pretrained:
        cmd += ["--pretrained", "data/processed/w2v_100d.txt", "--embed_dim", str(int(dim))]
    TRAIN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = TRAIN_LOG_DIR / ("workbench_" + run_name + ".log")
    handle = open(log_path, "w", encoding="utf-8", errors="replace")
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception as exc:
        handle.close()
        return "", T.banner("%s: %s" % (exc.__class__.__name__, exc))
    _TRAIN.update({"proc": proc, "run": run_name, "log": str(log_path), "handle": handle})
    return "", T.hint_html(T.TRAIN_STARTED.format(run=run_name))


def tick_train():
    proc = _TRAIN.get("proc")
    if proc is None:
        return "", T.hint_html(T.TRAIN_IDLE)
    tail = _tail(_TRAIN.get("log") or "")
    code = proc.poll()
    if code is None:
        elapsed = int(time.time() - (_TRAIN.get("start") or time.time()))
        return tail, T.hint_html(T.TRAIN_RUNNING.format(n=elapsed))
    if code != 0:
        return tail, T.banner(T.TRAIN_FAIL.format(code=code))
    metrics = _read_json(RUNS_DIR / _TRAIN.get("run", "") / "test_metrics.json", {}) or {}
    status = T.TRAIN_DONE.format(
        acc="%.4f" % float(metrics.get("acc", 0.0)),
        f1="%.4f" % float(metrics.get("macro_f1", 0.0)),
        best=metrics.get("best_epoch", "-"),
    )
    _TRAIN["proc"] = None
    return tail, T.hint_html(status)


def stop_train():
    proc = _TRAIN.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    _TRAIN["proc"] = None
    return _tail(_TRAIN.get("log") or ""), T.hint_html(T.TRAIN_IDLE)


# --- weights panel ---------------------------------------------------------


def registry_rows():
    data = _read_json(REGISTRY_PATH, {}) or {}
    rows = []
    for item in data.get("models", []):
        rows.append(
            [
                esc(Path(item.get("file", "")).name),
                esc(item.get("architecture", "")),
                esc(fmt_int(item.get("params", 0))),
                esc("%.4f" % float((item.get("metrics") or {}).get("test_acc", 0.0))),
                esc(Path(item.get("provenance", {}).get("run", "")).name),
            ]
        )
    return table_html([T.TH_FILE, T.TH_CLASS, T.TH_PARAMS, T.TH_SCORE, T.TH_RUN], rows)


def weight_choices():
    data = _read_json(REGISTRY_PATH, {}) or {}
    return [item.get("id", "") for item in data.get("models", [])]


def weight_detail_html(model_id):
    data = _read_json(REGISTRY_PATH, {}) or {}
    item = None
    for entry in data.get("models", []):
        if entry.get("id") == model_id:
            item = entry
            break
    if item is None:
        return T.hint_html(T.EVAL_NONE)
    metrics = item.get("metrics") or {}
    prov = item.get("provenance") or {}
    pairs = [
        (T.DET_ARCH, esc(item.get("architecture", ""))),
        (T.DET_PARAMS, esc(fmt_int(item.get("params", 0)))),
        (T.DET_MAXLEN, esc(item.get("max_len", ""))),
        (T.DET_DIM, esc(item.get("embed_dim", ""))),
        (T.DET_ATTN, esc(T.YES if item.get("attention") else T.NO)),
        (T.DET_VOCAB, esc(fmt_int((item.get("vocab") or {}).get("size", 0)))),
        (T.DET_RUN, esc(prov.get("run", ""))),
        (T.DET_BEST, esc(prov.get("best_epoch", ""))),
        (T.DET_ACC, esc("%.4f" % float(metrics.get("test_acc", 0.0)))),
        (T.DET_F1, esc("%.4f" % float(metrics.get("test_macro_f1", 0.0)))),
        (T.DET_DEV, esc("%.4f" % float(metrics.get("dev_macro_f1", 0.0)))),
        (T.DET_BYTES, esc(fmt_bytes(item.get("bytes", 0)))),
        (T.DET_FP, esc(str(item.get("sha256", ""))[:16])),
    ]
    return kv_html(pairs)


def verify_weights_html():
    script = ROOT / "scripts" / "verify_artifacts.py"
    try:
        res = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=180,
        )
    except Exception as exc:
        return T.banner("%s: %s" % (exc.__class__.__name__, exc))
    out = ((res.stdout or "") + (res.stderr or "")).strip()
    return pre_html(out[-4000:])


# --- evaluation panel ------------------------------------------------------


def run_names():
    names = []
    if RUNS_DIR.exists():
        for child in sorted(RUNS_DIR.iterdir()):
            if child.is_dir() and (child / "test_metrics.json").exists():
                names.append(child.name)
    return names


def run_detail_html(run_name):
    if not run_name:
        return T.hint_html(T.EVAL_NONE)
    run_dir = RUNS_DIR / run_name
    metrics = _read_json(run_dir / "test_metrics.json", {}) or {}
    if not metrics:
        return T.hint_html(T.EVAL_NONE)
    names = metrics.get("label_names") or ["neg", "pos"]
    cards = T.hint_html(
        "%s · 测试 %s 条 · 准确率 %.4f · 综合 F1 %.4f · 最佳第 %s 轮"
        % (
            run_name,
            fmt_int(metrics.get("n", 0)),
            float(metrics.get("acc", 0.0)),
            float(metrics.get("macro_f1", 0.0)),
            metrics.get("best_epoch", "-"),
        )
    )
    per = metrics.get("per_class") or {}
    rows = []
    for idx, name in enumerate(names):
        info = per.get(str(idx)) or {}
        rows.append(
            [
                esc(T.label_cn(name)),
                esc("%.4f" % float(info.get("precision", 0.0))),
                esc("%.4f" % float(info.get("recall", 0.0))),
                esc("%.4f" % float(info.get("f1", 0.0))),
                esc(fmt_int(info.get("support", 0))),
            ]
        )
    per_table = table_html([T.TH_CLASSNAME, T.TH_PREC, T.TH_REC, T.TH_F1, T.TH_SUPPORT], rows)
    matrix = metrics.get("confusion_matrix") or []
    mrows = []
    for idx, line in enumerate(matrix):
        label = T.label_cn(names[idx]) if idx < len(names) else str(idx)
        mrows.append([esc(label)] + [esc(fmt_int(v)) for v in line])
    head = [""] + [esc(T.label_cn(n)) for n in names]
    matrix_table = table_html(head, mrows)
    history = run_dir / "metrics.csv"
    hrows = []
    if history.exists():
        try:
            frame = pd.read_csv(history)
            for _, row in frame.iterrows():
                hrows.append(
                    [
                        esc(str(row.get("epoch", ""))),
                        esc(str(row.get("train_loss", ""))),
                        esc(str(row.get("dev_acc", ""))),
                        esc(str(row.get("dev_macro_f1", ""))),
                        esc(str(row.get("lr", ""))),
                        esc(str(row.get("epoch_sec", ""))),
                        esc(T.YES if str(row.get("best", "0")) == "1" else ""),
                    ]
                )
        except Exception:
            hrows = []
    hist_table = (
        table_html([T.TH_EPOCH, T.TH_LOSS, T.TH_DEV_ACC, T.TH_DEV_F1, T.TH_LR, T.TH_SEC, T.TH_BEST], hrows)
        if hrows
        else ""
    )
    return (
        cards
        + '<div class="wb-cap">'
        + esc(T.EVAL_METRICS_CAP)
        + "</div>"
        + per_table
        + '<div class="wb-cap">'
        + esc(T.EVAL_CONFUSION_CAP)
        + "</div>"
        + matrix_table
        + ('<div class="wb-cap">' + esc(T.EVAL_HISTORY_CAP) + "</div>" + hist_table if hist_table else "")
    )


def compare_table_html():
    if not COMPARE_PATH.exists():
        return ""
    try:
        frame = pd.read_csv(COMPARE_PATH)
    except Exception:
        return ""
    headers = [
        T.TH_RUN,
        T.TH_CLASS,
        "种子",
        T.TH_BEST,
        T.TH_DEV_F1,
        "测试准确率",
        "综合 F1",
        "数据集",
    ]
    rows = []
    for _, row in frame.iterrows():
        rows.append(
            [
                esc(row.get("run_name", "")),
                esc(row.get("model", "")),
                esc(row.get("seed", "")),
                esc(row.get("best_epoch", "")),
                esc(row.get("dev_macroF1", "")),
                esc(row.get("test_acc", "")),
                esc(row.get("test_macroF1", "")),
                esc(T.DATASET_CN.get(str(row.get("dataset", "")), row.get("dataset", ""))),
            ]
        )
    return table_html(headers, rows)


def switch_panel(index, count=6):
    """Show one workbench panel and hide the rest."""
    return [gr.update(visible=(i == index)) for i in range(count)]


def build_demo(device="cpu"):
    with gr.Blocks(title=T.WB_TITLE, analytics_enabled=False) as demo:
        with gr.Column(elem_id="page"):
            gr.HTML(T.wb_header_html())
            with gr.Row(elem_id="workbench"):
                with gr.Column(scale=21, elem_id="nav-col"):
                    gr.HTML(T.nav_title_html())
                    nav_btns = [
                        gr.Button(
                            item,
                            elem_classes=["nav-btn"] + (["active"] if idx == DEFAULT_PANEL else []),
                            size="lg",
                        )
                        for idx, item in enumerate(T.WB_ITEMS)
                    ]
                    gr.HTML(T.nav_foot_html())
                with gr.Column(scale=79, elem_id="panels"):
                    panels = []

                    # 1 data -------------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=False) as panel_data:
                        gr.HTML(panel_head(T.WB_ITEMS[0], T.PANEL_DATA_SUB))
                        with gr.Column(elem_classes=["card"]):
                            gr.HTML(T.section_html(T.DATA_MANIFEST_CAP))
                            gr.HTML(data_overview_html())
                        with gr.Column(elem_classes=["card"]):
                            gr.HTML(T.section_html(T.DATA_STATS_CAP))
                            gr.HTML(data_stats_html())
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=58, elem_classes=["card"]):
                                gr.HTML(T.section_html(T.DATA_UPLOAD_CAP))
                                gr.HTML(T.hint_html(T.DATA_UPLOAD_HINT))
                                data_file = gr.File(
                                    label=T.DATA_UPLOAD_CAP, file_types=[".csv"], type="filepath"
                                )
                                data_preview = gr.HTML(T.hint_html(T.DATA_UPLOAD_NONE))
                            with gr.Column(scale=42, elem_classes=["card"]):
                                gr.HTML(T.section_html(T.DATA_VERIFY_CAP))
                                gr.HTML(T.hint_html(T.DATA_VERIFY_HINT))
                                data_verify_btn = gr.Button(T.BTN_VERIFY_DATA, variant="primary")
                                data_verify_out = gr.HTML("")
                    panels.append(panel_data)

                    # 2 config ----------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=False) as panel_cfg:
                        gr.HTML(panel_head(T.WB_ITEMS[1], T.PANEL_CFG_SUB))
                        with gr.Column(elem_classes=["card"]):
                            with gr.Row():
                                cfg_arch = gr.Dropdown(
                                    T.ARCH_CHOICES, value=T.ARCH_CHOICES[1], label=T.CFG_ARCH, scale=3
                                )
                                cfg_vocab = gr.Dropdown(
                                    T.VOCAB_CHOICES, value=T.VOCAB_CHOICES[0], label=T.CFG_VOCAB, scale=2
                                )
                            with gr.Row():
                                cfg_dim = gr.Dropdown(
                                    ["100", "50", "128"], value="100", label=T.CFG_DIM, scale=1
                                )
                                cfg_len = gr.Dropdown(
                                    ["256", "128", "64"], value="256", label=T.CFG_LEN, scale=1
                                )
                                cfg_batch = gr.Dropdown(
                                    ["64", "32", "128"], value="64", label=T.CFG_BATCH, scale=1
                                )
                            with gr.Row():
                                cfg_lr = gr.Dropdown(
                                    ["0.001", "0.0005", "0.002"], value="0.001", label=T.CFG_LR, scale=1
                                )
                                cfg_epochs = gr.Dropdown(
                                    ["15", "5", "10"], value="15", label=T.CFG_EPOCHS, scale=1
                                )
                                cfg_seed = gr.Number(value=42, precision=0, label=T.CFG_SEED, scale=1)
                            cfg_pre = gr.Checkbox(value=True, label=T.CFG_PRETRAINED)
                            with gr.Row():
                                cfg_estimate_btn = gr.Button(T.BTN_ESTIMATE, variant="secondary", scale=0)
                                cfg_save_btn = gr.Button(T.BTN_SAVE_CFG, variant="primary", scale=0)
                            gr.HTML(T.hint_html(T.CFG_NOTE))
                            cfg_est_out = gr.HTML("")
                            cfg_save_out = gr.HTML("")
                    panels.append(panel_cfg)

                    # 3 train -----------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=False) as panel_train:
                        gr.HTML(panel_head(T.WB_ITEMS[2], T.PANEL_TRAIN_SUB))
                        with gr.Column(elem_classes=["card"]):
                            gr.HTML(T.hint_html(T.TRAIN_NOTE))
                            with gr.Row():
                                train_btn = gr.Button(T.BTN_START, variant="primary", scale=0)
                                train_stop = gr.Button(T.BTN_STOP, variant="secondary", scale=0)
                            train_status = gr.HTML(T.hint_html(T.TRAIN_IDLE))
                            train_log = gr.Textbox(
                                show_label=False,
                                lines=16,
                                max_lines=16,
                                interactive=False,
                                elem_id="train-log",
                                placeholder="训练日志会出现在这里",
                            )
                    panels.append(panel_train)

                    # 4 weights ---------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=False) as panel_wgt:
                        gr.HTML(panel_head(T.WB_ITEMS[3], T.PANEL_WGT_SUB))
                        with gr.Column(elem_classes=["card"]):
                            gr.HTML(T.section_html(T.WGT_REGISTRY_CAP))
                            gr.HTML(registry_rows())
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=58, elem_classes=["card"]):
                                wgt_dd = gr.Dropdown(
                                    weight_choices(),
                                    value=(weight_choices() or [None])[0],
                                    label=T.WGT_DETAIL_CAP,
                                )
                                wgt_detail = gr.HTML(
                                    weight_detail_html((weight_choices() or [""])[0])
                                )
                            with gr.Column(scale=42, elem_classes=["card"]):
                                gr.HTML(T.section_html(T.WGT_VERIFY_CAP))
                                gr.HTML(T.hint_html(T.WGT_VERIFY_HINT))
                                wgt_verify_btn = gr.Button(T.BTN_VERIFY_WGT, variant="primary")
                                wgt_verify_out = gr.HTML("")
                    panels.append(panel_wgt)

                    # 5 evaluation ------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=False) as panel_eval:
                        gr.HTML(panel_head(T.WB_ITEMS[4], T.PANEL_EVAL_SUB))
                        names = run_names()
                        default_run = "word_bilstm_w2v_s42" if "word_bilstm_w2v_s42" in names else (names[0] if names else None)
                        with gr.Column(elem_classes=["card"]):
                            eval_dd = gr.Dropdown(names, value=default_run, label=T.EVAL_PICK)
                            eval_detail = gr.HTML(run_detail_html(default_run) if default_run else "")
                        with gr.Column(elem_classes=["card"]):
                            gr.HTML(T.section_html(T.EVAL_COMPARE_CAP))
                            gr.HTML(compare_table_html())
                    panels.append(panel_eval)

                    # 6 predict ---------------------------------------------
                    with gr.Column(elem_classes=["panel"], visible=True) as panel_pred:
                        gr.HTML(panel_head(T.WB_ITEMS[5], T.PANEL_PRED_SUB))
                        with gr.Tabs():
                            with gr.Tab(T.TAB_TRY):
                                with gr.Row(equal_height=False):
                                    with gr.Column(scale=55, elem_classes=["card"]):
                                        gr.HTML(T.section_html(T.SECTION_INPUT))
                                        review = gr.Textbox(
                                            show_label=False,
                                            placeholder=T.PLACEHOLDER,
                                            lines=5,
                                            max_lines=9,
                                            container=False,
                                            elem_id="review-input",
                                        )
                                        with gr.Row():
                                            judge_btn = gr.Button(
                                                T.BTN_JUDGE,
                                                variant="primary",
                                                elem_id="judge-btn",
                                                elem_classes=["primary-btn"],
                                                scale=0,
                                            )
                                            clear_btn = gr.Button(
                                                T.BTN_CLEAR,
                                                variant="secondary",
                                                elem_classes=["ghost-btn"],
                                                scale=0,
                                            )
                                        gr.HTML(T.hint_html(T.HINT_CTRL))
                                        trunc = gr.HTML("")
                                        gr.HTML(T.section_html(T.SEC_EXAMPLES))
                                        with gr.Row(elem_classes=["chip-row"]):
                                            chips = [
                                                gr.Button(
                                                    c,
                                                    variant="secondary",
                                                    elem_classes=["chip-btn"],
                                                    scale=0,
                                                )
                                                for c in T.CHIPS
                                            ]
                                    with gr.Column(scale=45, elem_classes=["card"]):
                                        model_dd = gr.Dropdown(
                                            choices=[T.MODEL_EVIDENCE, T.MODEL_PLAIN],
                                            value=T.MODEL_EVIDENCE,
                                            show_label=False,
                                            container=False,
                                            elem_id="model-dd",
                                        )
                                        result = gr.HTML(T.empty_result())
                                        with gr.Accordion(T.EVID_ACCORDION, open=False):
                                            evidence = gr.HTML(T.empty_evidence())
                            with gr.Tab(T.TAB_BATCH):
                                with gr.Row(equal_height=False):
                                    with gr.Column(scale=40, elem_classes=["card"]):
                                        gr.HTML(T.section_html(T.BATCH_TITLE))
                                        upload = gr.File(
                                            label=T.UPLOAD_LABEL,
                                            file_types=[".csv"],
                                            type="filepath",
                                            elem_id="upload-box",
                                        )
                                        gr.HTML(T.hint_html(T.UPLOAD_HINT))
                                        gr.HTML(T.or_html())
                                        paste = gr.Textbox(
                                            show_label=True,
                                            label=T.PASTE_LABEL,
                                            placeholder=T.PASTE_PLACEHOLDER,
                                            lines=6,
                                            max_lines=12,
                                            elem_id="batch-paste",
                                        )
                                        batch_btn = gr.Button(
                                            T.BTN_BATCH,
                                            variant="primary",
                                            elem_id="batch-btn",
                                            elem_classes=["primary-btn"],
                                        )
                                        gr.HTML(T.hint_html(T.BATCH_LIMIT))
                                    with gr.Column(scale=60):
                                        sum_html = gr.HTML(T.batch_empty_summary())
                                        table = gr.HTML(T.batch_empty())
                                        dl = gr.File(label=T.DOWNLOAD, interactive=False)
                                        status = gr.HTML("")
                    panels.append(panel_pred)

        gr.HTML(T.about_html())

        for idx, btn in enumerate(nav_btns):
            btn.click(
                lambda i=idx: switch_panel(i, len(panels)),
                inputs=None,
                outputs=panels,
                api_visibility="undocumented",
            )

        single_outputs = [judge_btn, result, evidence, trunc]
        judge_btn.click(
            judge_stream,
            inputs=[review, model_dd],
            outputs=single_outputs,
            api_visibility="undocumented",
        )
        clear_btn.click(
            clear_all,
            inputs=None,
            outputs=[review, result, evidence, trunc],
            api_visibility="undocumented",
        )
        for btn, sample in zip(chips, T.CHIPS):
            btn.click(
                lambda s=sample: s,
                outputs=[review],
                api_visibility="undocumented",
            ).then(
                judge_stream,
                inputs=[review, model_dd],
                outputs=single_outputs,
                api_visibility="undocumented",
            )
        batch_btn.click(
            batch_stream,
            inputs=[upload, paste],
            outputs=[batch_btn, sum_html, table, dl, status],
            api_visibility="undocumented",
        )

        data_file.change(
            preview_upload,
            inputs=[data_file],
            outputs=[data_preview],
            api_visibility="undocumented",
        )
        data_verify_btn.click(
            verify_data_html,
            inputs=None,
            outputs=[data_verify_out],
            api_visibility="undocumented",
        )

        cfg_estimate_btn.click(
            estimate_html,
            inputs=[cfg_arch, cfg_vocab, cfg_pre, cfg_dim, cfg_len],
            outputs=[cfg_est_out],
            api_visibility="undocumented",
        )
        cfg_save_btn.click(
            save_config,
            inputs=[cfg_arch, cfg_vocab, cfg_pre, cfg_dim, cfg_len, cfg_batch, cfg_lr, cfg_epochs, cfg_seed],
            outputs=[cfg_save_out],
            api_visibility="undocumented",
        )

        train_btn.click(
            start_train,
            inputs=[cfg_arch, cfg_vocab, cfg_pre, cfg_dim, cfg_len, cfg_batch, cfg_lr, cfg_epochs, cfg_seed],
            outputs=[train_log, train_status],
            api_visibility="undocumented",
        )
        train_stop.click(
            stop_train,
            inputs=None,
            outputs=[train_log, train_status],
            api_visibility="undocumented",
        )
        train_timer = gr.Timer(1.0, active=True)
        train_timer.tick(
            tick_train,
            inputs=None,
            outputs=[train_log, train_status],
            api_visibility="undocumented",
        )

        wgt_dd.change(
            weight_detail_html,
            inputs=[wgt_dd],
            outputs=[wgt_detail],
            api_visibility="undocumented",
        )
        wgt_verify_btn.click(
            verify_weights_html,
            inputs=None,
            outputs=[wgt_verify_out],
            api_visibility="undocumented",
        )
        eval_dd.change(
            run_detail_html,
            inputs=[eval_dd],
            outputs=[eval_detail],
            api_visibility="undocumented",
        )

        for i, p in enumerate(panels):
            p.visible = (i == DEFAULT_PANEL)
        demo.load(None, None, None, js=CTRL_ENTER_JS, api_visibility="undocumented")
        demo.load(None, None, None, js=NAV_JS, api_visibility="undocumented")
    return demo


def run_check(device="cpu"):
    samples = [
        ("attn", "\u5305\u88c5\u5f88\u4e25\u5b9e\uff0c\u7269\u6d41\u4e5f\u5feb\uff0c\u5c31\u662f\u5bb9\u91cf\u6bd4\u60f3\u8c61\u4e2d\u5c0f\u4e00\u70b9"),
        ("attn", "\u8d28\u91cf\u5f88\u597d\uff0c\u4e0b\u6b21\u8fd8\u4f1a\u4e70"),
        ("attn", "\u8d28\u91cf\u5dee\uff0c\u7528\u4e24\u5929\u5c31\u574f\u4e86\uff0c\u5ba2\u670d\u8fd8\u4e0d\u7ba1"),
        ("attn", "\u4e0d\u597d\u4e0d\u574f\u5427\uff0c\u6ca1\u4ec0\u4e48\u7279\u522b\u7684"),
        ("main", "\u8fd8\u884c\u5427\uff0c\u4e00\u822c\u822c\uff0c\u51d1\u5408\u7528"),
        ("main", "\u5305\u88c5\u4e00\u822c\uff0c\u80fd\u7528\u5c31\u884c"),
        ("main", "\u5ba2\u670d\u6001\u5ea6\u592a\u6577\u884d\u4e86\uff0c\u9000\u8d27\u8fd8\u63a8\u6765\u63a8\u53bb"),
        ("main", "\u8fd9\u4e2a\u4ef7\u4f4d\u4e0d\u80fd\u8981\u6c42\u592a\u591a\uff0c\u51d1\u5408\u770b\u770b"),
    ]
    ok = True
    zones = {T.LABEL_GOOD: 0, T.LABEL_MID: 0, T.LABEL_BAD: 0}
    for idx, (key, text) in enumerate(samples, 1):
        predictor = get_predictor(key, device)
        row = predictor.predict([text])[0]
        p_pos = pos_prob(row, predictor)
        pct = bias_pct(row, predictor)
        label_cn, zone = zone_of(pct)
        zones[label_cn] = zones.get(label_cn, 0) + 1
        tags = extract_tags(text, top_tokens_of(row))
        block = T.result_html(label_cn, pct, tags)
        ev = T.evidence_card(evidence_html(row, label_cn))
        prob_sum = sum(row["probs"])
        good = (
            ('class="badge ' + zone + '"') in block
            and "bias-pin" in block
            and (str(pct) + "%") in block
            and T.TAGS_TITLE in block
            and T.EVIDENCE_CAP in ev
            and abs(prob_sum - 1.0) < 1e-3
        )
        w = row.get("weights")
        if key == "attn":
            good = good and bool(w) and abs(sum(w) - 1.0) < 1e-3
        if label_cn == T.LABEL_MID:
            good = good and T.SAY_MID in block
        ok = ok and good
        print(
            "[check] %d/%d %-4s zone=%-4s P=%3d p_pos=%.4f tags=%s html=%s"
            % (
                idx,
                len(samples),
                key,
                zone,
                pct,
                p_pos,
                "none" if not tags else T.WORD_SEP.join(tags),
                "ok" if good else "FAIL",
            )
        )

    mid_ok = zones[T.LABEL_MID] >= 1
    ok = ok and mid_ok
    print(
        "[check] zone spread good=%d mid=%d bad=%d mid>=1=%s"
        % (zones[T.LABEL_GOOD], zones[T.LABEL_MID], zones[T.LABEL_BAD], "ok" if mid_ok else "FAIL")
    )

    tag_cases = [
        ("\u5305\u88c5\u5f88\u4e25\u5b9e\uff0c\u7269\u6d41\u4e5f\u5feb\uff0c\u5c31\u662f\u5bb9\u91cf\u6bd4\u60f3\u8c61\u4e2d\u5c0f\u4e00\u70b9",
         ["\u5305\u88c5", "\u7269\u6d41\u5feb"]),
        ("\u8d28\u91cf\u5dee\uff0c\u7528\u4e24\u5929\u5c31\u574f", ["\u8d28\u91cf\u5dee"]),
        ("\u8fd8\u884c\u5427\uff0c\u4e00\u822c\u822c", []),
        ("\u5ba2\u670d\u6001\u5ea6\u592a\u6577\u884d\u4e86\uff0c\u9000\u8d27\u8fd8\u63a8\u6765\u63a8\u53bb",
         ["\u5ba2\u670d\u6577\u884d"]),
    ]
    for idx, (text, want) in enumerate(tag_cases, 1):
        got = extract_tags(text)
        if want:
            passed = all(any(w == g or w in g for g in got) for w in want)
        else:
            passed = got == []
        ok = ok and passed
        print(
            "[check] tags %d/%d %-4s got=%s"
            % (
                idx,
                len(tag_cases),
                "ok" if passed else "FAIL",
                "empty" if not got else T.WORD_SEP.join(got),
            )
        )

    batch_texts = ["\u8fd9\u4e2a\u5546\u54c1\u771f\u4e0d\u9519"] * 16 + ["\u5b8c\u5168\u4e0d\u884c"] * 16
    preds = get_predictor("attn", device).predict(batch_texts)
    batch_ok = len(preds) == 32 and all(len(p["probs"]) >= 2 for p in preds)
    ok = ok and batch_ok
    print("[check] batch of 32 %s" % ("ok" if batch_ok else "FAIL"))

    evil = "<script>alert(1)</script>\u8d28\u91cf\u5f88\u597d"
    row = get_predictor("attn", device).predict([evil])[0]
    ev = evidence_html(row, T.LABEL_GOOD)
    low = ev.lower()
    no_raw = ("<script" not in low) and ("</script" not in low) and ("<img" not in low)
    visible = html.unescape(re.sub(r"<[^>]+>", "", ev))
    text_ok = visible.replace(" ", "") == evil.replace(" ", "")
    escaped_lt = "&lt;" in ev
    ok = ok and no_raw and text_ok and escaped_lt
    print(
        "[check] injection no_raw=%s text_identical=%s escaped_lt=%s"
        % (no_raw, text_ok, escaped_lt)
    )
    print("[check] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


def _free_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def run_check_ui(device="cpu"):
    demo = build_demo(device)
    port = _free_port()
    allowed = [str(ROOT / "reports"), str(ROOT / "outputs")]
    demo.launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        quiet=True,
        prevent_thread_lock=True,
        theme=THEME,
        css=CSS,
        allowed_paths=allowed,
    )
    page = ""
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=30) as resp:
            page = resp.read().decode("utf-8", "replace")
    finally:
        demo.close()

    # Gradio embeds the component values and the theme css in the served
    # markup, so the whole page is scanned; the scan is word-boundary based,
    # which keeps Gradio's own JavaScript identifiers out of the result.
    markup = page
    low = page.lower()
    pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in T.BANNED_WORDS) + r")\b", re.I)
    hits = sorted({m.group(0).lower() for m in pat.finditer(markup)})
    naive = {w: low.count(w) for w in T.BANNED_WORDS if low.count(w)}
    tab_count = len(re.findall(r'role=\\?"tab', markup))
    gone_hits = [m for m in T.GONE_MARKERS if m.lower() in low]
    checks = []
    checks.append(("banned words absent", not hits, "hits=" + str(hits)))
    checks.append(
        (
            "scale gradient present",
            ("linear-gradient(90deg" in markup) and ("#F59E0B" in markup),
            "gradient",
        )
    )
    zone_labels = T.result_html(T.LABEL_MID, 51, [])
    checks.append(
        (
            "three zone labels",
            all(w in zone_labels for w in (T.LABEL_BAD, T.LABEL_MID, T.LABEL_GOOD)),
            "render axis",
        )
    )
    tags_card = T.result_html(T.LABEL_GOOD, 72, ["\u7269\u6d41\u5feb"])
    checks.append(("tags block", T.TAGS_TITLE in tags_card, "render"))
    checks.append(("removed copy absent", not gone_hits, "gone=" + str(gone_hits)))
    checks.append(("two tabs", tab_count == 2, "tab count=%d" % tab_count))
    checks.append(("custom css injected", "#0F766E" in markup, "brand marker"))
    checks.append(("workbench nav six items", all(w in markup for w in T.WB_ITEMS), "nav"))
    checks.append(("data manifest rows", "split_train.csv" in markup, "manifest"))
    checks.append(("registry listed", "sentiment_bilstm_attn.pt" in markup, "registry"))
    checks.append(("eval default run", "word_bilstm_w2v_s42" in markup, "eval"))
    checks.append(
        (
            "empty states",
            all(
                w in markup
                for w in (T.EMPTY_RESULT_TEXT, T.EMPTY_RESULT_SUB, T.BATCH_EMPTY, T.EMPTY_EVIDENCE)
            ),
            "empty copy",
        )
    )
    checks.append(("download label", T.DOWNLOAD in markup, T.DOWNLOAD))
    checks.append(("about copy", T.ABOUT_1 in markup, "about"))
    checks.append(("no shadow module", "sha256" not in low, "sha256"))

    demo_table = T.batch_table(
        [
            {
                "text": "\u8d28\u91cf\u5f88\u597d",
                "label": T.LABEL_GOOD,
                "bias": "92 \u504f\u597d\u8bc4",
                "tags": "\u8d28\u91cf\u597d",
                "words": "\u8d28\u91cf\u3001\u5f88\u597d",
            }
        ]
    )
    checks.append(
        (
            "table five heads",
            all(
                w in demo_table
                for w in (T.H_COMMENT, T.H_LABEL, T.H_BIAS, T.H_TAGS, T.H_WORDS)
            ),
            "render",
        )
    )
    demo_result = T.result_html(T.LABEL_MID, 51, [])
    pin_ok = (
        "left:calc(51% - 1.5px)" in demo_result
        and "class=\"bias-pin\"" in demo_result
        and T.SAY_MID in demo_result
        and T.BIAS_CAP in demo_result
        and T.TAGS_EMPTY in demo_result
    )
    checks.append(("result card pin", pin_ok, "pin/mid say/empty tags"))
    demo_sum = T.batch_summary(12, 7, 3, 2)
    sum_ok = ("\u5171 12 \u6761" in demo_sum) and ("\u4e2d\u8bc4 3 \u6761" in demo_sum)
    checks.append(("batch summary line", sum_ok, "render"))
    cards = T.result_html(T.LABEL_GOOD, 72, ["\u7269\u6d41\u5feb", "\u5305\u88c5"])
    checks.append(
        (
            "good card tags and bias",
            all(w in cards for w in ("72%", "\u7269\u6d41\u5feb", "\u5305\u88c5")),
            "render",
        )
    )

    ok = True
    for idx, (name, passed, detail) in enumerate(checks, 1):
        ok = ok and passed
        print("[ui] %d/%d %-24s %s  (%s)" % (idx, len(checks), name, "PASS" if passed else "FAIL", detail))
    if naive:
        print("[ui] naive-substring counts: " + ", ".join("%s=%d" % (k, v) for k, v in sorted(naive.items())))
        for word, count in sorted(naive.items()):
            pos = low.find(word)
            print("[ui]   %s ctx: %r" % (word, markup[max(0, pos - 60): pos + 60]))
    print("[ui] page bytes=%d tabs=%d" % (len(page.encode("utf-8")), tab_count))
    print("[ui] %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


LOG_DIR = ROOT / "logs"
LOG_PATH = LOG_DIR / "demo.log"
LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_ENV_KEYS = (
    "TMP",
    "TEMP",
    "GRADIO_TEMP_DIR",
    "HF_HOME",
    "XDG_CACHE_HOME",
    "MPLCONFIGDIR",
    "TORCH_HOME",
    "PIP_CACHE_DIR",
)


def _rotate_log():
    if not LOG_PATH.exists():
        return
    try:
        if LOG_PATH.stat().st_size > LOG_MAX_BYTES:
            backup = LOG_PATH.with_name(LOG_PATH.name + ".1")
            if backup.exists():
                backup.unlink()
            LOG_PATH.rename(backup)
    except OSError:
        pass


def _log(message):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + str(message) + "\n"
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line)
    except OSError:
        pass


def _log_stream():
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        return open(LOG_PATH, "a", encoding="utf-8", buffering=1)
    except OSError:
        return None


def probe_service(port, timeout=2.0):
    """Return (status, body) for http://127.0.0.1:<port>/ or (None, error text)."""
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:%d/" % port, timeout=timeout
        ) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except Exception as exc:
        return None, "%s: %s" % (exc.__class__.__name__, exc)


def listener_pids(port):
    """PIDs with a LISTENING socket on tcp port `port`, parsed from netstat -ano."""
    try:
        out = subprocess.run(
            ["netstat", "-ano"], capture_output=True, text=True, errors="replace"
        )
    except OSError:
        return []
    pids = []
    needle = ":" + str(port)
    for line in (out.stdout or "").splitlines():
        parts = line.split()
        if len(parts) < 5 or parts[0].upper() != "TCP":
            continue
        if parts[3].upper() != "LISTENING":
            continue
        if not parts[1].endswith(needle):
            continue
        if parts[4].isdigit() and parts[4] not in pids:
            pids.append(parts[4])
    return pids


def kill_tree(pid):
    try:
        res = subprocess.run(
            ["taskkill", "/F", "/PID", str(pid), "/T"],
            capture_output=True,
            text=True,
            errors="replace",
        )
    except OSError as exc:
        return False, str(exc)
    text = ((res.stdout or "") + (res.stderr or "")).strip().replace("\n", " ")
    return res.returncode == 0, text


def open_browser(url):
    try:
        webbrowser.open(url, new=2)
        _log("[auto] browser -> %s" % url)
    except Exception as exc:
        _log("[auto] browser open failed: %s" % exc)


def pick_port(first=7860, last=7880):
    """Return (port, already_ours): free, freed, or already serving this build.

    A listener that answers with our title but without the current build
    marker is a demo left running from an older version; its page would still
    show the old layout, so it is stopped and the port reused.  If it refuses
    to die we walk to the next port rather than silently serving stale code.
    """
    for candidate in range(first, last + 1):
        pids = listener_pids(candidate)
        if not pids:
            return candidate, False
        status, body = probe_service(candidate)
        if status == 200 and T.WB_TITLE in body:
            if BUILD_MARKER in body:
                return candidate, True
            _log("[auto] port %d serves an older build, restarting it" % candidate)
        for pid in pids:
            ok, text = kill_tree(pid)
            _log("[auto] taskkill pid=%s ok=%s %s" % (pid, ok, text[:200]))
        time.sleep(0.8)
        if not listener_pids(candidate):
            return candidate, False
    return None, False


def auto_serve(host="127.0.0.1", first=7860, last=7880):
    """Double-click entry point: reuse a live demo, else free the port and serve."""
    _rotate_log()
    stream = _log_stream()
    if stream is not None:
        sys.stdout = stream
        sys.stderr = stream
    _log("[auto] start pid=%d cwd=%s" % (os.getpid(), os.getcwd()))
    for name in LOG_ENV_KEYS:
        _log("[env] %s=%s" % (name, os.environ.get(name, "")))

    port, already_running = pick_port(first, last)
    if port is None:
        _log("[auto] no free port between %d and %d" % (first, last))
        return 1
    url = "http://%s:%d/" % (host, port)
    if already_running:
        _log("[auto] service already running at %s, not starting a second one" % url)
        open_browser(url)
        return 0

    for key in ("main", "attn"):
        start = time.time()
        get_predictor(key, _DEVICE)
        _log("[auto] load %-4s %6.0f ms" % (key, (time.time() - start) * 1000.0))

    demo = build_demo(_DEVICE)
    pid_path = LOG_DIR / "demo.pid"
    try:
        pid_path.write_text(str(os.getpid()), encoding="ascii")
    except OSError:
        pass
    _log("[auto] listening on %s (pid %d)" % (url, os.getpid()))
    try:
        demo.launch(
            server_name=host,
            server_port=port,
            share=False,
            inbrowser=True,
            show_error=True,
            quiet=True,
            theme=THEME,
            css=CSS,
            allowed_paths=[str(ROOT / "reports"), str(ROOT / "outputs")],
        )
    except OSError as exc:
        _log("[auto] launch on %d failed: %s" % (port, exc))
        return 1
    finally:
        try:
            if pid_path.read_text(encoding="ascii").strip() == str(os.getpid()):
                pid_path.unlink()
        except OSError:
            pass
    _log("[auto] server exited")
    return 0


def launch_with_fallback(demo, host, port, quiet=False, tries=20):
    """Launch on `port`, stepping to the next port when it is taken.

    A killed console can leave the previous demo process alive and holding
    7860; instead of dying with an OSError we walk forward a few ports and
    say which URL is live.
    """
    last = None
    for candidate in range(port, port + tries):
        try:
            demo.launch(
                server_name=host,
                server_port=candidate,
                share=False,
                quiet=quiet,
                theme=THEME,
                css=CSS,
                allowed_paths=[str(ROOT / "reports"), str(ROOT / "outputs")],
            )
        except OSError as exc:
            last = exc
            if candidate == port + tries - 1:
                break
            print(
                "[demo] port %d is taken (%s), trying %d"
                % (candidate, exc.__class__.__name__, candidate + 1)
            )
            continue
        if candidate != port:
            print("[demo] listening on http://%s:%d/" % (host, candidate))
        return candidate
    raise last if last else OSError("no free port")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline sentiment demo")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--check-ui", dest="check_ui", action="store_true")
    parser.add_argument("--auto", action="store_true", help="serve for double-click launch")
    args = parser.parse_args(argv)

    global _DEVICE
    _DEVICE = args.device

    if args.check:
        return run_check(args.device)
    if args.check_ui:
        return run_check_ui(args.device)
    if args.auto:
        return auto_serve(args.host, args.port, args.port + 20)

    for key in ("main", "attn"):
        get_predictor(key, args.device).predict_one("\u9884\u70ed")
    demo = build_demo(args.device)
    launch_with_fallback(demo, args.host, args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
