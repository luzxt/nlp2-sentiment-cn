"""Aspect keyword tags for one review (round 12).

Pure rule-based; no model, no extra dependency.  Pure ASCII source, every
Chinese literal is written as an escaped codepoint so the file survives any
GBK/UTF-8 confusion on Windows.

Contract:

    extract_tags(text, top_tokens=None, max_tags=4) -> list[str]

Rules
  1. find the aspect words of ASPECTS in the text (longest trigger wins,
     one tag per aspect);
  2. if a polar word sits within 8 characters of the aspect, append it
     ("aspect + slow word" -> "logistics slow"); the closest polar word wins, and a polar
     word is assigned to the nearest aspect only;
  3. keep tags 2-4 characters long, otherwise fall back to the bare aspect;
  4. order by first appearance; fill up to 2 tags from top_tokens when the
     text has fewer aspects than that;
  5. return [] when nothing can be said.
"""

from __future__ import annotations

import re

ASPECTS = [
    ("\u7269\u6d41", ["\u7269\u6d41", "\u5feb\u9012", "\u914d\u9001", "\u53d1\u8d27",
                      "\u9001\u8fbe", "\u987a\u4e30", "\u5230\u8d27", "\u8fd0\u8f93"]),
    ("\u8d28\u91cf", ["\u8d28\u91cf", "\u505a\u5de5", "\u6750\u8d28", "\u54c1\u8d28",
                      "\u8010\u7528", "\u7ed3\u5b9e", "\u597d\u7528"]),
    ("\u5305\u88c5", ["\u5305\u88c5", "\u76d2\u5b50", "\u5305\u6750", "\u6ce1\u6cab",
                      "\u5c01\u88c5", "\u7eb8\u7bb1"]),
    ("\u4ef7\u683c", ["\u4ef7\u683c", "\u4ef7\u94b1", "\u592a\u8d35", "\u4fbf\u5b9c",
                      "\u6027\u4ef7\u6bd4", "\u5212\u7b97", "\u4e0d\u503c"]),
    ("\u5ba2\u670d", ["\u5ba2\u670d", "\u552e\u540e", "\u5e97\u5bb6", "\u5356\u5bb6",
                      "\u6c9f\u901a", "\u6001\u5ea6", "\u56de\u590d"]),
    ("\u5916\u89c2", ["\u5916\u89c2", "\u989c\u503c", "\u989c\u8272", "\u6b3e\u5f0f",
                      "\u597d\u770b", "\u6f02\u4eae", "\u8bbe\u8ba1"]),
    ("\u5473\u9053", ["\u5473\u9053", "\u53e3\u611f", "\u9999\u5473", "\u96be\u5403",
                      "\u597d\u5403", "\u65b0\u9c9c"]),
    ("\u901f\u5ea6", ["\u901f\u5ea6", "\u5feb", "\u6162", "\u53ca\u65f6", "\u5ef6\u8fdf",
                      "\u5f53\u5929"]),
]

POS_WORDS = ["\u597d", "\u5f88\u597d", "\u4e0d\u9519", "\u6ee1\u610f", "\u559c\u6b22",
             "\u503c\u5f97", "\u63a8\u8350", "\u5feb", "\u65b0\u9c9c", "\u5212\u7b97",
             "\u7ed3\u5b9e", "\u597d\u770b", "\u8d34\u5fc3"]

NEG_WORDS = ["\u5dee", "\u5f88\u5dee", "\u5931\u671b", "\u540e\u6094", "\u5783\u573e",
             "\u6162", "\u8d35", "\u96be\u5403", "\u7834\u635f", "\u9000\u8d27",
             "\u6577\u884d", "\u4e0d\u7b26", "\u592a\u65e7", "\u566a\u97f3"]

WINDOW = 8
MIN_TAGS = 2
MAX_TAG_CHARS = 4
MIN_TAG_CHARS = 2


def _find_all(text, word):
    out = []
    start = 0
    while True:
        idx = text.find(word, start)
        if idx < 0:
            return out
        out.append(idx)
        start = idx + 1


def _aspect_matches(text):
    """Best match per aspect: longest trigger, then earliest position."""
    matches = []
    for aspect, triggers in ASPECTS:
        best = None
        for trig in triggers:
            for pos in _find_all(text, trig):
                cand = (len(trig), -pos, trig, pos)
                if best is None or cand > best:
                    best = cand
        if best is not None:
            length, neg_pos, trig, pos = best
            matches.append({"aspect": aspect, "pos": pos, "end": pos + length, "trig": trig})
    matches.sort(key=lambda m: m["pos"])
    return matches


def _drop_modifier_matches(matches):
    """A one-character aspect trigger (fast/slow) next to another aspect is a
    modifier of that aspect, not an aspect of its own."""
    kept = []
    for m in matches:
        if len(m["trig"]) == 1:
            near = False
            for other in matches:
                if other is m:
                    continue
                gap = max(other["pos"], m["pos"]) - min(other["end"], m["end"])
                if gap <= 6:
                    near = True
                    break
            if near:
                continue
        kept.append(m)
    return kept


def _distance(word_pos, word_len, m):
    end = word_pos + word_len
    if end <= m["pos"]:
        return m["pos"] - end
    if word_pos >= m["end"]:
        return word_pos - m["end"]
    return 0


def _polar_assignment(text, matches):
    """Nearest aspect for every polar word within WINDOW characters.

    A polar word belongs to exactly one aspect (the nearest one); negative
    words are scanned first so a tie keeps the negative reading.
    """
    best = {}
    for words in (NEG_WORDS, POS_WORDS):
        for word in words:
            for pos in _find_all(text, word):
                pick = None
                for idx, m in enumerate(matches):
                    gap = _distance(pos, len(word), m)
                    if gap > WINDOW:
                        continue
                    if pick is None or gap < pick[0]:
                        pick = (gap, idx, word)
                if pick is None:
                    continue
                gap, idx, word = pick
                cur = best.get(idx)
                if cur is None or gap < cur[0]:
                    best[idx] = (gap, word)
    return best


def _trim(tag, aspect):
    if len(tag) > MAX_TAG_CHARS:
        return aspect
    if len(tag) < MIN_TAG_CHARS:
        return aspect
    return tag


# Only plain words may become fallback tags: no punctuation, 2-6 chars.
_WORD_RE = re.compile(r"^[\u4e00-\u9fa5A-Za-z0-9]{2,6}$")

STOP_FALLBACK = set(
    [
        "\u8fd8\u4f1a",  # hai hui
        "\u7279\u522b",  # te bie
        "\u5c31\u662f",
        "\u8fd9\u4e2a",
        "\u90a3\u4e2a",
        "\u771f\u7684",
        "\u975e\u5e38",
        "\u6bd4\u8f83",
        "\u8fd8\u662f",
        "\u53ef\u4ee5",
        "\u611f\u89c9",
        "\u89c9\u5f97",
        "\u6ca1\u6709",
        "\u4ec0\u4e48",
        "\u4e00\u70b9",
        "\u4e0b\u6b21",
        "\u5df2\u7ecf",
        "\u800c\u4e14",
        "\u4f46\u662f",
        "\u4e0d\u8fc7",
        "\u6240\u4ee5",
        "\u56e0\u4e3a",
        "\u5982\u679c",
        "\u73b0\u5728",
        "\u77e5\u9053",
        "\u4e1c\u897f",
        "\u65f6\u5019",
        "\u8fd8\u6709",
        "\u4e0d\u80fd",
        "\u4e0d\u4f1a",
        "\u4e0d\u662f",
        "\u6709\u70b9",
        "\u4e00\u4e9b",
        "\u8fd9\u6837",
        "\u90a3\u6837",
        "\u600e\u4e48",
        "\u4e00\u4e0b",
        "\u53d1\u73b0",
        "\u6ca1\u4ec0\u4e48",
        "\u4e0d\u4ec0\u4e48",
        "\u4e0d\u9519",
    ]
)


def _token_list(top_tokens):
    if not top_tokens:
        return []
    items = []
    for item in top_tokens:
        if isinstance(item, (list, tuple)):
            word = item[0]
            try:
                weight = float(item[1])
            except (TypeError, ValueError):
                weight = 0.0
        else:
            word = item
            weight = 0.0
        word = str(word).strip()
        if word and _WORD_RE.match(word):
            items.append((weight, word))
    items.sort(key=lambda p: p[0], reverse=True)
    return [word for _, word in items]


def extract_tags(text, top_tokens=None, max_tags=4):
    text = str(text or "")
    tags = []
    if text.strip():
        matches = _drop_modifier_matches(_aspect_matches(text))
        polar = _polar_assignment(text, matches)
        for idx, m in enumerate(matches):
            aspect = m["aspect"]
            extra = polar.get(idx)
            tag = aspect + extra[1] if extra else aspect
            tag = _trim(tag, aspect)
            if tag not in tags:
                tags.append(tag)
    if len(tags) < MIN_TAGS:
        for word in _token_list(top_tokens):
            if len(tags) >= MIN_TAGS:
                break
            if word in tags or word in STOP_FALLBACK:
                continue
            if any(word in t for t in tags):
                continue
            tags.append(word)
    return tags[:max_tags]
