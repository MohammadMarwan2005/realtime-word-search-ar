"""T3 - word list and search engine (eight directions, exact then tolerant)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .grid import DIRECTIONS

LOW_CONFIDENCE = 0.60           # only cells below this may be replaced by another candidate
MAX_SCORE_DROP = 0.12           # and the candidate must be almost as good as the first one


class WordListError(RuntimeError):
    pass


def normalize_arabic(w):
    """Forms that a 28-letter sheet cannot show: hamza seats, taa marbuta, alef maqsura, tatweel."""
    w = "".join(ch for ch in unicodedata.normalize("NFC", w) if not unicodedata.combining(ch))
    return w.translate(str.maketrans("أإآٱىةؤئ", "اااايهوي", "ـء"))


def clean_word(line, lang="en"):
    if lang == "ar":
        return re.sub(r"[^ء-ي]", "", normalize_arabic(line))
    return re.sub(r"[^A-Z]", "", line.upper())


def load_words(path, lang="en") -> list[str]:
    """One word per line. Accepts UTF-8 with or without BOM, UTF-16 and Windows-1256."""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except OSError as e:
        raise WordListError(f"cannot read the word file: {path}") from e
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1256", errors="replace")
    words = [clean_word(line, lang) for line in text.splitlines()]
    words = list(dict.fromkeys(w for w in words if len(w) >= 2))
    if not words:
        raise WordListError(f"no words in {path.name} (expected one word per line)")
    return words


@dataclass
class Match:
    word: str
    cells: list                 # [(row, col), ...] from the first letter to the last
    direction: str              # "E", "SW", ... or "PATH"
    uncertain: bool = False     # found only by the tolerant search
    changed: list = field(default_factory=list)      # cells whose letter was replaced
    cost: float = 0.0

    @property
    def start(self):
        return self.cells[0]


@dataclass
class SearchResult:
    words: list
    matches: dict               # word -> list[Match], empty list = not found

    @property
    def found(self):
        return [w for w in self.words if self.matches[w]]

    @property
    def missing(self):
        return [w for w in self.words if not self.matches[w]]

    def value(self):
        """How convincing the result is; used to choose the sheet orientation."""
        v = 0.0
        for w in self.found:
            m = self.matches[w][0]
            v += len(w) * (0.5 if m.uncertain else 1.0)
        return v

    def to_dict(self):
        out = []
        for w in self.words:
            ms = self.matches[w]
            out.append({"word": w, "found": bool(ms), "uncertain": bool(ms) and ms[0].uncertain,
                        "occurrences": [{"start": [int(v) for v in m.start], "direction": m.direction,
                                         "cells": [[int(r), int(c)] for r, c in m.cells]} for m in ms]})
        return out


def _runs(rows, cols, length):
    """Every straight run of `length` cells: (direction, rows array, cols array)."""
    k = np.arange(length)
    for name, (dr, dc) in DIRECTIONS.items():
        r0, r1 = max(0, -dr * (length - 1)), rows - max(0, dr * (length - 1))
        c0, c1 = max(0, -dc * (length - 1)), cols - max(0, dc * (length - 1))
        if r1 <= r0 or c1 <= c0:
            continue
        rr, cc = np.meshgrid(np.arange(r0, r1), np.arange(c0, c1), indexing="ij")
        yield name, rr.reshape(-1, 1) + dr * k, cc.reshape(-1, 1) + dc * k


def _dedupe(matches):
    """A palindrome is found once from each end: keep one line per set of cells."""
    seen, out = set(), []
    for m in matches:
        key = frozenset(m.cells)
        if key not in seen:
            seen.add(key)
            out.append(m)
    return out


def allowed_changes(word):
    """0 for very short words (a wrong find would be likely), 1, or 2 for long words."""
    return 0 if len(word) < 5 else 1 if len(word) < 7 else 2


def search_exact(index, words, alphabet):
    """index: rows x cols matrix of letter numbers (-1 = unreadable)."""
    rows, cols = index.shape
    code = {ch: i for i, ch in enumerate(alphabet)}
    out = {}
    for w in words:
        if len(w) > max(rows, cols) or any(ch not in code for ch in w):
            out[w] = []
            continue
        target = np.array([code[ch] for ch in w])
        hits = []
        for name, rr, cc in _runs(rows, cols, len(w)):
            for i in np.flatnonzero((index[rr, cc] == target).all(1)):
                hits.append(Match(w, [(int(a), int(b)) for a, b in zip(rr[i], cc[i])], name))
        out[w] = _dedupe(hits)
    return out


def search_tolerant(reading, word):
    """At most 1-2 letters replaced, only in low-confidence cells, only by their next candidates."""
    k = allowed_changes(word)
    rows, cols = reading.shape
    if k == 0 or len(word) > max(rows, cols) or any(ch not in reading.alphabet for ch in word):
        return []
    target = np.array([reading.alphabet.index(ch) for ch in word])
    index, conf, S = reading.index, reading.confidence, reading.scores
    top = S.max(2)
    third = np.take_along_axis(S, reading.order[:, :, 2:3], 2)[:, :, 0]
    best = None
    for name, rr, cc in _runs(rows, cols, len(word)):
        wrong = index[rr, cc] != target
        nw = wrong.sum(1)
        s = S[rr, cc, target]
        drop = top[rr, cc] - s
        ok = (conf[rr, cc] < LOW_CONFIDENCE) & (drop < MAX_SCORE_DROP) & (s >= third[rr, cc]) & reading.present[rr, cc]
        for i in np.flatnonzero((nw >= 1) & (nw <= k) & (ok | ~wrong).all(1)):
            cost = float(drop[i][wrong[i]].sum())
            if best is None or cost < best.cost:
                cells = [(int(a), int(b)) for a, b in zip(rr[i], cc[i])]
                best = Match(word, cells, name, True, [c for c, bad in zip(cells, wrong[i]) if bad], cost)
    return [best] if best else []


def search_words(reading, words, tolerant=True) -> SearchResult:
    matches = search_exact(reading.index, words, reading.alphabet)
    if tolerant:
        for w in words:
            if not matches[w]:
                matches[w] = search_tolerant(reading, w)
    return SearchResult(list(words), matches)


def choose_orientation(readings, words, search=search_words):
    """readings: the grid read in the four rotations. The number of words found decides;
    the mean confidence only breaks ties (N, S, Z, H, O, X look the same after 180 degrees)."""
    best = None
    for k, rd in enumerate(readings):
        res = search(rd, words)
        key = (res.value(), float(rd.confidence.mean()))
        if best is None or key > best[0]:
            best = (key, k, rd, res)
    return best[1], best[2], best[3]
