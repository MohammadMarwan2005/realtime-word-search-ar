"""B1 - Arabic letters: first the body of the letter, then its dots.

ب ت ث have the same body, only the dots differ (likewise ج ح خ, د ذ, ر ز, س ش, ص ض, ط ظ, ع غ).
So the body alone is matched with templates, and the number and the side of the dots decide
inside the group. The result is an ordinary Reading, so voting, search, tracking and drawing
are the same as for English.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from .letters import ASSETS, G, INNER, PAD, Reading, cell_components, ink_size, normalize_glyph, unit
from .preprocess import denoise, normalize_background, threshold_otsu

CELL = 64                       # dots are small: read at a higher resolution than English
ALPHABET_AR = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"

# letters whose bodies are the same shape: they share the best body score
GROUPS = ["ا", "بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ", "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي"]
# letter -> (number of dots, side): +1 above the body, -1 below / inside the lower half
DOTS = {"ب": (1, -1), "ت": (2, 1), "ث": (3, 1), "ج": (1, -1), "خ": (1, 1), "ذ": (1, 1), "ز": (1, 1),
        "ش": (3, 1), "ض": (1, 1), "ظ": (1, 1), "غ": (1, 1), "ف": (1, 1), "ق": (2, 1), "ن": (1, 1), "ي": (2, -1)}
DOT_COST = 0.16                 # score lost per wrong dot, and for dots on the wrong side


@dataclass
class ArabicGlyphs:
    ink: np.ndarray             # bodies only
    present: np.ndarray
    size: np.ndarray
    dot_area: np.ndarray        # total area of the dots, in pixels
    dot_parts: np.ndarray       # how many separate dot components
    dot_pos: np.ndarray         # rows x cols x 2: dots' centre minus body's centre (y, x), in body sizes
    unit_dot: float             # area of one dot on this sheet

    def rot90(self, k):
        k %= 4
        if k == 0:
            return self
        pos, size = np.rot90(self.dot_pos, k), np.rot90(self.size, k)
        for _ in range(k):                                  # counter-clockwise: (y, x) -> (-x, y)
            pos = np.stack([-pos[:, :, 1], pos[:, :, 0]], 2)
        if k % 2:
            size = size[:, :, ::-1]
        return ArabicGlyphs(np.rot90(np.rot90(self.ink, k, (0, 1)), k, (2, 3)).copy(), np.rot90(self.present, k).copy(),
                            size.copy(), np.rot90(self.dot_area, k), np.rot90(self.dot_parts, k), pos.copy(), self.unit_dot)

    def dot_count(self):
        """Touching dots melt into one blob, so the area counts too, not only the components."""
        by_area = np.round(self.dot_area / max(self.unit_dot, 1e-6))
        n = np.where(self.dot_parts > 0, np.maximum(self.dot_parts, by_area), 0)
        return np.clip(n, 0, 3).astype(int)


def split_body(stats, ids):
    """Largest component = body, the others = dots (or the small mark inside kaf)."""
    main = max(ids, key=lambda i: stats[i, 4])
    dots = [i for i in ids if i != main and stats[i, 4] > 0.008 * stats[main, 4]]
    return main, dots


def extract_arabic(warped_gray, rows, cols, cell_px=CELL) -> ArabicGlyphs:
    # a strict threshold (no hysteresis) keeps the dots apart from the body
    norm = normalize_background(denoise(warped_gray), cell_px * 0.7)
    mask = threshold_otsu(norm)
    lab, st, cells = cell_components(mask, rows, cols, cell_px, 0.03, 1.3)
    P = G + 2 * PAD
    ink = np.zeros((rows, cols, P, P), np.float32)
    present = np.zeros((rows, cols), bool)
    size = np.zeros((rows, cols, 2), np.float32)
    area = np.zeros((rows, cols), np.float32)
    parts = np.zeros((rows, cols), int)
    pos = np.zeros((rows, cols, 2), np.float32)
    dark = float(np.percentile(norm[mask > 0], 25)) if mask.any() else 0.0
    soft = np.clip((255.0 - norm.astype(np.float32)) / max(255.0 - dark, 30), 0, 1)
    singles = []
    for (r, c), ids in cells.items():
        main, dots = split_body(st, ids)
        x, y, w, h = st[main, :4]
        if max(w, h) < 0.15 * cell_px:
            continue
        x0, y0, x1, y1 = max(0, x - 1), max(0, y - 1), x + w + 1, y + h + 1
        m = cv2.dilate((lab[y0:y1, x0:x1] == main).astype(np.uint8), np.ones((3, 3), np.uint8))
        for i in dots:                                      # do not take the edge of a near dot
            m[lab[y0:y1, x0:x1] == i] = 0
        piece = soft[y0:y1, x0:x1] * m
        g = normalize_glyph(piece, P, INNER)
        if g is None:
            continue
        ink[r, c], present[r, c], size[r, c] = g, True, ink_size(piece)
        if dots:
            a = np.array([float(st[i, 4]) for i in dots])
            ctr = np.array([[st[i, 1] + st[i, 3] / 2, st[i, 0] + st[i, 2] / 2] for i in dots])
            p = (ctr * a[:, None]).sum(0) / a.sum()
            pos[r, c] = (p - [y + h / 2, x + w / 2]) / max(w, h)
            area[r, c], parts[r, c] = a.sum(), len(dots)
            singles += [float(st[i, 4]) for i in dots
                        if 0.6 < st[i, 2] / max(st[i, 3], 1) < 1.7]
    unit_dot = float(np.percentile(singles, 40)) if singles else 1.0
    return ArabicGlyphs(ink, present, size, area, parts, pos, unit_dot)


class ArabicReader:
    """Same interface as LetterReader: glyphs(), classify(), read()."""
    cell_px = CELL

    def __init__(self, use_dots=True):
        d = np.load(ASSETS / "templates_arabic.npz")
        self.alphabet = ALPHABET_AR
        self.use_dots = use_dots
        self.T = d["bodies"].astype(np.float32) / 255              # 28 x fonts x G x G
        self.sizes = d["sizes"]
        self.L, self.F = self.T.shape[:2]
        self.U = unit(self.T.reshape(self.L * self.F, -1))
        self.groups = [[ALPHABET_AR.index(c) for c in g] for g in GROUPS]
        self.count = np.array([DOTS.get(c, (0, 0))[0] for c in ALPHABET_AR])
        self.side = np.array([DOTS.get(c, (0, 0))[1] for c in ALPHABET_AR])

    def glyphs(self, warped_gray, rows, cols, cell_px=CELL):
        return extract_arabic(warped_gray, rows, cols, cell_px)

    def read(self, warped_gray, rows, cols, cell_px=CELL):
        return self.classify(self.glyphs(warped_gray, rows, cols, cell_px))

    def classify(self, g: ArabicGlyphs) -> Reading:
        rows, cols = g.present.shape
        N = rows * cols
        ok = g.present.ravel()
        core = g.ink[:, :, PAD:-PAD, PAD:-PAD].reshape(N, -1)
        # step 1: the body
        ncc = (unit(core) @ self.U.T).reshape(N, self.L, self.F)
        if ok.any():
            size = g.size.reshape(N, 2)
            rel = np.log(np.maximum(size.max(1), 1) / max(float(np.median(size[ok].max(1))), 1))
            ncc = ncc - 0.10 * np.clip(np.abs(rel[:, None, None] - self.sizes[None]) - 0.10, 0, 1)
            top = np.argsort(-ncc[ok].max(1).mean(0))[:3]
            w = np.full(self.F, -0.03, np.float32)
            w[top] = 0
            ncc = ncc + w
        body = ncc.max(2)
        for ids in self.groups:
            body[:, ids] = body[:, ids].max(1, keepdims=True)
        scores = body
        # step 2: the dots
        if self.use_dots:
            n = g.dot_count().ravel()
            dy = g.dot_pos.reshape(N, 2)[:, 0]
            miss = np.abs(n[:, None] - self.count[None]).astype(np.float32)
            side = np.where(dy < -0.12, 1, np.where(dy > 0.0, -1, 0))        # +1 above, -1 below
            wrong = (n[:, None] > 0) & (self.count[None] > 0) & (side[:, None] * self.side[None] < 0)
            cost = DOT_COST * np.minimum(miss, 2) + DOT_COST * wrong
            kaf = ALPHABET_AR.index("ك")                                     # its inner mark is not a dot
            cost[:, kaf] = np.where(n <= 2, 0.0, 0.08)
            scores = body - cost
        scores = np.clip(scores, 0, None)
        scores[~ok] = 0
        return Reading(scores.reshape(rows, cols, self.L).astype(np.float32), g.present.copy(), self.alphabet)


@lru_cache(maxsize=1)
def _pictures():
    d = np.load(ASSETS / "templates_arabic.npz")
    return d["pictures"], d["widths"]


@lru_cache(maxsize=1024)
def letter_picture(ch, px):
    """Isolated letter for the status bar (OpenCV has no Arabic text)."""
    pics, widths = _pictures()
    i = ALPHABET_AR.find(ch)
    if i < 0:
        return np.zeros((px, px // 2), np.uint8)
    p = pics[i][:, :int(widths[i])]
    s = px / p.shape[0]
    return cv2.resize(p, (max(1, round(p.shape[1] * s)), px), interpolation=cv2.INTER_AREA)
