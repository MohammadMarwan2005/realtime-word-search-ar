"""T3 - letter reader: connected components + template matching + a second feature.

No learning of any kind: the templates are pictures of A..Z drawn from ordinary fonts
(tools/build_templates.py) and the score is a normalised cross-correlation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .preprocess import denoise, hysteresis, normalize_background, threshold_adaptive, threshold_otsu

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
G = 32                         # template side
INNER = 28                     # the letter's longer side inside the template
PAD = 2                        # extra border of a cell glyph, so matchTemplate can slide +-2 px
CELL = 48                      # cell size used for reading
HOLES = {**{c: 0 for c in ALPHABET}, **{c: 1 for c in "ADOPQR"}, "B": 2}
ASSETS = Path(__file__).parent / "assets"


def ink_size(ink):
    """(height, width) of the ink with sub-pixel edges (sum of the row / column maxima)."""
    return float(ink.max(1).sum()), float(ink.max(0).sum())


def normalize_glyph(ink, size=G, inner=INNER):
    """Crop to the ink, scale the longer side to `inner`, centre. Keeps the aspect ratio.

    ink: float32, 1 = letter, 0 = paper.
    """
    ys, xs = np.where(ink > 0.4)
    if len(xs) < 4:
        return None
    crop = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    s = inner / max(h, w)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    out = np.zeros((size, size), np.float32)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y:y + nh, x:x + nw] = crop
    return cv2.GaussianBlur(out, (3, 3), 0.7)


def unit(v):
    """Zero mean, unit length: the dot product of two such vectors is the NCC."""
    v = v - v.mean(-1, keepdims=True)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)


def count_holes(glyph, min_frac=0.006):
    """Closed white regions inside a letter (second feature: O has 1, C has 0, B has 2)."""
    big = cv2.resize(glyph, None, fx=2, fy=2, interpolation=cv2.INTER_LINEAR)
    paper = (big < 0.5).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(paper, connectivity=4)
    border = (st[:, 0] == 0) | (st[:, 1] == 0) | (st[:, 0] + st[:, 2] == big.shape[1]) | \
             (st[:, 1] + st[:, 3] == big.shape[0])
    ok = ~border & (st[:, 4] > min_frac * big.size)
    ok[0] = False                                       # label 0 is the ink itself
    return int(ok.sum())


def corner_asymmetry(glyph):
    """Ink that the lower-right part has and its mirror image has not, minus the opposite.

    O is symmetric (about 0), the tail of Q gives a clearly positive value. It does not depend on the font, unlike the templates.
    """
    h, w = glyph.shape
    right, left = glyph[int(h * .56):, w // 2:], glyph[int(h * .56):, :w - w // 2][:, ::-1]
    d = right - left
    pos, neg = float(np.clip(d, 0, None).sum()), float(np.clip(-d, 0, None).sum())
    return (pos if pos > neg else -neg) / (float(glyph.sum()) + 1e-6)


def stem_ratio(glyph):
    """Width just below the middle divided by the width at the top. V: above 0.55, Y: below 0.5."""
    on = glyph > 0.4
    ys = np.flatnonzero(on.any(1))
    if len(ys) < 8:
        return 0.54
    top, h = ys[0], ys[-1] - ys[0] + 1

    def width(t):
        xs = np.flatnonzero(on[min(int(top + h * t), len(on) - 1)])
        return xs[-1] - xs[0] + 1 if len(xs) else 0
    return float(np.mean([width(0.55), width(0.60), width(0.65)]) / max(1, width(0.1)))


# ---------------------------------------------------------------- cells -> glyphs
def binarize_grid(warped_gray, cell_px=CELL, method="normalized", filt="gaussian"):
    """Ink mask of the whole rectified grid. Also returns the background-normalised image."""
    norm = normalize_background(denoise(warped_gray, filt), cell_px * 0.7)
    if method == "normalized":
        return hysteresis(norm), norm
    if method == "otsu":
        return threshold_otsu(denoise(warped_gray, filt)), warped_gray
    if method == "adaptive":
        return threshold_adaptive(denoise(warped_gray, filt), cell_px | 1, 12), norm
    raise ValueError(method)


@dataclass
class Glyphs:
    ink: np.ndarray            # rows x cols x (G+2PAD) x (G+2PAD), float32 0..1
    present: np.ndarray        # rows x cols, bool
    size: np.ndarray           # rows x cols x 2: height and width of the letter in pixels

    def rot90(self, k):
        if k % 4 == 0:
            return self
        size = np.rot90(self.size, k)
        return Glyphs(np.rot90(np.rot90(self.ink, k, (0, 1)), k, (2, 3)).copy(), np.rot90(self.present, k).copy(),
                      (size[:, :, ::-1] if k % 2 else size).copy())


def cell_components(mask, rows, cols, cell_px=CELL, min_side=0.05, max_side=1.05):
    """Assign connected components to cells by their centre; drops frame/grid lines and dust."""
    n, lab, st, ctr = cv2.connectedComponentsWithStats(mask, connectivity=8)
    big = np.maximum(st[:, 2], st[:, 3])
    cells = {}
    min_area = (cell_px * min_side) ** 2
    for i in range(1, n):
        if st[i, 4] < min_area or big[i] > max_side * cell_px:
            continue
        cx, cy = st[i, 0] + st[i, 2] / 2, st[i, 1] + st[i, 3] / 2
        c, r = int(cx // cell_px), int(cy // cell_px)
        if 0 <= r < rows and 0 <= c < cols:
            cells.setdefault((r, c), []).append(i)
    return lab, st, cells


def extract_glyphs(warped_gray, rows, cols, cell_px=CELL, method="normalized", filt="gaussian") -> Glyphs:
    mask, norm = binarize_grid(warped_gray, cell_px, method, filt)
    lab, st, cells = cell_components(mask, rows, cols, cell_px)
    P = G + 2 * PAD
    ink = np.zeros((rows, cols, P, P), np.float32)
    present = np.zeros((rows, cols), bool)
    size = np.zeros((rows, cols, 2), np.float32)
    dark = float(np.percentile(norm[mask > 0], 25)) if mask.any() else 0.0
    soft = np.clip((255.0 - norm.astype(np.float32)) / max(255.0 - dark, 30), 0, 1)
    kernel = np.ones((3, 3), np.uint8)
    for (r, c), ids in cells.items():
        main = max(ids, key=lambda i: st[i, 4])
        # extra pieces only if they are a real part of a broken letter
        ids = [i for i in ids if i == main or st[i, 4] > 0.15 * st[main, 4]]
        x0 = max(0, min(st[i, 0] for i in ids) - 1)
        y0 = max(0, min(st[i, 1] for i in ids) - 1)
        x1 = max(st[i, 0] + st[i, 2] for i in ids) + 1
        y1 = max(st[i, 1] + st[i, 3] for i in ids) + 1
        if max(x1 - x0, y1 - y0) < 0.2 * cell_px:
            continue
        part = lab[y0:y1, x0:x1]
        m = np.isin(part, ids).astype(np.uint8)
        m = cv2.dilate(m, kernel)
        piece = soft[y0:y1, x0:x1] * m
        g = normalize_glyph(piece, P, INNER)
        if g is not None:
            ink[r, c], present[r, c], size[r, c] = g, True, ink_size(piece)
    return Glyphs(ink, present, size)


# ---------------------------------------------------------------- readings
@dataclass
class Reading:
    """What the reader believes about every cell."""
    scores: np.ndarray                 # rows x cols x letters
    present: np.ndarray                # rows x cols
    alphabet: str = ALPHABET

    def __post_init__(self):
        self.order = np.argsort(-self.scores, axis=2, kind="stable")

    @property
    def shape(self):
        return self.scores.shape[:2]

    @property
    def index(self):
        return np.where(self.present, self.order[:, :, 0], -1)

    @property
    def matrix(self):
        """rows x cols array of letters, '?' where the cell could not be read."""
        chars = np.array(list(self.alphabet) + ["?"])
        return chars[self.index]

    @property
    def confidence(self):
        """0..1: high when the best score is high AND the runner-up is far behind."""
        s = np.take_along_axis(self.scores, self.order[:, :, :2], 2)
        level = np.clip((s[:, :, 0] - 0.55) / 0.35, 0, 1)
        margin = np.clip((s[:, :, 0] - s[:, :, 1]) / 0.12, 0, 1)
        return np.where(self.present, level * (0.35 + 0.65 * margin), 0.0)

    def candidates(self, r, c, k=3):
        """The best k letters of a cell: [(letter, score), ...]."""
        return [(self.alphabet[i], float(self.scores[r, c, i])) for i in self.order[r, c, :k]]


class LetterReader:
    cell_px = CELL                 # size of the cells it wants to receive

    def __init__(self, use_second_feature=True, method="normalized", filt="gaussian", templates=None):
        d = np.load(templates or ASSETS / "templates_latin.npz")
        self.alphabet = ALPHABET
        self.fonts = [str(f) for f in d["fonts"]]
        self.T = d["templates"].astype(np.float32) / 255          # 26 x fonts x G x G
        self.sizes = d["sizes"]                                   # 26 x fonts x 2, relative to capital H
        self.L, self.F = self.T.shape[:2]
        self.U = unit(self.T.reshape(self.L * self.F, -1))
        self.use_second_feature, self.method, self.filt = use_second_feature, method, filt
        self.O, self.Q, self.V, self.Y = (ALPHABET.index(c) for c in "OQVY")
        self.tpl_holes = np.array([HOLES[c] for c in ALPHABET])

    def glyphs(self, warped_gray, rows, cols, cell_px=CELL) -> Glyphs:
        return extract_glyphs(warped_gray, rows, cols, cell_px, self.method, self.filt)

    def read(self, warped_gray, rows, cols, cell_px=CELL) -> Reading:
        return self.classify(self.glyphs(warped_gray, rows, cols, cell_px))

    def classify(self, g: Glyphs, refine=True) -> Reading:
        rows, cols = g.present.shape
        N = rows * cols
        ink = g.ink.reshape(N, *g.ink.shape[2:])
        core = ink[:, PAD:-PAD, PAD:-PAD]
        # 1) NCC of every cell with every template (same numbers as TM_CCOEFF_NORMED without shift)
        ncc = (unit(core.reshape(N, -1)) @ self.U.T).reshape(N, self.L, self.F)
        # 2) one sheet uses one font: trust the fonts that explain the whole sheet best
        ok = g.present.ravel()
        if ok.any():
            top = np.argsort(-ncc[ok].max(1).mean(0))[:3]
            weight = np.full(self.F, -0.03, np.float32)
            weight[top] = 0
            ncc = ncc + weight
            if self.use_second_feature:
                ncc = ncc - self._size_penalty(g.size.reshape(N, 2), ok)
        best_font = ncc.argmax(2)
        scores = ncc.max(2)
        if refine:
            self._refine(ink, core, ok, scores, best_font)
        scores[~ok] = 0
        return Reading(scores.reshape(rows, cols, self.L), g.present.copy(), self.alphabet)

    def _size_penalty(self, size, ok):
        """Capitals of one font share one height, except letters with a tail (Q, sometimes J).
        Templates are scaled to the same box, so this information must be compared separately."""
        rel = size / max(float(np.median(size[ok, 0])), 1.0)
        dh = np.abs(rel[:, None, None, 0] - self.sizes[None, :, :, 0])
        dw = np.abs(rel[:, None, None, 1] - self.sizes[None, :, :, 1])
        return 0.35 * np.clip(dh - 0.03, 0, 0.2) + 0.12 * np.clip(dw - 0.05, 0, 0.4)

    def _refine(self, ink, core, ok, scores, best_font):
        """Best few letters again: matchTemplate with a small slide, then the second feature."""
        order = np.argsort(-scores, axis=1)[:, :5]
        base = scores.copy()
        for i in np.flatnonzero(ok):
            cand = [k for k in order[i] if scores[i, k] > scores[i, order[i, 0]] - 0.15]
            if len(cand) == 1 and order[i, 0] not in (self.O, self.Q, self.V, self.Y):
                continue
            for k in cand:
                t = self.T[k, best_font[i, k]]
                m = float(cv2.matchTemplate(ink[i], t, cv2.TM_CCOEFF_NORMED).max())
                scores[i, k] = max(base[i, k], base[i, k] + m - self._plain(core[i], t))
            if not self.use_second_feature:
                continue
            self._shape_feature(core[i], i, scores)
            a, b = np.argsort(-scores[i])[:2]
            if scores[i, a] - scores[i, b] < 0.10:
                self._second_feature(core[i], i, a, b, scores, best_font)

    def _shape_feature(self, glyph, i, scores):
        """O or Q: asymmetry of the lower corners (O < 0.02, Q > 0.04 in 12 fonts).
        V or Y: is there a single stem below the middle? (V > 0.56, Y < 0.52)"""
        best = int(scores[i].argmax())
        if best in (self.O, self.Q):
            self._decide(scores[i], self.Q, self.O, (corner_asymmetry(glyph) - 0.032) * 4)
        elif best in (self.V, self.Y):
            self._decide(scores[i], self.V, self.Y, (stem_ratio(glyph) - 0.52) * 0.6)

    @staticmethod
    def _decide(row, a, b, evidence):
        """evidence > 0 speaks for a, < 0 for b. The better of the two keeps the top score."""
        top = max(row[a], row[b])
        d = 0.5 * float(np.clip(row[a] - row[b], -0.06, 0.06)) + float(np.clip(evidence, -0.08, 0.08))
        row[b], row[a] = top - max(0, d), top - max(0, -d)

    @staticmethod
    def _plain(glyph, t):
        return float(cv2.matchTemplate(glyph, t, cv2.TM_CCOEFF_NORMED)[0, 0])

    def _second_feature(self, glyph, i, a, b, scores, best_font):
        """Two similar letters: look at what makes them different.

        (the third feature, relative size, is applied to every letter in _size_penalty)
        holes  - number of closed holes (O/C, D/L, R/K, B/E ...)
        region - compare only the pixels where the two templates differ
                 (tail of Q, left corners of D, bottom of U and V)
        """
        ha, hb = self.tpl_holes[a], self.tpl_holes[b]
        if ha != hb:
            h = count_holes(glyph)
            if h == ha:
                scores[i, b] -= 0.04
            elif h == hb:
                scores[i, a] -= 0.04
        ta, tb = self.T[a, best_font[i, a]], self.T[b, best_font[i, b]]
        diff = ta - tb
        e = float((diff * diff).sum())
        if e > 1e-3:
            d = float(((glyph - (ta + tb) / 2) * diff).sum()) / e      # +0.5: exactly a, -0.5: exactly b
            d = float(np.clip(d, -0.5, 0.5))
            scores[i, a] += 0.08 * d
            scores[i, b] -= 0.08 * d
