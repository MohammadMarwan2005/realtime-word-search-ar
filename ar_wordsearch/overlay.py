"""T5 - coloured lines on a flat canvas, projected on the frame; status bar; debug drawings."""
from __future__ import annotations

import cv2
import numpy as np

from .grid import project

CANVAS_CELL = 48
# BGR, one colour per word
PALETTE = [(60, 76, 231), (219, 136, 46), (96, 174, 39), (18, 156, 243), (173, 68, 142),
           (133, 160, 22), (147, 64, 232), (43, 110, 139), (200, 180, 0), (80, 80, 200)]
NAVY, WHITE = (94, 55, 24), (255, 255, 255)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def word_colors(words):
    return {w: PALETTE[i % len(PALETTE)] for i, w in enumerate(words)}


class Overlay:
    """The canvas is drawn only when the results change; every frame just warps it."""

    ALPHA = 0.48

    def __init__(self):
        self.color = self.alpha = None
        self.version = 0

    def draw(self, result, rows, cols, colors, variant=0):
        s = CANVAS_CELL
        size = (cols * s, rows * s)
        color = np.zeros((size[1], size[0], 3), np.uint8)              # colour already multiplied by alpha
        alpha = np.zeros((size[1], size[0]), np.uint8)
        for w in result.found:
            matches = result.matches[w]
            if matches[0].direction == "PATH":                         # B2: one path at a time
                matches = [matches[variant % len(matches)]]
            for m in matches:
                layer = np.zeros_like(alpha)
                pts = [(int((c + 0.5) * s), int((r + 0.5) * s)) for r, c in m.cells]
                thick = int(s * 0.62)
                for a, b in zip(pts[:-1], pts[1:]):                    # round ends come with cv2.line
                    cv2.line(layer, a, b, 255, thick, cv2.LINE_AA)
                if m.uncertain:                                        # hollow line: found with doubt
                    inner = np.zeros_like(alpha)
                    for a, b in zip(pts[:-1], pts[1:]):
                        cv2.line(inner, a, b, 255, thick - 12, cv2.LINE_AA)
                    layer = cv2.subtract(layer, cv2.convertScaleAbs(inner, alpha=0.75))
                self._over(color, alpha, layer, colors[w], self.ALPHA)
                if m.direction == "PATH":
                    self._path_marks(color, alpha, pts, colors[w])
        self.color, self.alpha = color, alpha
        self.version += 1

    @staticmethod
    def _over(color, alpha, layer, bgr, opacity):
        a = cv2.convertScaleAbs(layer, alpha=opacity)
        inv = 255 - a
        for i in range(3):
            color[:, :, i] = cv2.add(cv2.multiply(color[:, :, i], inv, scale=1 / 255),
                                     cv2.convertScaleAbs(a, alpha=bgr[i] / 255))
        alpha[:] = cv2.add(cv2.multiply(alpha, inv, scale=1 / 255), a)

    def _path_marks(self, color, alpha, pts, bgr):
        """Small numbers along a bent path, and an arrow at its end."""
        dark = tuple(int(v * 0.45) for v in bgr)
        layer = np.zeros_like(alpha)
        a, b = np.array(pts[-2], float), np.array(pts[-1], float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        tri = np.array([b + d * 22, b + d * 6 + n * 13, b + d * 6 - n * 13])
        cv2.fillConvexPoly(layer, tri.astype(np.int32), 255, cv2.LINE_AA)
        self._over(color, alpha, layer, dark, 0.9)
        for i, (x, y) in enumerate(pts, 1):
            c = (x - 14, y - 14)
            layer = np.zeros_like(alpha)
            cv2.circle(layer, c, 8, 255, -1, cv2.LINE_AA)
            self._over(color, alpha, layer, dark, 0.95)
            t = str(i)
            layer = np.zeros_like(alpha)
            (tw, th), _ = cv2.getTextSize(t, FONT, 0.36, 1)
            cv2.putText(layer, t, (c[0] - tw // 2, c[1] + th // 2), FONT, 0.36, 255, 1, cv2.LINE_AA)
            self._over(color, alpha, layer, WHITE, 1.0)

    def project(self, frame, H, visible=None):
        """Paint the canvas on the frame. H: image -> grid units; its inverse carries the canvas."""
        if self.alpha is None or not self.alpha.any():
            return frame
        color, alpha = self.color, self.alpha
        if visible is not None and visible.min() < 250:                # do not draw over the hand
            m = cv2.resize(visible, (alpha.shape[1], alpha.shape[0]), interpolation=cv2.INTER_LINEAR)
            alpha = cv2.multiply(alpha, m, scale=1 / 255)
            color = cv2.multiply(color, cv2.merge([m, m, m]), scale=1 / 255)
        h, w = alpha.shape
        M = np.linalg.inv(np.diag([CANVAS_CELL, CANVAS_CELL, 1.0]) @ H)
        q = project(M, [[0, 0], [w, 0], [w, h], [0, h]])
        x0, y0 = np.maximum(np.floor(q.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(q.max(0)).astype(int) + 1, [frame.shape[1], frame.shape[0]])
        if x1 - x0 < 2 or y1 - y0 < 2:
            return frame
        M = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1.0]]) @ M
        size = (int(x1 - x0), int(y1 - y0))
        col = cv2.warpPerspective(color, M, size, flags=cv2.INTER_LINEAR)
        inv = 255 - cv2.warpPerspective(alpha, M, size, flags=cv2.INTER_LINEAR)
        roi = frame[y0:y1, x0:x1]
        frame[y0:y1, x0:x1] = cv2.add(cv2.multiply(roi, cv2.merge([inv, inv, inv]), scale=1 / 255), col)
        return frame


# ---------------------------------------------------------------- status bar
_glyph_cache: dict = {}


def text_mask(text, px):
    """White-on-black picture of a word. OpenCV cannot draw Arabic, so Arabic words are put
    together from the letter templates that ship with the package (separate letters, right to left)."""
    key = (text, px)
    if key in _glyph_cache:
        return _glyph_cache[key]
    if text.isascii():
        scale = px / 30
        t = max(1, round(px / 11))
        (w, h), b = cv2.getTextSize(text, FONT, scale, t)
        im = np.zeros((h + b + 4, w + 4), np.uint8)
        cv2.putText(im, text, (2, h + 2), FONT, scale, 255, t, cv2.LINE_AA)
    else:
        from .arabic import letter_picture
        parts = [letter_picture(ch, int(px * 1.25)) for ch in reversed(text)]
        im = np.hstack(parts)
    _glyph_cache[key] = im
    return im


def _paste(img, mask, x, y, bgr):
    """Draw a text mask with its left edge at x, vertically centred on y."""
    h, w = mask.shape
    y0 = int(y - h / 2)
    x0 = int(x)
    a = mask[max(0, -y0):max(0, img.shape[0] - y0), :max(0, img.shape[1] - x0)]
    y0 = max(0, y0)
    if a.size == 0:
        return
    roi = img[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]
    A = cv2.merge([a] * 3)
    roi[:] = cv2.add(cv2.multiply(roi, 255 - A, scale=1 / 255),
                     cv2.multiply(np.full_like(roi, bgr), A, scale=1 / 255))


def _chips(bar, x, y, words, px, style):
    """Row(s) of word boxes; wraps to a new line. Returns the y of the last line."""
    left = x
    for w in words:
        label, fill, border = style(w)
        m = text_mask(label, px)
        bw = m.shape[1] + px
        if x + bw > bar.shape[1] - 8 and x > left:
            x, y = left, y + int(px * 2)
        h = int(px * 0.82)
        cv2.rectangle(bar, (x, y - h), (x + bw, y + h), fill, -1, cv2.LINE_AA)
        if border:
            cv2.rectangle(bar, (x, y - h), (x + bw, y + h), border, 2, cv2.LINE_AA)
        _paste(bar, m, x + px // 2, y, WHITE)
        x += bw + px // 2
    return y


class StatusBar:
    """Found words in the colours of their lines, missing words in grey, state and FPS."""

    def __init__(self):
        self._key = self._img = None

    def render(self, width, height, result, colors, state, fps_text, note=""):
        px = int(np.clip(max(width, 0.65 * height) / 70, 11, 40))
        key = (width, id(result), state, note)
        if key != self._key:
            self._img = self._draw(width, px, result, colors, state, note)
            self._key = key
        bar = self._img.copy()
        if fps_text:
            m = text_mask(fps_text, int(px * 0.85))
            _paste(bar, m, width - m.shape[1] - 8, int(px * 1.3), WHITE)
        if len(_glyph_cache) > 600:
            _glyph_cache.clear()
        return bar

    @staticmethod
    def _draw(width, px, result, colors, state, note):
        bar = np.full((px * 12, width, 3), NAVY, np.uint8)
        y = int(px * 1.3)
        head = text_mask(f"STATE: {state}" + (f"   {note}" if note else ""), int(px * 0.85))
        _paste(bar, head, 10, y, WHITE)
        if result is not None:
            col = int(px * 9.5)
            y += int(px * 1.9)
            _paste(bar, text_mask(f"FOUND {len(result.found)}/{len(result.words)}", int(px * 0.85)), 10, y, WHITE)

            def found(w):
                m = result.matches[w]
                extra = "?" if m[0].uncertain else (f" x{len(m)}" if len(m) > 1 else "")
                return (w + extra if w.isascii() else w), colors[w], (WHITE if m[0].uncertain else None)
            y = _chips(bar, col, y, result.found, px, found)
            if result.missing:
                y += int(px * 1.9)
                _paste(bar, text_mask("NOT FOUND", int(px * 0.85)), 10, y, WHITE)
                y = _chips(bar, col, y, result.missing, px, lambda w: (w, (125, 118, 110), (115, 120, 250)))
        return bar[:min(len(bar), y + int(px * 1.3))]


def attach_bar(frame, bar, below):
    """below=True: extend the picture (photos). False: draw on the bottom of the frame itself (video)."""
    if below:
        return np.vstack([frame, bar])
    h = min(len(bar), frame.shape[0])
    roi = frame[-h:]
    roi[:] = cv2.addWeighted(roi, 0.18, bar[:h], 0.82, 0)
    return frame


def draw_debug(frame, engine):
    """Corners, letters read, confidence colours, covered cells, time per stage."""
    g = engine.grid
    if g is None:
        for q in engine.detector.last_candidates:
            cv2.polylines(frame, [np.int32(q)], True, (0, 200, 255), 1, cv2.LINE_AA)
    else:
        q = np.int32(project(g.H_inv, [[0, 0], [g.cols, 0], [g.cols, g.rows], [0, g.rows]]))
        cv2.polylines(frame, [q], True, (0, 255, 0), 2, cv2.LINE_AA)
        for i, p in enumerate(q):
            cv2.circle(frame, tuple(int(v) for v in p), 6, [(0, 0, 255), (0, 255, 255), (255, 0, 0), (255, 0, 255)][i], -1)
        rd = engine.reading
        if rd is not None and rd.shape == (g.rows, g.cols):
            m, conf = rd.matrix, rd.confidence
            ctr = g.cell_centers()
            size = g.cell_size_px()
            vis = engine.tracker.visible if engine.tracker is not None else np.ones(rd.shape, bool)
            for r in range(g.rows):
                for c in range(g.cols):
                    x, y = ctr[r, c]
                    col = (160, 160, 160) if not vis[r, c] else (0, 190, 0) if conf[r, c] > 0.6 else (0, 120, 255)
                    ch = m[r, c] if ord(m[r, c]) < 128 else "."
                    cv2.putText(frame, ch, (int(x + size * 0.12), int(y - size * 0.12)), FONT, size / 70, col, 1, cv2.LINE_AA)
    t = engine.timings
    lines = [f"{k}: {t.median(k):.1f} ms" for k in ("detect", "read", "search", "track", "draw", "total") if k in t.data]
    if engine.tracker is not None:
        lines += [f"inliers: {engine.tracker.inliers}", f"reproj: {engine.tracker.reprojection_px():.2f} px"]
    lines.append(f"full detections: {100 * engine.detections / max(1, engine.frames):.0f}% of frames")
    box = frame[4:14 + 20 * len(lines), 4:290]
    box[:] = cv2.convertScaleAbs(box, alpha=0.35)
    for i, s in enumerate(lines):
        cv2.putText(frame, s, (10, 24 + 20 * i), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
    return frame
