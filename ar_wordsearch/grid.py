"""T2 - find the grid frame, rectify it, count rows/columns, build the cell map."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .preprocess import hysteresis, normalize_background, threshold_adaptive

MIN_N, MAX_N = 8, 16          # allowed grid size
CANON = 640                   # side of the first rectified image

DIRECTIONS = {"E": (0, 1), "SE": (1, 1), "S": (1, 0), "SW": (1, -1),
              "W": (0, -1), "NW": (-1, -1), "N": (-1, 0), "NE": (-1, 1)}


@dataclass
class Grid:
    """H maps image pixels -> grid units, where cell (r, c) is the unit square [c,c+1] x [r,r+1]."""
    H: np.ndarray
    rows: int
    cols: int
    corners: np.ndarray                    # 4x2 frame corners in the image, clockwise from top-left
    score: float = 0.0
    frame_units: np.ndarray = field(default=None)   # the same 4 corners in grid units

    @property
    def H_inv(self):
        return np.linalg.inv(self.H)

    def warp(self, image, cell_px):
        """Rectified grid with square cells of cell_px pixels."""
        S = np.diag([cell_px, cell_px, 1.0])
        return cv2.warpPerspective(image, S @ self.H, (self.cols * cell_px, self.rows * cell_px),
                                   flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def cell_center(self, r, c):
        """Centre of a cell in the image (uses the inverse matrix)."""
        return project(self.H_inv, [[c + 0.5, r + 0.5]])[0]

    def cell_centers(self):
        cc, rr = np.meshgrid(np.arange(self.cols) + 0.5, np.arange(self.rows) + 0.5)
        return project(self.H_inv, np.stack([cc.ravel(), rr.ravel()], 1)).reshape(self.rows, self.cols, 2)

    def cell_size_px(self) -> float:
        """Side of a cell in the image: square root of the mean cell area."""
        q = project(self.H_inv, [[0, 0], [self.cols, 0], [self.cols, self.rows], [0, self.rows]])
        return float(np.sqrt(abs(cv2.contourArea(q.astype(np.float32))) / (self.rows * self.cols)))

    def rotated(self, k):
        """The same grid after np.rot90(letters, k): used once the reading direction is known."""
        H, rows, cols = self.H, self.rows, self.cols
        for _ in range(k % 4):             # rot90 counter-clockwise: (x, y) -> (y, cols - x)
            H = np.array([[0, 1, 0], [-1, 0, cols], [0, 0, 1.0]]) @ H
            rows, cols = cols, rows
        g = Grid(H, rows, cols, np.roll(self.corners, -(k % 4), axis=0), self.score)
        g.frame_units = project(H, g.corners)
        return g


def project(H, pts):
    p = np.asarray(pts, np.float64).reshape(-1, 2)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H).T
    return q[:, :2] / q[:, 2:3]


def neighbors(r, c, rows, cols):
    """The (up to 8) neighbours of a cell: {direction: (row, col)}."""
    return {d: (r + dr, c + dc) for d, (dr, dc) in DIRECTIONS.items()
            if 0 <= r + dr < rows and 0 <= c + dc < cols}


def neighbor_map(rows, cols):
    return {(r, c): neighbors(r, c, rows, cols) for r in range(rows) for c in range(cols)}


def order_corners(q):
    """Clockwise, starting from the corner nearest to the image's top-left."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    ctr = q.mean(0)
    q = q[np.argsort(np.arctan2(q[:, 1] - ctr[1], q[:, 0] - ctr[0]))]
    return np.roll(q, -int(np.argmin(q.sum(1))), axis=0)


# ---------------------------------------------------------------- candidates
def find_quads(binary, min_area_frac=0.015):
    """Convex quadrilaterals among all contours, largest first."""
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = min_area_frac * binary.size
    found = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w * h < min_area:
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        hull = cv2.convexHull(c)
        if area < 0.85 * cv2.contourArea(hull):
            continue
        per = cv2.arcLength(hull, True)
        for eps in (0.01, 0.02, 0.035, 0.05):
            q = cv2.approxPolyDP(hull, eps * per, True)
            if len(q) <= 4:
                break
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        if cv2.contourArea(q) < 0.85 * cv2.contourArea(hull) or not _sane(q.reshape(4, 2)):
            continue
        found.append((area, order_corners(_fit_sides(c, q.reshape(4, 2)))))
    found.sort(key=lambda t: -t[0])
    out = []
    for _, q in found:
        if all(np.abs(q - p).max() > 2.0 for p in out):
            out.append(q)
    return out


def _sane(q):
    """Reject very flat shapes: every angle between 25 and 155 degrees."""
    for i in range(4):
        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        cos = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)
        if abs(cos) > 0.906:
            return False
    return True


def _fit_sides(contour, q):
    """More exact corners: fit a line to each side and intersect neighbouring lines."""
    pts = contour.reshape(-1, 2).astype(np.float32)
    # CHAIN_APPROX_SIMPLE drops points on straight runs, so resample the outline evenly
    nxt = np.roll(pts, -1, axis=0)
    seg = np.maximum(1, np.abs(nxt - pts).max(1)).astype(int)
    dense = np.concatenate([p + (n - p) * (np.arange(0, s, 2, np.float32)[:, None] / s)
                            for p, n, s in zip(pts, nxt, seg)])
    lines = []
    for i in range(4):
        a, b = q[i].astype(np.float32), q[(i + 1) % 4].astype(np.float32)
        d = b - a
        L = np.linalg.norm(d) + 1e-6
        d /= L
        t = (dense - a) @ d
        off = np.abs((dense - a) @ np.array([-d[1], d[0]]))
        sel = dense[(t > 0.05 * L) & (t < 0.95 * L) & (off < 0.02 * L + 2)]
        if len(sel) < 6:
            return q
        vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0]))
    out = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        if abs(p[2]) < 1e-9:
            return q
        out.append(p[:2] / p[2])
    out = np.array(out)
    return out if np.abs(out - q).max() < 0.05 * np.sqrt(cv2.contourArea(q.astype(np.float32))) else q


def refine_subpix(gray, q, max_shift=3.0):
    """cv2.cornerSubPix on the full-resolution image, ignored if it jumps away."""
    h, w = gray.shape[:2]
    if (q < 6).any() or (q[:, 0] > w - 7).any() or (q[:, 1] > h - 7).any():
        return q.astype(np.float32)
    p = q.astype(np.float32).reshape(-1, 1, 2).copy()
    cv2.cornerSubPix(gray, p, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 20, 0.03))
    p = p.reshape(4, 2)
    ok = np.linalg.norm(p - q, axis=1) < max_shift
    return np.where(ok[:, None], p, q).astype(np.float32)


# ---------------------------------------------------------------- rows and columns
def ink_profile(mask, axis):
    """Projection profile: ink per column (axis=0) or per row (axis=1)."""
    return mask.astype(np.float32).sum(axis) / 255


def count_runs(profile, level=0.08):
    """Number of separate ink bumps in a projection profile."""
    p = cv2.GaussianBlur(profile.reshape(1, -1), (5, 1), 0).ravel()
    on = p > level * np.percentile(p, 95)
    return int(np.count_nonzero(np.diff(np.r_[0, on.astype(int)]) == 1))


def _letter_mask(canon_gray):
    """Keep only components that can be letters. Returns mask, letter centres, centres of small pieces."""
    if canon_gray.std() < 6:
        return None
    norm = normalize_background(canon_gray, 40)
    binary = hysteresis(cv2.GaussianBlur(norm, (3, 3), 0))
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 40:
        return None
    big = np.maximum(st[:, 2], st[:, 3])
    x2, y2 = st[:, 0] + st[:, 2], st[:, 1] + st[:, 3]
    ok = (big >= 10) & (big <= CANON / 7) & (st[:, 4] >= 18)
    ok &= (st[:, 0] > 1) & (st[:, 1] > 1) & (x2 < CANON - 1) & (y2 < CANON - 1)
    ok[0] = False
    if ok.sum() < 40:
        return None
    med = np.median(big[ok])
    # small letters and Arabic dots stay as "minor" pieces: they may fill a cell, nothing else
    minor = ok & (big > 0.25 * med) & (big <= 0.5 * med)
    ok &= (big > 0.5 * med) & (big < 1.8 * med)
    if ok.sum() < 40:
        return None
    mask = np.where(ok, 255, 0).astype(np.uint8)[lab]
    ctr = np.stack([st[:, 0] + st[:, 2] / 2, st[:, 1] + st[:, 3] / 2], 1)
    return mask, ctr[ok], ctr[minor]


def fit_axis(x, n):
    """Fit x = x0 + pitch * k, k = 0..n-1. Returns (cost, x0, pitch); a wrong n costs a lot."""
    lo, hi = np.percentile(x, 1.5), np.percentile(x, 98.5)
    x0, pitch = lo, (hi - lo) / (n - 1)
    for _ in range(4):
        k = np.clip(np.round((x - x0) / pitch), 0, n - 1)
        good = np.abs(x - x0 - pitch * k) < 0.35 * pitch
        if good.sum() < 0.6 * len(x) or np.ptp(k[good]) < 1:
            return 9.0, x0, pitch
        pitch, x0 = np.polyfit(k[good], x[good], 1)
        if pitch <= 0:
            return 9.0, x0, 1.0
    k = np.round((x - x0) / pitch)
    res = np.abs(x - x0 - pitch * k) / pitch
    cnt = np.bincount(np.clip(k, 0, n - 1).astype(int), minlength=n)
    empty = np.mean(cnt < 0.45 * len(x) / n)       # columns with (almost) no letters
    return float(np.sqrt(np.mean(res ** 2)) + empty), float(x0), float(pitch)


def analyze_canonical(canon_gray):
    """Is this rectified quad a letter grid? Returns dict(rows, cols, x0, px, y0, py, score) or None."""
    r = _letter_mask(canon_gray)
    if r is None:
        return None
    mask, ctr, minor = r
    fits = []
    for axis in (0, 1):                             # 0: columns, 1: rows
        x = ctr[:, axis]
        runs = count_runs(ink_profile(mask, axis))  # first guess from the projection profile
        order = [runs] + [n for n in range(MIN_N, MAX_N + 1) if n != runs]
        best = None
        for n in order:
            if not MIN_N <= n <= MAX_N:
                continue
            cost, x0, p = fit_axis(x, n)
            if best is None or cost < best[0]:
                best = (cost, x0, p, n)
            if n == runs and cost < 0.10:           # profile and letter centres agree
                break
        fits.append(best)
    (cc, x0, px, cols), (cr, y0, py, rows) = fits
    if cc > 0.16 or cr > 0.16:
        return None

    def per_cell(points):
        c = np.round((points[:, 0] - x0) / px).astype(int)
        r = np.round((points[:, 1] - y0) / py).astype(int)
        inside = (c >= 0) & (c < cols) & (r >= 0) & (r < rows)
        cells = np.zeros((rows, cols), int)
        np.add.at(cells, (r[inside], c[inside]), 1)
        return cells
    cells = per_cell(ctr)
    filled = float(np.mean((cells >= 1) | (per_cell(minor) >= 1)))
    single = float(np.mean(cells[cells > 0] == 1))
    # the frame must really surround the letters
    margins = [x0 / px, (CANON - x0) / px - (cols - 1), y0 / py, (CANON - y0) / py - (rows - 1)]
    if filled < 0.80 or single < 0.85 or max(margins) > 1.6 or min(margins) < 0.2:
        return None
    return dict(rows=rows, cols=cols, x0=x0, px=px, y0=y0, py=py,
                score=filled * single - (cc + cr) / 2)


# ---------------------------------------------------------------- public API
class GridDetector:
    """Full detection. Works on a reduced copy; the full frame is used only for sampling."""

    def __init__(self, work_side=800):
        self.work_side = work_side
        self.last_candidates = []

    def detect(self, gray, work_side=None, block=31) -> Grid | None:
        """Returns None ("no grid") when nothing in the picture looks like a letter grid."""
        side = work_side or self.work_side
        s = min(1.0, side / max(gray.shape))
        small = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else gray
        small = cv2.GaussianBlur(small, (3, 3), 0)
        quads = find_quads(threshold_adaptive(small, block, 8))
        self.last_candidates = [q / s for q in quads]
        best = None
        for q in quads[:14]:
            q = (q + 0.5) / s - 0.5
            g = self._evaluate(gray, q.astype(np.float32))
            if g is not None and (best is None or g.score > best.score + 0.02):
                best = g
                if g.score > 0.9:
                    break
        return best

    def detect_thorough(self, gray) -> Grid | None:
        """For single photos: try several working sizes, no hurry."""
        best = None
        for side, block in ((800, 31), (1280, 41), (1800, 61), (560, 25), (1280, 21)):
            g = self.detect(gray, side, block)
            if g is not None and (best is None or g.score > best.score):
                best = g
            if best is not None and best.score > 0.9:
                break
        return best

    @staticmethod
    def _evaluate(gray, quad) -> Grid | None:
        quad = refine_subpix(gray, quad)
        dst = np.float32([[0, 0], [CANON, 0], [CANON, CANON], [0, CANON]])
        H0 = cv2.getPerspectiveTransform(quad, dst)
        canon = cv2.warpPerspective(gray, H0, (CANON, CANON), flags=cv2.INTER_LINEAR)
        a = analyze_canonical(canon)
        if a is None:
            return None
        A = np.array([[1 / a["px"], 0, 0.5 - a["x0"] / a["px"]],
                      [0, 1 / a["py"], 0.5 - a["y0"] / a["py"]],
                      [0, 0, 1.0]])
        g = Grid(A @ H0, a["rows"], a["cols"], quad, a["score"])
        g.frame_units = project(g.H, quad)
        return g
