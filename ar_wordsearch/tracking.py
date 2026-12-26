"""T4 - pose tracking, occlusion mask, voting and pose smoothing."""
from __future__ import annotations

import cv2
import numpy as np

from .grid import Grid, project
from .letters import Reading

REF_CELL = 32                  # pixels per cell in the tracker's flat reference picture
MASK_CELL = 16                 # pixels per cell in the occlusion mask
LK = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 20, 0.03))
LK_FINE = dict(winSize=(13, 13), maxLevel=1, criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 15, 0.03))


class PlaneTracker:
    """Follows the sheet without detecting it again.

    Step 1 (motion): Lucas-Kanade from the previous frame to this one + RANSAC homography.
    Step 2 (no drift): flatten this frame with the predicted pose and run Lucas-Kanade against the
            reference picture taken at the start; the small remaining error corrects the pose.
    Because step 2 always compares with the same reference, errors do not add up over time.
    """

    def __init__(self, gray, bgr, grid: Grid):
        self.rows, self.cols = grid.rows, grid.cols
        self.S = np.diag([REF_CELL, REF_CELL, 1.0])
        self.size = (self.cols * REF_CELL, self.rows * REF_CELL)
        self.H = grid.H.copy()                                   # image -> grid units
        self.scale = 0.5 if max(gray.shape) > 900 else 1.0       # motion step works on a half-size frame
        self.prev = self._small(gray)
        self.error = 0.0
        self.inliers = 0
        self.visible = np.ones((self.rows, self.cols), bool)
        self.set_reference(gray, bgr, grid)

    def _small(self, gray):
        if self.scale == 1.0:
            return gray
        return cv2.resize(gray, None, fx=self.scale, fy=self.scale, interpolation=cv2.INTER_AREA)

    def _flat(self, image, H):
        return cv2.warpPerspective(image, self.S @ H, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def set_reference(self, gray, bgr, grid):
        """Take a new reference picture (at the start, or when the sheet comes closer)."""
        self.ref = self._flat(gray, grid.H)
        self.ref_cell_px = grid.cell_size_px()
        q = max(1, int(REF_CELL * 0.55))
        pts = cv2.goodFeaturesToTrack(self.ref, 260, 0.05, q, blockSize=5)
        self.points = np.zeros((0, 2), np.float32) if pts is None else pts.reshape(-1, 2)
        self.occlusion = OcclusionMask(self.ref, bgr, grid)

    @staticmethod
    def _follow(a, b, pts, lk, guess=None):
        """Lucas-Kanade forwards and backwards; keep the points that return to where they started."""
        p = pts.astype(np.float32).reshape(-1, 1, 2)
        flags = 0
        g = None
        if guess is not None:
            g, flags = guess.astype(np.float32).reshape(-1, 1, 2).copy(), cv2.OPTFLOW_USE_INITIAL_FLOW
        q, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p, g, flags=flags, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(b, a, q, None, **lk)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.abs(back - p).reshape(-1, 2).max(1) < 0.8)
        return q.reshape(-1, 2), ok

    def update(self, gray, max_rounds=2) -> bool:
        """Returns False when the sheet is lost."""
        cur = self._small(gray)
        prev, self.prev = self.prev, cur
        if len(self.points) < 12:
            return False
        # --- step 1: motion since the previous frame
        c = np.clip((self.points / REF_CELL).astype(int), 0, [self.cols - 1, self.rows - 1])
        use = self.visible[c[:, 1], c[:, 0]]
        base = self.points[use] if use.sum() >= 30 else self.points
        units = base / REF_CELL
        p0 = project(np.linalg.inv(self.H), units) * self.scale
        inside = (p0 > 4).all(1) & (p0[:, 0] < cur.shape[1] - 5) & (p0[:, 1] < cur.shape[0] - 5)
        if inside.sum() < 12:
            return False
        p1, ok = self._follow(prev, cur, p0[inside], LK)
        if ok.sum() < 12:
            return False
        H, inl = cv2.findHomography((p1[ok] / self.scale).astype(np.float64), units[inside][ok].astype(np.float64),
                                    cv2.RANSAC, 0.12)
        if H is None or inl.sum() < max(10, 0.25 * ok.sum()):
            return False
        # --- step 2: remove what is left of the error, against the reference
        for _ in range(max_rounds):
            flat = self._flat(gray, H)
            q, ok = self._follow(self.ref, flat, self.points, LK_FINE, guess=self.points)
            if ok.sum() < 12:
                return False
            D, inl = cv2.findHomography(q[ok].astype(np.float64), self.points[ok].astype(np.float64), cv2.RANSAC, 1.5)
            if D is None:
                return False
            good = inl.ravel() == 1
            if good.sum() < max(12, 0.22 * len(self.points)):
                self.inliers = int(good.sum())
                return False
            H = np.linalg.inv(self.S) @ D @ self.S @ H
            H /= H[2, 2]
            shift = np.abs(project(D, [[0, 0], [self.size[0], 0], self.size, [0, self.size[1]]])
                           - [[0, 0], [self.size[0], 0], self.size, [0, self.size[1]]]).max()
            self.inliers = int(good.sum())
            self.error = float(np.sqrt(np.mean(np.sum(
                (project(D, q[ok][good]) - self.points[ok][good]) ** 2, 1))))      # in reference pixels
            if shift < 0.6:
                break
        if not self._plausible(H, gray.shape):
            return False
        self.H = H
        return True

    def _plausible(self, H, shape):
        q = project(np.linalg.inv(H), [[0, 0], [self.cols, 0], [self.cols, self.rows], [0, self.rows]])
        area = cv2.contourArea(q.astype(np.float32), oriented=True)
        return np.isfinite(q).all() and cv2.isContourConvex(q.astype(np.float32)) and \
            0.004 * shape[0] * shape[1] < area < 6 * shape[0] * shape[1]

    def flat(self, gray):
        return self._flat(gray, self.H)

    def reprojection_px(self):
        """RMS reprojection error of the inliers, in image pixels."""
        return self.error * self.grid().cell_size_px() / REF_CELL

    def grid(self) -> Grid:
        q = project(np.linalg.inv(self.H), [[0, 0], [self.cols, 0], [self.cols, self.rows], [0, self.rows]])
        return Grid(self.H, self.rows, self.cols, q)

    def match_reference(self, gray, grid: Grid):
        """Is `grid` (just detected) the sheet we already know? Tries the four rotations.
        Returns the grid turned the right way, or None."""
        ref = cv2.GaussianBlur(self.ref, (5, 5), 0)
        best, best_score = None, 0.80                 # different letters reach about 0.7, equal ones 0.95
        for k in range(4):
            g = grid.rotated(k)
            if (g.rows, g.cols) != (self.rows, self.cols):
                continue
            ncc = cell_ncc(ref, cv2.GaussianBlur(self._flat(gray, g.H), (5, 5), 0), self.rows, self.cols)
            if np.median(ncc) > best_score:
                best, best_score = g, float(np.median(ncc))
        return best


def cell_ncc(a, b, rows, cols):
    """Correlation of every cell of two flat pictures (vectorised)."""
    def blocks(x):
        s = x.shape[0] // rows
        v = x.reshape(rows, s, cols, s).swapaxes(1, 2).reshape(rows, cols, -1).astype(np.float32)
        v -= v.mean(2, keepdims=True)
        return v
    A, B = blocks(a), blocks(b)
    return (A * B).sum(2) / (np.sqrt((A * A).sum(2) * (B * B).sum(2)) + 1e-3)


class OcclusionMask:
    """Which part of the sheet is covered (hand, pen)?

    a) a cell no longer looks like the reference (low correlation), or
    b) the paper colour changed there: skin and pens are not a darker white.
       A shadow lowers all three channels together, so it is not taken for a hand.
    """

    def __init__(self, ref_flat, bgr, grid):
        self.rows, self.cols = grid.rows, grid.cols
        self.ref = cv2.GaussianBlur(ref_flat, (5, 5), 0)
        self.paper = self._paper(bgr, grid.H)
        self.mask = np.full(self.paper.shape[:2], 255, np.uint8)          # 255 = visible
        self.cells = np.ones((self.rows, self.cols), bool)
        self.ncc = np.ones((self.rows, self.cols), np.float32)

    def _paper(self, bgr, H):
        """Local paper colour: the letters are removed by a grey dilation."""
        S = np.diag([MASK_CELL, MASK_CELL, 1.0])
        small = cv2.warpPerspective(bgr, S @ H, (self.cols * MASK_CELL, self.rows * MASK_CELL),
                                    flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return cv2.GaussianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), (3, 3), 0)

    def update(self, flat, bgr, H):
        now = self._paper(bgr, H).astype(np.float32) + 4
        ratio = np.log(now / (self.paper.astype(np.float32) + 4))
        ratio -= np.median(ratio.reshape(-1, 3), 0)                        # overall light / white balance
        chroma = ratio.max(2) - ratio.min(2)
        light = ratio.mean(2)
        odd = ((chroma > 0.16) | (light < -0.9)).astype(np.uint8)
        # the grey dilation shrank the hand by 3 px: give it back, then drop specks
        odd = cv2.morphologyEx(odd, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        odd = cv2.dilate(odd, np.ones((7, 7), np.uint8))
        self.ncc = cell_ncc(self.ref, cv2.GaussianBlur(flat, (5, 5), 0), self.rows, self.cols)
        bad = self.ncc < 0.45
        if bad.mean() > 0.7:                                               # blur, not a hand
            return self.cells
        s = MASK_CELL
        share = odd.reshape(self.rows, s, self.cols, s).mean((1, 3))
        self.cells = ~(bad | (share > 0.5))
        covered = np.maximum(odd, np.repeat(np.repeat((bad & (share < 0.05)).astype(np.uint8), s, 0), s, 1))
        now_mask = cv2.GaussianBlur((255 * (1 - covered)).astype(np.uint8), (5, 5), 0)
        self.mask = cv2.addWeighted(self.mask, 0.35, now_mask, 0.65, 0)    # soft in time
        return self.cells


class Voter:
    """Letter voting over several frames: every frame votes with its scores, covered cells do not."""

    def __init__(self):
        self.sum = None
        self.n = None
        self.frames = 0

    def add(self, reading: Reading, visible=None, weight=1.0):
        ok = reading.present if visible is None else reading.present & visible
        if self.sum is None:
            self.sum = np.zeros_like(reading.scores)
            self.n = np.zeros(reading.shape, np.float32)
        self.sum += reading.scores * ok[:, :, None] * weight
        self.n += ok * weight
        self.frames += 1

    def reading(self, alphabet) -> Reading:
        return Reading(self.sum / np.maximum(self.n, 1e-6)[:, :, None], self.n > 0, alphabet)


class PoseSmoother:
    """One-Euro filter on the four grid corners: strong smoothing at rest, little lag in motion."""

    def __init__(self, min_cutoff=1.2, beta=0.25, fps=30.0):
        self.min_cutoff, self.beta, self.dt = min_cutoff, beta, 1 / fps
        self.reset()

    def reset(self):
        self.x = self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1 / (2 * np.pi * cutoff)
        return 1 / (1 + tau / dt)

    def __call__(self, corners):
        c = np.asarray(corners, np.float64)
        if self.x is None:
            self.x, self.dx = c.copy(), np.zeros_like(c)
            return c
        a = self._alpha(1.5, self.dt)
        self.dx = a * (c - self.x) / self.dt + (1 - a) * self.dx
        speed = np.linalg.norm(self.dx, axis=1).mean()                     # pixels per second
        k = self._alpha(self.min_cutoff + self.beta * speed, self.dt)
        self.x = k * c + (1 - k) * self.x
        return self.x
