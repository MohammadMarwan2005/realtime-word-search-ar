"""T4/T5 - the state machine that joins all stages. Knows nothing about windows or files."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .grid import GridDetector, project
from .letters import LetterReader
from .overlay import Overlay, StatusBar, attach_bar, draw_debug, word_colors
from .preprocess import sharpness, to_gray
from .search import SearchResult, choose_orientation, search_words
from .tracking import REF_CELL, PlaneTracker, PoseSmoother, Voter
from .video import Timings

SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"

LOCK_FRAMES = 3           # equal detections in a row before reading
READ_FRAMES = 5           # frames that vote on every letter
LOST_FRAMES = 20          # tries to find the same sheet again before forgetting it
READ_TIMEOUT = 60         # frames; then the votes collected so far must do
BLUR_GATE = 0.5           # a frame less sharp than this part of the recent best is not read
SWAP_FRAMES = 12          # frames in a row that contradict the reference = another sheet


class WordSearchEngine:
    def __init__(self, words, reader=None, search=search_words, fps=30.0):
        self.words = list(words)
        self.reader = reader or LetterReader()
        self.search = search
        self.colors = word_colors(self.words)
        self.detector = GridDetector()
        self.timings = Timings()
        self.overlay, self.bar = Overlay(), StatusBar()
        self.smoother = PoseSmoother(fps=fps)
        self.frames = self.detections = self.searches = 0
        self.variant = 0
        self._sharp = 0.0
        self.log: list[tuple[int, str]] = []                # (frame, new state)
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        """Forget the sheet and start again (key r)."""
        self.state = SEARCH
        self.grid = self.tracker = self.reading = self.result = None
        self.smooth_H = None
        self._lock, self._wait, self._lost, self._swap = [], 0, 0, 0
        self._voters, self._k, self._matrix = None, None, None
        self._last_extra = 0
        self._retries = 0
        self.hint = ""
        self.smoother.reset()

    def _go(self, state):
        if state != self.state:
            self.state = state
            self.log.append((self.frames, state))

    def _restart(self):
        """The sheet is gone, replaced or unreadable: back to SEARCH (and write it in the log)."""
        self.reset()
        self.log.append((self.frames, SEARCH))

    # ------------------------------------------------------------ video
    def process(self, bgr):
        """One video frame: update the state machine. Draw with render()."""
        t0 = time.perf_counter()
        self.timings.begin()
        self.frames += 1
        gray = to_gray(bgr)
        if self.state in (SEARCH, LOCK):
            self._search_or_lock(gray, bgr)
        elif self.state == READ:
            self._read(gray, bgr)
        elif self.state == TRACK:
            self._track(gray, bgr)
        else:
            self._relocalise(gray, bgr)
        if self.tracker is not None and self.state in (READ, TRACK):
            self._update_pose()
        self.timings.end()
        self.timings.add("total", (time.perf_counter() - t0) * 1000)
        return self.state

    def _remember_sharpness(self, s):
        """Best sharpness of the last seconds; it survives reset(), fades slowly."""
        self._sharp = max(self._sharp * 0.997, s)

    def _detect(self, gray):
        self.detections += 1
        with self.timings.stage("detect"):
            return self.detector.detect(gray)

    def _search_or_lock(self, gray, bgr):
        g = self._detect(gray)
        self.grid = g
        if g is None:
            self._lock = []
            self._go(SEARCH)
            return
        self._wait += 1
        self._remember_sharpness(sharpness(g.warp(gray, REF_CELL)))
        # the sheet must hold still, but somebody whose hand never stops must not wait for ever
        limit = 0.015 if self._wait < 15 else 0.06
        if self._lock:
            p = self._lock[-1]
            side = np.sqrt(cv2.contourArea(g.corners.astype(np.float32)))
            still = (p.rows, p.cols) == (g.rows, g.cols) and np.abs(p.corners - g.corners).max() < limit * side
            if not still:
                self._lock = []
        self._lock.append(g)
        self._go(LOCK)
        if len(self._lock) >= LOCK_FRAMES:
            self.tracker = PlaneTracker(gray, bgr, g)
            self._voters, self._k = [Voter() for _ in range(4)], None
            self._wait = 0
            self._go(READ)
            if sharpness(self.tracker.ref) > BLUR_GATE * self._sharp:
                self._vote(gray)

    def _vote(self, gray):
        """Read this frame and add its votes. All four rotations until the direction is clear."""
        g = self.tracker.grid()
        with self.timings.stage("read"):
            glyphs = self.reader.glyphs(g.warp(gray, self.reader.cell_px), g.rows, g.cols,
                                        self.reader.cell_px)
            vis = self.tracker.visible
            for k in (range(4) if self._k is None else (self._k,)):
                self._voters[k].add(self.reader.classify(glyphs.rot90(k)), np.rot90(vis, k))
        if self._k is None:
            with self.timings.stage("search"):
                rds = [v.reading(self.reader.alphabet) for v in self._voters]
                k, _, res = choose_orientation(rds, self.words, self.search)
                self.searches += 1
            if self._voters[k].frames >= 2 and len(res.found) >= 2:
                self._k = k
            self._best_k = k

    def _read(self, gray, bgr):
        with self.timings.stage("track"):
            ok = self.tracker.update(gray)
        if not ok:
            self._restart()
            return
        flat = self.tracker.flat(gray)
        self.tracker.visible = self.tracker.occlusion.update(flat, bgr, self.tracker.H)
        s = sharpness(flat)
        self._remember_sharpness(s)
        self._wait += 1
        votes = max(v.frames for v in self._voters)
        if s < BLUR_GATE * self._sharp:                           # motion blur: do not read
            if self._wait >= READ_TIMEOUT and votes:
                self._finish_reading(gray, bgr)
            return
        self._vote(gray)
        if self._voters[self._best_k].frames >= READ_FRAMES:
            self._finish_reading(gray, bgr)

    def _finish_reading(self, gray, bgr):
        k = self._best_k
        self.voter = self._voters[k]
        first = self.voter.reading(self.reader.alphabet)
        if not self.search(first, self.words).found and first.confidence.mean() < 0.6 and self._retries < 3:
            retries = self._retries + 1                           # blurred reading: better start again
            self._restart()
            self._retries = retries
            return
        self._retries = 0
        if k:                                                     # turn everything the right way up
            self.tracker = PlaneTracker(gray, bgr, self.tracker.grid().rotated(k))
            self.smoother.reset()
        self._voters = None
        self._apply(first)
        self.hint = "" if len(self.result.found) >= 2 else self._mirror_hint(gray)
        self._last_extra = self.frames
        self._go(TRACK)

    def _mirror_hint(self, gray):
        """Almost no words found: would the mirrored picture have them? Then the camera flips it."""
        g = self.tracker.grid()
        flipped = cv2.flip(g.warp(gray, self.reader.cell_px), 1)
        glyphs = self.reader.glyphs(flipped, g.rows, g.cols, self.reader.cell_px)
        res = choose_orientation([self.reader.classify(glyphs.rot90(k)) for k in range(4)], self.words, self.search)[2]
        return "MIRRORED PICTURE? PRESS M" if len(res.found) >= max(2, 2 * len(self.result.found)) else ""

    def _apply(self, reading):
        """Search again only when the letter matrix changed."""
        self.reading = reading
        m = reading.matrix
        if self._matrix is not None and np.array_equal(m, self._matrix):
            return
        self._matrix = m
        with self.timings.stage("search"):
            result = self.search(reading, self.words)
            self.searches += 1
        if self.result is None or result.to_dict() != self.result.to_dict():
            self.result = result
            self.overlay.draw(result, *reading.shape, self.colors, self.variant)

    def _track(self, gray, bgr):
        tr = self.tracker
        with self.timings.stage("track"):
            ok = tr.update(gray)
            if ok:
                flat = tr.flat(gray)
                tr.visible = tr.occlusion.update(flat, bgr, tr.H)
        if not ok:
            self._lost = 0
            self._go(LOST)
            self._relocalise(gray, bgr)
            return
        # another sheet in the same place: the picture is sharp but most cells changed
        s = sharpness(flat)
        self._remember_sharpness(s)
        # (different letters still correlate about 0.7 as blobs; the same letter gives 0.95)
        changed = np.mean(tr.occlusion.ncc[tr.visible] < 0.75) > 0.42 if tr.visible.any() else False
        self._swap = self._swap + 1 if changed and s > 0.5 * self._sharp else 0
        if self._swap >= SWAP_FRAMES:
            self._restart()
            return
        self._improve(gray, bgr, s)

    def _improve(self, gray, bgr, s):
        """While tracking, keep reading now and then as long as something is still doubtful."""
        tr = self.tracker
        if self.frames - self._last_extra < 12 or s < 0.7 * self._sharp:
            return
        doubtful = (~self.reading.present).any() or (self.reading.confidence < 0.6).mean() > 0.02
        closer = tr.grid().cell_size_px() > 1.3 * tr.ref_cell_px and tr.visible.mean() > 0.97
        if not closer and not (doubtful and self.voter.frames < 25):
            return
        self._last_extra = self.frames
        with self.timings.stage("read"):
            g = tr.grid()
            rd = self.reader.read(g.warp(gray, self.reader.cell_px), g.rows, g.cols,
                                        self.reader.cell_px)
        size = g.cell_size_px()
        weight = float(np.clip(size / max(tr.ref_cell_px, 1), 0.5, 3)) ** 2      # nearer = better
        self.voter.add(rd, tr.visible, weight)
        self._apply(self.voter.reading(self.reader.alphabet))
        if closer:
            tr.set_reference(gray, bgr, g)

    def _relocalise(self, gray, bgr):
        """LOST: look for the same sheet; a different one, or a long absence, starts from SEARCH."""
        self._lost += 1
        g = self._detect(gray)
        if g is not None:
            same = self.tracker.match_reference(gray, g)
            if same is not None:
                self.tracker.H = same.H
                self.tracker.prev = self.tracker._small(gray)
                self.tracker.visible = np.ones((same.rows, same.cols), bool)
                self.smoother.reset()
                if self.tracker.update(gray):
                    self._go(TRACK)
                    return
            elif self._lost >= 4:
                self._restart()
                return
        if self._lost >= LOST_FRAMES:
            self._restart()

    def _update_pose(self):
        g = self.tracker.grid()
        self.grid = g
        q = self.smoother(g.corners)
        unit = np.float32([[0, 0], [g.cols, 0], [g.cols, g.rows], [0, g.rows]])
        self.smooth_H = cv2.getPerspectiveTransform(q.astype(np.float32), unit)

    def next_variant(self):
        """B2: show the next path of words that can be written in several ways (key n)."""
        self.variant += 1
        if self.result is not None:
            self.overlay.draw(self.result, *self.reading.shape, self.colors, self.variant)

    # ------------------------------------------------------------ single picture
    def solve_image(self, bgr) -> SearchResult | None:
        """A photo: no tracking and no voting, but a more patient detection. None = no grid."""
        self.reset()
        gray = to_gray(bgr)
        self.frames += 1
        self.detections += 1
        self.timings.begin()
        t0 = time.perf_counter()
        with self.timings.stage("detect"):
            g = self.detector.detect_thorough(gray)
        if g is not None:
            with self.timings.stage("read"):
                glyphs = self.reader.glyphs(g.warp(gray, self.reader.cell_px), g.rows, g.cols,
                                        self.reader.cell_px)
                rds = [self.reader.classify(glyphs.rot90(k)) for k in range(4)]
            with self.timings.stage("search"):
                k, self.reading, self.result = choose_orientation(rds, self.words, self.search)
            self.grid = g.rotated(k)
            self.smooth_H = self.grid.H
            self._go(TRACK)
            self.overlay.draw(self.result, *self.reading.shape, self.colors, self.variant)
        self.timings.end()
        self.timings.add("total", (time.perf_counter() - t0) * 1000)
        return self.result

    # ------------------------------------------------------------ drawing
    def render(self, bgr, debug=False, bar_below=False, note="", fps_text=None):
        out = bgr.copy()
        t0 = time.perf_counter()
        if self.state == TRACK and self.result is not None and self.smooth_H is not None:
            mask = self.tracker.occlusion.mask if self.tracker is not None else None
            self.overlay.project(out, self.smooth_H, mask)
        if debug:
            draw_debug(out, self)
        if not note and self.state == SEARCH:
            note = "no grid in view"
        note = note or self.hint
        if fps_text is None:
            fps_text = f"FPS {self.timings.fps():.0f}"
        state = self.state if not bar_below else ("SOLVED" if self.result is not None else "SEARCH")
        bar = self.bar.render(out.shape[1], out.shape[0], self.result, self.colors, state, fps_text, note)
        out = attach_bar(out, bar, bar_below)
        self.timings.add("draw", (time.perf_counter() - t0) * 1000)
        return out

    def corner_error(self, truth_corners):
        """Distance (px) between the projected grid corners and their true positions."""
        g = self.grid
        q = project(np.linalg.inv(self.smooth_H), [[0, 0], [g.cols, 0], [g.cols, g.rows], [0, g.rows]])
        return np.linalg.norm(q - truth_corners, axis=1)
