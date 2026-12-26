"""Shared by all experiments: paths, reproducible scenes, saving."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from ar_wordsearch.grid import GridDetector  # noqa: E402
from ar_wordsearch.letters import LetterReader  # noqa: E402
from ar_wordsearch.preprocess import to_gray  # noqa: E402
import simulate as sim  # noqa: E402

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
FONTS = ["LiberationSans-Bold.ttf"] + sim.TEST_FONTS[:6]


def save(name, data):
    (RESULTS / f"{name}.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=lambda v: v.item()), encoding="utf-8")
    print(f"-> results/{name}.json")


def save_csv(name, header, rows):
    lines = [",".join(header)] + [",".join(str(v) for v in r) for r in rows]
    (RESULTS / f"{name}.csv").write_text("\n".join(lines), encoding="utf-8")
    print(f"-> results/{name}.csv")


def random_sheet(n, seed, font=None, words=sim.WORDS):
    letters, placed = sim.make_puzzle(n, n, words, seed)
    return sim.render_sheet(letters, words, font or FONTS[seed % len(FONTS)], placed)


def true_grid(sheet, M):
    """Grid object from the known pose: separates reading errors from detection errors."""
    from ar_wordsearch.grid import Grid
    rows, cols = sheet.letters.shape
    H = sheet.H_grid @ np.linalg.inv(M)
    return Grid(H, rows, cols, sim.truth_corners(sheet, M))


def detect_and_read(gray, sheet, reader, detector, rot90=None):
    """Letter accuracy of the full chain (0 when the grid was not found)."""
    g = detector.detect(gray)
    if g is None:
        return None
    gl = reader.glyphs(g.warp(gray, reader.cell_px), g.rows, g.cols, reader.cell_px)
    best = 0.0
    for k in range(4):
        m = reader.classify(gl.rot90(k)).matrix
        if m.shape == sheet.letters.shape:
            best = max(best, float((m == sheet.letters).mean()))
    return best
