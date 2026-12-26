"""Accuracy on YOUR real snapshots (T1 "Testing Live").

    python experiments/exp_snapshots.py data/snapshots

For every picture  photo1.png  write the true letters in  photo1.letters.txt , one row per line:
    ELSBKQGBCN
    NGCHCERNBS
    ...
Pictures of the same sheet may share one file called  letters.txt  in that folder.
"""
import sys
from pathlib import Path

import numpy as np
from common import GridDetector, LetterReader, save, to_gray

from ar_wordsearch.video import IMAGE_EXT, imread_any, natural_key

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "data/snapshots")
det, reader, rows = GridDetector(), LetterReader(), []
for p in sorted(folder.glob("*"), key=natural_key):
    if p.suffix.lower() not in IMAGE_EXT or p.stem.endswith("_solved"):
        continue
    truth = next((t for t in (p.with_name(p.stem + ".letters.txt"), p.with_name("letters.txt")) if t.exists()), None)
    if truth is None:
        print(f"{p.name}: no letters file, skipped")
        continue
    T = np.array([list(r.strip().upper()) for r in truth.read_text(encoding="utf-8-sig").split()])
    gray = to_gray(imread_any(p))
    g = det.detect_thorough(gray)
    row = {"image": p.name, "size": list(gray.shape[::-1]), "grid": None if g is None else [g.rows, g.cols], "accuracy": 0.0, "errors": []}
    if g is not None:
        gl = reader.glyphs(g.warp(gray, 48), g.rows, g.cols)
        best = max((reader.classify(gl.rot90(k)).matrix for k in range(4)), key=lambda m: (m == T).mean() if m.shape == T.shape else -1)
        if best.shape == T.shape:
            row["accuracy"] = round(float((best == T).mean()), 4)
            row["errors"] = [f"{T[r, c]}->{best[r, c]}" for r, c in np.argwhere(best != T)]
        row["cell_px"] = round(g.cell_size_px(), 1)
    rows.append(row)
    print(row)
if rows:
    out = {"pictures": len(rows), "mean_accuracy": round(float(np.mean([r["accuracy"] for r in rows])), 4), "rows": rows}
    print("mean letter accuracy:", out["mean_accuracy"])
    save("t1_real_snapshots", out)
else:
    print("no snapshots with letters files in", folder)
