"""B1: Arabic confusion matrix, smallest cell, lost dots. B2: search time and correctness on bent paths."""
import time

import numpy as np
from common import ROOT, GridDetector, save, save_csv, sim, to_gray, true_grid

from ar_wordsearch.arabic import ALPHABET_AR as AR
from ar_wordsearch.arabic import DOTS, GROUPS, ArabicReader
from ar_wordsearch.freepath import find_paths
from ar_wordsearch.search import choose_orientation, clean_word

F = ROOT / "data/fonts_ar"
FONTS = {"Amiri (in templates)": F / "amiri-arabic-700.ttf", "Noto Sans Arabic": F / "noto-sans-arabic-arabic-700.ttf",
         "Noto Kufi": F / "noto-kufi-arabic-arabic-700.ttf", "Almarai": F / "almarai-arabic-700.ttf", "FreeSerif": "FreeSerifBold.ttf"}
WORDS = [clean_word(w, "ar") for w in ("كاميرا", "صورة", "رؤية", "حاسوب", "مرشح", "زاوية", "تتبع", "خوارزمية")]
ABSENT = ["ضفدع", "ثعلب"]
rd, det = ArabicReader(), GridDetector()
rng = np.random.default_rng(11)
same_body = {c: g for g in GROUPS for c in g}
C = np.zeros((28, 28), int)
out = {"per_font": {}}
found = wanted = false = 0
for name, font in FONTS.items():
    good = total = missed = 0
    for i in range(12):
        n = int(rng.integers(9, 15))
        L, p = sim.make_puzzle(n, n, WORDS, 60 + i, AR)
        sh = sim.render_sheet(L, (), font, p)
        g0 = to_gray(sim.shoot(sh, sim.pose_fit(sh, rot=float(rng.uniform(-180, 180)), tilt=float(rng.uniform(0, 30)), tilt_axis=float(rng.uniform(0, 360))), light=0.4, noise=4, seed=i))
        g = det.detect(g0)
        if g is None:
            missed += 1
            continue
        gl = rd.glyphs(g.warp(g0, rd.cell_px), g.rows, g.cols, rd.cell_px)
        _, r, res = choose_orientation([rd.classify(gl.rot90(k)) for k in range(4)], WORDS + ABSENT)
        if r.matrix.shape != L.shape:
            missed += 1
            continue
        good += (r.matrix == L).sum()
        total += L.size
        wanted += len(WORDS)
        found += sum(bool(res.matches[w]) for w in WORDS)
        false += sum(bool(res.matches[w]) for w in ABSENT)
        for a, b in zip(L.ravel(), r.matrix.ravel()):
            if b != "?":
                C[AR.index(a), AR.index(b)] += 1
    out["per_font"][name] = {"letters": int(total), "accuracy": round(good / total, 4), "sheets_missed": missed}
    print(name, out["per_font"][name])
E = C.copy()
np.fill_diagonal(E, 0)
dots_only = sum(int(E[i, j]) for i in range(28) for j in range(28) if AR[j] in same_body[AR[i]])
out["accuracy"] = round(float(np.trace(C) / C.sum()), 4)
out["errors"] = int(E.sum())
out["errors_same_body_wrong_dots"] = dots_only
out["words"] = {"hidden": wanted, "found": found, "absent_wrongly_found": false}
D = E + E.T
idx = np.dstack(np.unravel_index(np.argsort(-np.triu(D), axis=None), D.shape))[0][:10]
out["confused_pairs"] = [{"pair": f"{AR[a]} {AR[b]}", "errors": int(D[a, b])} for a, b in idx if D[a, b]]
save_csv("b1_confusion_matrix_ar", ["true/read"] + list(AR), [[AR[i]] + C[i].tolist() for i in range(28)])

rows = []
for px in (16, 20, 24, 28, 32, 36, 42, 48, 56):
    acc, dots, n_dotted = [], 0, 0
    for s, font in enumerate(list(FONTS.values())[:4]):
        L, p = sim.make_puzzle(10, 10, WORDS[:3], s, AR)
        sh = sim.render_sheet(L, (), font, p)
        M = sim.pose_matrix(sh, cell_px=px, rot=6, tilt=10)
        g = true_grid(sh, M)
        gl = rd.glyphs(g.warp(to_gray(sim.shoot(sh, M, noise=3, seed=s)), rd.cell_px), 10, 10, rd.cell_px)
        acc.append((rd.classify(gl).matrix == L).mean())
        want = np.vectorize(lambda c: DOTS.get(c, (0, 0))[0])(L)
        dots += int(((gl.dot_count() == want) & (want > 0)).sum())
        n_dotted += int((want > 0).sum())
    rows.append({"cell_px": px, "letter_accuracy": round(float(np.mean(acc)), 4), "dots_counted_right": round(dots / n_dotted, 4)})
    print(rows[-1])
out["cell_size"] = rows
save("b1_arabic", out)
print({k: out[k] for k in ("accuracy", "errors", "errors_same_body_wrong_dots", "words", "confused_pairs")})

W = sim.WORDS + ["ROBOT", "STEREO"]
ms, ok, multiple = [], 0, 0
for s in range(200):
    L, p = sim.make_puzzle(16, 16, W, s, bent=True)
    index = np.vectorize(sim.LATIN.index)(L)
    t = time.perf_counter()
    f = find_paths(index, W, sim.LATIN)
    ms.append((time.perf_counter() - t) * 1000)
    ok += all(any(q in (p[w], p[w][::-1]) for q in f[w]) for w in W)
    multiple += sum(len(f[w]) > 1 for w in W)
b2 = {"grid": "16x16", "words": len(W), "sheets": 200, "ms_median": round(float(np.median(ms)), 2), "ms_max": round(max(ms), 2),
      "sheets_with_every_hidden_path_found": ok, "words_with_several_paths": multiple, "frame_budget_ms_at_15_fps": 66.7}
print(b2)
save("b2_free_path", b2)
