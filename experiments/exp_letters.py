"""T3: confusion matrix, with and without the second feature, error analysis, words found / false finds."""
import cv2
import numpy as np
from common import FONTS, RESULTS, GridDetector, LetterReader, random_sheet, save, save_csv, sim, to_gray

from ar_wordsearch.letters import ALPHABET
from ar_wordsearch.search import choose_orientation, search_exact

ABSENT = ["ROBOT", "LENS", "STEREO", "GABOR"]
rng = np.random.default_rng(7)
full, plain = LetterReader(), LetterReader(use_second_feature=False)
det = GridDetector()
C = np.zeros((26, 26), int)
C0 = np.zeros((26, 26), int)
errors, crops = [], []
per_font, found, wanted, false, unsure, orient_ok, missed, scenes = {}, 0, 0, 0, 0, 0, 0, 0
top3 = []
for i in range(105):
    n = int(rng.integers(8, 17))
    font = FONTS[i % len(FONTS)]
    words = [w for w in sim.WORDS if len(w) <= n]
    sheet = random_sheet(n, 1000 + i, font, words)
    M = sim.pose_fit(sheet, rot=float(rng.uniform(-180, 180)), tilt=float(rng.uniform(0, 35)), tilt_axis=float(rng.uniform(0, 360)))
    gray = to_gray(sim.shoot(sheet, M, light=0.5, shadow=0.35 * (i % 3 == 0), noise=5, seed=i))
    scenes += 1
    g = det.detect(gray)
    if g is None:
        missed += 1
        continue
    gl = full.glyphs(g.warp(gray, 48), g.rows, g.cols)
    k, rd, res = choose_orientation([full.classify(gl.rot90(k)) for k in range(4)], words + ABSENT)
    m = rd.matrix
    ok = m.shape == sheet.letters.shape and (m == sheet.letters).mean() > 0.6
    orient_ok += ok
    if not ok:
        continue
    wanted += len(words)
    found += sum(bool(res.matches[w]) for w in words)
    unsure += sum(bool(res.matches[w]) and res.matches[w][0].uncertain for w in words)
    really = search_exact(np.vectorize(ALPHABET.index)(sheet.letters), ABSENT, ALPHABET)   # may appear by chance
    bad = [(w, res.matches[w][0]) for w in ABSENT if res.matches[w] and not really[w]]
    false += len(bad)
    for w, match in bad:
        print("wrong find:", w, "uncertain" if match.uncertain else "exact", match.cost, font, n)
    m0 = plain.classify(gl.rot90(k)).matrix
    ink = gl.rot90(k).ink
    a = per_font.setdefault(font.split(".")[0], [0, 0, 0])
    for r in range(n):
        for c in range(n):
            t = sheet.letters[r, c]
            top3.append(t in [x for x, _ in rd.candidates(r, c)])
            a[0] += 1
            a[1] += m[r, c] == t
            a[2] += m0[r, c] == t
            if m[r, c] != "?":
                C[ALPHABET.index(t), ALPHABET.index(m[r, c])] += 1
            if m0[r, c] != "?":
                C0[ALPHABET.index(t), ALPHABET.index(m0[r, c])] += 1
            if m[r, c] != t:
                errors.append({"true": t, "read": m[r, c], "font": font, "cell_px": round(g.cell_size_px(), 1),
                               "candidates": [(x, round(s, 3)) for x, s in rd.candidates(r, c)],
                               "confidence": round(float(rd.confidence[r, c]), 2), "holes_font": font})
                crops.append(ink[r, c])

def pairs(C):
    D = C + C.T
    np.fill_diagonal(D, 0)
    idx = np.dstack(np.unravel_index(np.argsort(-np.triu(D), axis=None), D.shape))[0][:10]
    return [{"pair": ALPHABET[a] + "/" + ALPHABET[b], "errors": int(D[a, b])} for a, b in idx if D[a, b]]


acc = lambda C: round(float(np.trace(C) / C.sum()), 4)
out = {"scenes": scenes, "grid_not_found": missed, "orientation_correct": orient_ok, "letters": int(C.sum()),
       "accuracy_full": acc(C), "accuracy_template_only": acc(C0), "truth_in_top3": round(float(np.mean(top3)), 4),
       "words_hidden": wanted, "words_found": found, "of_them_uncertain": unsure,
       "absent_words_tested": orient_ok * len(ABSENT), "absent_words_wrongly_found": false,
       "confused_pairs_full": pairs(C), "confused_pairs_template_only": pairs(C0),
       "per_font": {f: {"letters": a[0], "full": round(a[1] / a[0], 4), "template_only": round(a[2] / a[0], 4)} for f, a in per_font.items()},
       "note": "all fonts except LiberationSans-Bold are unknown to the reader"}
# five different kinds of errors for the report
kinds, seen = [], set()
for e, crop in sorted(zip(errors, crops), key=lambda t: -C[ALPHABET.index(t[0]["true"]), ALPHABET.index(t[0]["read"])] if t[0]["read"] != "?" else 0):
    if (e["true"], e["read"]) not in seen:
        seen.add((e["true"], e["read"]))
        e.pop("holes_font")
        kinds.append(e)
        if len(kinds) <= 6:
            cv2.imwrite(str(RESULTS / f"error_{len(kinds)}_{e['true']}_as_{e['read']}.png"),
                        cv2.resize(255 - (crop * 255).astype(np.uint8), (180, 180), interpolation=cv2.INTER_NEAREST))
out["error_examples"] = kinds[:8]
save("t3_letters", out)
save_csv("t3_confusion_matrix", ["true\\read"] + list(ALPHABET), [[ALPHABET[i]] + C[i].tolist() for i in range(26)])
for k in ("scenes", "grid_not_found", "orientation_correct", "letters", "accuracy_full", "accuracy_template_only", "truth_in_top3",
          "words_hidden", "words_found", "of_them_uncertain", "absent_words_tested", "absent_words_wrongly_found", "confused_pairs_full",
          "confused_pairs_template_only", "per_font"):
    print(k, out[k])
