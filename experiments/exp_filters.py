"""T1: Gaussian / median / bilateral on noise, Otsu / adaptive / normalised on uneven light, motion blur."""
import time

import numpy as np
from common import LetterReader, random_sheet, save, sim, to_gray, true_grid

from ar_wordsearch.preprocess import denoise, motion_blur, psnr


def accuracy(gray, sheet, M, **kw):
    g = true_grid(sheet, M)
    m = LetterReader(**kw).read(g.warp(gray, 48), g.rows, g.cols).matrix
    return float((m == sheet.letters).mean())


def scenes(n=6, **kw):
    for s in range(n):
        sheet = random_sheet(12 + s % 5, s)
        M = sim.pose_fit(sheet, rot=8 * (s - 2), tilt=15, tilt_axis=40)
        yield s, sheet, M


out = {"note": "simulated 1280x720 frames; letters read with the true grid position"}
rows = []
rng = np.random.default_rng(0)
for kind in ("gaussian", "salt_pepper"):
    for level in ((10, 25, 40) if kind == "gaussian" else (0.01, 0.03, 0.06)):
        acc = {f: {"psnr": [], "ms": [], "acc": []} for f in ("none", "gaussian", "median", "bilateral")}
        for s, sheet, M in scenes():
            clean = to_gray(sim.shoot(sheet, M, noise=0, seed=s))
            if kind == "gaussian":
                noisy = np.clip(clean + rng.normal(0, level, clean.shape), 0, 255).astype(np.uint8)
            else:
                noisy, r = clean.copy(), rng.random(clean.shape)
                noisy[r < level / 2], noisy[r > 1 - level / 2] = 0, 255
            for f in acc:
                t = time.perf_counter()
                for _ in range(5):
                    d = denoise(noisy, f)
                acc[f]["ms"].append((time.perf_counter() - t) * 200)
                acc[f]["psnr"].append(psnr(clean, d))
                acc[f]["acc"].append(accuracy(d, sheet, M, filt="none"))
        for f, v in acc.items():
            rows.append({"noise": kind, "level": level, "filter": f, "psnr_db": round(np.mean(v["psnr"]), 2),
                         "ms": round(np.median(v["ms"]), 3), "letter_accuracy": round(np.mean(v["acc"]), 4)})
            print(rows[-1])
out["filters"] = rows

rows = []
for light, shadow in ((0, 0), (0.5, 0.0), (0.6, 0.4), (0.8, 0.5)):
    for method in ("otsu", "adaptive", "normalized"):
        a = [accuracy(to_gray(sim.shoot(sh, M, light=light, shadow=shadow, noise=4, seed=s)), sh, M, method=method)
             for s, sh, M in scenes()]
        rows.append({"light": light, "shadow": shadow, "threshold": method, "letter_accuracy": round(np.mean(a), 4)})
        print(rows[-1])
out["thresholds"] = rows

rows = []
for length in (1, 3, 5, 7, 9, 11, 13, 15):
    a = []
    for s, sh, M in scenes():
        g = to_gray(motion_blur(sim.shoot(sh, M, noise=3, seed=s), length, 30))
        a.append(accuracy(g, sh, M))
    rows.append({"blur_px": length, "letter_accuracy": round(np.mean(a), 4)})
    print(rows[-1])
out["motion_blur"] = rows
save("t1_filters_thresholds_blur", out)
