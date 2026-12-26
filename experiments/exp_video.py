"""T4/T5: speed, share of full detections, projection error, occlusion, smoothing on simulated 1280x720 video."""
import time

import cv2
import numpy as np
from common import random_sheet, save, sim

from ar_wordsearch.engine import TRACK, WordSearchEngine
from ar_wordsearch.grid import project

W = sim.WORDS + ["ROBOT"]


def play(sheet, poses, occluders=None, blur=None, light=0.4, smooth=True, noise=4):
    e = WordSearchEngine(W)
    bg = sim.wood(1280, 720)
    ms, err, raw, state, vis_truth, jitter = [], [], [], [], [], []
    for i, p in enumerate(poses):
        M = sim.pose_matrix(sheet, **p)
        occ = occluders[i] if occluders else None
        f = sim.shoot(sheet, M, bg=bg, light=light, noise=noise, occluder=occ, blur=blur[i] if blur else 0, seed=i)
        t = time.perf_counter()
        e.process(f)
        e.render(f)
        ms.append((time.perf_counter() - t) * 1000)
        state.append(e.state)
        if e.state == TRACK:
            q = sim.truth_corners(sheet, M)
            err.append(e.corner_error(q))
            g = e.tracker.grid()
            raw.append(project(np.linalg.inv(g.H), [[0, 0], [g.cols, 0], [g.cols, g.rows], [0, g.rows]]) - q)
            jitter.append(project(np.linalg.inv(e.smooth_H), [[0, 0], [g.cols, 0], [g.cols, g.rows], [0, g.rows]]) - q)
            if occ is not None:
                n = sheet.letters.shape[0]
                T = cv2.warpPerspective(occ[1], np.diag([8, 8, 1.0]) @ sheet.H_grid @ np.linalg.inv(M), (8 * n, 8 * n))
                cov = T.reshape(n, 8, n, 8).mean((1, 3)) / 255
                vis_truth.append((float((cov > 0.5).mean()), float(((cov > 0.5) & e.tracker.visible).sum()), float((cov > 0.5).sum()),
                                  float(((cov < 0.02) & ~e.tracker.visible).sum()), float((cov < 0.02).sum())))
    err = np.concatenate(err) if err else np.zeros(1)
    r = {"frames": len(ms), "fps_median": round(1000 / np.median(ms), 1), "ms_95_percentile": round(float(np.percentile(ms, 95)), 1),
         "track_share": round(state.count(TRACK) / len(state), 3), "full_detection_share": round(e.detections / e.frames, 3),
         "searches": e.searches, "corner_error_px_median": round(float(np.median(err)), 2), "corner_error_px_95": round(float(np.percentile(err, 95)), 2),
         "letters_correct": round(float((e.reading.matrix == sheet.letters).mean()), 4) if e.reading is not None else None,
         "words_found": len(e.result.found) if e.result else 0, "stage_ms": {k: round(e.timings.median(k), 1) for k in ("detect", "read", "search", "track", "draw")}}
    if len(jitter) > 20:
        dj = lambda x: round(float(np.std(np.diff(np.array(x)[5:], axis=0))), 4)
        r["jitter_px_raw"], r["jitter_px_smoothed"] = dj(raw), dj(jitter)
    if vis_truth:
        v = np.array(vis_truth)
        r["max_covered_share"] = round(float(v[:, 0].max()), 3)
        r["covered_cells_recognised"] = round(1 - v[:, 1].sum() / max(1, v[:, 2].sum()), 3)
        r["free_cells_wrongly_hidden"] = round(v[:, 3].sum() / max(1, v[:, 4].sum()), 4)
    return r


out = {"note": "simulated video 1280x720, 2 CPU cores, times include drawing"}
for n in (8, 12, 16):
    s = random_sheet(n, 40 + n, "LiberationSans-Bold.ttf")
    cell = 0.78 * 720 / n
    out[f"static_{n}x{n}"] = play(s, [dict(cell_px=cell, rot=6, tilt=15)] * 240)
    out[f"moving_{n}x{n}"] = play(s, [dict(p, cell_px=cell) for p in sim.video_poses(240)])
    print(n, out[f"static_{n}x{n}"], "\n", out[f"moving_{n}x{n}"])
s = random_sheet(12, 77, "FreeSansBold.ttf")
N = 240
for name, scale, reach in (("hand_small", 0.6, 480), ("hand_large", 1.3, 720)):
    occ = [None] * 40 + [sim.hand(1280, 720, (1250 - reach * np.sin(np.pi * i / 200), 760 - (330 if scale < 1 else 470) * np.sin(np.pi * i / 200)), scale) for i in range(N - 40)]
    out[name] = play(s, [dict(cell_px=44, rot=5, tilt=12)] * N, occ)
    print(name, out[name])
blur = [0] * 40 + [int(9 * abs(np.sin(i / 9))) for i in range(200)]
out["motion_blur"] = play(s, [dict(p, cell_px=44) for p in sim.video_poses(240, speed=1.6)], blur=blur)
print("blur", out["motion_blur"])
save("t4_t5_video", out)
