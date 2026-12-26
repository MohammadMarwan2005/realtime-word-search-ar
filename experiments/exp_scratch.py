"""T6: our NumPy versions against OpenCV on the project's own picture."""
import time

import cv2
import numpy as np
from common import ROOT, save

from ar_wordsearch import scratch as S
from ar_wordsearch.grid import GridDetector
from ar_wordsearch.preprocess import threshold_adaptive, to_gray
from ar_wordsearch.video import imread_any


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, round((time.perf_counter() - t) * 1000, 2)


bgr = imread_any(ROOT / "data/examples/example_2.jpg")
gray = to_gray(bgr)
grid = GridDetector().detect(gray)
out = {}
rng = np.random.default_rng(0)

# homography: grid corners + noisy cell centres with 40 % outliers
src = grid.cell_centers().reshape(-1, 2)
dst = np.stack(np.meshgrid(np.arange(grid.cols) + .5, np.arange(grid.rows) + .5), 2).reshape(-1, 2) * 48 + rng.normal(0, 0.5, (len(src), 2))
(a, ta), (b, tb) = timed(lambda: S.find_homography_dlt(src, dst)), timed(lambda: cv2.findHomography(src, dst, 0)[0])
from ar_wordsearch.scratch.homography import apply_homography as ap  # noqa: E402
out["homography_dlt"] = {"max_difference_px": float(np.abs(ap(a, src) - ap(b, src)).max()), "ms": ta, "opencv_ms": tb}
bad = dst.copy()
o = rng.random(len(src)) < 0.4
bad[o] = rng.uniform(0, 576, (o.sum(), 2))
(r, t1), (q, t2) = timed(lambda: S.find_homography_ransac(src, bad, 3.0)), timed(lambda: cv2.findHomography(src, bad, cv2.RANSAC, 3.0))
out["homography_ransac"] = {"outliers": int(o.sum()), "outliers_kept": int((r[1] & o).sum()), "opencv_outliers_kept": int(((q[1].ravel() == 1) & o).sum()),
                            "max_difference_px": float(np.abs(ap(r[0], src) - ap(q[0], src)).max()), "ms": t1, "opencv_ms": t2}
# warp
H = np.diag([48, 48, 1.0]) @ grid.H
size = (grid.cols * 48, grid.rows * 48)
(a, ta), (b, tb) = timed(lambda: S.warp_perspective(bgr, H, size)), timed(lambda: cv2.warpPerspective(bgr, H, size))
d = np.abs(a.astype(int) - b.astype(int))
out["warp"] = {"mean_difference": float(d.mean()), "max_difference": int(d.max()), "ms": ta, "opencv_ms": tb}
# NCC
flat = to_gray(b)
tpl = flat[48 * 4 + 6:48 * 5 - 6, 48 * 3 + 6:48 * 4 - 6]
(a, ta), (b, tb) = timed(lambda: S.match_template_ncc(flat, tpl)), timed(lambda: cv2.matchTemplate(flat, tpl, cv2.TM_CCOEFF_NORMED))
out["ncc"] = {"max_difference": float(np.abs(a - b).max()), "same_best_position": bool(a.argmax() == b.argmax()), "ms": ta, "opencv_ms": tb}
# morphology
binary = threshold_adaptive(gray)
k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
for name, ours, theirs in (("erode", S.erode, lambda x, k: cv2.erode(x, k)), ("dilate", S.dilate, lambda x, k: cv2.dilate(x, k)),
                           ("opening", S.opening, lambda x, k: cv2.morphologyEx(x, cv2.MORPH_OPEN, k)),
                           ("closing", S.closing, lambda x, k: cv2.morphologyEx(x, cv2.MORPH_CLOSE, k))):
    (a, ta), (b, tb) = timed(lambda: ours(binary, k)), timed(lambda: theirs(binary, k))
    out[name] = {"different_pixels": int((a != b).sum()), "ms": ta, "opencv_ms": tb}
for c in (4, 8):
    (a, ta), (b, tb) = timed(lambda: S.connected_components(binary, c)), timed(lambda: cv2.connectedComponents(binary, connectivity=c))
    # the same partition, whatever the numbering
    pairs = np.unique(np.stack([a[1].ravel(), b[1].ravel()]), axis=1).shape[1]
    out[f"components_{c}"] = {"count": a[0], "opencv_count": b[0], "same_partition": bool(pairs == a[0] == b[0]), "ms": ta, "opencv_ms": tb}
# why NCC and not SSD: the same letter under a different light
other = np.clip(tpl * 0.55 + 20, 0, 255).astype(np.uint8)
out["light_change"] = {"ssd_same_letter": float(((tpl.astype(float) - other) ** 2).mean()),
                       "ncc_same_letter": float(S.match_template_ncc(other, tpl)[0, 0])}
for n, v in out.items():
    print(n, v)
save("t6_scratch_vs_opencv", out)
