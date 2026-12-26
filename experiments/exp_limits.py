"""T2/T4: smallest cell size, largest tilt, rotation, rejection of pictures without a grid."""
import numpy as np
from common import FONTS, GridDetector, LetterReader, detect_and_read, random_sheet, save, sim, to_gray
from PIL import Image, ImageDraw, ImageFont

reader, det = LetterReader(), GridDetector()
out = {}


def run(poses, n=12, repeats=7, **shoot):
    a = []
    for s in range(repeats):
        sheet = random_sheet(n, 300 + s, FONTS[s % len(FONTS)])
        for kw in poses(s):
            g = to_gray(sim.shoot(sheet, sim.pose_matrix(sheet, **kw), noise=4, light=0.3, seed=s, **shoot))
            a.append(detect_and_read(g, sheet, reader, det))
    return a


def row(name, value, a):
    ok = [x for x in a if x is not None]
    r = {name: value, "grid_found": round(len(ok) / len(a), 3), "letter_accuracy_when_found": round(float(np.mean(ok)), 4) if ok else None}
    print(r)
    return r


out["cell_size"] = [row("cell_px", px, run(lambda s: [dict(cell_px=px, rot=7 + 5 * s, tilt=10)]))
                    for px in (8, 10, 12, 14, 16, 18, 20, 24, 28, 34, 40)]
out["tilt"] = [row("tilt_deg", t, run(lambda s: [dict(cell_px=40, rot=4, tilt=t, tilt_axis=50 * s)]))
               for t in (0, 15, 30, 40, 50, 55, 60, 65, 70)]
out["rotation"] = [row("rotation_deg", r, run(lambda s: [dict(cell_px=38, rot=r, tilt=12, tilt_axis=30)])) for r in range(0, 360, 30)]

# grid size: does the counter give the right number for every size?
wrong = []
for rows in range(8, 17):
    for cols in range(8, 17):
        L, p = sim.make_puzzle(rows, cols, ["EDGE", "PIXEL"], rows * 20 + cols)
        sh = sim.render_sheet(L, ["EDGE", "PIXEL"], FONTS[(rows + cols) % len(FONTS)], p, lines=(rows + cols) % 4 == 0)
        g = det.detect(to_gray(sim.shoot(sh, sim.pose_fit(sh, rot=10, tilt=20, tilt_axis=70), noise=4)))
        if g is None or (g.rows, g.cols) != (rows, cols):
            wrong.append([rows, cols, None if g is None else [g.rows, g.cols]])
out["grid_size"] = {"tested": 81, "wrong": wrong}
print("grid size:", out["grid_size"])

# pictures without a letter grid
rng = np.random.default_rng(1)
false, total = 0, 0
font = ImageFont.truetype(sim.find_font(), 30)
for i in range(60):
    im = Image.new("RGB", (1240, 1000), (250, 250, 248))
    d = ImageDraw.Draw(im)
    kind = i % 4
    if kind == 0:                                    # framed page of text
        d.rectangle([50, 40, 1190, 960], outline=(0, 0, 0), width=8)
        for y in range(70, 920, 46):
            d.text((90, y), " ".join("".join(rng.choice(list(sim.LATIN), int(rng.integers(2, 9)))) for _ in range(9))[:52], font=font, fill=(10, 10, 10))
    elif kind == 1:                                  # empty table
        for k in range(13):
            d.line([100 + 80 * k, 100, 100 + 80 * k, 900], fill=(0, 0, 0), width=3)
            d.line([100, 100 + 66 * k, 1060, 100 + 66 * k], fill=(0, 0, 0), width=3)
    elif kind == 2:                                  # empty frame
        d.rectangle([200, 100, 1000, 900], outline=(0, 0, 0), width=10)
    sheet = sim.Sheet(np.asarray(im)[:, :, ::-1].copy(), np.full((10, 10), "A"), {}, np.diag([0.01, 0.01, 1.0]))
    f = sim.wood(1280, 720, i) if kind == 3 else sim.shoot(sheet, sim.pose_matrix(sheet, cell_px=60, rot=float(rng.uniform(-30, 30)), tilt=15), seed=i)
    total += 1
    false += det.detect(to_gray(f)) is not None
out["rejection"] = {"pictures_without_grid": total, "wrongly_accepted": false}
print(out["rejection"])
save("t2_t4_limits", out)
