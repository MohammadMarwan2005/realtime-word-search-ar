"""Make printable puzzle sheets and simulated camera pictures/videos with known ground truth.

Used by the tests and the experiments, and to print new sheets:
    python tools/simulate.py sheet out.png --size 12 --words words.txt --seed 3
    python tools/simulate.py video out.mp4 --size 12 --words words.txt --seconds 10
Needs Pillow (requirements-dev.txt); the application itself does not.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.grid import DIRECTIONS, project  # noqa: E402
from ar_wordsearch.preprocess import motion_blur  # noqa: E402

LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE"]
FONT_DIRS = ["/usr/share/fonts", "C:/Windows/Fonts", "/Library/Fonts", "/System/Library/Fonts"]
# fonts that are NOT among the reader's templates, so the measurements are honest
TEST_FONTS = ["FreeSansBold.ttf", "FiraSans-Bold.ttf", "GilliusADF-Bold.otf", "Loma-Bold.otf",
              "ArchivoBlack-Regular.ttf", "ComicRelief-Bold.ttf", "texgyreadventor-bold.otf", "FreeSerifBold.ttf"]


def find_font(name="LiberationSans-Bold.ttf"):
    if Path(name).exists():
        return str(name)
    for n in (name, "LiberationSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"):
        for d in FONT_DIRS:
            hit = next(Path(d).rglob(n), None) if Path(d).exists() else None
            if hit:
                return str(hit)
    raise SystemExit("no usable font found; pass --font path/to/font.ttf")


def make_puzzle(rows, cols, words, seed=0, alphabet=LATIN, bent=False):
    """Random grid with the words hidden in random directions (or bent paths). Returns letters, placed."""
    rng = np.random.default_rng(seed)
    dirs = list(DIRECTIONS.values())
    for _ in range(200):
        g = np.full((rows, cols), "", dtype="<U1")
        placed = {}
        for w in sorted(words, key=len, reverse=True):
            for _ in range(400):
                r, c = int(rng.integers(rows)), int(rng.integers(cols))
                cells = [(r, c)]
                d = dirs[rng.integers(8)]
                while len(cells) < len(w):
                    if bent:
                        d = dirs[rng.integers(8)]
                    r, c = r + d[0], c + d[1]
                    if not (0 <= r < rows and 0 <= c < cols) or (r, c) in cells:
                        break
                    cells.append((r, c))
                if len(cells) == len(w) and all(g[p] in ("", ch) for p, ch in zip(cells, w)):
                    for p, ch in zip(cells, w):
                        g[p] = ch
                    placed[w] = cells
                    break
            else:
                break
        if len(placed) == len(words):
            fill = rng.choice(list(alphabet), size=(rows, cols))
            return np.where(g == "", fill, g), placed
    raise ValueError("the words do not fit in the grid")


@dataclass
class Sheet:
    image: np.ndarray           # BGR page
    letters: np.ndarray
    placed: dict
    H_grid: np.ndarray          # page pixels -> grid units


def render_sheet(letters, words=(), font=None, placed=None, lines=False, width=1240, title="WORD SEARCH",
                 letter_scale=0.6, frame=9):
    font = find_font(font or "LiberationSans-Bold.ttf")
    rows, cols = letters.shape
    cell = (width - 200) / max(rows, cols)
    x0, y0 = (width - cols * cell) / 2, 250
    height = int(y0 + rows * cell + 110 + 70 * ((len(words) + 2) // 3) + 90)
    im = Image.new("RGB", (width, height), (252, 252, 250))
    d = ImageDraw.Draw(im)
    if ord(letters[0, 0]) > 0x600:
        letter_scale *= 1.15                             # Arabic letters fill less of the font size
    small, big = ImageFont.truetype(font, 44), ImageFont.truetype(font, 86)
    f = ImageFont.truetype(font, int(cell * letter_scale))
    d.text((width / 2, 130), title, font=big, fill=(18, 18, 18), anchor="mm")
    d.rectangle([x0 - frame, y0 - frame, x0 + cols * cell + frame, y0 + rows * cell + frame],
                outline=(10, 10, 10), width=frame)
    if lines:
        for i in range(1, cols):
            d.line([x0 + i * cell, y0, x0 + i * cell, y0 + rows * cell], fill=(120, 120, 120), width=2)
        for i in range(1, rows):
            d.line([x0, y0 + i * cell, x0 + cols * cell, y0 + i * cell], fill=(120, 120, 120), width=2)
    cap = f.getbbox("H", anchor="ls")
    for r in range(rows):
        for c in range(cols):
            ch = letters[r, c]
            cx, cy = x0 + (c + 0.5) * cell, y0 + (r + 0.5) * cell
            if ord(ch) > 0x600:                      # Arabic: centre the ink
                b = f.getbbox(ch, anchor="ls")
                d.text((cx - (b[0] + b[2]) / 2, cy - (b[1] + b[3]) / 2), ch, font=f, fill=(12, 12, 12), anchor="ls")
            else:                                    # Latin: common base line
                d.text((cx, cy - cap[1] / 2), ch, font=f, fill=(12, 12, 12), anchor="ms")
    for i, w in enumerate(words):
        d.text((100 + 360 * (i % 3), y0 + rows * cell + 90 + 66 * (i // 3)), w, font=small, fill=(30, 30, 30))
    H = np.array([[1 / cell, 0, -x0 / cell], [0, 1 / cell, -y0 / cell], [0, 0, 1.0]])
    return Sheet(np.asarray(im)[:, :, ::-1].copy(), letters, placed or {}, H)


# ---------------------------------------------------------------- camera
def wood(w, h, seed=1):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigmaX=60, sigmaY=1.2)
    n = n / n.std() * 9
    return np.clip(np.stack([n + 88, n + 118, n + 150], 2), 0, 255).astype(np.uint8)


def pose_matrix(sheet, W=1280, H=720, cell_px=None, rot=0.0, tilt=0.0, tilt_axis=0.0, shift=(0, 0)):
    """Page pixels -> image pixels for a pinhole camera looking at the centre of the grid."""
    rows, cols = sheet.letters.shape
    Hi = np.linalg.inv(sheet.H_grid)
    ctr = project(Hi, [[cols / 2, rows / 2]])[0]
    unit = 1 / sheet.H_grid[0, 0]
    cell_px = cell_px or 0.84 * H / max(rows, cols)
    f = 1.1 * W
    a, t, x = np.deg2rad([rot, tilt, tilt_axis])
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    ax = np.array([np.cos(x), np.sin(x), 0])
    R = cv2.Rodrigues(ax * t)[0] @ Rz
    s = cell_px / unit                                   # wanted scale at the centre
    P = np.c_[R[:, 0] * s, R[:, 1] * s, [0, 0, f]] / f   # depth f gives magnification s
    K = np.array([[f, 0, W / 2 + shift[0]], [0, f, H / 2 + shift[1]], [0, 0, 1.0]])
    M = K @ P @ np.array([[1, 0, -ctr[0]], [0, 1, -ctr[1]], [0, 0, 1.0]])
    return M / M[2, 2]


def pose_fit(sheet, W=1280, H=720, fill=1.0, margin=14, **kw):
    """pose_matrix with the largest cell size that keeps the whole grid inside the picture."""
    lo, hi = 4.0, 200.0
    rows, cols = sheet.letters.shape
    Hi = np.linalg.inv(sheet.H_grid)
    box = project(Hi, [[-.2, -.2], [cols + .2, -.2], [cols + .2, rows + .2], [-.2, rows + .2]])
    for _ in range(20):
        mid = (lo + hi) / 2
        q = project(pose_matrix(sheet, W, H, cell_px=mid, **kw), box)
        inside = (q > margin).all() and (q[:, 0] < W - margin).all() and (q[:, 1] < H - margin).all()
        lo, hi = (mid, hi) if inside else (lo, mid)
    return pose_matrix(sheet, W, H, cell_px=lo * fill, **kw)


def hand(W, H, tip, scale=1.0, angle=-125.0, color=(142, 172, 226)):
    """A simple hand: palm and five fingers. `tip` is where the middle finger points. Returns BGR, mask."""
    img = np.zeros((H, W, 3), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    a = np.deg2rad(angle)
    fwd, side = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    palm = np.array(tip, float) - fwd * 230 * scale
    parts = [(-62, 95, 188, 34), (-22, 100, 222, 36), (20, 100, 230, 36), (60, 90, 200, 33), (-88, -10, 90, 38)]
    for shade, grow in ((0.80, 3), (1.0, 0)):
        col = tuple(int(v * shade) for v in color)
        for m, cc in ((img, col), (mask, 255)):
            for off, b, e, th in parts:
                p = palm + side * off * scale + fwd * (0 if off > -80 else -30) * scale
                q = palm + side * (off * 1.35) * scale + fwd * e * scale
                cv2.line(m, tuple(int(v) for v in p), tuple(int(v) for v in q), cc, int(th * scale) + 2 * grow, cv2.LINE_AA)
            cv2.ellipse(m, tuple(int(v) for v in palm), (int(100 * scale) + grow, int(92 * scale) + grow), angle, 0, 360, cc, -1, cv2.LINE_AA)
            arm = palm - fwd * 700 * scale
            cv2.line(m, tuple(int(v) for v in palm), tuple(int(v) for v in arm), cc, int(125 * scale) + 2 * grow, cv2.LINE_AA)
    return img, mask


def shoot(sheet, M, W=1280, H=720, bg=None, light=0.0, shadow=0.0, noise=3.0, focus=0.7, blur=0, blur_angle=0,
          occluder=None, seed=0):
    """One simulated camera frame. light: 0..1 uneven light; shadow: 0..1 darkness of a hard shadow."""
    img = (wood(W, H) if bg is None else bg).copy()
    scale = np.sqrt(abs(np.linalg.det(M[:2, :2])))
    page = sheet.image
    if scale < 0.7:                                      # avoid aliasing when the page is far
        page = cv2.GaussianBlur(page, (0, 0), 0.42 / scale)
    cv2.warpPerspective(page, M, (W, H), dst=img, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_TRANSPARENT)
    if occluder is not None:
        a = cv2.merge([occluder[1]] * 3)
        img = cv2.add(cv2.multiply(img, 255 - a, scale=1 / 255), cv2.multiply(occluder[0], a, scale=1 / 255))
    if light or shadow:
        yy, xx = np.mgrid[0:90, 0:160].astype(np.float32)
        gain = 1 - light * np.clip((xx / 160 * 0.8 + yy / 90 * 0.4), 0, 1)
        gain = np.where(xx + 0.7 * yy > 130, gain * (1 - shadow), gain)
        gain = cv2.resize((gain * 255).astype(np.uint8), (W, H), interpolation=cv2.INTER_LINEAR)
        img = cv2.multiply(img, cv2.merge([gain] * 3), scale=1 / 255)
    if focus:
        img = cv2.GaussianBlur(img, (0, 0), focus)
    if blur > 1:
        img = motion_blur(img, blur, blur_angle)
    if noise:
        rng = np.random.default_rng(seed)
        n = np.empty(img.shape, np.int16)
        cv2.setRNGSeed(int(rng.integers(1 << 30)))
        cv2.randn(n, 0, noise)
        img = cv2.add(img, n, dtype=cv2.CV_8U)
    return img


def truth_corners(sheet, M):
    """Image positions of the four outer corners of the letter area."""
    rows, cols = sheet.letters.shape
    return project(M @ np.linalg.inv(sheet.H_grid), [[0, 0], [cols, 0], [cols, rows], [0, rows]])


def video_poses(n, fps=30, still=False, speed=1.0):
    """Hold, then rotate, tilt and move the sheet around: list of keyword arguments for pose_matrix."""
    out = []
    for i in range(n):
        t = 0 if still else max(0, i / fps - 1.0) * speed
        ramp = min(1, t / 2)
        out.append(dict(rot=ramp * 35 * np.sin(0.7 * t), tilt=ramp * 30 * np.sin(0.9 * t) ** 2,
                        tilt_axis=40 * t, shift=(ramp * 130 * np.sin(1.1 * t), ramp * 25 * np.sin(1.7 * t))))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sheet", "photo", "video"])
    ap.add_argument("out")
    ap.add_argument("--size", type=int, default=12)
    ap.add_argument("--words", help="text file, one word per line")
    ap.add_argument("--lang", default="en", choices=["en", "ar"])
    ap.add_argument("--bent", action="store_true", help="hide the words on bent paths (B2)")
    ap.add_argument("--font")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rot", type=float, default=12)
    ap.add_argument("--tilt", type=float, default=25)
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--hand", action="store_true")
    a = ap.parse_args()
    from ar_wordsearch.search import load_words
    from ar_wordsearch.video import VideoSaver, imwrite_any
    words = load_words(a.words, a.lang) if a.words else WORDS
    alphabet = LATIN if a.lang == "en" else "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"
    letters, placed = make_puzzle(a.size, a.size, words, a.seed, alphabet, a.bent)
    sheet = render_sheet(letters, words if a.lang == "en" else (), a.font, placed)
    if a.what == "sheet":
        imwrite_any(a.out, sheet.image)
    elif a.what == "photo":
        M = pose_matrix(sheet, rot=a.rot, tilt=a.tilt, tilt_axis=30)
        imwrite_any(a.out, shoot(sheet, M, light=0.4))
    else:
        bg, n = wood(1280, 720), int(a.seconds * 30)
        out = VideoSaver(a.out, 30, (1280, 720))
        for i, p in enumerate(video_poses(n)):
            occ = None
            if a.hand and n * 0.55 < i < n * 0.8:
                k = np.sin((i / n - 0.55) / 0.25 * np.pi)
                occ = hand(1280, 720, (1180 - 380 * k, 640 - 180 * k), 0.8)
            out.write(shoot(sheet, pose_matrix(sheet, **p), bg=bg, light=0.4, occluder=occ, seed=i))
        out.close()
    print("saved", a.out)


if __name__ == "__main__":
    main()
