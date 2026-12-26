"""Draw the Arabic body templates (B1). Needs Pillow and Arabic .ttf files; NOT needed to run the app.

    python tools/build_templates_arabic.py Amiri-Bold.ttf arialbd.ttf ...
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.arabic import ALPHABET_AR, split_body  # noqa: E402
from ar_wordsearch.letters import ASSETS, ink_size, normalize_glyph  # noqa: E402


def draw(ch, path, size=200):
    im = Image.new("L", (size * 3, size * 3), 0)
    ImageDraw.Draw(im).text((size, size * 2), ch, font=ImageFont.truetype(path, size), fill=255, anchor="ls")
    return np.asarray(im)


def body(img):
    n, lab, st, _ = cv2.connectedComponentsWithStats((img > 127).astype(np.uint8), connectivity=8)
    main, _ = split_body(st, range(1, n))
    keep = cv2.dilate((lab == main).astype(np.uint8), np.ones((3, 3), np.uint8))
    return img.astype(np.float32) / 255 * keep


def main():
    fonts = sys.argv[1:]
    if not fonts:
        raise SystemExit(__doc__)
    bodies, sizes = [], []
    for f in fonts:
        b = [body(draw(c, f)) for c in ALPHABET_AR]
        s = np.array([max(ink_size(x)) for x in b])
        bodies.append([normalize_glyph(x) for x in b])
        sizes.append(np.log(s / np.median(s)))
    bodies = np.round(np.clip(np.array(bodies).swapaxes(0, 1), 0, 1) * 255).astype(np.uint8)
    # pictures of whole letters for the status bar, from the first font
    pics, widths = [], []
    for c in ALPHABET_AR:
        im = draw(c, fonts[0], 60)[45:165]
        xs = np.flatnonzero(im.max(0) > 60)
        crop = im[:, max(0, xs[0] - 4):xs[-1] + 5]
        widths.append(crop.shape[1])
        pics.append(np.pad(crop, ((0, 0), (0, 120 - crop.shape[1]))))
    np.savez_compressed(ASSETS / "templates_arabic.npz", bodies=bodies, sizes=np.array(sizes, np.float32).T,
                        fonts=np.array([Path(f).stem for f in fonts]), pictures=np.array(pics), widths=np.array(widths))
    print(bodies.shape, [Path(f).stem for f in fonts])


if __name__ == "__main__":
    main()
