"""Draw the A..Z templates once, from ordinary fonts (needs Pillow; NOT needed to run the app).

The result, ar_wordsearch/assets/templates_latin.npz, holds pictures only. To add a font that is
installed on your computer:   python tools/build_templates.py C:/Windows/Fonts/verdanab.ttf ...
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.letters import ALPHABET, ASSETS, ink_size, normalize_glyph  # noqa: E402

BASE = "/usr/share/fonts/truetype/"
DEFAULT = [BASE + p for p in (
    "liberation/LiberationSans-Bold.ttf", "liberation/LiberationSans-Regular.ttf",      # Arial shapes
    "dejavu/DejaVuSans-Bold.ttf", "dejavu/DejaVuSans.ttf",                              # Verdana-like
    "dejavu/DejaVuSansMono-Bold.ttf",                                                   # I with bars
    "crosextra/Carlito-Bold.ttf", "crosextra/Carlito-Regular.ttf",                      # Calibri shapes
    "liberation/LiberationSerif-Bold.ttf", "liberation/LiberationSerif-Regular.ttf",    # Times shapes
    "liberation/LiberationMono-Bold.ttf",                                               # Courier-like
    "google-fonts/Poppins-Bold.ttf", "google-fonts/Poppins-Regular.ttf",                # geometric
    "google-fonts/ofl/OpenSans@700", "google-fonts/ofl/Roboto@700",                     # Segoe UI / Android shapes
    "google-fonts/ofl/Montserrat@700", "google-fonts/ofl/SourceSans3@600",
    "dejavu/DejaVuSerif-Bold.ttf", "liberation/LiberationSansNarrow-Bold.ttf")]


def draw(ch, font_path, size=160):
    path, _, weight = str(font_path).partition("@")          # "Font@700": variable font, bold
    if weight:
        path = str(next(Path(BASE).rglob(Path(path).name + "[[]*")))
    font = ImageFont.truetype(path, size)
    if weight:
        axes = font.get_variation_axes()
        font.set_variation_by_axes([int(weight) if a["maximum"] >= 700 else a["default"] for a in axes])
    im = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(im).text((size // 2, size // 4), ch, font=font, fill=255)
    return np.asarray(im, np.float32) / 255


def main():
    old_t = old_f = None
    fonts = sys.argv[1:]
    if fonts and (ASSETS / "templates_latin.npz").exists():      # add to the existing set
        d = np.load(ASSETS / "templates_latin.npz")
        old_t, old_f, old_s = d["templates"], list(d["fonts"]), d["sizes"]
    fonts = fonts or DEFAULT
    raw = {(c, f): draw(c, f) for c in ALPHABET for f in fonts}
    t = np.stack([[normalize_glyph(raw[c, f]) for f in fonts] for c in ALPHABET])
    sizes = np.float32([[np.array(ink_size(raw[c, f])) / ink_size(raw["H", f])[0] for f in fonts] for c in ALPHABET])
    t = np.round(np.clip(t, 0, 1) * 255).astype(np.uint8)
    names = [Path(f.replace("@", "-")).stem for f in fonts]
    if old_t is not None:
        t, names = np.concatenate([old_t, t], 1), old_f + names
        sizes = np.concatenate([old_s, sizes], 1)
    np.savez_compressed(ASSETS / "templates_latin.npz", templates=t, sizes=sizes, fonts=np.array(names))
    print(t.shape, names)


if __name__ == "__main__":
    main()
