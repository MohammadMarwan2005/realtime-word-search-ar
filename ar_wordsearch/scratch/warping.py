"""Inverse warping with bilinear interpolation, vectorised (no loop over pixels)."""
import numpy as np


def warp_perspective(image, H, size, border=0):
    """Same meaning as cv2.warpPerspective(image, H, (width, height)).

    For every OUTPUT pixel we ask where it comes from (inverse of H). Going forwards instead
    would leave holes, because several input pixels may land on one output pixel and none on another.
    """
    w, h = size
    xx, yy = np.meshgrid(np.arange(w, dtype=float), np.arange(h, dtype=float))
    M = np.linalg.inv(H)
    d = M[2, 0] * xx + M[2, 1] * yy + M[2, 2]
    d = np.where(np.abs(d) < 1e-12, 1e-12, d)
    x = (M[0, 0] * xx + M[0, 1] * yy + M[0, 2]) / d
    y = (M[1, 0] * xx + M[1, 1] * yy + M[1, 2]) / d
    img = image.astype(float)
    if img.ndim == 2:
        img = img[:, :, None]
    # one extra pixel of border colour on each side, so that edges blend like in OpenCV
    img = np.pad(img, ((1, 1), (1, 1), (0, 0)), constant_values=border)
    H0, W0 = img.shape[:2]
    x, y = np.clip(x + 1, 0, W0 - 1.000001), np.clip(y + 1, 0, H0 - 1.000001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    a, b = (x - x0)[..., None], (y - y0)[..., None]
    out = (img[y0, x0] * (1 - a) * (1 - b) + img[y0, x0 + 1] * a * (1 - b)
           + img[y0 + 1, x0] * (1 - a) * b + img[y0 + 1, x0 + 1] * a * b)
    if image.ndim == 2:
        out = out[:, :, 0]
    return np.clip(np.rint(out), 0, 255).astype(np.uint8) if image.dtype == np.uint8 else out.astype(image.dtype)
