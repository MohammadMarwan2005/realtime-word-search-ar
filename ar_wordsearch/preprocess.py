"""T1 - filters, thresholds, background normalisation, blur measure, PSNR."""
from __future__ import annotations

import cv2
import numpy as np


def to_gray(image):
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(gray, method="gaussian"):
    """The three filters compared in experiments/exp_filters.py."""
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (3, 3), 0)
    if method == "median":
        return cv2.medianBlur(gray, 3)
    if method == "bilateral":
        return cv2.bilateralFilter(gray, 5, 45, 5)
    if method == "none":
        return gray
    raise ValueError(method)


def threshold_otsu(gray):
    """Ink = 255. One threshold for the whole image."""
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]


def threshold_adaptive(gray, block=31, c=10):
    """Ink = 255. A different threshold around every pixel, so shadows do not matter."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, block | 1, c)


def normalize_background(gray, letter_px):
    """Divide by the estimated paper brightness: removes shadows and uneven light.

    The paper is estimated by a morphological closing (dark letters disappear) whose kernel is
    larger than a stroke, computed on a small copy because the background is smooth.
    """
    f = max(1, int(letter_px // 8))
    small = cv2.resize(gray, None, fx=1 / f, fy=1 / f, interpolation=cv2.INTER_AREA) if f > 1 else gray
    k = max(3, int(round(letter_px / f * 0.8))) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg = cv2.GaussianBlur(bg, (k, k), 0)
    if f > 1:
        bg = cv2.resize(bg, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, bg, scale=255)


def hysteresis(norm):
    """Otsu finds the sure ink; paler pixels are accepted when they touch it. Keeps the hairlines
    of serif fonts (E, U, N ...) without accepting noise or pale printed grid lines."""
    t, strong = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    weak = cv2.threshold(norm, t + 0.4 * (255 - t), 255, cv2.THRESH_BINARY_INV)[1]
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(n, np.uint8)
    keep[np.unique(lab[strong > 0])] = 255
    keep[0] = 0
    return keep[lab]


def sharpness(gray) -> float:
    """Variance of the Laplacian, divided by contrast so that light level matters less."""
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    return float(lap.var() / (float(gray.std()) ** 2 + 1e-3))


def motion_blur(image, length, angle_deg=0.0):
    """Artificial motion blur: average along a line."""
    length = max(1, int(length))
    if length == 1:
        return image.copy()
    n = length | 1
    k = np.zeros((n, n), np.float32)
    k[n // 2] = 1
    m = cv2.getRotationMatrix2D((n // 2, n // 2), angle_deg, 1)
    k = cv2.warpAffine(k, m, (n, n))
    return cv2.filter2D(image, -1, k / k.sum())


def psnr(a, b) -> float:
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return float("inf") if mse == 0 else 10 * np.log10(255 ** 2 / mse)
