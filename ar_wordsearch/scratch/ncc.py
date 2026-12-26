"""Zero-mean normalised cross-correlation (cv2.TM_CCOEFF_NORMED)."""
import numpy as np


def _box_sum(a, h, w):
    """Sum of every h x w window, from an integral image."""
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1))
    s[1:, 1:] = a.cumsum(0).cumsum(1)
    return s[h:, w:] - s[:-h, w:] - s[h:, :-w] + s[:-h, :-w]


def match_template_ncc(image, template):
    """score = sum((I - mean I)(T - mean T)) / (|I - mean I| |T - mean T|), one value per position.

    Subtracting the mean cancels added light, dividing by the norms cancels multiplied light:
    that is why NCC survives lighting changes and SSD does not.
    """
    I, T = np.asarray(image, float), np.asarray(template, float)
    h, w = T.shape
    n = h * w
    T0 = T - T.mean()
    windows = np.lib.stride_tricks.sliding_window_view(I, (h, w))
    num = np.empty(windows.shape[:2])
    for r in range(len(num)):                       # one output row at a time keeps the memory small
        num[r] = np.tensordot(windows[r], T0, axes=([1, 2], [0, 1]))
    var = _box_sum(I * I, h, w) - _box_sum(I, h, w) ** 2 / n
    den = np.sqrt(np.maximum(var, 0) * (T0 ** 2).sum())
    return np.where(den > 1e-6, num / np.maximum(den, 1e-6), 0.0)
