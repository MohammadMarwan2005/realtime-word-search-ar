"""Erosion, dilation, opening, closing and connected components labelling."""
import numpy as np


def _extreme(image, kernel, func, fill):
    kernel = np.asarray(kernel) > 0
    kh, kw = kernel.shape
    ay, ax = kh // 2, kw // 2
    p = np.pad(image, ((ay, kh - 1 - ay), (ax, kw - 1 - ax)), constant_values=fill)
    H, W = image.shape
    out = None
    for dy, dx in zip(*np.nonzero(kernel)):         # a loop over the kernel, not over the pixels
        shifted = p[dy:dy + H, dx:dx + W]
        out = shifted.copy() if out is None else func(out, shifted)
    return out


def dilate(image, kernel):
    """Maximum under the kernel: white grows."""
    return _extreme(image, kernel, np.maximum, 0)


def erode(image, kernel):
    """Minimum under the kernel: white shrinks. Outside the picture counts as white, as in OpenCV."""
    return _extreme(image, kernel, np.minimum, 255)


def opening(image, kernel):
    """Erode then dilate: removes white specks."""
    return dilate(erode(image, kernel), kernel)


def closing(image, kernel):
    """Dilate then erode: fills black specks."""
    return erode(dilate(image, kernel), kernel)


def connected_components(binary, connectivity=8):
    """Two-pass labelling on runs with union-find. Returns (count with background, labels).

    Pass 1: every horizontal run of white pixels gets a label; touching runs of the previous row
    are joined in the union-find. Pass 2: labels are replaced by consecutive numbers.
    """
    b = np.asarray(binary) > 0
    H, W = b.shape
    d = np.diff(np.pad(b, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    ry, rs = np.nonzero(d == 1)                      # row and start of every run
    re = np.nonzero(d == -1)[1]                      # end (exclusive)
    parent = np.arange(len(ry))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    reach = 1 if connectivity == 8 else 0
    first = np.searchsorted(ry, np.arange(H + 1))
    for y in range(1, H):
        i, i_end, j, j_end = first[y - 1], first[y], first[y], first[y + 1]
        while i < i_end and j < j_end:
            if rs[i] < re[j] + reach and rs[j] < re[i] + reach:
                a, c = find(i), find(j)
                if a != c:
                    parent[max(a, c)] = min(a, c)
            if re[i] < re[j]:
                i += 1
            else:
                j += 1
    roots = np.array([find(i) for i in range(len(ry))], int)
    _, number = np.unique(roots, return_inverse=True)
    labels = np.zeros(H * W, np.int32)
    lengths = re - rs
    if len(ry):
        idx = np.repeat(ry * W + rs - np.r_[0, np.cumsum(lengths)[:-1]], lengths) + np.arange(lengths.sum())
        labels[idx] = np.repeat(number + 1, lengths)
    return int(number.max() + 1 if len(ry) else 0) + 1, labels.reshape(H, W)
