"""Homography: normalised DLT and RANSAC."""
import numpy as np


def _normalize(p):
    """Move the centre to (0,0) and scale the mean distance to sqrt(2) (Hartley).

    Without it the DLT matrix mixes numbers like 1 and 1e6 (x*u) and the solution is inaccurate.
    """
    c = p.mean(0)
    d = np.sqrt(((p - c) ** 2).sum(1)).mean()
    s = np.sqrt(2) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (p - c) * s, T


def apply_homography(H, p):
    q = np.c_[p, np.ones(len(p))] @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def find_homography_dlt(src, dst):
    """H with dst ~ H src, from 4 or more pairs: smallest singular vector of A h = 0."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("at least 4 point pairs are needed")
    a, Ta = _normalize(src)
    b, Tb = _normalize(dst)
    x, y, u, v = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    o, z = np.ones_like(x), np.zeros_like(x)
    # u = (h1 x + h2 y + h3) / (h7 x + h8 y + h9): every pair gives two linear equations
    A = np.concatenate([np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], 1),
                        np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], 1)])
    h = np.linalg.svd(A)[2][-1].reshape(3, 3)
    H = np.linalg.inv(Tb) @ h @ Ta
    return H / H[2, 2]


def _degenerate(p):
    """Three of the four points on one line: no unique homography."""
    for i in range(4):
        a, b, c = np.delete(p, i, 0)
        if abs((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])) < 1e-6:
            return True
    return False


def find_homography_ransac(src, dst, threshold=3.0, confidence=0.995, max_iter=2000, seed=0):
    """Returns (H, inlier mask). Stops early when a better sample has become very unlikely."""
    src, dst = np.asarray(src, float).reshape(-1, 2), np.asarray(dst, float).reshape(-1, 2)
    n = len(src)
    rng = np.random.default_rng(seed)
    best = np.zeros(n, bool)
    need, i = max_iter, 0
    while i < need:
        i += 1
        k = rng.choice(n, 4, replace=False)
        if _degenerate(src[k]) or _degenerate(dst[k]):
            continue
        H = find_homography_dlt(src[k], dst[k])
        err = np.linalg.norm(apply_homography(H, src) - dst, axis=1)
        inl = np.nan_to_num(err, nan=np.inf) < threshold
        if inl.sum() > best.sum():
            best = inl
            w = inl.mean()                                     # chance that a sample is all inliers: w^4
            if w >= 1:
                break
            need = min(max_iter, int(np.ceil(np.log(1 - confidence) / np.log(1 - w ** 4 + 1e-12))))
    if best.sum() < 4:
        return None, best
    for _ in range(3):                                         # refit on all inliers
        H = find_homography_dlt(src[best], dst[best])
        new = np.linalg.norm(apply_homography(H, src) - dst, axis=1) < threshold
        if new.sum() < 4 or (new == best).all():
            break
        best = new
    return H, best
