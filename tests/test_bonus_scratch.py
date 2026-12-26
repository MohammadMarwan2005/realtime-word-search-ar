"""B1, B2 and T6."""
import cv2
import numpy as np
import pytest
import simulate as sim

from ar_wordsearch import scratch as S
from ar_wordsearch.freepath import find_paths, search_free_paths
from ar_wordsearch.letters import ALPHABET


def test_free_paths_match_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        g = rng.integers(0, 3, (4, 4))
        words = ["ABC", "AAB", "CABA", "ABBA"]
        got = find_paths(g, words, "ABC", max_paths=10 ** 6)
        for w in words:
            t = ["ABC".index(c) for c in w]
            paths = [[(r, c)] for r in range(4) for c in range(4) if g[r, c] == t[0]]
            for v in t[1:]:
                paths = [p + [q] for p in paths for q in np.ndindex(4, 4)
                         if g[q] == v and q not in p and max(abs(q[0] - p[-1][0]), abs(q[1] - p[-1][1])) == 1]
            want = {min(tuple(p), tuple(p[::-1])) if w == w[::-1] else tuple(p) for p in paths}
            assert {min(tuple(p), tuple(p[::-1])) if w == w[::-1] else tuple(p) for p in got[w]} == want


def test_free_path_on_sheet(reader):
    from ar_wordsearch.engine import WordSearchEngine
    L, placed = sim.make_puzzle(10, 10, sim.WORDS, 3, bent=True)
    sh = sim.render_sheet(L, sim.WORDS, placed=placed)
    e = WordSearchEngine(sim.WORDS + ["ROBOT"], reader, search_free_paths)
    f = sim.shoot(sh, sim.pose_fit(sh, rot=20, tilt=15))
    r = e.solve_image(f)
    assert set(sim.WORDS) <= set(r.found)
    e.next_variant()
    assert e.render(f).shape == f.shape


def test_arabic_sheet():
    from ar_wordsearch.arabic import ALPHABET_AR, ArabicReader
    from ar_wordsearch.engine import WordSearchEngine
    from pathlib import Path
    font = Path(__file__).parents[1] / "data/fonts_ar/amiri-arabic-700.ttf"
    words = ["كاميرا", "حاسوب", "مرشح", "تتبع", "صوره"]
    L, p = sim.make_puzzle(10, 10, words, 2, ALPHABET_AR)
    sh = sim.render_sheet(L, (), font, p)
    e = WordSearchEngine(words + ["ضفدع"], ArabicReader())
    f = sim.shoot(sh, sim.pose_fit(sh, rot=10, tilt=10))
    r = e.solve_image(f)
    assert (e.reading.matrix == L).mean() > 0.95 and len(r.found) >= 4 and "ضفدع" in r.missing
    assert e.render(f, bar_below=True).shape[1] == f.shape[1]


# ------------------------------------------------------------------ T6
def test_scratch_uses_no_opencv():
    from pathlib import Path
    for f in (Path(S.__file__).parent).glob("*.py"):
        assert "import cv2" not in f.read_text(encoding="utf-8")


def test_homography_dlt_and_ransac():
    rng = np.random.default_rng(1)
    H = np.array([[1.1, 0.2, 30], [-0.1, 0.9, 12], [4e-4, -2e-4, 1]])
    a = rng.uniform(0, 600, (60, 2))
    b = cv2.perspectiveTransform(a[None], H)[0]
    assert np.allclose(S.find_homography_dlt(a, b), H, atol=1e-6)
    b[:24] = rng.uniform(0, 600, (24, 2))
    R, inl = S.find_homography_ransac(a, b, 2.0)
    assert np.allclose(R, H, atol=1e-5) and not inl[:24].any() and inl[24:].all()


def test_warp_ncc_morphology_components(examples):
    from ar_wordsearch.video import imread_any
    g = cv2.cvtColor(imread_any(examples / "example_2.jpg"), cv2.COLOR_BGR2GRAY)[200:500, 400:800]
    H = np.array([[0.9, 0.1, 10], [-0.05, 1.1, 5], [2e-4, 1e-4, 1]])
    d = np.abs(S.warp_perspective(g, H, (300, 260)).astype(int) - cv2.warpPerspective(g, H, (300, 260)))
    assert d.max() <= 6 and d.mean() < 0.3                       # OpenCV may use fixed-point weights
    t = g[100:130, 150:185]
    assert np.abs(S.match_template_ncc(g, t) - cv2.matchTemplate(g, t, cv2.TM_CCOEFF_NORMED)).max() < 1e-2
    b = cv2.adaptiveThreshold(g, 255, 0, 1, 31, 8)
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (5, 3))
    assert (S.erode(b, k) == cv2.erode(b, k)).all() and (S.dilate(b, k) == cv2.dilate(b, k)).all()
    assert (S.opening(b, k) == cv2.morphologyEx(b, cv2.MORPH_OPEN, k)).all()
    assert (S.closing(b, k) == cv2.morphologyEx(b, cv2.MORPH_CLOSE, k)).all()
    for c in (4, 8):
        (n, a), (m, q) = S.connected_components(b, c), cv2.connectedComponents(b, connectivity=c)
        assert n == m == np.unique(np.stack([a.ravel(), q.ravel()]), axis=1).shape[1]


@pytest.mark.parametrize("word", ["AB"])
def test_unknown_letters_are_not_found(word):
    assert find_paths(np.zeros((3, 3), int), ["A?"], ALPHABET)["A?"] == []
