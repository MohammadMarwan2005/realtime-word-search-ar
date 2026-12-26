"""T2: corners, counting, neighbours, rejection."""
import numpy as np
import pytest
import simulate as sim

from ar_wordsearch.grid import GridDetector, neighbor_map, order_corners, project
from ar_wordsearch.preprocess import to_gray
from ar_wordsearch.video import imread_any


def scene(rows, cols, seed=0, **pose):
    L, p = sim.make_puzzle(rows, cols, ["EDGE", "PIXEL"], seed)
    sh = sim.render_sheet(L, ["EDGE", "PIXEL"], placed=p)
    M = sim.pose_fit(sh, **pose)
    return sh, M, to_gray(sim.shoot(sh, M, seed=seed))


def test_order_corners_any_input_order():
    q = np.float32([[10, 10], [100, 20], [90, 120], [5, 100]])
    for perm in ([2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0]):
        assert np.allclose(order_corners(q[perm]), q)


@pytest.mark.parametrize("rows,cols", [(8, 8), (8, 16), (13, 10), (16, 16)])
@pytest.mark.parametrize("rot", [0, 37, 180])
def test_counts_rows_and_columns(rows, cols, rot):
    sh, M, g = scene(rows, cols, rot=rot, tilt=20)
    G = GridDetector().detect(g)
    assert G is not None and {G.rows, G.cols} == {rows, cols}
    # the four corners of the letter area are in the right place, in some rotation
    q = project(G.H_inv, [[0, 0], [G.cols, 0], [G.cols, G.rows], [0, G.rows]])
    t = sim.truth_corners(sh, M)
    assert min(np.abs(np.roll(q, k, 0) - t).max() for k in range(4)) < 4


def test_examples(examples):
    for name, n in (("example_1.png", 10), ("example_2.jpg", 12)):
        G = GridDetector().detect(to_gray(imread_any(examples / name)))
        assert (G.rows, G.cols) == (n, n)


def test_rotated_grid_is_consistent():
    _, _, g = scene(9, 12, rot=5)
    G = GridDetector().detect(g)
    c = G.cell_centers()
    for k in range(4):
        assert np.allclose(G.rotated(k).cell_centers(), np.rot90(c, k))


def test_neighbors():
    nb = neighbor_map(5, 6)
    assert len(nb[0, 0]) == 3 and len(nb[0, 3]) == 5 and len(nb[2, 2]) == 8
    assert nb[2, 2]["NE"] == (1, 3)


def test_no_grid():
    d = GridDetector()
    assert d.detect(np.full((720, 1280), 200, np.uint8)) is None
    assert d.detect(to_gray(sim.wood(1280, 720))) is None
    frame = np.full((720, 1280), 230, np.uint8)
    frame[100:600, 300:900] = 10
    frame[110:590, 310:890] = 230
    assert d.detect(frame) is None
