"""T4 and T5: state machine on simulated video."""
import cv2
import numpy as np
import pytest
import simulate as sim

from ar_wordsearch.engine import LOCK, LOST, READ, SEARCH, TRACK, WordSearchEngine
from ar_wordsearch.tracking import Voter

W = sim.WORDS + ["ROBOT"]
BG = sim.wood(1280, 720)


def sheet(seed=0, n=12):
    L, p = sim.make_puzzle(n, n, sim.WORDS, seed)
    return sim.render_sheet(L, W, placed=p)


def feed(e, sh, poses, occ=None, start=0):
    for i, p in enumerate(poses):
        M = sim.pose_matrix(sh, cell_px=42, **p)
        e.process(sim.shoot(sh, M, bg=BG, occluder=occ, seed=start + i))
    return M


def test_states_and_few_detections():
    e, sh = WordSearchEngine(W), sheet()
    feed(e, sh, [dict(rot=100, tilt=20)] * 60)
    assert [s for _, s in e.log] == [LOCK, READ, TRACK]
    assert e.detections / e.frames <= 0.20
    assert (e.reading.matrix == sh.letters).all() and e.result.missing == ["ROBOT"]
    assert e.searches <= 6


def test_projection_follows_motion():
    e, sh = WordSearchEngine(W), sheet(1)
    M = feed(e, sh, sim.video_poses(110))
    assert e.state == TRACK and e.corner_error(sim.truth_corners(sh, M)).max() < 3
    f = sim.shoot(sh, M, bg=BG)
    r, c = sh.placed["CAMERA"][0]
    x, y = e.grid.cell_center(r, c).astype(int)
    d = np.abs(e.render(f).astype(int) - f.astype(int)).sum(2)
    assert d[y - 3:y + 4, x - 3:x + 4].mean() > 25               # painted over the first letter


def test_hand_is_not_painted():
    e, sh = WordSearchEngine(W), sheet(2)
    pose = dict(rot=4, tilt=10)
    feed(e, sh, [pose] * 15)
    occ = sim.hand(1280, 720, (700, 330), 1.0)
    M = feed(e, sh, [pose] * 15, occ, 15)
    assert e.state == TRACK and e.corner_error(sim.truth_corners(sh, M)).max() < 3
    f = sim.shoot(sh, M, bg=BG, occluder=occ)
    d = np.abs(e.render(f).astype(int) - f.astype(int)).sum(2)
    inside = cv2.erode(occ[1], np.ones((15, 15))) > 0
    inside[560:] = False                                        # status bar
    assert 0.03 < (~e.tracker.visible).mean() < 0.5 and (d[inside] > 30).mean() < 0.03


def test_lost_and_same_sheet_again():
    e, sh = WordSearchEngine(W), sheet(3)
    feed(e, sh, [dict(rot=5)] * 15)
    result = e.result
    for i in range(5):
        e.process(BG.copy())
    assert e.state == LOST
    feed(e, sh, [dict(rot=60, shift=(80, 0))] * 3)
    assert e.state == TRACK and e.result is result              # no new reading was needed


def test_other_sheet_is_noticed():
    e, a, b = WordSearchEngine(W), sheet(4), sheet(5)
    feed(e, a, [dict(rot=5)] * 20)
    feed(e, b, [dict(rot=5)] * 40)
    assert e.state == TRACK and (e.reading.matrix == b.letters).mean() > 0.97


def test_no_sheet_and_reset():
    e = WordSearchEngine(W)
    for _ in range(3):
        e.process(BG.copy())
        assert e.render(BG).shape == BG.shape
    assert e.state == SEARCH and e.result is None
    e.reset()


def test_voter_ignores_covered_cells(reader):
    from ar_wordsearch.letters import Reading
    good, bad = np.zeros((1, 1, 26), np.float32), np.zeros((1, 1, 26), np.float32)
    good[..., 0], bad[..., 1] = 0.7, 0.9
    v = Voter()
    v.add(Reading(good, np.ones((1, 1), bool)))
    v.add(Reading(bad, np.ones((1, 1), bool)), np.zeros((1, 1), bool))
    assert v.reading(reader.alphabet).matrix[0, 0] == "A"


@pytest.mark.parametrize("debug,below", [(True, False), (False, True)])
def test_render_modes(debug, below, examples):
    from ar_wordsearch.search import load_words
    from ar_wordsearch.video import imread_any
    im = imread_any(examples / "example_2.jpg")
    e = WordSearchEngine(load_words(examples / "words.txt"))
    e.solve_image(im)
    out = e.render(im, debug=debug, bar_below=below)
    assert out.shape[1] == im.shape[1] and (out.shape[0] > im.shape[0]) == below


def test_mirrored_camera_gives_a_hint():
    e, sh = WordSearchEngine(W), sheet(6)
    f = cv2.flip(sim.shoot(sh, sim.pose_matrix(sh, cell_px=42), bg=BG), 1)
    for _ in range(12):
        e.process(f)
    assert "MIRRORED" in e.hint
