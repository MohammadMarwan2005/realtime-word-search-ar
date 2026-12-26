"""T3: reader, exact and tolerant search, orientation, word file."""
import numpy as np
import pytest
import simulate as sim

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.letters import ALPHABET, Reading, corner_asymmetry, count_holes
from ar_wordsearch.preprocess import to_gray
from ar_wordsearch.search import WordListError, choose_orientation, load_words, search_exact, search_words


def index_of(rows):
    return np.array([[ALPHABET.index(c) for c in r] for r in rows])


def reading_of(rows, best=0.95, other=0.4):
    idx = index_of(rows)
    s = np.full((*idx.shape, 26), other, np.float32)
    np.put_along_axis(s, idx[:, :, None], best, 2)
    return Reading(s, np.ones(idx.shape, bool))


def test_reads_alphabet(reader):
    L = np.array(list(ALPHABET + ALPHABET + ALPHABET[:12])).reshape(8, 8)
    sh = sim.render_sheet(L, [])
    g = to_gray(sim.shoot(sh, sim.pose_fit(sh, rot=5, tilt=15)))
    G = GridDetector().detect(g)
    rd = reader.read(G.warp(g, 48), 8, 8)
    assert (rd.matrix == L).mean() > 0.98
    c = rd.candidates(0, 0)
    assert len(c) == 3 and c[0][0] == "A" and c[0][1] >= c[1][1] >= c[2][1]


def test_second_features(reader):
    t = lambda ch: reader.T[ALPHABET.index(ch), 0]
    assert [count_holes(t(c)) for c in "CODB"] == [0, 1, 1, 2]
    assert corner_asymmetry(t("Q")) > corner_asymmetry(t("O")) + 0.02


@pytest.mark.parametrize("name,dr,dc", [("E", 0, 1), ("SE", 1, 1), ("S", 1, 0), ("SW", 1, -1), ("W", 0, -1), ("NW", -1, -1), ("N", -1, 0), ("NE", -1, 1)])
def test_all_directions(name, dr, dc):
    g = np.full((9, 9), "Z")
    for i, ch in enumerate("EDGE"[:3] + "K"):
        g[4 + dr * i, 4 + dc * i] = ch
    m = search_exact(index_of(g), ["EDGK"], ALPHABET)["EDGK"]
    assert len(m) == 1 and m[0].direction == name and m[0].start == (4, 4) and m[0].cells[-1] == (4 + 3 * dr, 4 + 3 * dc)


def test_repeated_crossing_palindrome_missing():
    g = ["LEVELZZZ",
         "ZZIZZZZZ",
         "ZZSZZZZZ",
         "ZZIZZZZZ",
         "ZZOZZZZZ",
         "ZZNZZZZZ",
         "ZZZLEVEL",
         "ZZZZZZZZ"]
    r = search_exact(index_of(g), ["LEVEL", "VISION", "ROBOT", "TOOLONGFORTHEGRID"], ALPHABET)
    assert len(r["LEVEL"]) == 2                    # two places, each once although it is a palindrome
    assert r["VISION"][0].cells[0] == (0, 2)       # crosses LEVEL at V
    assert r["ROBOT"] == [] and r["TOOLONGFORTHEGRID"] == []


def test_tolerant_uses_only_doubtful_cells():
    rows = ["CAMEOAZZ"] + ["ZZZZZZZZ"] * 7                 # the R of CAMERA was read as O
    sure = reading_of(rows)
    assert search_words(sure, ["CAMERA"]).missing == ["CAMERA"]
    doubt = reading_of(rows)
    doubt.scores[0, 4, ALPHABET.index("O")] = 0.80
    doubt.scores[0, 4, ALPHABET.index("R")] = 0.78
    doubt = Reading(doubt.scores, doubt.present)
    m = search_words(doubt, ["CAMERA"]).matches["CAMERA"][0]
    assert m.uncertain and m.changed == [(0, 4)]
    assert search_words(doubt, ["ROBOT"]).missing == ["ROBOT"]


def test_orientation_by_words_not_confidence():
    right = reading_of(["NOISIVZZ"] + ["HNSZXOHN"] * 7, best=0.90)
    wrong = reading_of(["HNSZXOHN"] * 8, best=0.99)              # surer of itself, but no words
    k, _, res = choose_orientation([wrong, wrong, right, wrong], ["VISION"])
    assert k == 2 and res.found == ["VISION"]


def test_word_file(tmp_path):
    p = tmp_path / "w.txt"
    p.write_bytes("\ufeffcamera\r\n\r\n  Pixel \r\ncamera\r\n".encode("utf-8"))
    assert load_words(p) == ["CAMERA", "PIXEL"]
    p.write_bytes("edge\n".encode("utf-16"))
    assert load_words(p) == ["EDGE"]
    p.write_text("كَاميرا\nرؤية\n", encoding="utf-8")
    assert load_words(p, "ar") == ["كاميرا", "رويه"]
    p.write_text("\n\n")
    with pytest.raises(WordListError):
        load_words(p)
