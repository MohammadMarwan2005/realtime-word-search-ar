"""T1 and T5: every kind of source, and the application from the command line."""
import json

import cv2
import numpy as np
import pytest

from ar_wordsearch.app import main
from ar_wordsearch.preprocess import motion_blur, normalize_background, psnr, sharpness
from ar_wordsearch.video import FrameSource, SourceError, VideoSaver, imread_any, imwrite_any


def make_video(path, images, size=(320, 240)):
    v = VideoSaver(path, 30, size)
    for im in images:
        v.write(im)
    v.close()


def test_folder_order_unicode_and_broken_files(tmp_path):
    folder = tmp_path / "صور"
    for i in (1, 2, 10):
        imwrite_any(folder / f"صورة{i}.png", np.full((20, 30, 3), i, np.uint8))
    (folder / "صورة3.jpg").write_text("not an image")
    (folder / "notes.txt").write_text("x")
    s = FrameSource(folder)
    assert s.kind == "images"
    values = []
    while (f := s.read()) is not None:
        values.append(int(f.image[0, 0, 0]))
    assert values == [1, 2, 10]


def test_video_file_unicode_name(tmp_path):
    p = tmp_path / "فيديو.mp4"
    make_video(p, [np.full((240, 320, 3), 40 * i, np.uint8) for i in range(5)])
    s = FrameSource(p)
    assert s.kind == "video"
    n = 0
    while s.read() is not None:
        n += 1
    assert n == 5
    s.release()


def test_mirror_and_large_image(tmp_path):
    im = np.zeros((100, 4000, 3), np.uint8)
    im[:, :100] = 255
    imwrite_any(tmp_path / "a.png", im)
    f = FrameSource(tmp_path / "a.png", mirror=True, max_side=1000).read()
    assert f.image.shape[1] == 1000 and f.image[5, -3, 0] > 200 and f.image[5, 3, 0] < 50


def test_missing_and_empty_sources(tmp_path):
    with pytest.raises(SourceError):
        FrameSource(tmp_path / "none.mp4")
    with pytest.raises(SourceError):
        FrameSource(tmp_path)


def test_app_on_image_folder(tmp_path, examples):
    out = tmp_path / "out"
    assert main(["--source", str(examples), "--no-display", "--out", str(out)]) == 0
    rows = {r["image"]: r for r in json.loads((out / "results.json").read_text(encoding="utf-8"))}
    assert rows["example_1.png"]["grid"] == [10, 10] and rows["example_2.jpg"]["grid"] == [12, 12]
    for name in ("example_1.png", "example_2.jpg"):
        found = {w["word"]: w["found"] for w in rows[name]["words"]}
        assert found.pop("ROBOT") is False and all(found.values())
    assert (out / "example_1_solved.jpg").exists()


def test_app_on_video_file(tmp_path, examples):
    im = cv2.resize(imread_any(examples / "example_2.jpg"), (960, 720))
    make_video(tmp_path / "clip.mp4", [im] * 20, (960, 720))
    out = tmp_path / "out"
    code = main(["--source", str(tmp_path / "clip.mp4"), "--words", str(examples / "words.txt"), "--no-display", "--out", str(out)])
    assert code == 0 and (out / "clip_solved.mp4").exists()
    info = json.loads((out / "clip_results.json").read_text(encoding="utf-8"))
    assert info["frames"] == 20 and sum(w["found"] for w in info["sheets"][0]["words"]) == 8


def test_app_very_short_video(tmp_path, examples):
    im = cv2.resize(imread_any(examples / "example_2.jpg"), (960, 720))
    make_video(tmp_path / "s.mp4", [im] * 2, (960, 720))
    main(["--source", str(tmp_path / "s.mp4"), "--words", str(examples / "words.txt"), "--no-display", "--out", str(tmp_path)])
    assert sum(w["found"] for w in json.loads((tmp_path / "s_results.json").read_text(encoding="utf-8"))["sheets"][0]["words"]) == 8


def test_app_reports_errors(tmp_path):
    assert main(["--source", str(tmp_path / "x.mp4"), "--words", "nothing.txt", "--no-display"]) == 2


def test_preprocess_helpers():
    rng = np.random.default_rng(0)
    a = cv2.GaussianBlur(rng.integers(0, 255, (120, 160), np.uint8), (5, 5), 0)
    assert psnr(a, a) == float("inf") and psnr(a, 255 - a) < 30
    assert sharpness(motion_blur(a, 9)) < sharpness(a)
    ramp = np.tile(np.linspace(80, 250, 200), (200, 1)).astype(np.uint8)
    assert np.ptp(normalize_background(ramp, 20)[20:-20, 20:-20]) < 25
