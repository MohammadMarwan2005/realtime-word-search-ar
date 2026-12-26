"""T1 - one class that reads a camera, a video file, a single image or a folder of images."""
from __future__ import annotations

import re
import shutil
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".jfif"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".wmv", ".3gp", ".mpg", ".mpeg", ".mts"}


class SourceError(RuntimeError):
    """The source is missing or cannot be opened (message is shown to the user as is)."""


def imread_any(path) -> np.ndarray | None:
    """cv2.imread that also works with Arabic / non-ASCII paths on Windows. Applies EXIF rotation."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def imwrite_any(path, image) -> None:
    path = Path(path)
    ok, buf = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise SourceError(f"cannot encode {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(path))


def limit_size(image, max_side: int):
    """Shrink very large photos / 4K videos. Never enlarges."""
    h, w = image.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return image
    return cv2.resize(image, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def natural_key(p: Path):
    """img2 before img10."""
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(p))]


@dataclass
class Frame:
    image: np.ndarray
    index: int
    name: str
    path: Path | None = None


class FrameSource:
    """FrameSource("0") | FrameSource("clip.mp4") | FrameSource("photos/") | FrameSource("a.jpg").

    `kind` is "camera", "video" or "images". read() returns a Frame, or None at the end.
    """

    def __init__(self, source, mirror=False, width=1280, height=720, max_side=1920):
        self.mirror, self.max_side = mirror, max_side
        self.index, self.fps, self.count = 0, 30.0, 0
        self.cap, self.files, self.skipped = None, [], []
        self._tmp = None
        src = str(source).strip().strip('"')
        if src.isdigit():
            self.kind = "camera"
            backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            self.cap = cv2.VideoCapture(int(src), backend)
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(int(src))
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                raise SourceError(f"cannot open camera {src}. Try --source 1, or close other camera apps.")
        elif "://" in src:                                   # phone used as an IP camera
            self.kind = "camera"
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                raise SourceError(f"cannot open stream {src}")
        else:
            path = Path(src).expanduser()
            if not path.exists():
                raise SourceError(f"source not found: {path}")
            if path.is_dir():
                self._open_folder(path)
            elif path.suffix.lower() in IMAGE_EXT:
                self.kind, self.files = "images", [path]
            else:
                self._open_video(path)
        if self.kind == "images":
            self.count = len(self.files)

    def _open_folder(self, folder: Path):
        self.kind = "images"
        everything = sorted((p for p in folder.rglob("*") if p.is_file()), key=natural_key)
        self.files = [p for p in everything if p.suffix.lower() in IMAGE_EXT]
        self.skipped = [p for p in everything if p.suffix.lower() in VIDEO_EXT | {".heic", ".heif"}]
        if not self.files:
            extra = "".join(f"\n  not an image I can read: {p.name}" for p in self.skipped)
            raise SourceError(f"no images in folder {folder} (looked for {', '.join(sorted(IMAGE_EXT))}){extra}")

    def _open_video(self, path: Path):
        self.kind = "video"
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():                          # non-ASCII path on some Windows builds
            self._tmp = tempfile.TemporaryDirectory()
            copy = Path(self._tmp.name) / ("video" + path.suffix)
            shutil.copy(path, copy)
            self.cap = cv2.VideoCapture(str(copy))
        if not self.cap.isOpened():
            raise SourceError(f"cannot open {path.name} as a video or an image")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0
        self.count = max(0, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    def read(self) -> Frame | None:
        if self.kind == "images":
            while self.index < len(self.files):
                path = self.files[self.index]
                self.index += 1
                image = imread_any(path)
                if image is None:
                    print(f"[skip] cannot read image: {path.name}")
                    self.skipped.append(path)
                    continue
                return self._frame(image, path.name, path)
            return None
        ok, image = self.cap.read()
        if not ok or image is None:
            return None
        self.index += 1
        return self._frame(image, f"frame {self.index}", None)

    def _frame(self, image, name, path):
        image = limit_size(image, self.max_side)
        if self.mirror:
            image = cv2.flip(image, 1)
        return Frame(image, self.index - 1, name, path)

    def step_back(self):
        """Images only: make the next read() return the previous image."""
        self.index = max(0, self.index - 2)

    def release(self):
        if self.cap is not None:
            self.cap.release()
        if self._tmp is not None:
            self._tmp.cleanup()
            self._tmp = None


class VideoSaver:
    """mp4 writer. Writes to a plain temporary name, then moves to the final (maybe Arabic) path."""

    def __init__(self, path, fps, size):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._dir = tempfile.TemporaryDirectory()
        self._tmp = Path(self._dir.name) / "out.mp4"
        self.size = (size[0] // 2 * 2, size[1] // 2 * 2)
        self.writer = cv2.VideoWriter(str(self._tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, self.size)
        if not self.writer.isOpened():
            raise SourceError("cannot create the output video (mp4v codec missing)")

    def write(self, image):
        self.writer.write(image[:self.size[1], :self.size[0]])

    def close(self):
        self.writer.release()
        shutil.move(str(self._tmp), str(self.path))
        self._dir.cleanup()


class Timings:
    """Moving median of the time (ms) of every stage, and of the whole frame."""

    def __init__(self, window=60):
        self.window, self.data = window, {}
        self.current: dict[str, float] = {}

    def begin(self):
        self.current = {}

    class _Stage:
        def __init__(self, owner, name):
            self.owner, self.name = owner, name

        def __enter__(self):
            self.t = time.perf_counter()

        def __exit__(self, *_):
            dt = (time.perf_counter() - self.t) * 1000
            self.owner.current[self.name] = self.owner.current.get(self.name, 0) + dt

    def stage(self, name):
        return self._Stage(self, name)

    def add(self, name, ms):
        self.data.setdefault(name, deque(maxlen=self.window)).append(ms)

    def end(self):
        for k, v in self.current.items():
            self.add(k, v)

    def median(self, name) -> float:
        d = self.data.get(name)
        return float(np.median(d)) if d else 0.0

    def fps(self) -> float:
        m = self.median("total")
        return 1000 / m if m > 0 else 0.0
