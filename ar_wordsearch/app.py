"""T5 - the application: window, keys, saving. One command for camera, video and image folder."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .engine import TRACK, WordSearchEngine
from .preprocess import sharpness, to_gray
from .search import WordListError, load_words, search_words
from .video import FrameSource, SourceError, VideoSaver, imwrite_any, limit_size

WINDOW = "AR Word Search"
KEYS = "keys: q quit | p/space pause | s snapshot | r reset | d debug | m mirror | n next path"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m ar_wordsearch", formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Finds words in a printed word-search sheet and draws them on the picture.",
        epilog="examples:\n"
               "  python -m ar_wordsearch --source 0 --words words.txt              live camera\n"
               "  python -m ar_wordsearch --source clip.mp4 --words words.txt       video file\n"
               "  python -m ar_wordsearch --source photos/ --words words.txt        folder of images\n\n" + KEYS)
    ap.add_argument("--source", default="0", help="camera number, stream address, video file, image, or folder of images")
    ap.add_argument("--words", help="text file, one word per line. For images it may be omitted when words.txt "
                                    "(or <image name>.txt) is next to them")
    ap.add_argument("--mirror", action="store_true", help="for webcams that deliver a mirrored picture")
    ap.add_argument("--lang", choices=["en", "ar"], default="en", help="letters on the sheet (ar = B1)")
    ap.add_argument("--free-path", action="store_true", help="words may bend (B2)")
    ap.add_argument("--debug", action="store_true", help="start in debug mode")
    ap.add_argument("--out", default="output", help="folder for solved images, solved video, snapshots and results")
    ap.add_argument("--no-save", action="store_true", help="show only, do not save the solved video/images")
    ap.add_argument("--record", action="store_true", help="camera: also record the solved video")
    ap.add_argument("--no-display", action="store_true", help="no window (process the file and save)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    return ap.parse_args(argv)


class Window:
    """cv2 window that is also closed by its X button. Falls back to no window on servers."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.sized = False
        if enabled:
            try:
                cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            except cv2.error:
                print("[info] this OpenCV has no window support: saving to files only")
                self.enabled = False

    def show(self, image, wait):
        """Returns the pressed key as a character, "" if none, "q" if the window was closed."""
        if not self.enabled:
            return ""
        if not self.sized or self.sized != image.shape[:2]:
            h, w = image.shape[:2]
            s = min(1.0, 1280 / w, 860 / h)
            cv2.resizeWindow(WINDOW, int(w * s), int(h * s))
            self.sized = image.shape[:2]
        cv2.imshow(WINDOW, image)
        t0 = time.perf_counter()
        while True:
            k = cv2.waitKey(max(1, wait) if wait else 50) & 0xFF
            if k != 255:
                return "q" if k == 27 else chr(k).lower()
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1 and time.perf_counter() - t0 > 0.04:
                    return "q"
            except cv2.error:
                return "q"
            if wait:
                return ""

    def close(self):
        if self.enabled:
            cv2.destroyAllWindows()


class App:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.debug = args.debug
        self.source = FrameSource(args.source, args.mirror, args.width, args.height,
                                  max_side=2600 if self._is_pictures(args.source) else 1920)
        self.engines = {}
        self.shots = 0

    @staticmethod
    def _is_pictures(src):
        p = Path(str(src))
        return p.is_dir()

    def engine(self, words_file):
        """One engine per word list (images in a folder may have their own lists)."""
        key = str(words_file)
        if key not in self.engines:
            words = load_words(words_file, self.args.lang)
            print(f"[words] {Path(words_file).name}: {', '.join(words)}")
            if self.args.lang == "ar":
                from .arabic import ArabicReader
                reader = ArabicReader()
            else:
                from .letters import LetterReader
                reader = LetterReader()
            if self.args.free_path:
                from .freepath import search_free_paths as search
            else:
                search = search_words
            self.engines[key] = WordSearchEngine(words, reader, search, fps=self.source.fps)
        return self.engines[key]

    def run(self):
        try:
            if self.source.kind == "images":
                return self.run_images()
            return self.run_video()
        finally:
            self.source.release()

    # ------------------------------------------------------------ folder of images
    def words_for(self, path: Path):
        """<name>.txt next to the image, then --words, then words.txt in the image's folder / the source folder."""
        own = path.with_suffix(".txt")
        if own.exists():
            return own
        if self.args.words:
            return self.args.words
        for p in (path.parent / "words.txt", Path(self.args.source) / "words.txt"):
            if p.exists():
                return p
        raise WordListError(f"no word list for {path.name}: use --words words.txt, or put words.txt in the folder")

    def run_images(self):
        a, src = self.args, self.source
        if a.words:
            load_words(a.words, a.lang)                    # a bad list is reported before any work
        for p in src.skipped:
            print(f"[skip] {p.name}: not an image OpenCV can read"
                  + (" (convert HEIC to JPG)" if p.suffix.lower() in (".heic", ".heif") else " (pass a video by itself)"))
        win = Window(not a.no_display)
        rows, used = {}, set()
        while True:
            f = src.read()
            if f is None:
                break
            note = f"image {src.index}/{src.count}: {f.name if f.name.isascii() else ''}"
            try:
                e = self.engine(self.words_for(f.path))
            except WordListError as err:
                print(f"[skip] {err}")
                rows[str(f.path)] = {"image": f.name, "grid": None, "error": str(err)}
                continue
            t0 = time.perf_counter()
            result = e.solve_image(f.image)
            ms = (time.perf_counter() - t0) * 1000
            shot = e.render(f.image, self.debug, bar_below=True, note=note if result else note + "   NO GRID FOUND", fps_text=f"{ms:.0f} ms")
            info = {"image": f.name, "grid": None if result is None else [e.grid.rows, e.grid.cols], "ms": round(ms, 1)}
            if result is None:
                print(f"[{src.index}/{src.count}] {f.name}: no grid found")
            else:
                print(f"[{src.index}/{src.count}] {f.name}: grid {e.grid.rows}x{e.grid.cols}, found "
                      f"{len(result.found)}/{len(result.words)}"
                      + (f", not found: {', '.join(result.missing)}" if result.missing else ""))
                info["letters"] = ["".join(r) for r in e.reading.matrix]
                info["words"] = result.to_dict()
            rows[str(f.path)] = info
            if not a.no_save:
                name = f.path.stem + "_solved"
                while name in used:                         # same file name in two sub-folders
                    name += "_"
                used.add(name)
                imwrite_any(self.out / f"{name}.jpg", shot)
            key = win.show(shot, 0) if win.enabled else ""
            while key in ("d", "s", "n"):
                if key == "d":
                    self.debug = not self.debug
                if key == "n":
                    e.next_variant()
                if key == "s":
                    self.snapshot(f.image, shot)
                shot = e.render(f.image, self.debug, bar_below=True, note=note, fps_text=f"{ms:.0f} ms")
                key = win.show(shot, 0)
            if key == "q":
                break
            if key == "b":
                src.step_back()
        win.close()
        if not a.no_save and rows:
            self.save_json("results.json", list(rows.values()))
            print(f"[saved] solved images and results.json in {self.out.resolve()}")
        return 0 if rows else 1

    # ------------------------------------------------------------ camera and video
    def run_video(self):
        a, src = self.args, self.source
        if not a.words:
            local = Path(a.source).with_name("words.txt") if src.kind == "video" else Path("words.txt")
            if not local.exists():
                raise WordListError("use --words words.txt (one word per line)")
            a.words = local
        e = self.engine(a.words)
        live = src.kind == "camera"
        win = Window(not a.no_display)
        if live and not win.enabled:
            raise SourceError("the live camera needs a window (remove --no-display)")
        stem = "camera" if live else Path(a.source).stem
        saver, target = None, self.out / f"{stem}_solved.mp4"
        saving = a.record if live else not a.no_save
        print("[run]", KEYS)
        paused, shot, f, last = False, None, None, time.perf_counter()
        sheets, keep = [], KeyFrames()
        budget = 1000 / src.fps
        try:
            while True:
                t0 = time.perf_counter()
                if not paused:
                    f = src.read()
                    if f is None:
                        break
                    before = e.result
                    state = e.process(f.image)
                    now = time.perf_counter()
                    e.timings.add("loop", (now - last) * 1000)
                    last = now
                    shot = e.render(f.image, self.debug, fps_text=self._fps(e, live))
                    if state == TRACK and e.result is not before and e.result is not None:
                        self._report(e, sheets, f.index, src.fps, live)
                    if not live and not sheets:
                        keep.offer(f)
                    if saving:
                        saver = saver or VideoSaver(target, src.fps, (shot.shape[1], shot.shape[0]))
                        saver.write(shot)
                spent = (time.perf_counter() - t0) * 1000
                key = win.show(shot, 1 if live and not paused else max(1, int(budget - spent)) if not paused else 30)
                if key == "q":
                    break
                if key in ("p", " "):
                    paused = not paused
                    last = time.perf_counter()
                elif key == "r":
                    e.reset()
                elif key == "d":
                    self.debug = not self.debug
                elif key == "m":
                    src.mirror = not src.mirror
                    e.reset()
                elif key == "n":
                    e.next_variant()
                elif key == "s":
                    self.snapshot(f.image, shot)
                if paused and key and key not in "p ":
                    shot = e.render(f.image, self.debug)
        finally:
            if saver is not None:
                saver.close()
                print(f"[saved] {target.resolve()}")
        if e.frames == 0:
            raise SourceError("no frames could be read from the source")
        if not live:
            if not sheets:
                self._rescue(e, keep, sheets, stem, win)
            self._summary(e, sheets, stem)
            if win.enabled and shot is not None and f is None:
                print("[end] video finished, press any key to close")
                win.show(shot, 0)
        win.close()
        return 0

    @staticmethod
    def _fps(e, live):
        ms = e.timings.median("total") + e.timings.median("draw")
        speed = 1000 / ms if ms else 0
        return f"FPS {1000 / max(e.timings.median('loop'), 1e-3):.0f}" if live else f"FPS {speed:.0f}"

    @staticmethod
    def _report(e, sheets, index, fps, live):
        letters = ["".join(r) for r in e.reading.matrix]
        info = {"frame": index, "second": round(index / fps, 2), "grid": [int(v) for v in e.reading.shape],
                "letters": letters, "words": e.result.to_dict()}
        same = sheets and sheets[-1]["grid"] == info["grid"] and \
            np.mean([x == y for p, q in zip(sheets[-1]["letters"], letters) for x, y in zip(p, q)]) > 0.7
        if same:
            sheets[-1].update(letters=letters, words=info["words"])     # better reading of the same sheet
        else:
            sheets.append(info)
        r = e.result
        print(f"[frame {index}] grid {info['grid'][0]}x{info['grid'][1]}, found {len(r.found)}/{len(r.words)}"
              + (f", not found: {', '.join(r.missing)}" if r.missing else ""))

    def _rescue(self, e, keep, sheets, stem, win):
        """The clip was too short or never still: solve its sharpest frames as photos."""
        print("[info] the sheet never held still long enough, trying the sharpest frames as photos")
        for f in keep.frames():
            if e.solve_image(f.image) is not None and e.result.found:
                shot = e.render(f.image, self.debug, fps_text="")
                self._report(e, sheets, f.index, self.source.fps, False)
                if not self.args.no_save:
                    imwrite_any(self.out / f"{stem}_solved.jpg", shot)
                    print(f"[saved] {(self.out / f'{stem}_solved.jpg').resolve()}")
                win.show(shot, 1500)
                return
        print("[info] no letter grid was found in this video")

    def _summary(self, e, sheets, stem):
        t = e.timings
        info = {"frames": e.frames, "median_fps": round(1000 / max(t.median("total") + t.median("draw"), 1e-3), 1),
                "full_detection_percent": round(100 * e.detections / max(1, e.frames), 1), "sheets": sheets,
                "states": [{"frame": f, "state": s} for f, s in e.log]}
        print(f"[done] {info['frames']} frames, {info['median_fps']} FPS (median), "
              f"full detection in {info['full_detection_percent']}% of frames")
        if not self.args.no_save:
            self.save_json(f"{stem}_results.json", info)

    # ------------------------------------------------------------ files
    def save_json(self, name, data):
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / name).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def snapshot(self, raw, shot):
        name = time.strftime("snap_%Y%m%d_%H%M%S") + f"_{self.shots:02d}"
        self.shots += 1
        imwrite_any(self.out / "snapshots" / f"{name}.png", raw)
        imwrite_any(self.out / "snapshots" / f"{name}_solved.jpg", shot)
        print(f"[snapshot] {name}.png")


class KeyFrames:
    """The sharpest frame of every half second (only used when a video never gets solved)."""

    def __init__(self, every=15, limit=60):
        self.every, self.limit, self.best = every, limit, []

    def offer(self, f):
        slot = f.index // self.every
        s = sharpness(to_gray(limit_size(f.image, 480)))
        if self.best and self.best[-1][0] == slot:
            if s > self.best[-1][1]:
                self.best[-1] = (slot, s, f)
        elif len(self.best) < self.limit:
            self.best.append((slot, s, f))

    def frames(self):
        return [f for _, _, f in sorted(self.best, key=lambda b: -b[1])]


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):       # Arabic names must not crash a non-UTF-8 Windows console
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = parse_args(argv)
    try:
        return App(args).run()
    except (SourceError, WordListError) as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
