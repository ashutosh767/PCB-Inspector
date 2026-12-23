#!/usr/bin/env python3
"""
server.py - the PCB Inspector website with the live Inspect and Datasets pages.

    python showcase/server.py            # then use the page that opens (http://127.0.0.1:8765)

It runs the same code as aoi_app.py, so it checks photos the same way and works on the same
datasets/, deleted_data/ and history/ folders. The previous screen is still at /old.

Extra care for your data, on top of what aoi_app.py does:
  - before boxes are overwritten, the old label file is kept in history/label_versions/
  - removing an inspection photo moves it to deleted_data/ (aoi_app.py erases it)
  - once a day, at the first start, all labels and logs are zipped into backups/daily/
"""
from __future__ import annotations

import argparse
import datetime as dt
import errno
import json
import re
import subprocess
import sys
import threading
import urllib.request
import webbrowser
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import aoi_app as core  # noqa: E402
import build_data  # noqa: E402

VERSIONS = core.HISTORY / "label_versions"
WRITE = threading.RLock()               # one change to the datasets at a time
PAGES = {"/": "index.html", "/index.html": "index.html", "/inspect": "inspect.html", "/inspect.html": "inspect.html",
         "/datasets": "datasets.html", "/datasets.html": "datasets.html"}
TYPES = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8"}


# --------------------------------------------------------------------------
# Safeguards, wrapped round the functions in aoi_app.py
# --------------------------------------------------------------------------
def keep_version(label: Path, batch: str, write):
    """Run write(); if it changed the label file, keep the previous contents in history/label_versions/."""
    before = label.read_bytes() if label.exists() else None
    kept = None
    if before is not None:
        folder = VERSIONS / batch
        folder.mkdir(parents=True, exist_ok=True)
        kept = folder / f"{label.stem}__{dt.datetime.now():%Y%m%d_%H%M%S_%f}.txt"
        kept.write_bytes(before)                      # first the copy, then the change
    result = write()
    if kept and label.exists() and label.read_bytes() == before:
        kept.unlink()                                 # nothing changed: no version needed
    return result


_write_labels, _update_checked, _save_labels = core._write_labels, core.update_checked, core.save_labels


def write_labels(d: Path, f: Path, boxes, size):
    return keep_version(d / "labels" / f"{f.stem}.txt", d.name, lambda: _write_labels(d, f, boxes, size))


def update_checked(file, boxes, size):
    label = core.LABELLED / "labels" / f"{Path(file).stem}.txt"
    return keep_version(label, "CHECKED", lambda: _update_checked(file, boxes, size))


def save_labels(sess, boxes, board, changes=None):
    stem = sess.get("saved_stem")
    if not stem:
        return _save_labels(sess, boxes, board, changes)
    if not (core.LABELLED / "images" / f"{stem}.jpg").exists():
        sess.pop("saved_stem")                        # it was removed meanwhile: save it as a new photo
        return _save_labels(sess, boxes, board, changes)
    return keep_version(core.LABELLED / "labels" / f"{stem}.txt", "CHECKED", lambda: _save_labels(sess, boxes, board, changes))


def remove_labels(file):
    """Like aoi_app.remove_labels, but the photo goes to deleted_data/CHECKED and can be restored."""
    if not re.fullmatch(r"CHECKED_[A-Za-z0-9_-]+", Path(file).stem):
        raise ValueError("Only photos saved from this app can be removed.")
    core.delete_batch_photo("CHECKED", f"{Path(file).stem}.jpg")
    with (core.LABELLED / "log.csv").open("a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},{Path(file).stem}.jpg,,0,,,\"removed\"\n")
    return {"removed": 1, "since_training": core.checked_since_training()}


core._write_labels, core.update_checked, core.save_labels, core.remove_labels = write_labels, update_checked, save_labels, remove_labels


def daily_backup() -> Path | None:
    out = ROOT / "backups" / "daily" / f"labels_{dt.date.today()}.zip"
    if out.exists():
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for top in ("datasets", "deleted_data", "history"):
            for f in sorted((ROOT / top).rglob("*")):
                if f.is_file() and f.suffix in (".txt", ".csv"):
                    z.write(f, f.relative_to(ROOT))
    tmp.rename(out)
    return out


# --------------------------------------------------------------------------
# Extra data for the new pages
# --------------------------------------------------------------------------
def batches() -> dict:
    out = []
    for d in sorted((p for p in (ROOT / "datasets").iterdir() if (p / "images").is_dir()), key=lambda p: p.name):
        photos = core._list_photos(d)
        kinds: dict[str, int] = {}
        for p in photos:
            for b in p["boxes"]:
                kinds[b["label"]] = kinds.get(b["label"], 0) + 1
        out.append({"name": d.name, "photos": len(photos), "boxes": sum(kinds.values()), "kinds": kinds,
                    "good": sum(p["reviewed"] and not p["boxes"] for p in photos),
                    "unreviewed": sum(not p["reviewed"] for p in photos)})
    waiting = core.pending_changes()
    waiting.pop("recent", None)
    return {"batches": out, "classes": core.aoi.DEFECT_CLASSES, "pending": waiting,
            "since_training": core.checked_since_training()}


def live_data_js() -> bytes:
    """data.js with today's dataset numbers in place of the ones from the last build."""
    text = (HERE / "data.js").read_text()
    head, body = text.split("window.PROJECT = ", 1)
    data = json.loads(body.rstrip().rstrip(";"))
    data["data"] = build_data.datasets()
    return f"{head}window.PROJECT = {json.dumps(data)};\n".encode()


class Handler(core.Handler):
    def _local(self) -> bool:
        """Only pages from this server may use it, never another website open in the same browser."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (origin is None or origin.removeprefix("http://") in hosts)

    def _get(self):
        if not self._local():
            return self._send(403, b"not allowed", "text/plain")
        path = self.path.split("?")[0]
        if path in PAGES:
            return self._send(200, (HERE / PAGES[path]).read_bytes(), TYPES[".html"])
        if path == "/data.js":
            return self._send(200, live_data_js(), TYPES[".js"])
        if re.fullmatch(r"/[a-z_]+\.(js|css)", path) and (HERE / path[1:]).is_file():
            return self._send(200, (HERE / path[1:]).read_bytes(), TYPES[Path(path).suffix])
        if path == "/old":
            return self._send(200, (ROOT / "aoi_ui.html").read_bytes(), TYPES[".html"])
        if path == "/api/showcase":
            return self._json({"showcase": True, "model": core.APP.lib.models()})
        if path == "/api/batches":
            return self._json(batches())
        super()._get()

    def do_POST(self):
        if not self._local():
            return self._json({"error": "not allowed"}, 403)
        if self.path in ("/api/analyze", "/api/ai", "/api/warmup", "/api/unload"):
            return super().do_POST()
        with WRITE:
            super().do_POST()


def warm_up():
    """Load the model now, so the first photo is checked as fast as the rest."""
    try:
        model, _ = core.APP.lib.model_for(None)
        if model:
            with core.APP.busy:
                model.detect(np.full((960, 1280, 3), 60, np.uint8), core.aoi.ViewResult(index=1, image_path=""))
            print("  model ready")
    except Exception as e:
        print(f"  the model did not load: {e}")


def refresh_scores():
    """After a new training, rebuild data.js so the home page shows the new model's results."""
    try:
        new = json.loads((ROOT / "models" / "model_scores.json").read_text())
        old = json.loads((HERE / "data.js").read_text().split("window.PROJECT = ", 1)[1].rstrip().rstrip(";"))["scores"]
        if new != old:
            print("  new training found: updating the results on the home page...")
            ok = subprocess.run([sys.executable, str(HERE / "build_data.py")], stdout=subprocess.DEVNULL).returncode == 0
            print("  results updated, reload the page" if ok else "  the results could not be updated")
    except (OSError, ValueError, KeyError, IndexError) as e:
        print(f"  the results could not be updated: {e}")


def main():
    ap = argparse.ArgumentParser(description="PCB Inspector website (opens in your browser)")
    ap.add_argument("--port", type=int, default=core.PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    url = f"http://{core.HOST}:{a.port}"
    try:
        server = ThreadingHTTPServer((core.HOST, a.port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        try:
            json.load(urllib.request.urlopen(url + "/api/showcase", timeout=3))["showcase"]
        except Exception:
            sys.exit(f"The previous app is still running at {url}.\nClick its Terminal window, press Ctrl + C, then start this again.\n"
                     "(Only one may run at a time, so they can't both change your datasets.)")
        print(f"Already running at {url}")
        if not a.no_browser:
            webbrowser.open(url)
        return
    core.APP = core.App()
    core._setup_history()
    print(f"PCB Inspector running at {url}  (press Ctrl+C to stop)")
    saved = daily_backup()
    if saved:
        print(f"  labels backed up to {saved.relative_to(ROOT)}")
    print(f"  change history: {core.history_info()['entries']} entries")
    threading.Thread(target=lambda: (warm_up(), refresh_scores()), daemon=True).start()
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
