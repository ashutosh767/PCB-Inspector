#!/usr/bin/env python3
"""
aoi_app.py - PCB AOI Inspector: a point-and-click app for checking solder joints
in USB-microscope photos. It runs on your own computer and opens in your browser.

    python aoi_app.py            # then use the page that opens (http://127.0.0.1:8765)

Every photo is checked three ways and the results are combined:

  1. Reference check   compares the photo with known-good photos of the same area
                       (golden/<board>/...). Finds missing, shifted or extra parts,
                       bridges and solder balls. The matching board and area are found
                       automatically, so any photo of a known board works.
  2. Pin check         compares every IC / connector pin with its neighbours in the
                       same row (pin_check.py). Needs nothing else: works on any photo.
  3. AI model          a trained YOLO model in models/ (optional), which names all 10
                       defect types once you have trained it on labelled photos.

From the page you can also confirm or reject each finding, draw boxes around defects
the software missed, save the photo with its labels for training (labelled/, in the
same layout as a Label Studio export), and save good photos as new references.
"""

from __future__ import annotations

import base64
import copy
import datetime as dt
import json
import os
import shutil
import re
import threading
import time
import traceback
import uuid
import webbrowser
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

import pcb_aoi as aoi
from pin_check import check_pins
import claude_check
import local_check

ROOT = aoi.ROOT
HOST, PORT = "127.0.0.1", 8765
LABELLED = ROOT / "datasets" / "CHECKED"   # your checked photos go straight into the training data
MAX_SESSIONS_IN_MEMORY = 40

SOURCE_NAMES = {"golden": "Reference", "pins": "Pin check", "local": "Local AI", "claude": "Claude",
                "model": "Trained model"}


# --------------------------------------------------------------------------
# Golden library (all boards) and models, loaded once and reloaded on change
# --------------------------------------------------------------------------
class Library:
    def __init__(self, s: aoi.Settings):
        self.s = s
        self.lock = threading.Lock()
        self._golden: dict[str, tuple[float, list]] = {}
        self._models: dict[str, aoi.ModelDetector] = {}

    def boards(self) -> dict[str, int]:
        folder = ROOT / "golden"
        out = {}
        if folder.exists():
            for d in sorted(p for p in folder.iterdir() if p.is_dir()):
                n = sum(1 for f in d.iterdir() if f.suffix.lower() in aoi.IMAGE_EXTS)
                if n:
                    out[d.name] = n
        return out

    def golden(self, board: str) -> list:
        folder = ROOT / "golden" / board
        if not folder.exists():
            return []
        stamp = max([folder.stat().st_mtime] + [f.stat().st_mtime for f in folder.iterdir()])
        with self.lock:
            cached = self._golden.get(board)
            if cached and cached[0] == stamp:
                return cached[1]
            views = aoi.load_golden(board, self.s)
            self._golden[board] = (stamp, views)
            return views

    def models(self) -> list[str]:
        folder = ROOT / "models"
        if not folder.exists():
            return []
        return sorted(p.name for p in folder.iterdir() if p.suffix in (".pt", ".mlpackage"))

    def model_for(self, board: str | None):
        names = self.models()
        if not names:
            return None, None
        pick = next((n for n in names if board and Path(n).stem == board), None)
        if pick is None:
            pick = next((n for n in names if Path(n).stem in ("all", "default")), None)
        if pick is None and len(names) == 1:
            pick = names[0]
        if pick is None:
            return None, None
        with self.lock:
            if pick not in self._models:
                try:
                    self._models[pick] = aoi.ModelDetector(ROOT / "models" / pick, self.s)
                except SystemExit as e:          # ultralytics not installed
                    print(f"[model] {e}")
                    return None, None
            return self._models[pick], pick


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def _overlap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    return iw * ih / max(1, min(aw * ah, bw * bh))


def _union(a, b):
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1 - x0, y1 - y0)


REFERENCE_TEXT = {
    "missing_component": "A part that is on the good reference is missing here",
    "solder_bridge": "More solder than the good reference: bridge or excess solder",
    "solder_ball": "A small new solder spot that the good reference does not have",
    "insufficient_solder": "Less solder than the good reference: insufficient solder or lifted lead",
    "component_shift": "A dark part where the good reference has none: shifted or extra part",
}


def _clean_hint(hint: str) -> tuple[str, str]:
    """'solder_bridge or excess_solder?' -> ('solder_bridge', readable description)."""
    first = re.split(r"[ ?]", hint.strip())[0]
    label = first if first in aoi.DEFECT_CLASSES else "anomaly"
    return label, REFERENCE_TEXT.get(label, "Differs from the good reference: check for a shifted part, "
                                            "wrong polarity or a cold joint")


def _jpeg_data_url(img: np.ndarray, width: int = 1600, quality: int = 80) -> str:
    small, _ = aoi.resize_to_width(img, min(width, img.shape[1]))
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def analyse(img: np.ndarray, board_choice: str, sensitivity: str, lib: Library, ai: str = "off") -> dict:
    t0 = time.time()
    s = copy.copy(lib.s)
    factor = {"low": 1.3, "normal": 1.0, "high": 0.75}.get(sensitivity, 1.0)
    s.diff_threshold = max(8, int(round(lib.s.diff_threshold * factor)))

    vr = aoi.ViewResult(index=1, image_path="")
    vr.problems, vr.sharpness, vr.brightness = aoi.quality_problems(img, s)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    glare = float((gray >= 250).mean() * 100)
    if glare > 3:
        vr.problems.append(f"Glare: {glare:.1f}% of the photo is pure white. Dim the LEDs or add a diffuser.")

    notes, used = [], []
    findings: list[dict] = []

    # 1. reference check against every board (or the chosen one)
    boards = list(lib.boards()) if board_choice in ("", "auto") else [board_choice]
    views = [v for b in boards for v in lib.golden(b)]
    heat_url, ref_url, matched_board, matched_view = None, None, None, None
    if views:
        before = len(vr.problems)
        heat = aoi.golden_compare(img, views, s, vr)
        new_problems = vr.problems[before:]
        del vr.problems[before:]
        if heat is not None:
            matched_board, matched_view = vr.golden_view.split("/", 1)
            used.append("golden")
            heat_url = _jpeg_data_url(heat, quality=70)
            ref = next((v for v in views if v.path.parent.name == matched_board and v.path.name == matched_view), None)
            ref_url = _jpeg_data_url(ref.image, quality=80) if ref is not None else None
            for d in vr.detections:
                label, text = _clean_hint(d.hint)
                findings.append({"label": label, "hint": text, "score": d.score, "box": list(d.box),
                                 "sources": ["golden"]})
        elif s.strict_pass:
            notes.append("No good reference photo matches this view, so the reference check was skipped. "
                         "Save a good photo of this area as a reference to enable it.")
            notes += [p for p in new_problems if "partly overlaps" in p]
    elif s.strict_pass:
        notes.append("No good reference photos saved yet. Open a photo of a good board and press "
                     "'Save as good reference' to enable the reference check.")
    vr.detections = []

    # 2. pin check (no reference needed)
    pin_findings, rows = check_pins(img)
    used.append("pins")
    for p in pin_findings:
        f = {"label": p.label, "hint": p.hint[0].upper() + p.hint[1:], "score": p.score,
             "box": list(p.box), "sources": ["pins"]}
        twin = next((g for g in findings if _overlap(g["box"], f["box"]) > 0.3), None)
        if twin:            # the same spot found twice: keep one, more specific name
            twin["sources"].append("pins")
            twin["label"], twin["hint"] = f["label"], f["hint"]
            twin["score"] = max(twin["score"], f["score"])
            twin["box"] = list(_union(twin["box"], f["box"]))
        else:
            findings.append(f)

    # 3. AI inspector: free local model (Ollama) or Claude (paid API)
    if ai in ("local", "claude"):
        src = "local" if ai == "local" else "claude"
        who = "Local AI" if ai == "local" else "Claude"
        try:
            board_name = matched_board or (board_choice if board_choice not in ("", "auto") else None)
            if ai == "local":
                cr = local_check.inspect(img, board_name, s.local_model)
            else:
                cr = claude_check.inspect(img, board_name, s.claude_model)
            used.append(src)
            for c in cr["findings"]:
                f = {"label": c["label"], "hint": c["hint"], "score": c["score"], "box": c["box"],
                     "sources": [src]}
                twin = next((g for g in findings if _overlap(g["box"], f["box"]) > 0.3), None)
                if twin:
                    twin["sources"].append(src)
                    if c["label"] != "anomaly":
                        twin["label"] = c["label"]
                    twin["hint"] = c["hint"]
                    twin["score"] = max(twin["score"], c["score"])
                else:
                    findings.append(f)
            if cr["summary"]:
                notes.insert(0, f"{who}: {cr['summary']}")
            if cr["notes"]:
                notes.insert(1, f"{who} on photo quality: {cr['notes']}")
        except Exception as e:
            notes.insert(0, f"{who} did not run: {e}")

    # 4. trained AI model (optional)
    model, model_name = lib.model_for(matched_board or (board_choice if board_choice not in ("", "auto") else None))
    if model:
        used.append("model")
        model.detect(img, vr)
        for d in vr.detections:
            f = {"label": d.label, "hint": "Named by the trained model", "score": d.score,
                 "box": list(d.box), "sources": ["model"]}
            twin = next((g for g in findings if _overlap(g["box"], f["box"]) > 0.3), None)
            if twin:
                twin["sources"].append("model")
                twin["label"] = d.label          # the model's name wins
                twin["score"] = max(twin["score"], d.score)
            else:
                findings.append(f)
    elif lib.models():
        notes.append("A model is in models/ but none is named after this board; name it <board>.pt or all.pt.")

    findings.sort(key=lambda f: (-len(f["sources"]), -f["score"]))
    for i, f in enumerate(findings, 1):
        f["id"] = i
        f["sources"] = [SOURCE_NAMES[x] for x in f["sources"]]

    verdict, why = decide(findings, vr.problems, [SOURCE_NAMES[u] for u in used], s.strict_pass)
    if why:
        notes.insert(0, why)

    h, w = img.shape[:2]
    return {
        "verdict": verdict,
        "findings": findings,
        "quality": {"sharpness": round(vr.sharpness, 1), "brightness": round(vr.brightness),
                    "glare": round(glare, 1), "blur_threshold": s.blur_threshold,
                    "problems": vr.problems},
        "matched": {"board": matched_board, "view": matched_view, "inliers": vr.inliers},
        "pin_rows": [{"pins": r.pins, "box": list(r.box), "vertical": r.vertical} for r in rows],
        "checks": [SOURCE_NAMES[u] for u in used], "model": model_name,
        "notes": notes, "heatmap": heat_url, "reference": ref_url, "width": w, "height": h,
        "seconds": round(time.time() - t0, 2),
    }


TRUSTED = {"Reference", "Trained model"}       # checks that can confirm a board is good


def decide(findings: list, problems: list, checks: list, strict: bool = False) -> tuple[str, str | None]:
    """Simple mode (default): FAIL if anything was found, otherwise PASS.
    Strict mode (strict_pass: true): PASS only when a check that can confirm every part is in place
    (a matching good reference, or a trained model) ran on a clear photo; otherwise CHECK."""
    if findings:
        return "FAIL", None
    if not strict:
        if not ({"Local AI", "Claude"} | TRUSTED) & set(checks):
            return "PASS", ("Only the pin check ran, which looks at IC and connector pins only. Switch the "
                            "AI inspector to Free or Claude to also find missing parts and solder defects.")
        return "PASS", None
    if problems:
        return "CHECK", None
    if TRUSTED & set(checks):
        return "PASS", None
    ai = [c for c in checks if c in ("Local AI", "Claude")]
    if ai:
        return "CHECK", (f"{' and '.join(ai)} found nothing, but no good reference photo matches this view, "
                         "so a missing or shifted part cannot be ruled out. Check by eye, or save a good "
                         "photo of this area as a reference.")
    return "CHECK", ("Only the pin check ran. It found nothing, but missing or shifted parts need "
                     "a reference photo to be found.")


def add_ai(res: dict, img: np.ndarray, ai: str, board_choice: str, settings: aoi.Settings) -> dict:
    """Run the AI inspector on a photo whose quick checks are done, and merge its findings
    into that result. Existing finding numbers stay the same; new ones are added at the end."""
    t0 = time.time()
    src = SOURCE_NAMES["local" if ai == "local" else "claude"]
    if src in res["checks"]:
        return res
    board_name = res["matched"]["board"] or (board_choice if board_choice not in ("", "auto") else None)
    notes = [n for n in res["notes"] if not n.startswith(("Only the pin check ran", f"{src} did not run"))
             and "cannot be ruled out" not in n]
    res["notes"] = notes
    try:
        if ai == "local":
            cr = local_check.inspect(img, board_name, settings.local_model, max_side=settings.local_max_side,
                                     keep_alive=settings.local_keep_alive)
        else:
            cr = claude_check.inspect(img, board_name, settings.claude_model)
    except Exception as e:
        res["notes"] = [f"{src} did not run: {e}"] + notes
        res["ai_seconds"] = round(time.time() - t0, 1)
        return res
    findings = res["findings"]
    next_id = max([f["id"] for f in findings], default=0) + 1
    for c in cr["findings"]:
        twin = next((g for g in findings if _overlap(g["box"], c["box"]) > 0.3), None)
        if twin:
            if src not in twin["sources"]:
                twin["sources"].append(src)
            if c["label"] != "anomaly":
                twin["label"] = c["label"]
            twin["hint"] = c["hint"]
            twin["score"] = max(twin["score"], c["score"])
        else:
            findings.append({"id": next_id, "label": c["label"], "hint": c["hint"], "score": c["score"],
                             "box": c["box"], "sources": [src]})
            next_id += 1
    extra = []
    if cr["summary"]:
        extra.append(f"{src}: {cr['summary']}")
    if cr["notes"]:
        extra.append(f"{src} on photo quality: {cr['notes']}")
    res["notes"] = extra + notes
    res["checks"] = res["checks"] + [src]
    res["verdict"], why = decide(findings, res["quality"]["problems"], res["checks"], settings.strict_pass)
    if why:
        res["notes"].insert(0, why)
    res["ai_seconds"] = round(time.time() - t0, 1)
    return res


# --------------------------------------------------------------------------
# Saving labels and references
# --------------------------------------------------------------------------
def save_labels(sess: dict, boxes: list[dict], board: str, changes: dict | None = None) -> dict:
    img_dir, lab_dir = LABELLED / "images", LABELLED / "labels"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    (LABELLED / "classes.txt").write_text("\n".join(aoi.DEFECT_CLASSES) + "\n")
    stem = sess.get("saved_stem")
    if not stem:
        now = dt.datetime.now()
        safe = re.sub(r"[^A-Za-z0-9-]", "", board) or "UNKNOWN"
        stem = f"CHECKED_{safe}_{now:%Y-%m-%d}_{now:%H%M%S}{now.microsecond // 1000:03d}"
        sess["saved_stem"] = stem
    cv2.imwrite(str(img_dir / f"{stem}.jpg"), sess["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = sess["image"].shape[:2]
    lines = []
    for b in boxes:
        if b["label"] not in aoi.DEFECT_CLASSES:
            continue
        x, y, bw, bh = [float(v) for v in b["box"]]
        x, y = max(0.0, x), max(0.0, y)
        bw, bh = min(bw, w - x), min(bh, h - y)
        if bw < 2 or bh < 2:
            continue
        lines.append(f"{aoi.DEFECT_CLASSES.index(b['label'])} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                     f"{bw / w:.6f} {bh / h:.6f}")
    (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    kinds = {}
    for b in boxes:
        if b.get("label") in aoi.DEFECT_CLASSES:
            kinds[b["label"]] = kinds.get(b["label"], 0) + 1
    log = LABELLED / "log.csv"
    new_log = not log.exists()
    with log.open("a") as f:
        if new_log:
            f.write("time,file,original_photo,boxes,defects,model_said,you_changed\n")
        f.write(",".join([dt.datetime.now().isoformat(timespec="seconds"), f"{stem}.jpg",
                          '"' + sess.get("name", "").replace('"', "'") + '"', str(len(lines)),
                          '"' + " ".join(f"{k}:{v}" for k, v in kinds.items()) + '"',
                          str(len((sess.get("result") or {}).get("findings", []))),
                          '"' + str(changes).replace('"', "'") + '"']) + "\n")
    total = sum(1 for _ in lab_dir.glob("*.txt"))
    return {"file": f"{stem}.jpg", "boxes": len(lines), "total": total, "folder": str(LABELLED),
            "since_training": checked_since_training()}


def remove_labels(file: str) -> dict:
    """Take a checked photo back out of the training data."""
    stem = Path(file).stem
    if not re.fullmatch(r"CHECKED_[A-Za-z0-9_-]+", stem):
        raise ValueError("Only photos saved from this app can be removed.")
    removed = 0
    for f in (LABELLED / "images" / f"{stem}.jpg", LABELLED / "labels" / f"{stem}.txt"):
        if f.exists():
            f.unlink()
            removed += 1
    with (LABELLED / "log.csv").open("a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},{stem}.jpg,,0,,,\"removed\"\n")
    return {"removed": removed, "since_training": checked_since_training()}


def list_checked() -> list[dict]:
    """Every photo saved to datasets/CHECKED, newest first, with its boxes in pixels."""
    img_dir, lab_dir = LABELLED / "images", LABELLED / "labels"
    if not img_dir.exists():
        return []
    used, when = trained_checked()
    out = []
    for img in sorted(img_dir.glob("*.jpg"), key=lambda f: f.stat().st_mtime, reverse=True):
        lab = lab_dir / f"{img.stem}.txt"
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and parts[0].isdigit() and int(parts[0]) < len(aoi.DEFECT_CLASSES):
                    c, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:])
                    boxes.append({"label": aoi.DEFECT_CLASSES[c], "rel": [cx - bw / 2, cy - bh / 2, bw, bh]})
        t = (lab if lab.exists() else img).stat().st_mtime
        out.append({"file": img.name, "boxes": boxes, "time": dt.datetime.fromtimestamp(t).strftime("%d %b %H:%M"),
                    "new": img.name not in used or (lab.exists() and lab.stat().st_mtime > when)})
    return out


def update_checked(file: str, boxes: list[dict], size: list) -> dict:
    """Overwrite the boxes of a photo already in datasets/CHECKED."""
    stem = Path(file).stem
    if not re.fullmatch(r"CHECKED_[A-Za-z0-9_-]+", stem) or not (LABELLED / "images" / f"{stem}.jpg").exists():
        raise ValueError("That photo is not in the training data any more.")
    w, h = float(size[0]), float(size[1])
    lines = []
    for b in boxes:
        if b.get("label") not in aoi.DEFECT_CLASSES:
            continue
        x, y, bw, bh = [float(v) for v in b["box"]]
        x, y = max(0.0, x), max(0.0, y)
        bw, bh = min(bw, w - x), min(bh, h - y)
        if bw < 2 or bh < 2:
            continue
        lines.append(f"{aoi.DEFECT_CLASSES.index(b['label'])} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} "
                     f"{bw / w:.6f} {bh / h:.6f}")
    (LABELLED / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    with (LABELLED / "log.csv").open("a") as f:
        f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},{stem}.jpg,,{len(lines)},,,\"edited later\"\n")
    return {"file": f"{stem}.jpg", "boxes": len(lines), "since_training": checked_since_training()}


def dataset_counts() -> dict:
    """Photos and boxes per defect type across every folder in datasets/ (for the home page)."""
    root = ROOT / "datasets"
    photos, good, per = 0, 0, {c: 0 for c in aoi.DEFECT_CLASSES}
    if not root.exists():
        return {"photos": 0, "good": 0, "boxes": per}
    for board in root.iterdir():
        lab_dir = board / "labels"
        if not lab_dir.is_dir():
            continue
        names = aoi.DEFECT_CLASSES
        if (board / "classes.txt").exists():
            names = [c.strip() for c in (board / "classes.txt").read_text().splitlines() if c.strip()]
        for f in lab_dir.glob("*.txt"):
            photos += 1
            lines = [l.split() for l in f.read_text().splitlines() if l.strip()]
            good += not lines
            for l in lines:
                if l[0].isdigit() and int(l[0]) < len(names) and names[int(l[0])] in per:
                    per[names[int(l[0])]] += 1
    return {"photos": photos, "good": good, "boxes": per}


def trained_checked() -> tuple[set, float]:
    """Checked photos used by the last FULL training (quick runs don't count), and when it finished."""
    rec = ROOT / "models" / "full_training.json"
    try:
        d = json.loads(rec.read_text())
        return set(d.get("checked_photos", [])), rec.stat().st_mtime
    except (OSError, ValueError):
        return set(), 0.0


def checked_since_training() -> int:
    """How many checked photos are not yet part of a full training (or were edited after it)."""
    img_dir, lab_dir = LABELLED / "images", LABELLED / "labels"
    if not img_dir.exists():
        return 0
    used, when = trained_checked()
    n = 0
    for img in img_dir.glob("*.jpg"):
        lab = lab_dir / f"{img.stem}.txt"
        edited = lab.exists() and lab.stat().st_mtime > when
        n += img.name not in used or edited
    return n


def save_reference(sess: dict, board: str) -> dict:
    board = re.sub(r"[^A-Za-z0-9_-]", "", board)
    if not board:
        raise ValueError("Give the board a short name, e.g. FC, GNSS or PWR.")
    folder = ROOT / "golden" / board
    folder.mkdir(parents=True, exist_ok=True)
    nums = [int(m.group(1)) for f in folder.iterdir() if (m := re.match(r"view_(\d+)", f.name))]
    path = folder / f"view_{max(nums, default=0) + 1:02d}.jpg"
    cv2.imwrite(str(path), sess["image"], [cv2.IMWRITE_JPEG_QUALITY, 95])
    return {"saved": f"{board}/{path.name}", "views": len(nums) + 1}


# --------------------------------------------------------------------------
# Web server
# --------------------------------------------------------------------------
class App:
    def __init__(self):
        self.settings = aoi.Settings.load(ROOT / "aoi_config.json")
        self.lib = Library(self.settings)
        self.sessions: dict[str, dict] = {}
        self.busy = threading.Lock()
        self.ai_busy = threading.Lock()      # one AI check at a time; quick checks never wait for it

    def remember(self, img: np.ndarray, name: str) -> str:
        sid = uuid.uuid4().hex[:12]
        self.sessions[sid] = {"image": img, "name": name}
        while len(self.sessions) > MAX_SESSIONS_IN_MEMORY:
            self.sessions.pop(next(iter(self.sessions)))
        return sid


APP: App | None = None


def trim_borders(img: np.ndarray):
    """Cut away plain black (or white) bars around the photo, e.g. from a phone screenshot.
    Returns (image, (x, y, w, h) of the kept part) or (image, None) if nothing was cut."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = g.shape
    def keep(axis):
        mean, std = g.mean(axis=axis), g.std(axis=axis)
        idx = np.where((mean > 18) & (mean < 245) | (std > 12))[0]
        return (idx.min(), idx.max() + 1) if len(idx) else (0, g.shape[1 - axis])
    y0, y1 = keep(1)
    x0, x1 = keep(0)
    if (y1 - y0) * (x1 - x0) > 0.96 * H * W or (y1 - y0) < 100 or (x1 - x0) < 100:
        return img, None
    return img[y0:y1, x0:x1].copy(), (int(x0), int(y0), int(x1 - x0), int(y1 - y0))


CHECK_LOG = ROOT / "photos" / "checks.csv"


def log_check(name: str, res: dict) -> None:
    """One line per checked photo, for the Quality overview page."""
    try:
        CHECK_LOG.parent.mkdir(parents=True, exist_ok=True)
        new = not CHECK_LOG.exists()
        labels = " ".join(sorted({f["label"] for f in res.get("findings", [])}))
        with CHECK_LOG.open("a") as f:
            if new:
                f.write("time,photo,verdict,findings,seconds,defects\n")
            f.write(f"{dt.datetime.now().isoformat(timespec='seconds')},\"{name.replace(chr(34), '')}\","
                    f"{res.get('verdict', '')},{len(res.get('findings', []))},{res.get('seconds', '')},{labels}\n")
    except OSError:
        pass


# --------------------------------------------------------------------------
# Browsing and editing every labelled photo in datasets/
# --------------------------------------------------------------------------
DELETED = ROOT / "deleted_data"          # deleted photos are moved here, never erased
_THUMBS: dict = {}


def _batch_dir(batch: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", batch or ""):
        raise ValueError("Unknown batch.")
    d = ROOT / "datasets" / batch
    if not (d / "images").is_dir():
        raise ValueError(f"There is no batch called {batch}.")
    return d


def _photo(d: Path, file: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_. -]{1,120}", file or "") or file.startswith("."):
        raise ValueError("Unknown photo.")
    f = d / "images" / file
    if not f.is_file():
        raise ValueError("That photo is not in the batch any more.")
    return f


def _names(d: Path) -> list[str]:
    if (d / "classes.txt").exists():
        n = [c.strip() for c in (d / "classes.txt").read_text().splitlines() if c.strip()]
        if n:
            return n
    return list(aoi.DEFECT_CLASSES)


def list_batch(batch: str) -> dict:
    return {"batch": batch, "photos": _list_photos(_batch_dir(batch))}


def _list_photos(d: Path) -> list:
    names = _names(d)
    photos = []
    for img in sorted(p for p in (d / "images").iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")):
        lab = d / "labels" / f"{img.stem}.txt"
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5 and parts[0].isdigit() and int(parts[0]) < len(names):
                    cx, cy, bw, bh = map(float, parts[1:])
                    boxes.append({"label": names[int(parts[0])], "rel": [cx - bw / 2, cy - bh / 2, bw, bh]})
        photos.append({"file": img.name, "boxes": boxes, "reviewed": lab.exists(),
                       "when": dt.datetime.fromtimestamp(img.stat().st_ctime).isoformat(timespec="seconds")})
    return photos


def batch_image(batch: str, file: str, width: int = 0) -> bytes:
    return _image_bytes(_photo(_batch_dir(batch), file), width)


def _image_bytes(f: Path, width: int = 0) -> bytes:
    if not width:
        return f.read_bytes()
    key = (str(f), f.stat().st_mtime, width)
    if key not in _THUMBS:
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        if w > width:
            img = cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
        _THUMBS[key] = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        while len(_THUMBS) > 1500:
            _THUMBS.pop(next(iter(_THUMBS)))
    return _THUMBS[key]


# The change history lives OUTSIDE datasets/, so copying or replacing dataset folders can't wipe it,
# and every write is mirrored to a backup copy.
HISTORY = ROOT / "history"
EDIT_LOG = HISTORY / "dataset_changes.csv"
EDIT_BAK = HISTORY / "dataset_changes_backup.csv"
OLD_EDIT_LOG = ROOT / "datasets" / "edit_log.csv"
EDIT_HEAD = "time,batch,file,action,boxes,added,changed,removed\n"


def _history_rows(f: Path) -> list[str]:
    try:
        return [l for l in f.read_text().splitlines() if l.strip() and not l.startswith("time,")]
    except OSError:
        return []


def _setup_history():
    """Create history/, bring in the old datasets/edit_log.csv, and restore from the backup if the main file is gone."""
    HISTORY.mkdir(exist_ok=True)
    rows = _history_rows(EDIT_LOG)
    have = set(rows)
    extra = [r for r in _history_rows(EDIT_BAK) + _history_rows(OLD_EDIT_LOG) if r not in have and not have.add(r)]
    if extra or not EDIT_LOG.exists():
        allrows = sorted(rows + extra)
        EDIT_LOG.write_text(EDIT_HEAD + "".join(r + "\n" for r in allrows))
        shutil.copy2(EDIT_LOG, EDIT_BAK)
    if OLD_EDIT_LOG.exists():
        OLD_EDIT_LOG.rename(HISTORY / f"edit_log_old_{dt.datetime.now():%Y%m%d_%H%M%S}.csv")


def history_info() -> dict:
    return {"file": str(EDIT_LOG.relative_to(ROOT)), "entries": len(_history_rows(EDIT_LOG))}


def _read_boxes(lab: Path, names: list[str]) -> list[tuple]:
    out = []
    if lab.exists():
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) == 5 and p[0].isdigit() and int(p[0]) < len(names):
                out.append((names[int(p[0])], *map(float, p[1:])))
    return out


def _diff_boxes(old: list[tuple], new: list[tuple]) -> tuple[int, int, int]:
    """(added, changed, removed): boxes are matched by overlap; a matched box that moved, resized or
    changed type counts as changed."""
    def iou(a, b):
        ax0, ay0, ax1, ay1 = a[1] - a[3] / 2, a[2] - a[4] / 2, a[1] + a[3] / 2, a[2] + a[4] / 2
        bx0, by0, bx1, by1 = b[1] - b[3] / 2, b[2] - b[4] / 2, b[1] + b[3] / 2, b[2] + b[4] / 2
        iw, ih = max(0, min(ax1, bx1) - max(ax0, bx0)), max(0, min(ay1, by1) - max(ay0, by0))
        inter = iw * ih
        return inter / (a[3] * a[4] + b[3] * b[4] - inter + 1e-12)
    left = list(old)
    changed = added = 0
    for n in new:
        best = max(left, key=lambda o: iou(o, n), default=None)
        if best is not None and iou(best, n) > 0.2:
            left.remove(best)
            same = best[0] == n[0] and all(abs(x - y) < 2e-4 for x, y in zip(best[1:], n[1:]))
            changed += not same
        else:
            added += 1
    return added, changed, len(left)


def _log_edit(batch, file, action, boxes="", added=0, changed=0, removed=0):
    if not EDIT_LOG.exists():
        _setup_history()                     # main file missing: rebuild it from the backup first
    line = f"{dt.datetime.now().isoformat(timespec='seconds')},{batch},{file},{action},{boxes},{added},{changed},{removed}\n"
    for f in (EDIT_LOG, EDIT_BAK):
        new = not f.exists() or f.stat().st_size == 0
        with f.open("a") as log:
            if new:
                log.write(EDIT_HEAD)
            log.write(line)
            log.flush()
            os.fsync(log.fileno())


def full_training_started() -> str:
    """When the last full training started ('' = never). Dataset changes after it are still pending."""
    try:
        d = json.loads((ROOT / "models" / "full_training.json").read_text())
        return d.get("started") or d.get("time") or ""
    except (OSError, ValueError):
        return ""


def pending_changes() -> dict:
    """Dataset edits and deletes since the last full training, read from datasets/edit_log.csv."""
    since = full_training_started()
    if not EDIT_LOG.exists():
        _setup_history()
    res = {"history": history_info(), "since": since, "photos_edited": 0, "boxes_added": 0, "boxes_changed": 0, "boxes_removed": 0,
           "photos_deleted": 0, "photos_added": 0, "recent": []}
    if not EDIT_LOG.exists():
        return res
    import csv
    edited, deleted, del_batches = set(), set(), {}
    with EDIT_LOG.open() as f:
        rows = list(csv.reader(f))
    for r in rows:
        if len(r) < 4 or r[0] == "time" or r[0] <= since:
            continue
        r += [""] * (8 - len(r))
        t, batch, file, action = r[:4]
        num = lambda v: int(v) if str(v).strip().isdigit() else 0
        if action in ("batch_created", "batch_renamed", "moved", "merged"):
            continue                      # same photos and labels, nothing new for the model
        if action == "batch_deleted":
            res["photos_deleted"] += num(r[4]); del_batches[batch] = num(r[4])
        elif action == "added":
            res["photos_added"] = res.get("photos_added", 0) + 1
        elif action == "deleted":
            res["photos_deleted"] += 1
            deleted.add((batch, file))
            edited.discard((batch, file))
        elif action == "restored":                 # a pending delete undone, or an old photo back
            if (batch, file) in deleted:
                deleted.discard((batch, file)); res["photos_deleted"] -= 1
            else:
                res["photos_added"] += 1
        elif action == "batch_restored":
            n = num(r[4])
            if batch in del_batches:
                res["photos_deleted"] -= del_batches.pop(batch)
            else:
                res["photos_added"] += n
        else:
            edited.add((batch, file))
            res["boxes_added"] += num(r[5]); res["boxes_changed"] += num(r[6]); res["boxes_removed"] += num(r[7])
        res["recent"].append({"time": t, "batch": batch, "file": file, "action": action, "boxes": num(r[4]),
                              "added": num(r[5]), "changed": num(r[6]), "removed": num(r[7])})
    res["photos_edited"] = len(edited - deleted)
    res["recent"] = res["recent"][-5000:][::-1]
    res.setdefault("photos_added", 0)
    res["total"] = res["photos_edited"] + res["photos_deleted"] + res["photos_added"]
    return res


def save_batch_labels(batch: str, file: str, boxes: list[dict], size: list) -> dict:
    d = _batch_dir(batch)
    f = _photo(d, file)
    lines, added, changed, removed = _write_labels(d, f, boxes, size)
    if added or changed or removed:
        _log_edit(batch, f.name, "edited", len(lines), added, changed, removed)
    return {"file": f.name, "boxes": len(lines), "added": added, "changed": changed, "removed": removed,
            "pending": pending_changes()}


def _write_labels(d: Path, f: Path, boxes: list[dict], size: list):
    names = _names(d)
    before = _read_boxes(d / "labels" / f"{f.stem}.txt", names)
    w, h = float(size[0]), float(size[1])
    lines = []
    for b in boxes:
        lab = b.get("label")
        if lab not in aoi.DEFECT_CLASSES:
            continue
        if lab not in names:                       # keep this folder's own class order, add the new one at the end
            names.append(lab)
            (d / "classes.txt").write_text("\n".join(names) + "\n")
        x, y, bw, bh = [float(v) for v in b["box"]]
        x, y = max(0.0, x), max(0.0, y)
        bw, bh = min(bw, w - x), min(bh, h - y)
        if bw < 2 or bh < 2:
            continue
        lines.append(f"{names.index(lab)} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}")
    (d / "labels").mkdir(exist_ok=True)
    lab = d / "labels" / f"{f.stem}.txt"
    lab.write_text("\n".join(lines) + ("\n" if lines else ""))
    added, changed, removed = _diff_boxes(before, _read_boxes(lab, names))
    return lines, added, changed, removed


def delete_batch_photo(batch: str, file: str) -> dict:
    d = _batch_dir(batch)
    f = _photo(d, file)
    dest = DELETED / batch
    (dest / "images").mkdir(parents=True, exist_ok=True)
    (dest / "labels").mkdir(parents=True, exist_ok=True)
    shutil.move(str(f), dest / "images" / f.name)
    lab = d / "labels" / f"{f.stem}.txt"
    if lab.exists():
        shutil.move(str(lab), dest / "labels" / lab.name)
    if (d / "classes.txt").exists() and not (dest / "classes.txt").exists():
        shutil.copy2(d / "classes.txt", dest / "classes.txt")
    _log_edit(batch, f.name, "deleted", "", 0, 0, 0)
    return {"moved_to": f"deleted_data/{batch}", "left": sum(1 for _ in (d / "images").iterdir()),
            "pending": pending_changes()}


# ---- deleted_data/: look at, edit and bring back deleted photos and batches ----
def _deleted_dir(src: str) -> Path:
    """src is a batch name (photos deleted one by one) or _batches/<folder> (a whole deleted batch)."""
    if not re.fullmatch(r"(_batches/)?[A-Za-z0-9][A-Za-z0-9_-]{0,80}", src or ""):
        raise ValueError("Unknown deleted folder.")
    d = DELETED / src
    if not (d / "images").is_dir():
        raise ValueError("That deleted folder is empty or gone.")
    return d


def _deleted_origin(src: str) -> str:
    if not src.startswith("_batches/"):
        return src
    return re.sub(r"(_leftovers)?_\d{8}_\d{6}$", "", src.split("/", 1)[1])


def list_deleted() -> dict:
    out = []
    if DELETED.exists():
        dirs = [d for d in DELETED.iterdir() if d.is_dir() and d.name != "_batches"]
        dirs += [d for d in (DELETED / "_batches").iterdir() if d.is_dir()] if (DELETED / "_batches").is_dir() else []
        for d in dirs:
            if not (d / "images").is_dir():
                continue
            photos = _list_photos(d)
            if not photos:
                continue
            src = str(d.relative_to(DELETED)).replace("\\", "/")
            when = max(p["when"] for p in photos)
            m = re.search(r"_(\d{8})_(\d{6})$", d.name)          # a whole batch: the time it was deleted
            if src.startswith("_batches/") and m:
                when = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").isoformat()
            out.append({"src": src, "batch": _deleted_origin(src), "whole": src.startswith("_batches/"),
                        "when": when, "photos": photos})
    out.sort(key=lambda g: g["when"], reverse=True)
    return {"groups": out, "photos": sum(len(g["photos"]) for g in out)}


def deleted_image(src: str, file: str, width: int = 0) -> bytes:
    return _image_bytes(_photo(_deleted_dir(src), file), width)


def save_deleted_labels(src: str, file: str, boxes: list[dict], size: list) -> dict:
    d = _deleted_dir(src)
    lines, added, changed, removed = _write_labels(d, _photo(d, file), boxes, size)
    if added or changed or removed:      # counts once the photo is restored (ignored while it stays deleted)
        _log_edit(_deleted_origin(src), file, "edited", len(lines), added, changed, removed)
    return {"file": file, "boxes": len(lines)}


def restore_deleted(src: str, files: list | None = None) -> dict:
    """Move deleted photos (with their boxes) back into their batch. A whole deleted batch comes back as a batch."""
    d = _deleted_dir(src)
    batch = _deleted_origin(src)
    if files is None and src.startswith("_batches/"):
        name, k = batch, 1
        while (ROOT / "datasets" / name).exists():
            k += 1
            name = f"{batch}_restored{'' if k == 2 else k - 1}"
        n = sum(1 for f in (d / "images").iterdir() if f.is_file())
        shutil.move(str(d), ROOT / "datasets" / name)
        _log_edit(name, "", "batch_restored", n)
        return {"restored": n, "batch": name, "pending": pending_changes()}
    files = files if files is not None else [f.name for f in (d / "images").iterdir() if f.is_file()]
    dst = ROOT / "datasets" / batch
    if not dst.exists():
        create_batch(batch)
    done = []
    for f in files:
        new = _move_one(d, dst, f)
        _log_edit(batch, new, "restored")
        done.append(new)
    if not any((d / "images").iterdir()):           # nothing left: tidy the empty folder
        shutil.rmtree(d)
    return {"restored": len(done), "batch": batch, "files": done, "pending": pending_changes()}


BATCH_RE = r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}"


def _new_batch_name(name: str) -> str:
    name = (name or "").strip().replace(" ", "_")
    if not re.fullmatch(BATCH_RE, name):
        raise ValueError("Use 1–40 letters, digits, - or _ for the batch name (no spaces or dots).")
    if (ROOT / "datasets" / name).exists():
        raise ValueError(f"A batch called {name} already exists.")
    return name


def create_batch(name: str) -> dict:
    name = _new_batch_name(name)
    d = ROOT / "datasets" / name
    (d / "images").mkdir(parents=True)
    (d / "labels").mkdir()
    (d / "classes.txt").write_text("\n".join(aoi.DEFECT_CLASSES) + "\n")
    _log_edit(name, "", "batch_created")
    return {"batch": name}


def rename_batch(batch: str, name: str) -> dict:
    d = _batch_dir(batch)
    if batch == "CHECKED":
        raise ValueError("CHECKED is where the app saves inspection photos; it can't be renamed.")
    name = _new_batch_name(name)
    d.rename(ROOT / "datasets" / name)
    _log_edit(name, batch, "batch_renamed")
    return {"batch": name}


def remove_batch(batch: str) -> dict:
    d = _batch_dir(batch)
    n = sum(1 for f in (d / "images").iterdir() if f.is_file())
    dest = DELETED / "_batches" / f"{batch}_{dt.datetime.now():%Y%m%d_%H%M%S}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), dest)
    _log_edit(batch, "", "batch_deleted", n)
    return {"moved_to": str(dest.relative_to(ROOT)), "photos": n}


def _move_one(src: Path, dst: Path, file: str, copy: bool = False) -> str:
    """Move (or copy) one photo and its label from batch src to batch dst, keeping the defect types right."""
    img = _photo(src, file)
    s_names, d_names = _names(src), _names(dst)
    stem, ext, k = img.stem, img.suffix, 1
    target = dst / "images" / img.name
    while target.exists() or (dst / "labels" / f"{target.stem}.txt").exists():
        k += 1
        target = dst / "images" / f"{stem}_{k}{ext}"
    lab = src / "labels" / f"{stem}.txt"
    if lab.exists():
        out = []
        for line in lab.read_text().splitlines():
            p = line.split()
            if len(p) == 5 and p[0].isdigit() and int(p[0]) < len(s_names):
                name = s_names[int(p[0])]
                if name not in d_names:
                    d_names.append(name)
                    (dst / "classes.txt").write_text("\n".join(d_names) + "\n")
                out.append(" ".join([str(d_names.index(name))] + p[1:]))
        (dst / "labels").mkdir(exist_ok=True)
        (dst / "labels" / f"{target.stem}.txt").write_text("\n".join(out) + ("\n" if out else ""))
        if not copy:
            lab.unlink()
    if copy:
        shutil.copy2(img, target)
    else:
        shutil.move(str(img), target)
    return target.name


def copy_photos(batch: str, files: list, to: str) -> dict:
    """Copy photos (with their boxes) into another batch; the originals stay where they are."""
    src, dst = _batch_dir(batch), _batch_dir(to)
    if to == "CHECKED":
        raise ValueError("CHECKED only holds photos saved from inspections. Pick another batch.")
    if not (dst / "classes.txt").exists():
        (dst / "classes.txt").write_text("\n".join(aoi.DEFECT_CLASSES) + "\n")
    (dst / "images").mkdir(exist_ok=True)
    done = []
    for f in files:
        new = _move_one(src, dst, f, copy=True)
        _log_edit(to, new, "added")
        done.append(new)
    return {"copied": len(done), "to": to, "files": done, "pending": pending_changes()}


def move_photos(batch: str, files: list, to: str) -> dict:
    src, dst = _batch_dir(batch), _batch_dir(to)
    if src == dst:
        raise ValueError("Pick a different batch to move to.")
    if to == "CHECKED":
        raise ValueError("CHECKED only holds photos saved from inspections. Pick another batch.")
    if not (dst / "classes.txt").exists():
        (dst / "classes.txt").write_text("\n".join(aoi.DEFECT_CLASSES) + "\n")
    moved = [_move_one(src, dst, f) for f in files]
    _log_edit(to, batch, "moved", len(moved))
    return {"moved": len(moved), "to": to}


def merge_batches(batch: str, into: str) -> dict:
    src = _batch_dir(batch)
    files = [f.name for f in (src / "images").iterdir() if f.is_file()]
    res = move_photos(batch, files, into) if files else {"moved": 0}
    left = [f for f in src.rglob("*") if f.is_file() and f.name != "classes.txt"]
    if left:      # anything unexpected is kept, never erased
        dest = DELETED / "_batches" / f"{batch}_leftovers_{dt.datetime.now():%Y%m%d_%H%M%S}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), dest)
    else:
        shutil.rmtree(src)
    _log_edit(into, batch, "merged", res["moved"])
    return {"moved": res["moved"], "into": into}


def delete_photos(batch: str, files: list) -> dict:
    for f in files:
        delete_batch_photo(batch, f)
    return {"deleted": len(files)}


def add_photo(batch: str, name: str, data: bytes) -> dict:
    """A new photo from the Mac goes in as NOT reviewed: no label file until it is opened and saved."""
    d = _batch_dir(batch)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem)[:80] or "photo"
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"{name} is not a photo this app can read.")
    target, k = d / "images" / f"{stem}.jpg", 1
    while target.exists():
        k += 1
        target = d / "images" / f"{stem}_{k}.jpg"
    cv2.imwrite(str(target), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    _log_edit(batch, target.name, "added", 1)
    return {"file": target.name}


def quality_report() -> dict:
    """Everything the Quality overview page shows, from files on this Mac."""
    import csv
    root = ROOT / "datasets"
    batches = []
    if root.exists():
        for board in sorted(b for b in root.iterdir() if (b / "labels").is_dir()):
            names = aoi.DEFECT_CLASSES
            if (board / "classes.txt").exists():
                names = [c.strip() for c in (board / "classes.txt").read_text().splitlines() if c.strip()]
            photos = good = 0
            boxes = {}
            for f in (board / "labels").glob("*.txt"):
                lines = [l.split() for l in f.read_text().splitlines() if l.strip()]
                photos += 1
                good += not lines
                for l in lines:
                    if l[0].isdigit() and int(l[0]) < len(names):
                        boxes[names[int(l[0])]] = boxes.get(names[int(l[0])], 0) + 1
            batches.append({"name": board.name, "photos": photos, "good": good, "boxes": boxes})
    # inspections done with the app
    checks = {"photos": 0, "fail": 0, "seconds": [], "found": {}, "days": {}, "last": None}
    if CHECK_LOG.exists():
        with CHECK_LOG.open() as f:
            for row in csv.DictReader(f):
                checks["photos"] += 1
                bad = row.get("verdict", "").upper().startswith("FAIL")
                checks["fail"] += bad
                try:
                    checks["seconds"].append(float(row.get("seconds") or 0))
                except ValueError:
                    pass
                for k in (row.get("defects") or "").split():
                    checks["found"][k] = checks["found"].get(k, 0) + 1
                day = (row.get("time") or "")[:10]
                d = checks["days"].setdefault(day, {"photos": 0, "fail": 0})
                d["photos"] += 1
                d["fail"] += bad
                checks["last"] = row.get("time")
    secs = [x for x in checks.pop("seconds") if x > 0]
    checks["avg_seconds"] = round(sum(secs) / len(secs), 2) if secs else None
    checks["days"] = [{"day": k, **v} for k, v in sorted(checks["days"].items())[-14:]]
    # the model
    model = {"ready": (ROOT / "models" / "pcb_defects.pt").exists()}
    if model["ready"]:
        model["saved"] = dt.datetime.fromtimestamp((ROOT / "models" / "pcb_defects.pt").stat().st_mtime).strftime("%d %b %Y %H:%M")
    try:
        full = json.loads((ROOT / "models" / "full_training.json").read_text())
        model["full"] = {k: full.get(k) for k in ("time", "started", "epochs", "imgsz")}
    except (OSError, ValueError):
        model["full"] = None
    res_csv = ROOT / "runs" / "train" / "results.csv"
    scores = ROOT / "models" / "model_scores.json"
    try:   # the real scores: photos the model never saw in training (written by train_model.py)
        sc = json.loads(scores.read_text())
        mt = (ROOT / "models" / "pcb_defects.pt").stat().st_mtime
        if abs(sc.get("model_time", 0) - mt) < 120:
            model["metrics"] = {"source": sc.get("source", "test"), "images": sc.get("images"), "time": sc.get("time"),
                                "precision": sc["precision"], "recall": sc["recall"], "map50": sc["map50"],
                                "per_class": sc.get("per_class", {})}
    except (OSError, ValueError, KeyError):
        pass
    if res_csv.exists() and "metrics" not in model:
        try:
            with res_csv.open() as f:
                rows = [{k.strip(): v.strip() for k, v in r.items() if k} for r in csv.DictReader(f)]
            if rows:
                last = rows[-1]
                model["metrics"] = {"source": "training", "epochs_done": len(rows),
                                    "precision": float(last.get("metrics/precision(B)", 0) or 0),
                                    "recall": float(last.get("metrics/recall(B)", 0) or 0),
                                    "map50": float(last.get("metrics/mAP50(B)", 0) or 0)}
        except (OSError, ValueError):
            pass
    return {"batches": batches, "dataset": dataset_counts(), "checks": checks, "model": model,
            "since_training": checked_since_training(), "pending": pending_changes()}


def save_capture(img: np.ndarray, name: str, board: str) -> str | None:
    """Every photo taken with the app's camera is kept in photos/<date>/, ready for training."""
    if not name.startswith("capture_"):
        return None                       # opened from a file: it is already on the Mac
    day = dt.date.today().isoformat()
    folder = ROOT / "photos" / day
    folder.mkdir(parents=True, exist_ok=True)
    prefix = re.sub(r"[^A-Za-z0-9_-]", "", board) if board not in ("", "auto") else ""
    fname = (f"{prefix}_" if prefix else "") + re.sub(r"[^A-Za-z0-9_.-]", "_", name)
    if not fname.lower().endswith(".jpg"):
        fname += ".jpg"
    cv2.imwrite(str(folder / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return f"photos/{day}/{fname}"


def decode_image(data_url: str) -> np.ndarray:
    raw = base64.b64decode(data_url.split(",", 1)[-1])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("That file is not a photo this app can read (use JPG, PNG, BMP or TIFF).")
    return img


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        try:
            self._get()
        except Exception as e:      # show the problem on the page instead of a blank screen
            traceback.print_exc()
            self._json({"error": f"{type(e).__name__}: {e}"}, 500)

    def _get(self):
        if self.path in ("/", "/index.html"):
            self._send(200, (ROOT / "aoi_ui.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/classic":
            self._send(200, (ROOT / "aoi_ui_classic.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/batch/"):
            self._json(list_batch(Path(self.path.split("?")[0]).name))
        elif self.path.startswith("/data/"):
            from urllib.parse import urlparse, parse_qs, unquote
            u = urlparse(self.path)
            parts = u.path.split("/")
            if len(parts) != 4:
                return self._send(404, b"not found", "text/plain")
            wq = parse_qs(u.query).get("w", ["0"])[0]
            body = batch_image(unquote(parts[2]), unquote(parts[3]), min(1600, int(wq)) if wq.isdigit() else 0)
            self._send(200, body, "image/png" if parts[3].lower().endswith(".png") and not wq.isdigit() else "image/jpeg")
        elif self.path == "/api/deleted":
            self._json(list_deleted())
        elif self.path.startswith("/api/deleted/img?"):
            from urllib.parse import urlparse, parse_qs
            q = parse_qs(urlparse(self.path).query)
            wq = q.get("w", ["0"])[0]
            body = deleted_image(q.get("src", [""])[0], q.get("file", [""])[0], min(1600, int(wq)) if wq.isdigit() else 0)
            self._send(200, body, "image/jpeg" if wq.isdigit() or not q.get("file", [""])[0].lower().endswith(".png") else "image/png")
        elif self.path == "/api/quality":
            self._json(quality_report())
        elif self.path == "/api/checked":
            self._json({"photos": list_checked(), "since_training": checked_since_training()})
        elif self.path.startswith("/checked/"):
            name = Path(self.path.split("?")[0]).name
            f = LABELLED / "images" / name
            if re.fullmatch(r"CHECKED_[A-Za-z0-9_-]+\.jpg", name) and f.exists():
                self._send(200, f.read_bytes(), "image/jpeg")
            else:
                self._send(404, b"not found", "text/plain")
        elif self.path == "/api/status":
            lib = APP.lib
            self._json({"boards": lib.boards(), "models": lib.models(), "classes": aoi.DEFECT_CLASSES,
                        "labelled": sum(1 for _ in (LABELLED / "labels").glob("*.txt"))
                        if (LABELLED / "labels").exists() else 0,
                        "since_training": checked_since_training(),
                        "dataset": dataset_counts(),
                        "app_version": 7,
                        "claude": {"key": bool(claude_check.get_key()), "model": APP.settings.claude_model},
                        "local": local_check.status(APP.settings.local_model),
                        "settings": asdict(APP.settings)})
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", 0))
            if length > 80 * 1024 * 1024:
                return self._json({"error": "Photo is too large (over 80 MB)."}, 413)
            req = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/api/analyze":
                raw = decode_image(req["image"])
                saved = save_capture(raw, req.get("name", ""), req.get("board", "auto"))
                img, crop = trim_borders(raw)
                sid = APP.remember(img, req.get("name", "photo"))
                with APP.busy:
                    ai = req.get("ai") or ("claude" if req.get("claude") else "off")
                    res = analyse(img, req.get("board", "auto"), req.get("sensitivity", "normal"), APP.lib, ai)
                res["id"] = sid
                if crop:            # the screen shows the trimmed photo, so boxes line up
                    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    res["trimmed_image"] = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
                    res["notes"].append(f"Black borders were removed: the photo itself is {crop[2]} x {crop[3]} pixels.")
                if saved:
                    res["notes"].append(f"Photo saved: {saved}")
                APP.sessions[sid]["result"] = res
                log_check(req.get("name", "photo"), res)
                print(f"[analyse] {req.get('name', 'photo')}: {res['verdict']}, "
                      f"{len(res['findings'])} finding(s), {res['seconds']} s")
                self._json(res)
            elif self.path == "/api/ai":
                sess = APP.sessions.get(req["id"])
                if not sess or "result" not in sess:
                    return self._json({"error": "This photo is no longer in memory; open it again."}, 404)
                with APP.ai_busy:
                    res = add_ai(sess["result"], sess["image"], req.get("ai", "local"),
                                 req.get("board", "auto"), APP.settings)
                print(f"[ai] {sess['name']}: {res['verdict']}, {len(res['findings'])} finding(s), "
                      f"{res.get('ai_seconds')} s")
                self._json(res)
            elif self.path == "/api/warmup":
                if req.get("ai") == "local":
                    threading.Thread(target=local_check.warm_up,
                                     args=(APP.settings.local_model, APP.settings.local_keep_alive),
                                     daemon=True).start()
                self._json({"ok": True})
            elif self.path == "/api/unload":
                threading.Thread(target=local_check.unload, args=(APP.settings.local_model,), daemon=True).start()
                self._json({"ok": True})
            elif self.path == "/api/claude_key":
                claude_check.save_key(req.get("key", ""))
                self._json({"ok": True})
            elif self.path == "/api/labels":
                sess = APP.sessions.get(req["id"])
                if not sess:
                    return self._json({"error": "This photo is no longer in memory; open it again."}, 404)
                self._json(save_labels(sess, req.get("boxes", []), req.get("board") or "board", req.get("changes")))
            elif self.path == "/api/batch/create":
                self._json(create_batch(req.get("name", "")))
            elif self.path == "/api/batch/rename":
                self._json(rename_batch(req.get("batch", ""), req.get("name", "")))
            elif self.path == "/api/batch/remove":
                self._json(remove_batch(req.get("batch", "")))
            elif self.path == "/api/batch/move":
                self._json(move_photos(req.get("batch", ""), list(req.get("files", [])), req.get("to", "")))
            elif self.path == "/api/batch/merge":
                self._json(merge_batches(req.get("batch", ""), req.get("into", "")))
            elif self.path == "/api/batch/delete_many":
                self._json(delete_photos(req.get("batch", ""), list(req.get("files", []))))
            elif self.path == "/api/batch/add":
                self._json(add_photo(req.get("batch", ""), req.get("name", "photo"), base64.b64decode(req.get("data", "").split(",")[-1])))
            elif self.path == "/api/batch/save":
                self._json(save_batch_labels(req.get("batch", ""), req.get("file", ""), req.get("boxes", []), req.get("size", [1, 1])))
            elif self.path == "/api/deleted/save":
                self._json(save_deleted_labels(req.get("src", ""), req.get("file", ""), req.get("boxes", []), req.get("size", [1, 1])))
            elif self.path == "/api/deleted/restore":
                fl = req.get("files")
                self._json(restore_deleted(req.get("src", ""), list(fl) if fl is not None else None))
            elif self.path == "/api/batch/copy":
                self._json(copy_photos(req.get("batch", ""), list(req.get("files", [])), req.get("to", "")))
            elif self.path == "/api/batch/delete":
                self._json(delete_batch_photo(req.get("batch", ""), req.get("file", "")))
            elif self.path == "/api/checked/save":
                self._json(update_checked(req.get("file", ""), req.get("boxes", []), req.get("size", [1, 1])))
            elif self.path == "/api/unlabel":
                self._json(remove_labels(req.get("file", "")))
            elif self.path == "/api/reference":
                sess = APP.sessions.get(req["id"])
                if not sess:
                    return self._json({"error": "This photo is no longer in memory; open it again."}, 404)
                self._json(save_reference(sess, req.get("board", "")))
            else:
                self._json({"error": "unknown request"}, 404)
        except (ValueError, KeyError) as e:
            self._json({"error": str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            self._json({"error": f"Analysis failed: {e}"}, 500)


def main():
    import argparse
    ap = argparse.ArgumentParser(description="PCB AOI Inspector (opens in your browser)")
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    global APP
    APP = App()
    server = ThreadingHTTPServer((HOST, a.port), Handler)
    url = f"http://{HOST}:{a.port}"
    print(f"PCB AOI Inspector running at {url}  (press Ctrl+C to stop)")
    boards = APP.lib.boards()
    print(f"  reference photos: {boards or 'none yet'}")
    print(f"  models: {APP.lib.models() or 'none yet'}")
    _setup_history()
    h = history_info()
    print(f"  change history: {h['entries']} entries in {h['file']}")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
