#!/usr/bin/env python3
"""
pcb_aoi.py - Automated Optical Inspection (AOI) of PCB solder joints
with a USB digital microscope, made for a MacBook (Apple Silicon) but
also runs on Windows and Linux.

It takes 4-6 micro-photos of one board, checks each photo, and gives a
PASS / FAIL / CHECK verdict with marked-up images and an HTML report.

Two detectors work together:

  1. Golden-board comparison (works from day one, no training needed)
     Each photo is matched to the closest photo of a known-good board,
     aligned to it, colour-corrected, and compared pixel by pixel.
     Anything that differs (bridges, missing parts, solder balls,
     shifted parts, ...) is boxed as an "anomaly" with a best-guess hint.

  2. Trained YOLO model (optional, once you have labelled photos)
     Finds and names the 10 defect classes directly.

Commands
  cameras   list the cameras the computer can see
  golden    save known-good reference photos for a board
  capture   take 4-6 photos with a live preview
  inspect   check photos that are already on disk
  run       capture + inspect in one go (normal daily use)
  train     train the YOLO model on your labelled dataset
  import-labels  turn a Label Studio YOLO export into dataset/ + data.yaml
  evaluate  measure accuracy on labelled photos the model has never seen

Label Studio -> trained model -> accuracy on new photos
  python pcb_aoi.py import-labels --export ~/Downloads/project-1-at-2026-12-10.zip
  python pcb_aoi.py train   --data dataset/data.yaml --board FC --epochs 150
  python pcb_aoi.py evaluate --model models/FC.pt                       # the held-back test photos
  python pcb_aoi.py evaluate --model models/FC.pt --export new_export/  # new labelled micro photos

Examples
  python pcb_aoi.py cameras
  python pcb_aoi.py golden  --board FC --capture --camera 1 --count 6
  python pcb_aoi.py run     --board FC --camera 1 --count 6
  python pcb_aoi.py inspect --board FC --images photos/FC_0001/
  python pcb_aoi.py train   --data data.yaml --epochs 150
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import random
import re
import shutil
import sys
import tempfile
import time
import webbrowser
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Defect classes (must match data.yaml and your Label Studio labels)
# --------------------------------------------------------------------------
DEFECT_CLASSES = [
    "solder_bridge",
    "insufficient_solder",
    "excess_solder",
    "cold_joint",
    "missing_component",
    "tombstone",
    "component_shift",
    "wrong_polarity",
    "solder_ball",
    "lifted_lead",
]

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# Settings (override any of them in aoi_config.json)
# --------------------------------------------------------------------------
@dataclass
class Settings:
    work_width: int = 1600           # photos are resized to this width for analysis
    blur_threshold: float = 25.0     # sharpness below this -> "photo is blurred" (calibrate for your camera)
    min_brightness: float = 35.0     # mean brightness limits (0-255)
    max_brightness: float = 225.0
    min_inliers: int = 30            # feature matches needed to trust the alignment
    diff_threshold: int = 32         # colour difference (0-255) that counts as a change
    shift_tolerance: int = 2         # pixels of misalignment that are ignored
    min_area_frac: float = 0.00006   # smallest anomaly, as a fraction of the photo area
    border_ignore: int = 12          # pixels ignored at the edges of the aligned photo
    max_anomalies_per_view: int = 25
    yolo_conf: float = 0.35          # model confidence needed to report a defect
    yolo_imgsz: int = 1280
    camera_width: int = 1920
    camera_height: int = 1080
    jpeg_quality: int = 95
    claude_model: str = "claude-opus-5-5"   # model used by the Claude vision check
    local_model: str = "qwen3-vl:4b-instruct"   # free local AI (Ollama); 8b-instruct needs 16 GB RAM
    local_max_side: int = 896               # photo size sent to the local AI: smaller is faster
    local_keep_alive: str = "5m"            # free the local AI's memory this long after the last photo
    strict_pass: bool = False               # true: PASS only when a good reference photo matched

    @classmethod
    def load(cls, path: Path | None) -> "Settings":
        s = cls()
        if path and path.exists():
            data = json.loads(path.read_text())
            for k, v in data.items():
                if hasattr(s, k):
                    setattr(s, k, type(getattr(s, k))(v))
                else:
                    print(f"[config] unknown setting ignored: {k}")
        return s


# --------------------------------------------------------------------------
# Data structures
# --------------------------------------------------------------------------
@dataclass
class Detection:
    source: str                 # "model" or "golden"
    label: str                  # defect class, or "anomaly"
    score: float                # model confidence (0-1) or anomaly strength (0-1)
    box: tuple[int, int, int, int]  # x, y, w, h in original photo pixels
    hint: str = ""


@dataclass
class ViewResult:
    index: int
    image_path: str
    verdict: str = "PASS"       # PASS / FAIL / CHECK
    sharpness: float = 0.0
    brightness: float = 0.0
    golden_view: str = ""
    inliers: int = 0
    problems: list[str] = field(default_factory=list)
    detections: list[Detection] = field(default_factory=list)
    annotated_path: str = ""
    heatmap_path: str = ""


# --------------------------------------------------------------------------
# Small image helpers
# --------------------------------------------------------------------------
def read_image(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def resize_to_width(img: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    if w == width:
        return img, 1.0
    scale = width / w
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (width, round(h * scale)), interpolation=interp), scale


def sharpness_score(bgr: np.ndarray, work_width: int) -> float:
    small, _ = resize_to_width(bgr, min(work_width, bgr.shape[1]))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_problems(bgr: np.ndarray, s: Settings) -> tuple[list[str], float, float]:
    sharp = sharpness_score(bgr, s.work_width)
    bright = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean())
    problems = []
    if sharp < s.blur_threshold:
        problems.append(f"Photo is blurred (sharpness {sharp:.0f} < {s.blur_threshold:.0f}): refocus and retake")
    if bright < s.min_brightness:
        problems.append(f"Photo is too dark (brightness {bright:.0f})")
    if bright > s.max_brightness:
        problems.append(f"Photo is too bright / glare (brightness {bright:.0f})")
    return problems, sharp, bright


def list_images(paths: list[str]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        pp = Path(p)
        if pp.is_dir():
            out += sorted(f for f in pp.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif pp.suffix.lower() in IMAGE_EXTS and pp.exists():
            out.append(pp)
        else:
            print(f"[warn] skipped (not an image): {p}")
    return out


# --------------------------------------------------------------------------
# Camera capture
# --------------------------------------------------------------------------
def open_camera(index: int, s: Settings) -> cv2.VideoCapture:
    if sys.platform == "darwin":
        cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    elif sys.platform.startswith("win"):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Camera {index} could not be opened. Run 'python pcb_aoi.py cameras' to list "
            "cameras. On a Mac, allow camera access for Terminal in System Settings > "
            "Privacy & Security > Camera.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, s.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s.camera_height)
    for _ in range(10):          # let auto-exposure settle
        cap.read()
    return cap


def list_cameras(max_index: int = 6) -> None:
    print("Looking for cameras ...")
    found = False
    for i in range(max_index):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                print(f"  camera {i}: {w} x {h}")
                found = True
        cap.release()
    if not found:
        print("  no camera found. Check the USB cable and camera permission.")
    print("Tip: on a Mac, camera 0 is usually the built-in FaceTime camera or iPhone; "
          "the microscope is often 1.")


def capture_photos(camera: int, count: int, out_dir: Path, prefix: str, s: Settings) -> list[Path]:
    """Live preview. SPACE = take photo, F = take even if blurred, R = redo last, Q = finish."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = open_camera(camera, s)
    saved: list[Path] = []
    message, message_until = "", 0.0
    win = "PCB AOI capture"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while len(saved) < count:
            ok, frame = cap.read()
            if not ok or frame is None:
                message, message_until = "No picture from camera...", time.time() + 1
                time.sleep(0.05)
                continue
            sharp = sharpness_score(frame, s.work_width)
            good = sharp >= s.blur_threshold
            disp, _ = resize_to_width(frame, 1280)
            colour = (0, 200, 0) if good else (0, 0, 255)
            bar = disp.copy()
            cv2.rectangle(bar, (0, 0), (disp.shape[1], 70), (0, 0, 0), -1)
            disp = cv2.addWeighted(bar, 0.55, disp, 0.45, 0)
            cv2.putText(disp, f"Photo {len(saved) + 1} of {count}   sharpness {sharp:.0f} "
                        f"({'OK' if good else 'BLURRED'})", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2, cv2.LINE_AA)
            cv2.putText(disp, "SPACE take   F take anyway   R redo last   Q finish",
                        (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            h, w = disp.shape[:2]
            cv2.line(disp, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (255, 255, 255), 1)
            cv2.line(disp, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (255, 255, 255), 1)
            if time.time() < message_until:
                cv2.putText(disp, message, (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord(" "), ord("f"), ord("F")):
                if key == ord(" ") and not good:
                    message, message_until = "Too blurred - refocus, or press F to take anyway", time.time() + 2
                    continue
                path = out_dir / f"{prefix}_{len(saved) + 1:02d}.jpg"
                cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality])
                saved.append(path)
                message, message_until = f"Saved {path.name} - move to the next area", time.time() + 1.5
            elif key in (ord("r"), ord("R")) and saved:
                last = saved.pop()
                last.unlink(missing_ok=True)
                message, message_until = f"Removed {last.name}", time.time() + 1.5
            elif key in (ord("q"), ord("Q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        for _ in range(5):
            cv2.waitKey(1)
    print(f"Captured {len(saved)} photo(s) in {out_dir}")
    return saved


# --------------------------------------------------------------------------
# Golden-board comparison
# --------------------------------------------------------------------------
class GoldenView:
    """One known-good reference photo, prepared for fast matching."""

    def __init__(self, path: Path, s: Settings):
        self.path = path
        self.image, _ = resize_to_width(read_image(path), s.work_width)
        self.gray = _feature_gray(self.image)
        self.orb = cv2.ORB_create(nfeatures=6000, fastThreshold=12)
        self.kp, self.desc = self.orb.detectAndCompute(self.gray, None)
        self.lab = cv2.cvtColor(cv2.GaussianBlur(self.image, (5, 5), 0), cv2.COLOR_BGR2LAB)
        k = 2 * s.shift_tolerance + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        # min / max envelope of the golden photo: small shifts stay inside it
        self.lab_max = cv2.dilate(self.lab, kernel)
        self.lab_min = cv2.erode(self.lab, kernel)


def _feature_gray(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


def load_golden(board: str, s: Settings) -> list[GoldenView]:
    folder = ROOT / "golden" / board
    if not folder.exists():
        return []
    paths = sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    return [GoldenView(p, s) for p in paths]


def align(test_work: np.ndarray, gv: GoldenView, s: Settings):
    """Return (homography test->golden, number of inlier matches)."""
    if gv.desc is None or len(gv.kp) < 10:
        return None, 0
    gray = _feature_gray(test_work)
    kp, desc = gv.orb.detectAndCompute(gray, None)
    if desc is None or len(kp) < 10:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(desc, gv.desc, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
    if len(good) < 10:
        return None, len(good)
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([gv.kp[m.trainIdx].pt for m in good])
    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    if H is None:
        return None, 0
    return H, int(mask.sum())


def _colour_match(test_lab: np.ndarray, ref_lab: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Match the mean / spread of each LAB channel to the golden photo (lighting changes)."""
    out = np.empty_like(test_lab)
    for c in range(3):
        t_mean, t_std = cv2.meanStdDev(test_lab[..., c], mask=valid)
        r_mean, r_std = cv2.meanStdDev(ref_lab[..., c], mask=valid)
        gain = float(r_std[0, 0]) / max(float(t_std[0, 0]), 1e-3)
        gain = float(np.clip(gain, 0.6, 1.6))
        bias = float(r_mean[0, 0]) - gain * float(t_mean[0, 0])
        out[..., c] = cv2.convertScaleAbs(test_lab[..., c], alpha=gain, beta=bias)
    return out


def _region_hint(test_bgr, gold_bgr, region_mask, area, perimeter, img_area) -> str:
    """Best guess at what an anomaly is, from how its colours changed."""
    def fractions(bgr):
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        h, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        m = region_mask > 0
        metal = ((sat < 70) & (val > 150))[m].mean()          # bright grey = solder / tin
        dark = (val < 60)[m].mean()                            # black = IC / part body
        return metal, dark

    metal_t, dark_t = fractions(test_bgr)
    metal_g, dark_g = fractions(gold_bgr)
    d_metal, d_dark = metal_t - metal_g, dark_t - dark_g
    circular = perimeter > 0 and 4 * np.pi * area / perimeter ** 2 > 0.6
    small = area < 0.0008 * img_area

    if d_dark < -0.30:
        return "missing_component?"
    if d_dark > 0.30:
        return "component_shift or extra part?"
    if d_metal > 0.20:
        if small and circular and metal_g < 0.15:   # new solder on plain board = loose ball
            return "solder_ball?"
        return "solder_bridge or excess_solder?"
    if d_metal < -0.20:
        if area > 0.0025 * img_area:          # a whole part's worth of shiny metal is gone
            return "missing_component?"
        return "insufficient_solder or lifted_lead?"
    return "changed area: check shift, polarity, cold joint"


def _merge_nearby(stats: np.ndarray, gap: int, min_keep: float):
    """Join changed areas that nearly touch (e.g. a missing part's body and its pads)."""
    groups = [[int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 0] + stats[i, 2]),
               int(stats[i, 1] + stats[i, 3]), int(stats[i, 4]), [i]] for i in range(1, len(stats))
              if stats[i, 4] >= min_keep]
    groups = sorted(groups, key=lambda g: -g[4])[:300]      # ignore specks
    merged = True
    while merged:
        merged = False
        for a in range(len(groups)):
            for b in range(a + 1, len(groups)):
                A, B = groups[a], groups[b]
                if A[0] - gap <= B[2] and B[0] - gap <= A[2] and A[1] - gap <= B[3] and B[1] - gap <= A[3]:
                    groups[a] = [min(A[0], B[0]), min(A[1], B[1]), max(A[2], B[2]), max(A[3], B[3]),
                                 A[4] + B[4], A[5] + B[5]]
                    del groups[b]
                    merged = True
                    break
            if merged:
                break
    return [(g[0], g[1], g[2] - g[0], g[3] - g[1], g[4], g[5]) for g in groups]


def golden_compare(original: np.ndarray, golden: list[GoldenView], s: Settings, result: ViewResult):
    """Fill result.detections with anomalies. Returns a heat-map image or None."""
    test_work, scale = resize_to_width(original, s.work_width)

    best = (None, 0, None)
    for gv in golden:
        H, inliers = align(test_work, gv, s)
        if inliers > best[1]:
            best = (H, inliers, gv)
    H, inliers, gv = best
    result.inliers = inliers
    if H is None or inliers < s.min_inliers:
        result.problems.append(
            f"Could not match this photo to any golden photo ({inliers} matches). "
            "Take the photo from the same position / magnification as the golden photos.")
        return None
    result.golden_view = f"{gv.path.parent.name}/{gv.path.name}"

    gh, gw = gv.image.shape[:2]
    warped = cv2.warpPerspective(test_work, H, (gw, gh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(test_work.shape[:2], 255, np.uint8), H, (gw, gh),
                                flags=cv2.INTER_NEAREST)
    valid = cv2.erode(valid, np.ones((2 * s.border_ignore + 1,) * 2, np.uint8))
    if cv2.countNonZero(valid) < 0.3 * gw * gh:
        result.problems.append("Photo only partly overlaps the golden photo; move closer to the golden position.")
        return None

    test_lab = cv2.cvtColor(cv2.GaussianBlur(warped, (5, 5), 0), cv2.COLOR_BGR2LAB)
    test_lab = _colour_match(test_lab, gv.lab, valid)

    # How far each pixel falls outside the golden min/max envelope (per channel)
    over = cv2.subtract(test_lab, gv.lab_max)
    under = cv2.subtract(gv.lab_min, test_lab)
    d = cv2.add(over, under)
    dl, da, db = cv2.split(d)
    diff = cv2.add(cv2.addWeighted(dl, 0.5, da, 1.0, 0), db)   # lightness counts half
    diff = cv2.bitwise_and(diff, diff, mask=valid)

    _, binary = cv2.threshold(diff, s.diff_threshold, 255, cv2.THRESH_BINARY)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

    img_area = gw * gh
    min_area = s.min_area_frac * img_area
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    H_inv = np.linalg.inv(H)
    found = []
    for x, y, w, h, area, members in _merge_nearby(stats, gap=max(6, gw // 200), min_keep=min_area / 4):
        if area < min_area:
            continue
        region = np.isin(labels[y:y + h, x:x + w], members).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perimeter = cv2.arcLength(max(contours, key=cv2.contourArea), True) if contours else 0
        hint = _region_hint(warped[y:y + h, x:x + w], gv.image[y:y + h, x:x + w],
                            region, area, perimeter, img_area)
        strength = float(diff[y:y + h, x:x + w][region > 0].mean()) / 255.0
        # map the box from golden coordinates back to the original photo
        corners = np.float32([[x, y], [x + w, y], [x, y + h], [x + w, y + h]]).reshape(-1, 1, 2)
        back = cv2.perspectiveTransform(corners, H_inv).reshape(-1, 2) / scale
        x0, y0 = np.floor(back.min(axis=0)).astype(int)
        x1, y1 = np.ceil(back.max(axis=0)).astype(int)
        oh, ow = original.shape[:2]
        x0, y0 = max(0, x0 - 4), max(0, y0 - 4)
        x1, y1 = min(ow - 1, x1 + 4), min(oh - 1, y1 + 4)
        found.append((strength * area, Detection("golden", "anomaly", round(min(1.0, strength * 3), 3),
                                                 (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), hint)))
    found.sort(key=lambda t: -t[0])
    result.detections += [d for _, d in found[: s.max_anomalies_per_view]]

    heat = cv2.applyColorMap(cv2.convertScaleAbs(diff, alpha=3.0), cv2.COLORMAP_JET)
    return cv2.addWeighted(gv.image, 0.5, heat, 0.5, 0)


# --------------------------------------------------------------------------
# Trained YOLO model
# --------------------------------------------------------------------------
class ModelDetector:
    def __init__(self, weights: Path, s: Settings):
        try:
            from ultralytics import YOLO
        except ImportError:
            raise SystemExit("The model needs ultralytics: pip install ultralytics")
        self.model = YOLO(str(weights))
        self.s = s
        self.device = "cpu"
        try:
            import torch
            if torch.backends.mps.is_available():
                self.device = "mps"          # Apple GPU on M1 / M2 / M3
            elif torch.cuda.is_available():
                self.device = "0"
        except Exception:
            pass
        if str(weights).endswith((".mlpackage", ".mlmodel")):
            self.device = None               # Core ML picks the Neural Engine itself

    def detect(self, original: np.ndarray, result: ViewResult) -> None:
        kwargs = dict(conf=self.s.yolo_conf, imgsz=self.s.yolo_imgsz, verbose=False)
        if self.device:
            kwargs["device"] = self.device
        r = self.model.predict(original, **kwargs)[0]
        names = r.names
        for b in r.boxes:
            x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
            result.detections.append(Detection(
                "model", names[int(b.cls)], round(float(b.conf), 3), (x0, y0, x1 - x0, y1 - y0)))


# --------------------------------------------------------------------------
# Drawing and reports
# --------------------------------------------------------------------------
VERDICT_COLOURS = {"PASS": (60, 170, 60), "FAIL": (40, 40, 220), "CHECK": (0, 170, 230)}


def annotate(original: np.ndarray, result: ViewResult) -> np.ndarray:
    img = original.copy()
    t = max(2, img.shape[1] // 600)
    fs = max(0.5, img.shape[1] / 2400)
    for k, d in enumerate(result.detections, 1):
        x, y, w, h = d.box
        colour = (0, 0, 255) if d.source == "model" else (0, 140, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), colour, t)
        text = f"{k}. {d.label} {d.score:.2f}" if d.source == "model" else f"{k}. {d.hint}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y - 6 if y - th - 10 > 0 else y + h + th + 6
        cv2.rectangle(img, (x, ty - th - 4), (x + tw + 6, ty + 4), colour, -1)
        cv2.putText(img, text, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    banner_h = int(48 * fs * 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], banner_h), VERDICT_COLOURS[result.verdict], -1)
    cv2.putText(img, f"View {result.index}: {result.verdict}   ({len(result.detections)} finding(s))",
                (12, int(banner_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.6, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def write_reports(out_dir: Path, board: str, views: list[ViewResult], board_verdict: str,
                  used: list[str]) -> Path:
    stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary = {
        "board": board, "time": stamp, "verdict": board_verdict, "detectors": used,
        "views": [{**asdict(v), "detections": [asdict(d) for d in v.detections]} for v in views],
    }
    (out_dir / "report.json").write_text(json.dumps(summary, indent=2))

    with open(out_dir / "report.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["board", "time", "view", "photo", "view_verdict", "finding", "source",
                     "label", "hint", "score", "x", "y", "w", "h"])
        for v in views:
            if not v.detections:
                wr.writerow([board, stamp, v.index, Path(v.image_path).name, v.verdict, "", "", "", "",
                             "", "", "", "", ""])
            for k, d in enumerate(v.detections, 1):
                wr.writerow([board, stamp, v.index, Path(v.image_path).name, v.verdict, k, d.source,
                             d.label, d.hint, d.score, *d.box])

    cards = []
    for v in views:
        rows = "".join(
            f"<tr><td>{k}</td><td>{html.escape(d.label)}</td><td>{html.escape(d.hint)}</td>"
            f"<td>{d.source}</td><td>{d.score:.2f}</td></tr>"
            for k, d in enumerate(v.detections, 1)) or "<tr><td colspan=5>No findings</td></tr>"
        probs = "".join(f"<li>{html.escape(p)}</li>" for p in v.problems)
        heat = (f'<a href="{Path(v.heatmap_path).name}">difference heat-map</a>' if v.heatmap_path else "")
        cards.append(f"""
<section class="card">
  <h2>View {v.index} <span class="v {v.verdict}">{v.verdict}</span></h2>
  <p class="meta">{html.escape(Path(v.image_path).name)} &middot; sharpness {v.sharpness:.0f}
     &middot; brightness {v.brightness:.0f}
     {f"&middot; matched golden {html.escape(v.golden_view)} ({v.inliers} matches)" if v.golden_view else ""}
     {"&middot; " + heat if heat else ""}</p>
  {f"<ul class='probs'>{probs}</ul>" if probs else ""}
  <a href="{Path(v.annotated_path).name}"><img src="{Path(v.annotated_path).name}" alt="View {v.index}"></a>
  <table><tr><th>#</th><th>Defect</th><th>Hint</th><th>Found by</th><th>Score</th></tr>{rows}</table>
</section>""")

    page = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>AOI report {html.escape(board)} {stamp}</title>
<style>
 body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;margin:24px;background:#f5f6f7;color:#222}}
 h1{{margin:0 0 4px}} .sub{{color:#666;margin-bottom:20px}}
 .v{{padding:3px 12px;border-radius:6px;color:#fff;font-size:.8em}}
 .PASS{{background:#2e9a3c}} .FAIL{{background:#d0312d}} .CHECK{{background:#e69500}}
 .card{{background:#fff;border-radius:10px;padding:16px 20px;margin-bottom:20px;box-shadow:0 1px 3px #0002}}
 .card img{{max-width:100%;border-radius:6px}} .meta{{color:#666;font-size:.9em}}
 table{{border-collapse:collapse;width:100%;margin-top:10px}} td,th{{border-bottom:1px solid #ddd;padding:6px;text-align:left}}
 .probs{{color:#b36b00}}
</style></head><body>
<h1>Board {html.escape(board)} <span class="v {board_verdict}">{board_verdict}</span></h1>
<div class="sub">{stamp} &middot; {len(views)} photo(s) &middot; detectors: {", ".join(used)}</div>
{"".join(cards)}
<p class="meta">Orange boxes: differences from the golden board (the hint is a best guess; an operator
confirms). Red boxes: defects named by the trained model.</p>
</body></html>"""
    path = out_dir / "report.html"
    path.write_text(page)
    return path


# --------------------------------------------------------------------------
# Inspection
# --------------------------------------------------------------------------
def inspect_board(board: str, images: list[Path], s: Settings, model_path: Path | None,
                  out_root: Path, open_report: bool = True) -> str:
    if not images:
        raise SystemExit("No photos to inspect.")
    if not 4 <= len(images) <= 6:
        print(f"[note] {len(images)} photo(s) given; 4-6 per board is recommended.")

    golden = load_golden(board, s)
    model = None
    if model_path:
        if not Path(model_path).exists():
            raise SystemExit(f"Model not found: {model_path}")
        model = ModelDetector(Path(model_path), s)
    else:
        default = ROOT / "models" / f"{board}.pt"
        if default.exists():
            model = ModelDetector(default, s)
            model_path = default

    used = []
    if golden:
        used.append(f"golden comparison ({len(golden)} reference photos)")
    if model:
        used.append(f"YOLO model ({Path(model_path).name})")
    if not used:
        raise SystemExit(
            f"Nothing to compare with for board '{board}'. Either save golden photos first:\n"
            f"  python pcb_aoi.py golden --board {board} --capture --camera 1\n"
            f"or give a trained model with --model path/to/best.pt")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / f"{board}_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Inspecting board {board}: {len(images)} photo(s) using {', '.join(used)}")

    views: list[ViewResult] = []
    for i, path in enumerate(images, 1):
        t0 = time.time()
        original = read_image(path)
        v = ViewResult(index=i, image_path=str(path))
        v.problems, v.sharpness, v.brightness = quality_problems(original, s)

        heat = None
        if golden:
            heat = golden_compare(original, golden, s, v)
        if model:
            model.detect(original, v)

        if v.detections:
            v.verdict = "FAIL"
        elif v.problems:
            v.verdict = "CHECK"
        else:
            v.verdict = "PASS"

        ann_path = out_dir / f"view_{i:02d}_annotated.jpg"
        cv2.imwrite(str(ann_path), annotate(original, v), [cv2.IMWRITE_JPEG_QUALITY, 90])
        v.annotated_path = str(ann_path)
        if heat is not None:
            hp = out_dir / f"view_{i:02d}_heatmap.jpg"
            cv2.imwrite(str(hp), heat, [cv2.IMWRITE_JPEG_QUALITY, 85])
            v.heatmap_path = str(hp)
        shutil.copy2(path, out_dir / f"view_{i:02d}_original{path.suffix.lower()}")
        views.append(v)

        print(f"  view {i} {path.name:<28} {v.verdict:<5} {len(v.detections)} finding(s)  "
              f"[{time.time() - t0:.1f}s]")
        for k, d in enumerate(v.detections, 1):
            name = d.label if d.source == "model" else f"anomaly - {d.hint}"
            print(f"      {k}. {name}  (score {d.score:.2f}, box {d.box})")
        for p in v.problems:
            print(f"      ! {p}")

    if any(v.verdict == "FAIL" for v in views):
        verdict = "FAIL"
    elif any(v.verdict == "CHECK" for v in views):
        verdict = "CHECK"
    else:
        verdict = "PASS"

    report = write_reports(out_dir, board, views, verdict, used)
    print(f"\nBOARD {board}: {verdict}")
    print(f"Report: {report}")
    if open_report:
        webbrowser.open(report.resolve().as_uri())
    return verdict


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_model(data: Path, epochs: int, imgsz: int, base: str, batch: int, board: str | None,
                export_coreml: bool) -> None:
    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        raise SystemExit("Training needs ultralytics: pip install ultralytics")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    print(f"Training {base} on {data} with device={device}")
    model = YOLO(base)
    model.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
                project=str(ROOT / "runs"), name="aoi", exist_ok=True, patience=40,
                # light augmentation that suits microscope photos
                degrees=5, translate=0.05, scale=0.2, fliplr=0.5, flipud=0.5,
                hsv_h=0.01, hsv_s=0.4, hsv_v=0.3, mosaic=0.5)
    best = ROOT / "runs" / "aoi" / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(data), imgsz=imgsz, device=device, split="val")
    print(f"Validation mAP50: {metrics.box.map50:.3f}   mAP50-95: {metrics.box.map:.3f}")
    if board:
        (ROOT / "models").mkdir(exist_ok=True)
        shutil.copy2(best, ROOT / "models" / f"{board}.pt")
        print(f"Saved as models/{board}.pt (used automatically when inspecting {board})")
    if export_coreml:
        path = YOLO(str(best)).export(format="coreml", imgsz=imgsz, nms=True)
        print(f"Core ML model: {path}")


# --------------------------------------------------------------------------
# Label Studio import
# --------------------------------------------------------------------------
_LS_HASH = re.compile(r"^[0-9a-f]{8}-")          # Label Studio puts "1a2b3c4d-" before file names


def original_name(name: str) -> str:
    """'1a2b3c4d-FC_top_2026-12-11_0001.jpg' -> 'FC_top_2026-12-11_0001.jpg'"""
    return _LS_HASH.sub("", name)


def session_key(name: str) -> str:
    """Photos from one capture session share a key: board_side_date (the number is dropped)."""
    stem = Path(original_name(name)).stem
    return re.sub(r"[_-]?\d+$", "", stem) or stem


def open_export(export: Path) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Accept the exported .zip or its unzipped folder; return the folder holding labels/."""
    tmp = None
    if export.is_file() and export.suffix.lower() == ".zip":
        tmp = tempfile.TemporaryDirectory()
        with zipfile.ZipFile(export) as z:
            z.extractall(tmp.name)
        export = Path(tmp.name)
    if not export.exists():
        raise SystemExit(f"Export not found: {export}")
    hits = [p.parent for p in export.rglob("labels") if p.is_dir()]
    if not hits:
        raise SystemExit(f"No labels/ folder inside {export}. In Label Studio use Export -> YOLO "
                         f"(or 'YOLO with Images').")
    return hits[0], tmp


def read_export(export: Path, images_dir: Path | None) -> list[tuple[Path, list[str]]]:
    """Return (photo, YOLO label lines with OUR class numbers) for every labelled photo."""
    root, _tmp = open_export(export)
    read_export._keep = _tmp                     # keep the temporary folder alive

    classes_file = root / "classes.txt"
    if not classes_file.exists():
        raise SystemExit(f"classes.txt is missing in {root}")
    ls_classes = [c.strip() for c in classes_file.read_text().splitlines() if c.strip()]
    unknown = [c for c in ls_classes if c not in DEFECT_CLASSES]
    if unknown:
        raise SystemExit(f"Label Studio labels not in DEFECT_CLASSES: {unknown}\n"
                         f"Rename them in Label Studio or add them to DEFECT_CLASSES.")
    remap = {i: DEFECT_CLASSES.index(c) for i, c in enumerate(ls_classes)}

    search = [root / "images"] + ([images_dir] if images_dir else [])
    by_name: dict[str, Path] = {}
    for folder in search:
        if folder.exists():
            for f in folder.rglob("*"):
                if f.suffix.lower() in IMAGE_EXTS:
                    by_name.setdefault(f.stem, f)
                    by_name.setdefault(Path(original_name(f.name)).stem, f)

    items, missing = [], []
    for lab in sorted((root / "labels").glob("*.txt")):
        photo = by_name.get(lab.stem) or by_name.get(Path(original_name(lab.name)).stem)
        if photo is None:
            missing.append(lab.name)
            continue
        lines = []
        for ln in lab.read_text().splitlines():
            parts = ln.split()
            if len(parts) != 5:
                continue
            lines.append(" ".join([str(remap[int(parts[0])])] + parts[1:]))
        items.append((photo, lines))
    if missing:
        print(f"[warn] {len(missing)} label file(s) have no matching photo, e.g. {missing[:3]}.\n"
              f"       Export 'YOLO with Images', or pass --images-dir with your original photos.")
    if not items:
        raise SystemExit("No labelled photos found.")
    return items


def split_by_session(items, val: float, test: float, seed: int) -> dict[str, list]:
    """Whole capture sessions go to one split, so near-identical photos never sit on both sides."""
    rnd = random.Random(seed)
    boards: dict[str, dict[str, list]] = {}
    for it in items:
        key = session_key(it[0].name)
        boards.setdefault(key.split("_")[0], {}).setdefault(key, []).append(it)

    out = {"train": [], "val": [], "test": []}
    for board, sessions in sorted(boards.items()):
        keys = sorted(sessions)
        rnd.shuffle(keys)
        n = sum(len(v) for v in sessions.values())
        if len(keys) < 3:
            print(f"[warn] board {board}: only {len(keys)} capture session(s), so photos are split "
                  f"one by one. Take photos on more days for an honest test.")
            photos = [it for k in keys for it in sessions[k]]
            rnd.shuffle(photos)
            nt, nv = max(1, round(n * test)), max(1, round(n * val))
            out["test"] += photos[:nt]
            out["val"] += photos[nt:nt + nv]
            out["train"] += photos[nt + nv:]
            continue
        filled = {"test": 0, "val": 0}
        for k in keys:
            if filled["test"] < n * test:
                dest = "test"
            elif filled["val"] < n * val:
                dest = "val"
            else:
                dest = "train"
            out[dest] += sessions[k]
            if dest in filled:
                filled[dest] += len(sessions[k])
    return out


def write_yaml(path: Path, dataset_root: Path) -> None:
    names = "\n".join(f"  {i}: {c}" for i, c in enumerate(DEFECT_CLASSES))
    path.write_text(f"path: {dataset_root.resolve()}\ntrain: images/train\nval: images/val\n"
                    f"test: images/test\nnames:\n{names}\n")


def import_labels(export: Path, out: Path, images_dir: Path | None, val: float, test: float,
                  seed: int, replace: bool) -> Path:
    items = read_export(export, images_dir)
    if out.exists() and any(out.iterdir()):
        if not replace:
            raise SystemExit(f"{out} already has a dataset. Add --replace to rebuild it.")
        shutil.rmtree(out)
    splits = split_by_session(items, val, test, seed)

    counts = {s: [0] * len(DEFECT_CLASSES) for s in splits}
    for split, its in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for photo, lines in its:
            name = original_name(photo.name)
            shutil.copy2(photo, out / "images" / split / name)
            (out / "labels" / split / f"{Path(name).stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""))
            for ln in lines:
                counts[split][int(ln.split()[0])] += 1

    yaml_path = out / "data.yaml"
    write_yaml(yaml_path, out)

    print(f"\nDataset written to {out}")
    print(f"{'defect':<22}{'train':>7}{'val':>7}{'test':>7}")
    for i, c in enumerate(DEFECT_CLASSES):
        row = [counts[s][i] for s in ("train", "val", "test")]
        flag = "   <- need more examples" if row[0] < 200 else ""
        print(f"{c:<22}{row[0]:>7}{row[1]:>7}{row[2]:>7}{flag}")
    good = {s: sum(1 for _, l in its if not l) for s, its in splits.items()}
    print(f"{'photos':<22}" + "".join(f"{len(splits[s]):>7}" for s in ("train", "val", "test")))
    print(f"{'  of which defect-free':<22}" + "".join(f"{good[s]:>7}" for s in ("train", "val", "test")))
    print(f"\nNext: python pcb_aoi.py train --data {yaml_path}")
    return yaml_path


# --------------------------------------------------------------------------
# Evaluation on labelled photos
# --------------------------------------------------------------------------
def _iou(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _truth_boxes(label_file: Path, w: int, h: int) -> list[tuple[int, tuple]]:
    boxes = []
    if label_file.exists():
        for ln in label_file.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                c, xc, yc, bw, bh = int(p[0]), *map(float, p[1:])
                boxes.append((c, ((xc - bw / 2) * w, (yc - bh / 2) * h, (xc + bw / 2) * w, (yc + bh / 2) * h)))
    return boxes


def evaluate(model_path: Path, data: Path | None, split: str, export: Path | None,
             images_dir: Path | None, s: Settings, out_root: Path, iou_needed: float) -> None:
    try:
        from ultralytics import YOLO
        import torch
    except ImportError:
        raise SystemExit("Evaluation needs ultralytics: pip install ultralytics")
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")

    # 1. Where are the labelled photos?
    tmp = None
    if export:                                   # new photos labelled in Label Studio
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        items = read_export(export, images_dir)
        (root / "images" / "test").mkdir(parents=True)
        (root / "labels" / "test").mkdir(parents=True)
        for photo, lines in items:
            name = original_name(photo.name)
            shutil.copy2(photo, root / "images" / "test" / name)
            (root / "labels" / "test" / f"{Path(name).stem}.txt").write_text("\n".join(lines))
        data = root / "data.yaml"
        write_yaml(data, root)
        split, source = "test", f"new photos from {export}"
    else:
        if data is None or not data.exists():
            raise SystemExit("Give --data dataset/data.yaml or --export <new Label Studio export>")
        root = data.parent
        source = f"'{split}' photos of {data}"
    img_dir = root / "images" / split
    photos = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not photos:
        raise SystemExit(f"No photos in {img_dir}")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = out_root / f"eval_{stamp}"
    (out_dir / "photos").mkdir(parents=True)
    model = YOLO(str(model_path))
    model_names = list(model.names.values()) if isinstance(model.names, dict) else list(model.names)
    if model_names != DEFECT_CLASSES:
        print(f"[warn] the model's classes differ from DEFECT_CLASSES: {model_names}")
    print(f"Evaluating {model_path.name} on {len(photos)} {source} (device={device})\n")

    # 2. Standard detection scores from Ultralytics (mAP)
    m = model.val(data=str(data), split=split, imgsz=s.yolo_imgsz, device=device, plots=True,
                  project=str(out_dir), name="ultralytics", verbose=False)

    # 3. Our own check, at the confidence the inspection really uses
    nc = len(DEFECT_CLASSES)
    tp, fp, fn = [0] * nc, [0] * nc, [0] * nc
    photo_tp = photo_fp = photo_fn = photo_tn = 0
    rows = []
    for photo in photos:
        img = read_image(photo)
        h, w = img.shape[:2]
        truth = _truth_boxes(root / "labels" / split / f"{photo.stem}.txt", w, h)
        r = model.predict(img, conf=s.yolo_conf, imgsz=s.yolo_imgsz, device=device, verbose=False)[0]
        preds = [(int(b.cls), tuple(b.xyxy[0].tolist()), float(b.conf)) for b in r.boxes]

        used = set()
        matched_truth = set()
        for pi, (pc, pbox, _) in sorted(enumerate(preds), key=lambda t: -t[1][2]):
            best, best_iou = None, iou_needed
            for ti, (tc, tbox) in enumerate(truth):
                if ti in matched_truth or tc != pc:
                    continue
                v = _iou(pbox, tbox)
                if v >= best_iou:
                    best, best_iou = ti, v
            if best is None:
                fp[pc] += 1
            else:
                tp[pc] += 1
                matched_truth.add(best)
                used.add(pi)
        for ti, (tc, _) in enumerate(truth):
            if ti not in matched_truth:
                fn[tc] += 1

        has_defect, flagged = bool(truth), bool(preds)
        photo_tp += has_defect and flagged
        photo_fn += has_defect and not flagged
        photo_fp += flagged and not has_defect
        photo_tn += not has_defect and not flagged
        result = ("correct" if has_defect == flagged else
                  "MISSED DEFECT" if has_defect else "false alarm")
        rows.append([photo.name, len(truth), len(preds), "FAIL" if has_defect else "PASS",
                     "FAIL" if flagged else "PASS", result])

        # marked-up photo: green = your label, red = model
        vis = img.copy()
        t = max(2, w // 600)
        for tc, (x1, y1, x2, y2) in truth:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (60, 200, 60), t)
        for pc, (x1, y1, x2, y2), conf in preds:
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (40, 40, 230), t)
            cv2.putText(vis, f"{DEFECT_CLASSES[pc]} {conf:.2f}", (int(x1), max(15, int(y1) - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.5, w / 2400), (40, 40, 230), 2, cv2.LINE_AA)
        cv2.imwrite(str(out_dir / "photos" / f"{photo.stem}_{result.replace(' ', '_')}.jpg"), vis,
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    # 4. Print and save
    def pct(a, b):
        return f"{100 * a / b:5.1f}%" if b else "   - "

    print(f"\n{'defect':<22}{'found':>7}{'missed':>8}{'false':>7}{'recall':>9}{'precision':>11}{'mAP50':>8}")
    per_class_map = {int(c): float(v) for c, v in zip(m.box.ap_class_index, m.box.ap50)} \
        if hasattr(m.box, "ap_class_index") else {}
    csv_rows = []
    for i, c in enumerate(DEFECT_CLASSES):
        n_true = tp[i] + fn[i]
        if n_true == 0 and fp[i] == 0:
            continue
        mp = per_class_map.get(i)
        print(f"{c:<22}{tp[i]:>7}{fn[i]:>8}{fp[i]:>7}{pct(tp[i], n_true):>9}{pct(tp[i], tp[i] + fp[i]):>11}"
              f"{(f'{mp:.3f}' if mp is not None else '-'):>8}")
        csv_rows.append([c, tp[i], fn[i], fp[i], n_true, mp])
    T, F, N = sum(tp), sum(fp), sum(fn)
    print(f"{'ALL DEFECTS':<22}{T:>7}{N:>8}{F:>7}{pct(T, T + N):>9}{pct(T, T + F):>11}{m.box.map50:>8.3f}")

    n_photos = len(photos)
    defect_photos = photo_tp + photo_fn
    good_photos = photo_tn + photo_fp
    print(f"\nPhoto-level PASS / FAIL (confidence >= {s.yolo_conf}):")
    print(f"  accuracy            {pct(photo_tp + photo_tn, n_photos)}   ({photo_tp + photo_tn} of {n_photos} photos right)")
    print(f"  defects caught      {pct(photo_tp, defect_photos)}   of {defect_photos} defective photos")
    print(f"  escape rate         {pct(photo_fn, defect_photos)}   defective photos called PASS  <- keep this lowest")
    print(f"  false-call rate     {pct(photo_fp, good_photos)}   of {good_photos} good photos called FAIL")
    print(f"  mAP50 {m.box.map50:.3f}   mAP50-95 {m.box.map:.3f}")

    with open(out_dir / "per_photo.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["photo", "labelled_defects", "model_defects", "truth", "model", "result"])
        wr.writerows(rows)
    with open(out_dir / "per_defect.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["defect", "found", "missed", "false", "labelled", "mAP50"])
        wr.writerows(csv_rows)
    (out_dir / "summary.json").write_text(json.dumps({
        "model": str(model_path), "source": source, "photos": n_photos, "confidence": s.yolo_conf,
        "photo_accuracy": (photo_tp + photo_tn) / n_photos,
        "escape_rate": photo_fn / defect_photos if defect_photos else None,
        "false_call_rate": photo_fp / good_photos if good_photos else None,
        "box_recall": T / (T + N) if T + N else None, "box_precision": T / (T + F) if T + F else None,
        "map50": float(m.box.map50), "map50_95": float(m.box.map)}, indent=2))
    print(f"\nResults: {out_dir}  (photos/ has green = your labels, red = model; "
          f"ultralytics/ has the confusion matrix)")
    if tmp:
        tmp.cleanup()


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="PCB solder-joint AOI with a USB microscope",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--config", type=Path, default=ROOT / "aoi_config.json", help="settings file")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("cameras", help="list cameras")

    g = sub.add_parser("golden", help="save known-good reference photos for a board")
    g.add_argument("--board", required=True, help="short board name, e.g. FC, GNSS, PWR")
    g.add_argument("--images", nargs="+", help="existing photos (or a folder) of a good board")
    g.add_argument("--capture", action="store_true", help="take the photos now with the camera")
    g.add_argument("--camera", type=int, default=1)
    g.add_argument("--count", type=int, default=6)
    g.add_argument("--replace", action="store_true", help="delete old golden photos first")

    c = sub.add_parser("capture", help="take photos with a live preview")
    c.add_argument("--board", required=True)
    c.add_argument("--camera", type=int, default=1)
    c.add_argument("--count", type=int, default=6)
    c.add_argument("--out", type=Path, default=ROOT / "photos")

    i = sub.add_parser("inspect", help="inspect photos already on disk")
    i.add_argument("--board", required=True)
    i.add_argument("--images", nargs="+", required=True, help="4-6 photos or a folder")
    i.add_argument("--model", type=Path, help="trained YOLO weights (.pt or .mlpackage)")
    i.add_argument("--out", type=Path, default=ROOT / "results")
    i.add_argument("--no-open", action="store_true", help="don't open the report in the browser")

    r = sub.add_parser("run", help="capture and inspect one board")
    r.add_argument("--board", required=True)
    r.add_argument("--camera", type=int, default=1)
    r.add_argument("--count", type=int, default=6)
    r.add_argument("--model", type=Path)
    r.add_argument("--out", type=Path, default=ROOT / "results")
    r.add_argument("--no-open", action="store_true")

    t = sub.add_parser("train", help="train the YOLO defect model")
    t.add_argument("--data", type=Path, default=ROOT / "data.yaml")
    t.add_argument("--epochs", type=int, default=150)
    t.add_argument("--imgsz", type=int, default=1280)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--base", default="yolo11s.pt", help="starting weights (yolo11n.pt is faster)")
    t.add_argument("--board", help="also save the result as models/<board>.pt")
    t.add_argument("--coreml", action="store_true", help="also export a Core ML model")

    li = sub.add_parser("import-labels", help="Label Studio YOLO export -> dataset/ + data.yaml")
    li.add_argument("--export", type=Path, required=True, help="the exported .zip or its unzipped folder")
    li.add_argument("--images-dir", type=Path, help="your original photos, if the export has no images/")
    li.add_argument("--out", type=Path, default=ROOT / "dataset")
    li.add_argument("--val", type=float, default=0.15)
    li.add_argument("--test", type=float, default=0.15)
    li.add_argument("--seed", type=int, default=42)
    li.add_argument("--replace", action="store_true", help="rebuild an existing dataset/")

    e = sub.add_parser("evaluate", help="accuracy on labelled photos the model has not trained on")
    e.add_argument("--model", type=Path, required=True, help="e.g. models/FC.pt or runs/aoi/weights/best.pt")
    e.add_argument("--data", type=Path, default=ROOT / "dataset" / "data.yaml")
    e.add_argument("--split", default="test", choices=["test", "val"])
    e.add_argument("--export", type=Path, help="a NEW Label Studio export (zip or folder) to test on")
    e.add_argument("--images-dir", type=Path, help="original photos, if that export has no images/")
    e.add_argument("--iou", type=float, default=0.5, help="box overlap needed to count as found")
    e.add_argument("--out", type=Path, default=ROOT / "results")

    a = ap.parse_args()
    s = Settings.load(a.config)

    if a.cmd == "cameras":
        list_cameras()

    elif a.cmd == "golden":
        folder = ROOT / "golden" / a.board
        if a.replace and folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if a.capture:
            paths = capture_photos(a.camera, a.count, folder, "view_new", s)
        elif a.images:
            paths = list_images(a.images)
        else:
            raise SystemExit("Give --images or --capture")
        start = len([f for f in folder.iterdir() if f.name.startswith("view_") and not f.name.startswith("view_new")])
        for k, p in enumerate(paths, start + 1):
            img = read_image(p)
            problems, sharp, _ = quality_problems(img, s)
            dest = folder / f"view_{k:02d}.jpg"
            cv2.imwrite(str(dest), img, [cv2.IMWRITE_JPEG_QUALITY, s.jpeg_quality])
            if p.parent == folder and p.name.startswith("view_new"):
                p.unlink()
            print(f"  saved {dest.name}  sharpness {sharp:.0f}" + (f"  ! {'; '.join(problems)}" if problems else ""))
        print(f"Golden photos for {a.board}: {folder}")

    elif a.cmd == "capture":
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_photos(a.camera, a.count, a.out / f"{a.board}_{stamp}", a.board, s)

    elif a.cmd == "inspect":
        inspect_board(a.board, list_images(a.images), s, a.model, a.out, not a.no_open)

    elif a.cmd == "run":
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        photos = capture_photos(a.camera, a.count, ROOT / "photos" / f"{a.board}_{stamp}", a.board, s)
        if photos:
            inspect_board(a.board, photos, s, a.model, a.out, not a.no_open)

    elif a.cmd == "train":
        train_model(a.data, a.epochs, a.imgsz, a.base, a.batch, a.board, a.coreml)

    elif a.cmd == "import-labels":
        import_labels(a.export, a.out, a.images_dir, a.val, a.test, a.seed, a.replace)

    elif a.cmd == "evaluate":
        evaluate(a.model, None if a.export else a.data, a.split, a.export, a.images_dir, s, a.out, a.iou)


if __name__ == "__main__":
    main()
