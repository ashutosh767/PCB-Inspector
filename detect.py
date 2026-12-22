#!/usr/bin/env python3
"""
detect.py - check microscope photos with your trained model: PASS (0 defects) or FAIL (1 or more).

    python detect.py photo.jpg                 # one photo
    python detect.py some_folder/              # every photo in a folder
    python detect.py some_folder/ --conf 0.25  # more sensitive (more boxes, more false alarms)

For every photo it prints PASS / FAIL, saves the photo with the defects boxed in results/, and
writes results/results.csv. Phone screenshots with black bars are trimmed automatically.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
COLOURS = [(60, 60, 235), (0, 140, 255), (0, 200, 255), (180, 120, 40), (220, 60, 220),
           (60, 180, 60), (200, 200, 0), (255, 120, 120), (120, 120, 255), (0, 90, 200)]


def trim_borders(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    def keep(axis):
        mean, std = g.mean(axis=axis), g.std(axis=axis)
        idx = np.where(((mean > 18) & (mean < 245)) | (std > 12))[0]
        return (idx.min(), idx.max() + 1) if len(idx) else (0, g.shape[1 - axis])
    y0, y1 = keep(1)
    x0, x1 = keep(0)
    H, W = g.shape
    if (y1 - y0) * (x1 - x0) > 0.96 * H * W or y1 - y0 < 100 or x1 - x0 < 100:
        return img
    return img[y0:y1, x0:x1].copy()


def photos(paths: list[str]) -> list[Path]:
    out = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        elif p.suffix.lower() in IMAGE_EXTS and p.exists():
            out.append(p)
        else:
            print(f"[skip] not a photo: {p}")
    return out


def draw(img, boxes, verdict):
    out = img.copy()
    H, W = out.shape[:2]
    t = max(2, W // 500)
    fs = max(0.6, W / 1800)
    for k, (name, cls, conf, (x0, y0, x1, y1)) in enumerate(boxes, 1):
        col = COLOURS[cls % len(COLOURS)]
        cv2.rectangle(out, (x0 - 3, y0 - 3), (x1 + 3, y1 + 3), col, t)
        text = f"{k} {name.replace('_', ' ')} {conf:.0%}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
        ty = y0 - 8 if y0 - th - 14 > 0 else y1 + th + 10
        cv2.rectangle(out, (x0 - 3, ty - th - 6), (x0 + tw + 6, ty + 6), col, -1)
        cv2.putText(out, text, (x0 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    band = int(48 * fs * 1.6)
    cv2.rectangle(out, (0, 0), (W, band), (50, 160, 50) if verdict == "PASS" else (40, 40, 210), -1)
    cv2.putText(out, f"{verdict}   {len(boxes)} defect(s)", (14, int(band * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                fs * 1.5, (255, 255, 255), 3, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser(description="PASS / FAIL check of microscope photos with the trained model")
    ap.add_argument("photos", nargs="+", help="photos or folders")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "pcb_defects.pt")
    ap.add_argument("--conf", type=float, default=0.35, help="confidence needed to report a defect (0-1)")
    ap.add_argument("--imgsz", type=int, default=1280, help="use the same size as in training")
    ap.add_argument("--out", type=Path, default=ROOT / "results")
    a = ap.parse_args()

    if not a.model.exists():
        sys.exit(f"No trained model at {a.model}. Run train_model.py first.")
    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Install the library first:  pip install ultralytics")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    model = YOLO(str(a.model))
    names = model.names

    files = photos(a.photos)
    if not files:
        sys.exit("No photos to check.")
    out_dir = a.out / dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, n_fail = [], 0
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[skip] cannot read {f.name}")
            continue
        img = trim_borders(img)
        r = model.predict(img, conf=a.conf, imgsz=a.imgsz, device=device, verbose=False)[0]
        boxes = []
        for b in r.boxes:
            x0, y0, x1, y1 = [int(v) for v in b.xyxy[0].tolist()]
            cls = int(b.cls)
            boxes.append((names[cls], cls, float(b.conf), (x0, y0, x1, y1)))
        boxes.sort(key=lambda b: -b[2])
        verdict = "FAIL" if boxes else "PASS"
        n_fail += verdict == "FAIL"
        cv2.imwrite(str(out_dir / f"{f.stem}_{verdict}.jpg"), draw(img, boxes, verdict), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"{verdict}  {f.name}" + "".join(f"\n      {k}. {n.replace('_', ' ')}  {c:.0%}  at {bx}"
                                               for k, (n, _, c, bx) in enumerate(boxes, 1)))
        if not boxes:
            rows.append([f.name, verdict, "", "", "", "", "", ""])
        for n, _, c, (x0, y0, x1, y1) in boxes:
            rows.append([f.name, verdict, n, f"{c:.2f}", x0, y0, x1, y1])
    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["photo", "verdict", "defect", "confidence", "x0", "y0", "x1", "y1"])
        w.writerows(rows)
    print(f"\n{len(files)} photo(s): {len(files) - n_fail} PASS, {n_fail} FAIL")
    print(f"Marked-up photos and results.csv: {out_dir}")


if __name__ == "__main__":
    main()
