#!/usr/bin/env python3
"""
video_to_photos.py - turn a microscope video into many sharp, different photos.

Record a video with the microscope (QuickTime Player > File > New Movie Recording, click the
arrow next to the record button and choose the USB camera), slowly move the board around,
then run:

    python video_to_photos.py board_video.mov FS4
    python video_to_photos.py board_video.mov FS4 --every 0.5 --min-change 12

It keeps only frames that are sharp (not blurred by movement) and clearly different from the
last frame kept, and saves them as photos in photos_from_video/<NAME>/. Check them, then:
    good board:      python add_good_photos.py FS4 photos_from_video/FS4
    defect board:    zip the folder and send it to Claude for labelling
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser(description="Extract sharp, different photos from a microscope video")
    ap.add_argument("video", type=Path)
    ap.add_argument("name", help="board name, e.g. FS4 or DEFECTS1")
    ap.add_argument("--every", type=float, default=0.4, help="look at a frame every N seconds")
    ap.add_argument("--min-change", type=float, default=10.0,
                    help="how different a frame must be from the last one kept (higher = fewer photos)")
    ap.add_argument("--sharp", type=float, default=0.8,
                    help="keep frames at least this fraction as sharp as the frames around them")
    ap.add_argument("--max", type=int, default=300, help="most photos to keep")
    a = ap.parse_args()

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        sys.exit(f"Cannot open {a.video}. Try a .mov or .mp4 file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps * a.every))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    print(f"{a.video.name}: {total / fps:.0f} s at {fps:.0f} fps, looking at every {step}th frame")

    # pass 1: sharpness of the sampled frames, to know what "sharp" means for this video
    frames, scores, idx = [], [], 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                w = min(1280, frame.shape[1])
                small = cv2.resize(frame, (w, round(w * frame.shape[0] / frame.shape[1])), interpolation=cv2.INTER_AREA)
                g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                frames.append(idx)
                scores.append(sharpness(g))
        idx += 1
    if not frames:
        sys.exit("No frames read from the video.")
    # motion blur makes a frame softer than the frames just before and after it; plain areas
    # of the board are soft everywhere, so judge each frame against its neighbours, not the video
    sc = np.array(scores)
    sharp_ok = set()
    for k, f in enumerate(frames):
        near = sc[max(0, k - 4):k + 5]
        if sc[k] >= a.sharp * float(np.percentile(near, 75)):
            sharp_ok.add(f)
    print(f"{len(frames)} frames looked at, {len(sharp_ok)} sharp enough")

    # pass 2: keep sharp frames that differ enough from the last one kept
    out = ROOT / "photos_from_video" / a.name
    out.mkdir(parents=True, exist_ok=True)
    cap.release()
    cap = cv2.VideoCapture(str(a.video))
    last, kept, idx = None, 0, 0
    while kept < a.max:
        ok = cap.grab()
        if not ok:
            break
        if idx in sharp_ok:
            ok, frame = cap.retrieve()
            if ok:
                tiny = cv2.cvtColor(cv2.resize(frame, (160, round(160 * frame.shape[0] / frame.shape[1]))),
                                    cv2.COLOR_BGR2GRAY).astype(np.float32)
                if last is None or float(np.abs(tiny - last).mean()) >= a.min_change:
                    kept += 1
                    cv2.imwrite(str(out / f"{a.name}_video_{kept:04d}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    last = tiny
        idx += 1
    print(f"Saved {kept} photos to {out}")
    if kept < 10:
        print("Few photos: move the board further during the video, or lower --min-change.")


if __name__ == "__main__":
    main()
