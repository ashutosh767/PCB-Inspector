#!/usr/bin/env python3
"""
add_good_photos.py - add photos of a GOOD board (no defects) to the training data.

    python add_good_photos.py FS2 ~/Desktop/FS2_photos/      # folder of photos
    python add_good_photos.py FS1 photo1.jpg photo2.jpg      # or single photos

Copies each photo into datasets/<BOARD>/images/ with an empty label file (empty = no defects),
trims black bars from phone screenshots and skips exact duplicates. Only use it for boards
you have checked: a defect in a "good" photo teaches the model that the defect is normal.
"""

import hashlib
import sys
from datetime import date
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
CLASSES = ["solder_bridge", "insufficient_solder", "excess_solder", "cold_joint", "missing_component",
           "tombstone", "component_shift", "wrong_polarity", "solder_ball", "lifted_lead"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def trim_borders(img):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    def keep(axis):
        mean, std = g.mean(axis=axis), g.std(axis=axis)
        idx = np.where(((mean > 18) & (mean < 245)) | (std > 12))[0]
        return (idx.min(), idx.max() + 1) if len(idx) else (0, g.shape[1 - axis])
    (y0, y1), (x0, x1) = keep(1), keep(0)
    H, W = g.shape
    if (y1 - y0) * (x1 - x0) > 0.96 * H * W or y1 - y0 < 100 or x1 - x0 < 100:
        return img
    return img[y0:y1, x0:x1].copy()


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    board = "".join(c for c in sys.argv[1] if c.isalnum() or c in "-_") or "BOARD"
    files = []
    for p in map(Path, sys.argv[2:]):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS and not f.name.startswith("._"))
        elif p.suffix.lower() in IMAGE_EXTS:
            files.append(p)
    if not files:
        sys.exit("No photos found.")

    folder = ROOT / "datasets" / board
    (folder / "images").mkdir(parents=True, exist_ok=True)
    (folder / "labels").mkdir(parents=True, exist_ok=True)
    if not (folder / "classes.txt").exists():
        (folder / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    seen = {hashlib.md5(f.read_bytes()).hexdigest() for f in (folder / "images").iterdir()}
    n = len(list((folder / "images").iterdir()))
    added = skipped = 0
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"[skip] cannot read {f.name}")
            continue
        ok, buf = cv2.imencode(".jpg", trim_borders(img), [cv2.IMWRITE_JPEG_QUALITY, 95])
        digest = hashlib.md5(buf.tobytes()).hexdigest()
        if digest in seen:
            skipped += 1
            continue
        seen.add(digest)
        n += 1
        name = f"{board}_top_{date.today():%Y-%m-%d}_{n:04d}"
        (folder / "images" / f"{name}.jpg").write_bytes(buf.tobytes())
        (folder / "labels" / f"{name}.txt").write_text("")
        added += 1
    print(f"Added {added} good photo(s) to datasets/{board}/" + (f", skipped {skipped} duplicate(s)" if skipped else ""))
    print(f"datasets/{board} now has {n} photos.")


if __name__ == "__main__":
    main()
