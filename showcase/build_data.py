#!/usr/bin/env python3
"""
build_data.py - refresh the numbers on the showcase page from this project.

    env/bin/python showcase/build_data.py

Only reads the project. Writes showcase/data.js.
Run it again after a new training or after editing the datasets.
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import pcb_aoi as aoi  # noqa: E402  (the app's own settings and class list)

IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def datasets():
    batches, boxes = [], Counter()
    for d in sorted(p for p in (ROOT / "datasets").iterdir() if (p / "images").is_dir()):
        photos = good = 0
        c = Counter()
        names = aoi.DEFECT_CLASSES
        if (d / "classes.txt").exists():
            names = [n.strip() for n in (d / "classes.txt").read_text().splitlines() if n.strip()] or names
        for f in (d / "images").iterdir():
            if f.suffix.lower() not in IMAGES:
                continue
            photos += 1
            label = d / "labels" / f"{f.stem}.txt"
            rows = [r.split() for r in label.read_text().splitlines() if r.strip()] if label.exists() else []
            good += label.exists() and not rows
            c.update(names[int(r[0])] for r in rows)
        boxes += c
        batches.append({"name": d.name, "photos": photos, "good": good, "boxes": sum(c.values())})
    return {"batches": batches, "boxes": dict(boxes), "photos": sum(b["photos"] for b in batches),
            "good": sum(b["good"] for b in batches)}


def overlap(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0
    return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)


def app_test(model, s):
    """How many hand-marked defects in the test photos the model finds at the app's own settings."""
    found = total = 0
    for f in sorted((ROOT / "training_data/images/test").iterdir()):
        label = ROOT / "training_data/labels/test" / f"{f.stem}.txt"
        rows = [r.split() for r in label.read_text().splitlines() if r.strip()] if label.exists() else []
        if f.suffix.lower() not in IMAGES or not rows:
            continue
        img = cv2.imread(str(f))
        h, w = img.shape[:2]
        vr = aoi.ViewResult(index=1, image_path="")
        model.detect(img, vr)
        left = [(d.label, (d.box[0] / w, d.box[1] / h, (d.box[0] + d.box[2]) / w, (d.box[1] + d.box[3]) / h))
                for d in vr.detections]
        for r in rows:
            x, y, bw, bh = [float(v) for v in r[1:5]]
            total += 1
            hit = next((d for d in left if d[0] == aoi.DEFECT_CLASSES[int(r[0])] and
                        overlap((x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2), d[1]) >= 0.5), None)
            if hit:
                left.remove(hit)
                found += 1
    print(f"app settings ({s.yolo_imgsz} px, confidence {s.yolo_conf}): found {found} of {total}")
    return {"found": found, "total": total}


def app_scores():
    s = aoi.Settings.load(ROOT / "aoi_config.json")
    model = aoi.ModelDetector(ROOT / "models" / "pcb_defects.pt", s)
    return {"test": app_test(model, s), "conf": s.yolo_conf, "imgsz": s.yolo_imgsz}


def main():
    curve = [round(float(r["metrics/mAP50(B)"]), 4) for r in csv.DictReader((ROOT / "runs/train/results.csv").open())]
    checks = list(csv.DictReader((ROOT / "photos/checks.csv").open()))
    data = {
        "scores": json.loads((ROOT / "models/model_scores.json").read_text()),
        "training": json.loads((ROOT / "models/full_training.json").read_text()),
        "split": {s: sum(f.suffix.lower() in IMAGES for f in (ROOT / "training_data/images" / s).iterdir())
                  for s in ("train", "val", "test")},
        "curve": curve,
        "checks": {"total": len(checks), "fail": sum(c["verdict"] == "FAIL" for c in checks),
                   "median": round(statistics.median(float(c["seconds"]) for c in checks), 2)},
        "data": datasets(),
        "app": app_scores(),
    }
    (HERE / "data.js").write_text("// Made by build_data.py from the project files. Do not edit by hand.\n"
                                  "window.PROJECT = " + json.dumps(data, indent=1) + ";\n")
    print("wrote", HERE / "data.js")


if __name__ == "__main__":
    main()
