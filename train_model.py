#!/usr/bin/env python3
"""
train_model.py - train a PCB solder-defect detection model on your own labelled photos.

Runs on your Mac (Apple M1/M2/M3 GPU), free and offline.

Folder layout (one folder per board, exactly as Claude sends them):

    pcb_model/
      train_model.py
      detect.py
      datasets/
        FS1/  images/*.jpg   labels/*.txt   classes.txt
        FS2/  images/...     labels/...     classes.txt
        ...

Run:
    python train_model.py                  # train on every board in datasets/
    python train_model.py --epochs 200     # longer training (better, slower)
    python train_model.py --quick          # 20-epoch test run to check that everything works

Result:  models/pcb_defects.pt   (the app picks it up automatically;
          detect.py can use it too)
"""

from __future__ import annotations

import argparse
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CLASSES = ["solder_bridge", "insufficient_solder", "excess_solder", "cold_joint", "missing_component",
           "tombstone", "component_shift", "wrong_polarity", "solder_ball", "lifted_lead"]
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MIN_PER_CLASS = 150          # below this a defect type will be found unreliably


def collect(datasets: Path) -> list[tuple[str, Path, list[str]]]:
    """Return (board, photo, label lines) for every photo, with class numbers mapped to CLASSES."""
    items = []
    for board in sorted(p for p in datasets.iterdir() if p.is_dir()):
        img_dir, lab_dir = board / "images", board / "labels"
        if not img_dir.exists():
            print(f"[skip] {board.name}: no images/ folder")
            continue
        names = CLASSES
        if (board / "classes.txt").exists():
            names = [c.strip() for c in (board / "classes.txt").read_text().splitlines() if c.strip()]
        unknown = [c for c in names if c not in CLASSES]
        if unknown:
            sys.exit(f"{board.name}/classes.txt has unknown defect names: {unknown}")
        remap = {i: CLASSES.index(c) for i, c in enumerate(names)}
        unreviewed = 0
        for photo in sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS):
            lab = lab_dir / f"{photo.stem}.txt"
            lines = []
            if not lab.exists():          # added in the app but not reviewed yet: not a "good board"
                unreviewed += 1
                continue
            if lab.exists():
                for ln in lab.read_text().splitlines():
                    p = ln.split()
                    if len(p) == 5:
                        lines.append(" ".join([str(remap[int(p[0])])] + p[1:]))
            items.append((board.name, photo, lines))
        if unreviewed:
            print(f"[skip] {board.name}: {unreviewed} photo(s) not reviewed yet (open and save them in the app)")
    return items


def split(items, seed: int, val: float, test: float):
    """Same share of good and defective photos in every split, per board."""
    rnd = random.Random(seed)
    out = {"train": [], "val": [], "test": []}
    groups: dict[tuple, list] = {}
    for it in items:
        groups.setdefault((it[0], bool(it[2])), []).append(it)
    for key in sorted(groups):
        g = groups[key]
        rnd.shuffle(g)
        n = len(g)
        nt = round(n * test) if n >= 7 else 0
        nv = round(n * val) if n >= 7 else 0
        out["test"] += g[:nt]
        out["val"] += g[nt:nt + nv]
        out["train"] += g[nt + nv:]
    if not out["val"]:                       # very small data: validate on training photos
        out["val"] = list(out["train"])
    # too few defect photos to hold any back: check on (some of) the training ones instead,
    # so the scores at least show whether the model learned them
    if not any(l for _, _, l in out["val"]):
        out["val"] += [it for it in out["train"] if it[2]]
    return out


def main():
    ap = argparse.ArgumentParser(description="Train the PCB defect model")
    ap.add_argument("--datasets", type=Path, default=ROOT / "datasets")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--imgsz", type=int, default=1280, help="photo size used in training (bigger = finds smaller defects, slower)")
    ap.add_argument("--batch", type=int, default=4, help="lower it (2) if the Mac runs out of memory")
    ap.add_argument("--model", default="yolo11s.pt", help="starting model: yolo11n.pt (fast) or yolo11s.pt (better)")
    ap.add_argument("--quick", action="store_true", help="short test run: 20 epochs at 640 px")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--score", action="store_true",
                    help="measure the current model on the final test photos and show it in the app (no training)")
    ap.add_argument("--resume", action="store_true",
                    help="carry on a training that stopped (out of memory, Mac slept...) from its last saved epoch")
    a = ap.parse_args()
    import datetime as _dt
    started = _dt.datetime.now().isoformat(timespec="seconds")   # dataset edits after this wait for the next training
    if a.quick:
        a.epochs, a.imgsz = 20, 640
    work = ROOT / "training_data"
    info_file = work / "run_info.json"
    if a.resume:
        return resume(a, work, info_file)
    if a.score:
        return score_only(a, work)

    if not a.datasets.exists():
        sys.exit(f"Put the labelled board folders in {a.datasets} first.")
    items = collect(a.datasets)
    if not items:
        sys.exit("No photos found in datasets/.")

    counts = Counter(int(l.split()[0]) for _, _, lines in items for l in lines)
    boards = Counter(b for b, _, _ in items)
    good = sum(1 for _, _, l in items if not l)
    print(f"\nPhotos: {len(items)}  ({good} good, {len(items) - good} with defects)  boards: {dict(boards)}")
    print(f"{'defect':<22}{'examples':>9}")
    for i, c in enumerate(CLASSES):
        flag = "" if counts[i] >= MIN_PER_CLASS else ("   <- none yet" if counts[i] == 0 else "   <- need more")
        print(f"{c:<22}{counts[i]:>9}{flag}")
    if not counts:
        sys.exit("\nThere are no defect boxes yet, only good photos. The model needs photos WITH defects "
                 "(boxed) to learn from. Add labelled defect photos, then run this again.")

    # build the training folder
    if work.exists():
        shutil.rmtree(work)
    parts = split(items, a.seed, 0.15, 0.15)
    for name, its in parts.items():
        (work / "images" / name).mkdir(parents=True)
        (work / "labels" / name).mkdir(parents=True)
        for board, photo, lines in its:
            stem = f"{board}__{photo.stem}"
            shutil.copy2(photo, work / "images" / name / f"{stem}{photo.suffix.lower()}")
            (work / "labels" / name / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    yaml = work / "data.yaml"
    yaml.write_text(f"path: {work.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n"
                    + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(f"\nSplit: {len(parts['train'])} train / {len(parts['val'])} check during training / "
          f"{len(parts['test'])} final test")
    import json
    info_file.write_text(json.dumps({"started": started, "epochs": a.epochs, "imgsz": a.imgsz, "quick": a.quick,
        "checked_photos": sorted(photo.name for board, photo, _ in items if board == "CHECKED"),
        "low": [c for i, c in enumerate(CLASSES) if 0 < counts[i] < MIN_PER_CLASS]}, indent=1))

    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Install the training library first:  pip install ultralytics")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} ({'Mac GPU' if device == 'mps' else device}) - this can take a while...\n")

    model = YOLO(a.model)
    with memory_hint(a):
        model.train(data=str(yaml), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device,
                    project=str(ROOT / "runs"), name="train", exist_ok=True, patience=50, seed=a.seed,
                    # augmentation that suits microscope photos
                    degrees=5, translate=0.05, scale=0.25, fliplr=0.5, flipud=0.5,
                    hsv_h=0.01, hsv_s=0.4, hsv_v=0.35, mosaic=0.7, close_mosaic=10)
    finish(a, yaml, device, started, sorted(photo.name for board, photo, _ in items if board == "CHECKED"),
           any(l for _, _, l in parts["test"]), [c for i, c in enumerate(CLASSES) if 0 < counts[i] < MIN_PER_CLASS])


def finish(a, yaml, device, started, used, fair, low):
    from ultralytics import YOLO
    best = ROOT / "runs" / "train" / "weights" / "best.pt"
    (ROOT / "models").mkdir(exist_ok=True)
    final = ROOT / "models" / "pcb_defects.pt"
    shutil.copy2(best, final)
    full = not a.quick and a.epochs >= 50
    if full:   # the app's Training data page marks these photos as "used in full training"
        import json, datetime
        (ROOT / "models" / "full_training.json").write_text(json.dumps(
            {"time": datetime.datetime.now().isoformat(timespec="seconds"), "started": started, "epochs": a.epochs,
             "imgsz": a.imgsz, "checked_photos": used}, indent=1))
        print(f"Full training: {len(used)} of your checked photos and every dataset edit made before {started[11:16]} "
              "are now part of the model.")
    else:
        print("Quick/short training: your checked photos stay marked 'not trained yet' until a full training.")

    split_name = "test" if fair else "val"
    m = YOLO(str(final)).val(data=str(yaml), split=split_name, imgsz=a.imgsz, device=device, verbose=False)
    save_scores(m, split_name, a.imgsz, final)
    if full:
        move_trained_checked(used, started)
    if fair:
        print("\nResults on the test photos (never used for training):")
    else:
        print("\nResults on photos the model trained on: there are too few defect photos to hold some back\n"
              "for a fair test, so these numbers are OPTIMISTIC. Add more defect photos for real numbers.")
    print(f"  precision {m.box.mp:.2f}   recall {m.box.mr:.2f}   mAP50 {m.box.map50:.2f}")
    print("  precision = how many boxes are real defects; recall = how many real defects were found")
    if low:
        print(f"  Too few examples to be reliable yet: {', '.join(low)}")
    print(f"\nModel saved: {final}")
    print("Next:  python detect.py <photo or folder>")



def save_scores(m, split_name, imgsz, final):
    """Write the model's real scores (photos never used in training) for the app's Model page."""
    import json, datetime
    per = {}
    names = m.names if isinstance(m.names, dict) else dict(enumerate(m.names))
    nt = getattr(m, "nt_per_class", None)
    for k, c in enumerate(getattr(m, "ap_class_index", [])):
        p_, r_, ap50, _ = m.class_result(k)
        per[names[int(c)]] = {"precision": round(float(p_), 4), "recall": round(float(r_), 4), "map50": round(float(ap50), 4),
                              "boxes": int(nt[int(c)]) if nt is not None else None}
    test_dir = ROOT / "training_data" / "images" / split_name
    out = {"source": split_name, "time": datetime.datetime.now().isoformat(timespec="seconds"),
           "model_time": final.stat().st_mtime, "imgsz": imgsz,
           "images": sum(1 for _ in test_dir.iterdir()) if test_dir.exists() else None,
           "precision": round(float(m.box.mp), 4), "recall": round(float(m.box.mr), 4),
           "map50": round(float(m.box.map50), 4), "per_class": per}
    (ROOT / "models" / "model_scores.json").write_text(json.dumps(out, indent=1))
    if per:
        print(f"\n  {'defect':<22}{'boxes':>6}{'precision':>11}{'recall':>8}{'mAP50':>8}")
        for k, v in per.items():
            print(f"  {k:<22}{v['boxes'] if v['boxes'] is not None else '':>6}{v['precision']:>11.2f}{v['recall']:>8.2f}{v['map50']:>8.2f}")


def move_trained_checked(used, started=None):
    """After a full training, photos saved from inspections leave Training data and join Datasets/INSPECTIONS.
    Photos saved while the training was running stay in Training data for the next one."""
    src, dst = ROOT / "datasets" / "CHECKED", ROOT / "datasets" / "INSPECTIONS"
    if not used or not (src / "images").is_dir():
        return
    def names(d):
        f = d / "classes.txt"
        return [c.strip() for c in f.read_text().splitlines() if c.strip()] if f.exists() else list(CLASSES)
    (dst / "images").mkdir(parents=True, exist_ok=True)
    (dst / "labels").mkdir(parents=True, exist_ok=True)
    if not (dst / "classes.txt").exists():
        (dst / "classes.txt").write_text("\n".join(CLASSES) + "\n")
    import datetime
    t0 = datetime.datetime.fromisoformat(started).timestamp() if started else None
    s_names, d_names, moved = names(src), names(dst), 0
    for name in used:
        img = src / "images" / name
        if not img.exists():
            continue
        lab0 = src / "labels" / f"{img.stem}.txt"
        if t0 and lab0.exists() and lab0.stat().st_mtime > t0 + 1:
            continue          # edited while training ran: the model hasn't learned the edit, keep it for the next one
        target, k = dst / "images" / img.name, 1
        while target.exists():
            k += 1
            target = dst / "images" / f"{img.stem}_{k}{img.suffix}"
        lab = src / "labels" / f"{img.stem}.txt"
        if lab.exists():
            out = []
            for line in lab.read_text().splitlines():
                p = line.split()
                if len(p) == 5 and p[0].isdigit() and int(p[0]) < len(s_names):
                    n = s_names[int(p[0])]
                    if n not in d_names:
                        d_names.append(n)
                        (dst / "classes.txt").write_text("\n".join(d_names) + "\n")
                    out.append(" ".join([str(d_names.index(n))] + p[1:]))
            (dst / "labels" / f"{target.stem}.txt").write_text("\n".join(out) + ("\n" if out else ""))
            lab.unlink()
        shutil.move(str(img), target)
        moved += 1
    if moved:
        print(f"{moved} photo(s) from Training data are now in Datasets / INSPECTIONS (they are part of the model).")


def score_only(a, work):
    """Measure the current model on the final test photos of the last training, for the app."""
    final = ROOT / "models" / "pcb_defects.pt"
    yaml = work / "data.yaml"
    if not final.exists():
        sys.exit("There is no trained model yet (models/pcb_defects.pt).")
    if not yaml.exists():
        sys.exit("The test photos of the last training are gone (training_data/). Scores are saved after the next training.")
    import torch, json
    from ultralytics import YOLO
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    imgsz = a.imgsz
    try:
        imgsz = json.loads((ROOT / "models" / "full_training.json").read_text()).get("imgsz") or imgsz
    except (OSError, ValueError):
        pass
    split_name = "test" if any(f.stat().st_size > 0 for f in (work / "labels" / "test").glob("*.txt")) else "val"
    m = YOLO(str(final)).val(data=str(yaml), split=split_name, imgsz=imgsz, device=device, verbose=False)
    save_scores(m, split_name, imgsz, final)
    print(f"\nScores on the {split_name} photos: precision {m.box.mp:.2f}   recall {m.box.mr:.2f}   mAP50 {m.box.map50:.2f}")
    print("Saved for the app: reload the Model page.")


class memory_hint:
    """Turn the long out-of-memory traceback into what to do next."""
    def __init__(self, a): self.a = a
    def __enter__(self): return self
    def __exit__(self, et, ev, tb):
        if ev is not None and ("out of memory" in str(ev).lower() or "OutOfMemory" in type(ev).__name__ or "Insufficient Memory" in str(ev)):
            b = max(1, self.a.batch // 2)
            sys.exit(f"\n*** The Mac ran out of GPU memory. Nothing is lost: the finished epochs are saved. ***\n"
                     f"Carry on from the last saved epoch with a smaller batch:\n\n"
                     f"    caffeinate -i python train_model.py --resume --batch {b}\n")
        return False


def resume(a, work, info_file):
    import json
    last = ROOT / "runs" / "train" / "weights" / "last.pt"
    yaml = work / "data.yaml"
    if not last.exists() or not yaml.exists():
        sys.exit("There is no stopped training to carry on. Start a new one, e.g.\n"
                 "    caffeinate -i python train_model.py --epochs 60 --imgsz 960 --batch 2")
    info = json.loads(info_file.read_text()) if info_file.exists() else {}
    try:
        import torch
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Install the training library first:  pip install ultralytics")
    device = "mps" if torch.backends.mps.is_available() else ("0" if torch.cuda.is_available() else "cpu")
    ck = torch.load(last, map_location="cpu", weights_only=False)
    done, total = ck.get("epoch", -1) + 1, (ck.get("train_args") or {}).get("epochs", info.get("epochs", a.epochs))
    imgsz = (ck.get("train_args") or {}).get("imgsz", info.get("imgsz", a.imgsz))
    print(f"\nCarrying on the stopped training: {done} of {total} epochs done, {imgsz} px, batch {a.batch} now.\n")
    a.epochs, a.imgsz, a.quick = total, imgsz, info.get("quick", False)
    with memory_hint(a):
        YOLO(str(last)).train(resume=True, batch=a.batch, device=device)
    fair = any(f.stat().st_size > 0 for f in (work / "labels" / "test").glob("*.txt")) if (work / "labels" / "test").exists() else False
    finish(a, yaml, device, info.get("started") or __import__("datetime").datetime.fromtimestamp((work / "data.yaml").stat().st_mtime).isoformat(timespec="seconds"),
           info.get("checked_photos", []), fair, info.get("low", []))


if __name__ == "__main__":
    main()
