#!/usr/bin/env python3
"""
train_auto.py - full training that carries on by itself when it stops.

    caffeinate -i python train_auto.py          # 60 epochs, 960 px, batch 2
    caffeinate -i python train_auto.py --new    # forget a stopped training and start again

It runs train_model.py. If that stops (out of memory, killed by macOS...), it continues from the last
finished epoch. If you press Ctrl+C, close Terminal or restart the Mac, run the same command again:
it continues too. datasets/ is only read, and the current model is copied to backups/ first.
"""

from __future__ import annotations

import argparse
import datetime
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE = ROOT / "runs" / "auto_train.json"
WEIGHTS = ROOT / "runs" / "train" / "weights"
MAX_TRIES = 5        # stops in a row without finishing one more epoch
READ_EPOCH = ("import sys, torch; "
              "print(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('epoch', -1) + 1)")


def epochs_in(f: Path, since: float) -> int | None:
    """Finished epochs in a checkpoint of THIS training. 0 = all training done. None = no usable file."""
    if not f.exists() or f.stat().st_mtime < since:      # older file: belongs to the previous training
        return None
    r = subprocess.run([sys.executable, "-c", READ_EPOCH, str(f)], capture_output=True, text=True)
    return int(r.stdout.split()[-1]) if r.returncode == 0 and r.stdout.split() else None


def progress(since: float) -> int | None:
    last, best = WEIGHTS / "last.pt", WEIGHTS / "best.pt"
    n = epochs_in(last, since)
    if n is None and last.exists() and last.stat().st_mtime >= since and epochs_in(best, since):
        print("The last save is damaged. Using the best epoch saved before it.")
        shutil.copy2(best, last)
        n = epochs_in(last, since)
    return n


def save_state(**s):
    STATE.parent.mkdir(exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def load_state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except (OSError, ValueError):
        return {}


def keep_old_model():
    model = ROOT / "models" / "pcb_defects.pt"
    if model.exists():
        d = ROOT / "backups" / f"model_{datetime.datetime.now():%Y-%m-%d_%H%M%S}"
        d.mkdir(parents=True)
        for f in (model, ROOT / "models" / "full_training.json", ROOT / "models" / "model_scores.json"):
            if f.exists():
                shutil.copy2(f, d / f.name)
        print(f"Your current model is saved in {d.relative_to(ROOT)}")


def finish_only(a):
    """All epochs are done but the last step (saving and scoring the model) was interrupted."""
    import torch
    import train_model as t
    work = ROOT / "training_data"
    info = json.loads((work / "run_info.json").read_text())
    a.quick, a.epochs, a.imgsz = False, info["epochs"], info["imgsz"]
    fair = any(f.stat().st_size > 0 for f in (work / "labels" / "test").glob("*.txt"))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    t.finish(a, work / "data.yaml", device, info["started"], info["checked_photos"], fair, info["low"])


def main():
    ap = argparse.ArgumentParser(description="Train, and carry on by itself after a stop")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--new", action="store_true", help="forget a stopped training and start again")
    ap.add_argument("--wait", type=int, default=20, help="seconds to wait before carrying on")
    ap.add_argument("--finish-only", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.finish_only:
        return finish_only(a)

    st = load_state()
    since = st.get("since", 0) if st.get("running") and not a.new else 0
    done = progress(since) if since else None
    if done is None:
        keep_old_model()
        since = time.time()
        save_state(running=True, since=since)
    else:
        print("Found a stopped training. Carrying on with it (use --new to start again instead).")

    tries, train = 0, [sys.executable, str(ROOT / "train_model.py")]
    while True:
        if done is None:
            cmd = train + ["--epochs", str(a.epochs), "--imgsz", str(a.imgsz), "--batch", str(a.batch)]
        elif done == 0:
            cmd = [sys.executable, str(ROOT / "train_auto.py"), "--finish-only"]
        else:
            cmd = train + ["--resume", "--batch", str(a.batch)]
        if subprocess.run(cmd, cwd=ROOT).returncode == 0:
            save_state(running=False, since=since)
            print("\nUpdating the results on the website...")
            if subprocess.run([sys.executable, str(ROOT / "showcase" / "build_data.py")], cwd=ROOT).returncode:
                print("The results on the website could not be updated. The new model itself is saved.")
            print("\nTraining is complete. Restart the app or website to use the new model.")
            return
        before, done = done, progress(since)
        tries = 1 if done != before else tries + 1
        if tries >= MAX_TRIES:
            sys.exit(f"\nIt stopped {MAX_TRIES} times without finishing another epoch, so I stopped trying. "
                     "Read the error above.\nFinished epochs are saved. If it says out of memory, close other apps "
                     "and run:\n    caffeinate -i python train_auto.py --batch 1")
        where = "from the start" if done is None else "with the final step" if done == 0 else f"after epoch {done}"
        print(f"\n*** Training stopped. Carrying on {where}, batch {a.batch}, in {a.wait} seconds "
              "(Ctrl+C to stop). ***\n", flush=True)
        time.sleep(a.wait)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nStopped by you. Run the same command again to carry on from the last finished epoch.")
