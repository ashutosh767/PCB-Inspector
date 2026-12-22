# PCB Inspector – how to run it on your MacBook Air M1

Everything is in this folder:

| What | Where |
|---|---|
| The app (new screen) | `aoi_app.py`, `aoi_ui.html` |
| Old screen (all extra tools) | open `http://127.0.0.1:8765/classic` while the app runs |
| Training | `train_model.py` |
| All your labelled photos (984) | `datasets/` |
| The trained model (made in step 5) | `models/pcb_defects.pt` |
| Photos you take with the app | `photos/<date>/` |

---

## 1. Unzip
Move `PCB_Inspector.zip` to **Downloads** and double-click it. You now have `Downloads/PCB_Inspector`.

## 2. Open Terminal
Press **Cmd + Space**, type **Terminal**, press **Enter**.

## 3. One-time setup (about 5–10 minutes)
Copy and paste these lines one at a time, pressing **Enter** after each:

```
cd ~/Downloads/PCB_Inspector
python3 -m venv env
source env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

You will see `(env)` at the start of the Terminal line. That means it worked.
If `python3` is not found, install Python from https://www.python.org/downloads/ and repeat.

## 4. Every time you open a new Terminal
```
cd ~/Downloads/PCB_Inspector
source env/bin/activate
```

## 5. Train the AI model (once, and again after adding new photos)

**First a short test run** (about 1–2 hours) to check everything works:
```
caffeinate -i python train_model.py --quick
```

**Then the full training** (best results; leave it running overnight):
```
caffeinate -i python train_model.py
```

- `caffeinate -i` keeps the Mac awake. Keep the charger plugged in.
- In the first minutes Terminal shows how long one round ("epoch") takes. Full training has 150 rounds, so multiply to estimate the time.
- If it stops with an out-of-memory error, use `python train_model.py --batch 2`.
- When it finishes it prints **Model saved: models/pcb_defects.pt**. The app uses this file automatically.

## 6. Start the app
```
python aoi_app.py
```
Safari or Chrome opens **http://127.0.0.1:8765** by itself. (Or, after the setup, just double-click **Start PCB Inspector.command**. If macOS blocks it, right-click it → Open.)

To stop the app: click the Terminal window and press **Ctrl + C**.

## 7. Check a board
The app opens on the **welcome page** (live photo counts, how the inspection works, and the defect library).
Press **Start inspection** to go to the inspection page. **← Home** (or the logo) brings you back.

**New layout:** every page is in the **sidebar on the left**: Home, Inspect, Training data, Datasets, Model,
Quality overview and Reports. The highlighted item shows where you are; the small numbers count photos and changes
waiting for training. On a narrow window the sidebar shrinks to icons (hover for the name). Wherever this guide says
**← Home**, **Quality** or **Training data** at the top right, use the sidebar instead.

**Console tips:** the app opens in **dark mode**; the **Dark mode** switch in the sidebar changes it and is remembered.
Inspect is now **one screen**: the camera and your photo strip on the left, results on the right as each photo is checked
(there is no separate results page, and **← Back to photos** is gone). Press **⌘K** to jump to any page, batch or action
by typing, and **?** for all keyboard shortcuts. Messages appear as small pop-ups at the bottom right. After deleting
photos or a batch, or moving photos to another batch, press **Undo** in the pop-up (about 8 seconds) to put them back.

1. Plug in the microscope and click **Start camera**. Allow camera access when asked.
   Pick the microscope in the camera list if the MacBook camera opens instead.
2. Focus until the **Focus** bar is green, then press the **round button** (or **Space**).
3. Move to the next area and repeat: **4–6 photos** (up to 8).
   You can also use **Add photos from files**, or drag photos onto the window.
4. Press **Check all** (or **Enter**).
5. Each photo gets **PASS** or **FAIL**, with coloured boxes and the defect name on every defect.
   The top bar shows the overall result and a count of each defect type.
6. Click a photo to see it large. **Download report** saves an HTML report with all photos and boxes.
   **New check** clears the tray for the next board.

Every photo taken with the camera is also saved in `photos/<date>/`, so you can label it later.

## Quality workspace
Press **Quality overview** on the welcome page (or **Quality** in the inspection header). The sidebar works:
- **Overview**: labelled photos, defect boxes, classes ready, check time, examples per class, largest batches, what to collect next.
- **Inspect** / **Review queue**: go to the camera, or to the board you are checking now.
- **Training data**: the photos you saved from inspections (`datasets/CHECKED`).
- **Datasets**: every folder in `datasets/`, handled like files in Finder.
  - Batch list: **click** a batch to open it. **Right-click** or **⋯** shows Rename / Merge / Delete.
    **Drag one batch onto another** to merge them (you confirm first).
    **＋ New batch**, **Rename**, **Merge into…** (moves every photo and box into another batch, then removes the
    empty one) and **Delete batch** (the whole folder goes to `deleted_data/_batches/`).
  - Inside a batch: **click** a photo to edit its boxes (same editor as Training data). **Tick** photos (the box in
    the corner, or Shift-click) to **Move to…** another or a new batch, or **Delete** them (moved to
    `deleted_data/<batch>/`). **Right-click** a photo for the same actions. Boxes always move with their photo.
  - **＋ Add photos** puts photos from your Mac into the batch as **Not reviewed**. Training skips them until you
    open each one and save it (draw boxes, or press **Save as good board** if it has no defects).
  - CHECKED (photos saved from inspections) can't be renamed or used as a move target.
  - Every edit, move and delete is listed in `datasets/edit_log.csv`. Train again afterwards.
- **Model**: counts every change to your data that the model has not learned yet, since the last full
  training started: photos edited, boxes added / changed (moved, resized, retyped) / removed, photos deleted,
  and photos saved from inspections, with a list of each change. After a full `python train_model.py`
  (not `--quick`) the counts go back to zero. Also shows precision / recall / mAP50 and the training commands.
- **Reports**: photos checked per day, FAIL count, defects found, CSV export.
- **Home** (or the logo) goes back to the welcome page.

## 8. Correct the AI and teach it (learn from your corrections)
Click a checked photo to open it large. On the right, under **Is the AI right?**:
- **✓** = it is a real defect. **✗** = not a defect (the box turns grey and dashed).
- Wrong name? Pick the right defect type from the list.
- **Did it miss a defect?** Choose the type, press **＋ Draw a box**, and drag over the defect on the photo.
  The bin icon removes a box you drew. **Esc** cancels drawing.
- **🗑** deletes any box (the AI's or yours). Or click a box and press **Delete**.
- **Move a box:** drag inside it. **Resize:** drag any corner or edge (8 white handles appear on the
  selected box; the corner follows your pointer exactly). A size readout shows while you drag.
  Arrow keys nudge the selected box (Shift + arrow = bigger steps).
- **Zoom for accuracy:** scroll or pinch on the photo (up to 800%), drag the empty photo to pan,
  double-click or press **Fit** to see the whole photo. Drawing shows a crosshair at the pointer.
- **This board is good – all ✗** marks every AI box as wrong in one click.
- Press **Save to training data**.

The photo and your boxes go into `datasets/CHECKED/` (a log of every correction is in
`datasets/CHECKED/log.csv`). The blue chip at the top counts how many checked photos are waiting.
Saving a photo with every box ✗ teaches the model that this spot is good, which stops false alarms.

### See, edit or remove saved photos
Press **Training data** at the top right (or click the blue chip). You see every saved photo with its
boxes, newest first. Each is marked **waiting for full training** until a **full** training
(`python train_model.py`, not `--quick`) has used it, then **in the model ✓**. Quick test trainings don't
clear the list. If you edit a photo after a full training, it is marked as waiting again.
Click a photo to open it: move, resize, delete or add boxes, change a defect type, then **Save changes**.
**Remove from training data** deletes that photo from `datasets/CHECKED`. **← Back** returns to where you were.

Saved photos are **copies**. **New check**, closing the app or deleting photos from `photos/` does **not**
remove them from the training data. To take one back out, use the **Training data** page above.

When you have saved about 20–50 photos, train again (step 5). The new model learns from your corrections.

## What the model can find now
| Detects well (150+ examples) | Weak (too few examples) | Not yet (no photos) |
|---|---|---|
| Solder bridge (299), missing component (289), insufficient solder (273), component shift (180) | Excess solder (118), lifted lead (4) | Cold joint, tombstone, wrong polarity, solder ball |

Before the model is trained, the app still works but only checks the pin rows of chips and connectors
(the chip at the top says **AI model not trained yet**).

## Adding more photos later
- Good boards: `python add_good_photos.py GP3 ~/Desktop/new_good_photos`
- Defect photos: send them to Claude to label, put the new folder in `datasets/`, then run step 5 again.

## Problems?
| Problem | Fix |
|---|---|
| `command not found: python` | Run step 4 first (`source env/bin/activate`). |
| `No such file or directory` | You are in the wrong folder: run `cd ~/Downloads/PCB_Inspector`. |
| Browser shows "can't connect" | The app is not running: run `python aoi_app.py` again. |
| Camera is black | Close other apps using the camera, unplug/replug the microscope, then **Start camera**. |
| Many photos say "blurry" | Turn the microscope focus wheel until the Focus bar is green before each photo. |

### Editing a dataset photo
- Drag inside a box, **or its label**, to move it. Drag a corner or edge to resize.
- **← / →** go to the previous / next photo (your edits are saved first). **Option + arrows** nudge the selected box.
- Photos opened from the **Model** page step through that batch's changed photos, and closing goes back to the Model page.

### Change history
- Every dataset edit, delete and new photo is recorded in **history/dataset_changes.csv** (plus a backup copy),
  outside the datasets folder, so replacing or copying dataset folders can't wipe it.
- When the app starts, Terminal shows `change history: N entries`. The Model page shows the same number.

### Deleted photos (Model page)
- Every deleted photo and batch is listed under **Deleted photos**, grouped by batch.
- **Edit** opens it to view or fix its boxes. **Restore** puts it back into its batch with its boxes; **Restore all** / **Restore batch** bring back a whole group.
- Deleted photos are never used for training until you restore them.

### Camera
- The Take photos page shows only the camera menu, the focus bar and **Close camera**.
- The camera starts by itself when the page opens (the USB microscope is preferred over the Mac's own camera).
- Plug in a USB camera and it shows live straight away; unplug it and the page says so, plug it back and it restarts.
- Smooth live view: the live picture uses the biggest size that still runs at 20+ frames a second.
  Pressing the shutter switches for about a second to the camera's sharpest size, takes the photo, and goes back.
- Black picture: the app quietly tries smaller picture sizes until real frames arrive. If it still fails, turn on the
  microscope light, quit other apps using the camera (Photo Booth, FaceTime, Zoom), and plug straight into the Mac.

### Training stopped with "Insufficient Memory" / OutOfMemoryError
Nothing is lost: every finished epoch is saved. Carry on from where it stopped with a smaller batch:

    caffeinate -i python train_model.py --resume --batch 2

(Use `--batch 1` if it runs out of memory again.) New trainings on an 8 GB Mac: add `--batch 2` at 960 px or more.

### Model scores
- The Model page shows the model's **real** scores: precision, recall and mAP50 on test photos it never trained on,
  plus a table for each defect type. Every training writes them automatically.
- For a model trained before this update, run once:  `python train_model.py --score`

### Training data → Datasets
- Photos saved from inspections wait in **Training data** and are always used by the next full training.
- After a full training they move by themselves into **Datasets / INSPECTIONS**, so Training data only shows what the model hasn't learned yet.

### Datasets: copy, download, delete-and-continue
- **Copy to…** (toolbar, right-click, or in the photo editor) puts a copy with the same boxes into another batch.
- **⬇ Download** in the photo editor saves the original photo to your Mac.
- Deleting a photo in the editor opens the next photo straight away, so you can keep reviewing.
