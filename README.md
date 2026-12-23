# PCB Inspector

Finds soldering defects on circuit boards with a USB microscope. Take a photo, and a trained YOLO11 model gives it a PASS or FAIL and draws a named box around every defect it finds. Everything runs on your own computer.

![PCB Inspector home page with a 3D circuit board](docs/home.jpg)

## What it does

- **Inspect:** live microscope view with a focus meter. Press Space to take a photo; the result takes about a second or less on an Apple M1.
- **Correct:** delete, rename or draw boxes, then save the photo to the training data.
- **Edit the datasets:** move and resize boxes, add photos, organise batches, and restore anything deleted.
- **Train again:** one command retrains the model on everything in `datasets/`.
- **See it in 3D:** the home page has a circuit board and solder joints drawn in hand-written WebGL2, with no libraries.

![Inspect page with three solder bridges found](docs/inspect.jpg)

## How well it works

Measured on 128 test photos that were not used for training (YOLO11s, 960 px, trained 22 December 2026):

| Defect | Precision | Recall | mAP50 |
|---|---|---|---|
| Shifted part | 0.79 | 0.83 | 0.88 |
| Too much solder | 0.56 | 0.71 | 0.69 |
| Solder bridge | 0.51 | 0.68 | 0.51 |
| Too little solder | 0.53 | 0.52 | 0.47 |
| Missing part | 0.59 | 0.45 | 0.47 |
| **All** | **0.60** | **0.64** | **0.61** |

Missing parts and pins with too little solder are the weak spots: about half are still missed. The photos were split at random, so the test set can include other photos of boards seen in training. Expect lower scores on completely new boards.

## Run it

Needs Python 3.11 and a USB microscope or photo files. Developed on macOS with Apple Silicon.

```bash
git clone https://github.com/ashutosh767/PCB-Inspector.git
cd PCB-Inspector
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
python showcase/server.py
```

The site opens at http://127.0.0.1:8765. The trained model is included. The photo datasets are not, so the Datasets page starts empty.

## Train on your own photos

Add and box photos on the Datasets page, then run:

```bash
python train_auto.py
```

This trains for 60 epochs at 960 px with batch 2, carries on from the last finished epoch if it stops, and updates the scores on the home page.

![Datasets page with labelled solder bridge photos](docs/datasets.jpg)

## Main files

| File | Purpose |
|---|---|
| `showcase/` | The website: home, Inspect and Datasets pages, and their server |
| `aoi_app.py` | Photo checks, dataset editing and change history |
| `pcb_aoi.py` | Detection engine |
| `pin_check.py` | Extra check for pins with too little solder |
| `train_auto.py` | Full training that carries on by itself after a stop |
| `train_model.py` | Training and scoring |
| `models/pcb_defects.pt` | The trained model |

Detection uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.
