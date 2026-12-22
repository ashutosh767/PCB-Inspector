"""
pin_check.py - reference-free check of IC and connector pin rows.

Works on any microscope photo, with no golden photo and no trained model.
It finds rows of regularly spaced, similar-looking solder joints (IC pins,
connector pins) and compares every joint with its neighbours in the same row:

  solder_bridge?            bright solder in the gap between two pins,
                            or two pins merged into one wide blob
  missing / lifted pin?     a hole in the row where a joint should be
  bent / shifted pin?       a joint clearly off the line of its row
  weak joint?               a joint much smaller and duller than its neighbours

Because every pin is judged against its own row, lighting and focus changes
affect all pins equally and are mostly cancelled out.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Blob:
    x: float          # centre, in work-image pixels
    y: float
    w: float          # box size
    h: float
    area: float
    peak: float       # brightest top-hat value inside
    box: tuple        # x0, y0, x1, y1


@dataclass
class PinFinding:
    label: str
    hint: str
    score: float
    box: tuple        # x, y, w, h in ORIGINAL photo pixels


@dataclass
class PinRow:
    pins: int
    pitch: float
    box: tuple        # x, y, w, h in original pixels
    vertical: bool


WORK_WIDTH = 1600


def _blobs(gray: np.ndarray) -> tuple[list[Blob], np.ndarray]:
    k = max(15, gray.shape[1] // 40) | 1
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    level = max(40.0, float(np.percentile(tophat, 99)))
    _, binary = cv2.threshold(tophat, level * 0.6, 255, cv2.THRESH_BINARY)
    n, labels, st, cen = cv2.connectedComponentsWithStats(binary)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if 25 <= a <= 6000 and w >= 3 and h >= 3:
            peak = float(tophat[y:y + h, x:x + w][labels[y:y + h, x:x + w] == i].max())
            out.append(Blob(float(cen[i][0]), float(cen[i][1]), float(w), float(h), float(a), peak,
                            (int(x), int(y), int(x + w), int(y + h))))
    return out, tophat


def _similar(a: Blob, b: Blob, tol: float = 0.5) -> bool:
    return (abs(a.w - b.w) <= tol * max(a.w, b.w) and abs(a.h - b.h) <= tol * max(a.h, b.h))


def _chains(blobs: list[Blob]) -> list[list[Blob]]:
    """Link each blob to its nearest similar neighbour on the right -> horizontal chains."""
    order = sorted(range(len(blobs)), key=lambda i: blobs[i].x)
    nxt: dict[int, int] = {}
    taken: set[int] = set()
    for i in order:
        a = blobs[i]
        best, best_dx = None, None
        for j in order:
            b = blobs[j]
            dx = b.x - a.x
            if dx <= 0.6 * max(a.w, b.w) or dx > max(6 * a.w, 60):
                continue
            if abs(b.y - a.y) > 0.45 * max(a.h, b.h) or not _similar(a, b):
                continue
            if j in taken:
                continue
            if best_dx is None or dx < best_dx:
                best, best_dx = j, dx
        if best is not None:
            nxt[i] = best
            taken.add(best)
    starts = [i for i in order if i not in taken]
    chains = []
    for s in starts:
        c = [s]
        while c[-1] in nxt:
            c.append(nxt[c[-1]])
        chains.append([blobs[i] for i in c])
    return chains


def _regular_runs(chain: list[Blob], min_pins: int) -> list[list[Blob]]:
    """Split a chain where the spacing stops being regular; allow a missing pin (2x gap)."""
    if len(chain) < min_pins:
        return []
    gaps = np.diff([b.x for b in chain])
    pitch = float(np.median(gaps))
    out, run = [], [chain[0]]
    for g, b in zip(gaps, chain[1:]):
        ok = 0.75 * pitch <= g <= 1.3 * pitch or 1.75 * pitch <= g <= 2.3 * pitch
        if ok:
            run.append(b)
        else:
            if len(run) >= min_pins:
                out.append(run)
            run = [b]
    if len(run) >= min_pins:
        out.append(run)
    return out


def _check_run(run: list[Blob], all_blobs: list[Blob], tophat: np.ndarray, flip: bool):
    """Return findings (label, hint, score, box x0,y0,x1,y1 in work coords) for one row."""
    xs = np.array([b.x for b in run])
    ys = np.array([b.y for b in run])
    ws = np.array([b.w for b in run])
    hs = np.array([b.h for b in run])
    gaps = np.diff(xs)
    singles = gaps[gaps <= 1.3 * np.median(gaps)]
    pitch = float(np.median(singles)) if len(singles) else float(np.median(gaps))
    mw, mh = float(np.median(ws)), float(np.median(hs))
    slope, icpt = np.polyfit(xs, ys, 1) if len(xs) >= 3 else (0.0, float(np.mean(ys)))
    found = []
    H, W = tophat.shape

    pin_peak = float(np.median([b.peak for b in run]))

    # 1. solder across the gap between neighbouring pins. A bridge fills the whole gap,
    #    so the DARKEST column of the gap is still bright; a stray highlight is not.
    vals, boxes = [], []
    for a, b in zip(run[:-1], run[1:]):
        x0, x1 = int(a.box[2]) + 1, int(b.box[0]) - 1
        y0 = max(0, max(a.box[1], b.box[1]))
        y1 = min(H, min(a.box[3], b.box[3]))
        if b.x - a.x > 1.3 * pitch or x1 - x0 < 2 or y1 - y0 < 2:
            vals.append(None)
            boxes.append(None)
            continue
        region = tophat[y0:y1, max(0, x0):min(W, x1)]
        vals.append(float(region.max(axis=0).min()) if region.size else None)
        boxes.append((a.box[0], min(a.box[1], b.box[1]), b.box[2], max(a.box[3], b.box[3])))
    good = np.array([v for v in vals if v is not None])
    if len(good) >= 3:
        med = float(np.median(good))
        for v, bx in zip(vals, boxes):
            if v is not None and v > 0.45 * pin_peak and v > med + 25:
                score = min(1.0, v / max(pin_peak, 1.0))
                found.append(("solder_bridge", "solder across the gap between two pins", score, bx))

    # 2. two pins merged into one wide blob (a bridge that swallowed the gap). Such a blob
    #    can also split the row in two, so look a few pitches past both ends as well.
    x_lo, x_hi = xs.min() - 4 * pitch, xs.max() + 4 * pitch
    for o in all_blobs:
        if o in run or not (x_lo <= o.x <= x_hi):
            continue
        if abs(o.y - (slope * o.x + icpt)) > 0.4 * mh:
            continue
        # two merged pins measure about one pitch plus one pin width ...
        wide = o.w >= max(mw + 0.6 * pitch, 1.8 * mw)
        # ... and cover at least two positions on the row's own pin grid
        k0 = np.ceil((o.box[0] - 0.15 * pitch - xs.min()) / pitch)
        k1 = np.floor((o.box[2] + 0.15 * pitch - xs.min()) / pitch)
        on_grid = k1 - k0 + 1 >= 2
        if (wide and on_grid and o.w <= 4.5 * pitch and 0.7 * mh <= o.h <= 1.6 * mh
                and o.peak > 0.5 * pin_peak):
            found.append(("solder_bridge", "two or more pins joined into one blob",
                          min(1.0, o.w / (3 * pitch)), o.box))

    # 3. hole in the row: a missing, lifted or unsoldered pin
    for i, (a, b) in enumerate(zip(run[:-1], run[1:])):
        g = b.x - a.x
        if 1.75 * pitch <= g <= 2.3 * pitch and i >= 2 and len(run) - i - 1 >= 3:
            cx = (a.x + b.x) / 2
            cy = slope * cx + icpt
            x0, x1 = int(cx - 0.4 * pitch), int(cx + 0.4 * pitch) + 1
            y0, y1 = int(cy - mh / 2), int(cy + mh / 2) + 1
            region = tophat[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
            peak = float(region.max()) if region.size else 0.0
            if peak < 0.4 * pin_peak:
                bx0, bx1 = int(cx - 0.6 * mw), int(cx + 0.6 * mw) + 1
                found.append(("lifted_lead", "No solder joint at this pin, although the pins on both sides "
                              "have one: lifted, missing or unsoldered pin",
                              min(1.0, 1 - peak / max(pin_peak, 1)), (bx0, y0, bx1, y1)))

    # 4. pin off the line of its row
    resid = ys - (slope * xs + icpt)
    for b, r in zip(run, resid):
        if abs(r) > max(0.6 * mh, 5):
            found.append(("lifted_lead", "pin off the line of its row: bent or shifted",
                          min(1.0, abs(r) / (1.5 * mh)), b.box))

    # 5. much smaller and duller than its neighbours
    areas = np.array([b.area for b in run])
    peaks = np.array([b.peak for b in run])
    for b in run:
        if b.area < 0.3 * np.median(areas) and b.peak < 0.6 * np.median(peaks):
            found.append(("insufficient_solder", "joint much smaller and duller than its neighbours",
                          0.5, b.box))

    if flip:   # undo the axis swap for vertical rows
        found = [(l, h, s, (b[1], b[0], b[3], b[2])) for l, h, s, b in found]
    return found


def _row_info(run: list[Blob]) -> dict:
    xs = np.array([b.x for b in run]); ys = np.array([b.y for b in run])
    gaps = np.diff(xs)
    singles = gaps[gaps <= 1.3 * np.median(gaps)]
    slope, icpt = np.polyfit(xs, ys, 1) if len(xs) >= 3 else (0.0, float(np.mean(ys)))
    return {"run": run, "x0": float(xs.min()), "x1": float(xs.max()), "y_first": float(ys[np.argmin(xs)]),
            "pitch": float(np.median(singles)) if len(singles) else float(np.median(gaps)),
            "mw": float(np.median([b.w for b in run])), "mh": float(np.median([b.h for b in run])),
            "peak": float(np.median([b.peak for b in run])), "slope": float(slope), "icpt": float(icpt)}


def _gap_holes(runs: list[list[Blob]], tophat: np.ndarray, min_pins: int):
    """A missing joint can split one row of pins into two pieces with a gap of 2-3 pitches.
    Join collinear pieces with the same pitch and check each pin position in the gap."""
    H, W = tophat.shape
    rows = [_row_info(r) for r in runs]
    found = []
    for a in rows:
        for b in rows:
            if b["x0"] <= a["x1"] or max(len(a["run"]), len(b["run"])) < min_pins:
                continue
            p = (a["pitch"] + b["pitch"]) / 2
            if abs(a["pitch"] - b["pitch"]) > 0.2 * p or not (0.6 < a["mh"] / b["mh"] < 1.6):
                continue
            gap = b["x0"] - a["x1"]
            n = round(gap / p)
            if n < 2 or n > 3 or abs(gap / p - n) > 0.3:          # one or two pins missing, on the grid
                continue
            if abs(a["slope"] * b["x0"] + a["icpt"] - b["y_first"]) > 0.5 * max(a["mh"], b["mh"]):
                continue                                            # not on the same line
            ref = (a["peak"] + b["peak"]) / 2
            mw, mh = min(a["mw"], b["mw"]), max(a["mh"], b["mh"])
            for k in range(1, n):
                cx = a["x1"] + k * gap / n
                cy = a["slope"] * cx + a["icpt"]
                x0, x1 = int(cx - 0.4 * p), int(cx + 0.4 * p) + 1      # a joint may sit a little off-grid
                y0, y1 = int(cy - 0.5 * mh), int(cy + 0.5 * mh) + 1
                region = tophat[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
                peak = float(region.max()) if region.size else 0.0
                if peak < 0.45 * ref:
                    bx0, bx1 = int(cx - 0.6 * mw), int(cx + 0.6 * mw) + 1
                    found.append(("lifted_lead",
                                  "No solder joint at this pin, although the pins on both sides have one: "
                                  "lifted, missing or unsoldered pin",
                                  min(1.0, 1 - peak / max(ref, 1.0)), (bx0, y0, bx1, y1)))
    return found


def _transpose(blobs: list[Blob]) -> list[Blob]:
    return [Blob(b.y, b.x, b.h, b.w, b.area, b.peak, (b.box[1], b.box[0], b.box[3], b.box[2])) for b in blobs]


def check_pins(bgr: np.ndarray, min_pins: int = 6) -> tuple[list[PinFinding], list[PinRow]]:
    """Find pin rows in a photo and report joints that differ from their row."""
    h0, w0 = bgr.shape[:2]
    scale = WORK_WIDTH / w0
    work = cv2.resize(bgr, (WORK_WIDTH, round(h0 * scale)), interpolation=cv2.INTER_AREA) if w0 != WORK_WIDTH else bgr
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blobs, tophat = _blobs(gray)
    if len(blobs) < min_pins:
        return [], []

    findings, rows = [], []
    for vertical in (False, True):
        bl = _transpose(blobs) if vertical else blobs
        th = tophat.T if vertical else tophat
        short_runs = []
        for chain in _chains(bl):
            short_runs += _regular_runs(chain, 4)
            for run in _regular_runs(chain, min_pins):
                for label, hint, score, (x0, y0, x1, y1) in _check_run(run, bl, th, vertical):
                    findings.append(PinFinding(label, hint, round(float(score), 3),
                                               (int(x0 / scale), int(y0 / scale),
                                                int((x1 - x0) / scale), int((y1 - y0) / scale))))
                bx0 = min(b.box[0] for b in run); by0 = min(b.box[1] for b in run)
                bx1 = max(b.box[2] for b in run); by1 = max(b.box[3] for b in run)
                if vertical:
                    bx0, by0, bx1, by1 = by0, bx0, by1, bx1
                pitch = float(np.median(np.diff([b.x for b in run])))
                rows.append(PinRow(len(run), round(pitch / scale, 1),
                                   (int(bx0 / scale), int(by0 / scale),
                                    int((bx1 - bx0) / scale), int((by1 - by0) / scale)), vertical))
        for label, hint, score, (x0, y0, x1, y1) in _gap_holes(short_runs, th, min_pins):
            if vertical:
                x0, y0, x1, y1 = y0, x0, y1, x1
            findings.append(PinFinding(label, hint, round(float(score), 3),
                                       (int(x0 / scale), int(y0 / scale),
                                        int((x1 - x0) / scale), int((y1 - y0) / scale))))
    return _dedupe(findings), rows


def _same_pin(a, b) -> bool:
    """Boxes stacked on one pin (e.g. its toe and heel rows), side by side or one above the other."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ox = min(ax + aw, bx + bw) - max(ax, bx)
    oy = min(ay + ah, by + bh) - max(ay, by)
    if ox > 0.5 * min(aw, bw) and -oy < 1.5 * max(ah, bh):      # one above the other
        return True
    return oy > 0.5 * min(ah, bh) and -ox < 1.5 * max(aw, bw)   # side by side (vertical pin rows)


def _dedupe(found: list[PinFinding]) -> list[PinFinding]:
    merged: list[PinFinding] = []
    for f in sorted(found, key=lambda f: -f.score):
        twin = next((m for m in merged if m.label == f.label and _same_pin(m.box, f.box)), None)
        if twin:
            x0, y0 = min(twin.box[0], f.box[0]), min(twin.box[1], f.box[1])
            x1 = max(twin.box[0] + twin.box[2], f.box[0] + f.box[2])
            y1 = max(twin.box[1] + twin.box[3], f.box[1] + f.box[3])
            twin.box = (x0, y0, x1 - x0, y1 - y0)
        else:
            merged.append(PinFinding(f.label, f.hint, f.score, f.box))
    found = merged
    out: list[PinFinding] = []
    for f in sorted(found, key=lambda f: -f.score):
        x, y, w, h = f.box
        if any(_overlap((x, y, w, h), o.box) > 0.3 for o in out):
            continue
        out.append(f)
    return out


def _overlap(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    iw = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    ih = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = iw * ih
    return inter / max(1, min(aw * ah, bw * bh))
