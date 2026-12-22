"""
claude_check.py - inspect a microscope photo with Claude (Anthropic API).

Claude looks at the photo the way an experienced inspector would and returns every
defect it can see, with its type, a confidence and a box. No training is needed.

Needs:  pip install anthropic
        an Anthropic API key (console.anthropic.com), entered once in the app or set as
        the environment variable ANTHROPIC_API_KEY
Note:   each photo is sent to Anthropic's API over the internet, and each check is billed
        to your API account.
"""

from __future__ import annotations

import base64
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np

KEY_FILE = Path(__file__).resolve().parent / "claude_key.txt"
DEFAULT_MODEL = "claude-opus-5-5"
MAX_SIDE = 1568            # Claude sees images up to about this size; larger ones are scaled down

SYSTEM = """You are an expert PCB assembly inspector (IPC-A-610) doing automated optical inspection.
You look at one USB-microscope photo of part of a printed circuit board assembly and report
soldering and assembly defects you can actually see. Be precise and conservative: a false
alarm costs operator time, a missed defect can ship a bad board."""

PROMPT = """Inspect this microscope photo of a PCB assembly.{size}{board}

Report each defect you can see, using exactly one of these types:
- solder_bridge: solder joining two pins or pads that should be separate
- insufficient_solder: too little solder, exposed pad copper, no proper fillet
- excess_solder: ball-shaped joint, solder hiding the lead shape, solder on the part body
- cold_joint: dull, grainy, lumpy or poorly wetted joint
- missing_component: empty pads where a part should be
- tombstone: chip part standing up on one end
- component_shift: part rotated or off its pads
- wrong_polarity: diode, LED, capacitor or IC mark on the wrong side
- solder_ball: loose solder sphere on the board surface
- lifted_lead: IC or connector pin not touching its pad

Rules:
- Only report what is clearly visible. If you are unsure, still report it but with confidence below 0.5.
- Flux residue, dirt, scratches, glare and blur are NOT defects; mention them in "image_notes" instead.
- Empty pads that look intentionally unpopulated (no solder on them at all) are not defects; mention them in image_notes.
- Give a tight box around each defect as [x_min, y_min, x_max, y_max] {box_rule}.
- One entry per defect; two bridged pins are one solder_bridge.

Answer with JSON only, no other text:
{{"defects": [{{"type": "...", "confidence": 0.0, "box": [0, 0, 0, 0], "reason": "short reason"}}],
  "image_notes": "focus, glare, residue or anything that limits the inspection",
  "summary": "one sentence verdict"}}"""

CLASSES = ["solder_bridge", "insufficient_solder", "excess_solder", "cold_joint", "missing_component",
           "tombstone", "component_shift", "wrong_polarity", "solder_ball", "lifted_lead"]


def get_key() -> str | None:
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    if KEY_FILE.exists():
        key = KEY_FILE.read_text().strip()
        return key or None
    return None


def save_key(key: str) -> None:
    key = key.strip()
    if not key.startswith("sk-"):
        raise ValueError("That does not look like an Anthropic API key (it should start with 'sk-').")
    KEY_FILE.write_text(key + "\n")
    try:
        os.chmod(KEY_FILE, 0o600)          # readable by you only
    except OSError:
        pass


def _encode(img: np.ndarray) -> tuple[str, int, int, float]:
    h, w = img.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w))
    if scale < 1.0:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf.tobytes()).decode(), img.shape[1], img.shape[0], scale


def _parse(text: str, who: str = "Claude") -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"{who} did not return JSON: {text[:200]}")
    return json.loads(m.group(0))


def build_prompt(w: int, h: int, board: str | None, box_mode: str = "pixels") -> str:
    """box_mode 'pixels': coordinates in pixels of the image sent; 'norm1000': 0-1000 scale."""
    hint = f" It shows board '{board}'." if board else ""
    if box_mode == "norm1000":
        return PROMPT.format(size="", board=hint,
                             box_rule="on a 0-1000 scale, where 0,0 is the top-left and 1000,1000 the bottom-right corner")
    return PROMPT.format(size=f" The image is {w} x {h} pixels.", board=hint,
                         box_rule="in pixel coordinates of THIS image")


def to_findings(out: dict, w: int, h: int, scale: float, W0: int, H0: int, box_mode: str = "pixels",
                default_hint: str = "Seen by Claude") -> list[dict]:
    """Turn the model's JSON into findings with [x, y, w, h] boxes in original-photo pixels."""
    findings = []
    for d in out.get("defects", []) or []:
        try:
            x0, y0, x1, y1 = [float(v) for v in d["box"]]
        except (KeyError, TypeError, ValueError):
            continue
        if box_mode == "norm1000":
            x0, x1, y0, y1 = x0 * w / 1000, x1 * w / 1000, y0 * h / 1000, y1 * h / 1000
        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:          # empty or back-to-front box: unusable
            continue
        label = str(d.get("type", "")).strip().lower().replace(" ", "_")
        if label not in CLASSES:
            label = "anomaly"
        box = [int(x0 / scale), int(y0 / scale), int((x1 - x0) / scale), int((y1 - y0) / scale)]
        box[2], box[3] = min(box[2], W0 - box[0]), min(box[3], H0 - box[1])
        try:
            conf = float(d.get("confidence", 0.5))
        except (TypeError, ValueError):
            conf = 0.5
        findings.append({"label": label, "score": round(max(0.0, min(1.0, conf)), 2), "box": box,
                         "hint": str(d.get("reason", "")).strip() or default_hint})
    return findings


def inspect(img: np.ndarray, board: str | None = None, model: str | None = None, client=None) -> dict:
    """Return {"findings": [...], "notes": str, "summary": str, "model": str}. Boxes are in
    original-photo pixels as [x, y, w, h]."""
    if client is None:
        key = get_key()
        if not key:
            raise RuntimeError("No Anthropic API key yet. Add it in the app (Claude vision > key).")
        try:
            import anthropic
        except ImportError:
            raise RuntimeError("Claude vision needs the anthropic library: pip install anthropic")
        client = anthropic.Anthropic(api_key=key)
    model = model or DEFAULT_MODEL
    data, w, h, scale = _encode(img)
    msg = client.messages.create(
        model=model, max_tokens=2000, system=SYSTEM,
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": data}},
            {"type": "text", "text": build_prompt(w, h, board)},
        ]}],
    )
    text = "".join(getattr(b, "text", "") for b in msg.content)
    out = _parse(text)

    H0, W0 = img.shape[:2]
    findings = to_findings(out, w, h, scale, W0, H0)
    return {"findings": findings, "notes": str(out.get("image_notes", "") or "").strip(),
            "summary": str(out.get("summary", "") or "").strip(), "model": model}
