"""
local_check.py - FREE defect detection with an open-source vision AI running on your Mac.

Uses Ollama (https://ollama.com), a free app that runs AI models locally. Photos never leave
your computer, there is no API key and nothing to pay.

Set up once:
    1. Install Ollama from ollama.com and open it.
    2. In Terminal:   ollama pull qwen3-vl:4b-instruct     (about 3 GB; right for a MacBook Air)
                 or   ollama pull qwen3-vl:8b-instruct     (about 6 GB; a bit better, needs 16 GB RAM)
    3. Set "local_model" in aoi_config.json to the one you pulled.

Small local models are weaker than Claude at spotting fine solder defects: expect more
misses and false alarms, and review every finding.
"""

from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request

import cv2
import numpy as np

import claude_check as cc

OLLAMA = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3-vl:4b-instruct"
MAX_SIDE = 896           # smaller than for Claude: local models are slow on big images
KEEP_ALIVE = "5m"        # keep the model loaded between photos, then free the memory (setting: local_keep_alive)


def _box_mode(model: str) -> str:
    # Qwen2.5-VL answers in pixels of the image; Qwen3-VL and most others on a 0-1000 scale
    return "pixels" if "qwen2.5" in model.lower() else "norm1000"


def _get(path: str, timeout: float = 1.0):
    with urllib.request.urlopen(OLLAMA + path, timeout=timeout) as r:
        return json.loads(r.read())


def status(model: str | None = None) -> dict:
    """Is Ollama running, and is the model downloaded?"""
    model = model or DEFAULT_MODEL
    try:
        tags = _get("/api/tags")
    except Exception:
        return {"running": False, "installed": False, "model": model}
    names = [m.get("name", "") for m in tags.get("models", [])]
    want = model if ":" in model else model + ":latest"
    return {"running": True, "installed": want in names, "model": model, "available": names}


def warm_up(model: str | None = None, keep_alive: str | None = None) -> None:
    """Load the model into memory now, so the first photo does not wait for it."""
    body = json.dumps({"model": model or DEFAULT_MODEL, "keep_alive": keep_alive or KEEP_ALIVE}).encode()
    try:
        req = urllib.request.Request(OLLAMA + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=300).read()
    except Exception:
        pass


def unload(model: str | None = None) -> None:
    """Free the memory the model uses right now (when the AI inspector is switched off)."""
    body = json.dumps({"model": model or DEFAULT_MODEL, "keep_alive": 0}).encode()
    try:
        req = urllib.request.Request(OLLAMA + "/api/generate", data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=30).read()
    except Exception:
        pass


def inspect(img: np.ndarray, board: str | None = None, model: str | None = None, post=None,
            max_side: int | None = None, keep_alive: str | None = None) -> dict:
    model = model or DEFAULT_MODEL
    mode = _box_mode(model)
    H0, W0 = img.shape[:2]
    scale = min(1.0, (max_side or MAX_SIDE) / max(H0, W0))
    small = cv2.resize(img, (round(W0 * scale), round(H0 * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else img
    if mode == "pixels":                      # Qwen2.5-VL works on multiples of 28 pixels
        w28, h28 = max(28, small.shape[1] // 28 * 28), max(28, small.shape[0] // 28 * 28)
        small = cv2.resize(small, (w28, h28), interpolation=cv2.INTER_AREA)
    h, w = small.shape[:2]
    sx, sy = w / W0, h / H0
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 92])
    body = {
        "model": model, "stream": False, "format": "json", "keep_alive": keep_alive or KEEP_ALIVE,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 700},
        "messages": [
            {"role": "system", "content": cc.SYSTEM},
            {"role": "user", "content": cc.build_prompt(w, h, board, mode),
             "images": [base64.b64encode(buf.tobytes()).decode()]},
        ],
    }
    if post is None:
        def post(b):
            req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(b).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    return json.loads(r.read())
            except urllib.error.URLError as e:
                raise RuntimeError("Ollama is not running. Open the Ollama app, then try again.") from e
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="ignore")[:200]
                if e.code == 404:
                    raise RuntimeError(f"Model {model} is not downloaded. In Terminal run: ollama pull {model}") from e
                raise RuntimeError(f"Ollama error {e.code}: {detail}") from e
    reply = post(body)
    text = (reply.get("message") or {}).get("content", "")
    out = cc._parse(text, "The local AI")
    # sx and sy are equal apart from rounding; to_findings takes one scale
    findings = cc.to_findings(out, w, h, (sx + sy) / 2, W0, H0, mode, default_hint="Seen by the local AI")
    return {"findings": findings, "notes": str(out.get("image_notes", "") or "").strip(),
            "summary": str(out.get("summary", "") or "").strip(), "model": model}
