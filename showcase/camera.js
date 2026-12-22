// camera.js - the USB microscope. The same approach as the earlier app: the live view uses the biggest picture that
// still moves smoothly, and each photo is taken at the sharpest size that gave a real (not black) picture.
"use strict";
const Camera = {
  SIZES: [[2592, 1944], [1920, 1080], [1280, 960], [1280, 720], [800, 600], [640, 480]], BUILTIN: /facetime|built-?in|iphone|ipad|continuity|desk view|virtual|obs/i,
  stream: null, id: null, turn: 0, live: {}, sharp: {}, known: null, closed: false,
  wait: (p, ms) => { let t; return Promise.race([p, new Promise((_, no) => t = setTimeout(() => no(new Error("The camera did not answer")), ms))]).finally(() => clearTimeout(t)); },
  nap: ms => new Promise(r => setTimeout(r, ms)),
  async devices() { try { return (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "videoinput"); } catch { return []; } },
  usb(devs) { return devs.find(d => /usb|microscope|2\.0|uvc|digital/i.test(d.label) && !this.BUILTIN.test(d.label)) || devs.find(d => d.label && !this.BUILTIN.test(d.label)); },
  // camera.open gives up on a stream that arrives after the time limit, and closes it
  async open(id, w, h) { let late = false; const p = navigator.mediaDevices.getUserMedia({ video: { deviceId: id ? { exact: id } : undefined, width: { ideal: w }, height: { ideal: h }, frameRate: { ideal: 30 } } }); p.then(s => { if (late) s.getTracks().forEach(t => t.stop()); }, () => {}); try { return await this.wait(p, id ? 8000 : 60000); } catch (e) { late = true; throw e; } },
  async real(v, ms) { const c = document.createElement("canvas"); c.width = 64; c.height = 48; const g = c.getContext("2d", { willReadFrequently: true }), end = Date.now() + ms;
    while (Date.now() < end) { await this.nap(200); if (!v.videoWidth || v.readyState < 2) continue; g.drawImage(v, 0, 0, 64, 48); const d = g.getImageData(0, 0, 64, 48).data; let top = 0, sum = 0; for (let i = 0; i < d.length; i += 4) { const l = d[i] + d[i + 1] + d[i + 2]; sum += l; if (l > top) top = l; } if (top > 45 || sum / (d.length / 4) > 12) return true; } return false; },
  async fps(v, ms) { if (!v.requestVideoFrameCallback) return 30; let n = 0, on = true; const t = performance.now(), cb = () => { n++; if (on) v.requestVideoFrameCallback(cb); }; v.requestVideoFrameCallback(cb); await this.nap(ms); on = false; return n * 1000 / (performance.now() - t); },
  stop() { this.turn++; this.drop(); }, drop() { if (this.stream) this.stream.getTracks().forEach(t => t.stop()); this.stream = null; },
  // start(video, id): returns "ok", "none" (no USB camera), "denied", "black" or "old" (another start took over)
  async start(v, id) {
    this.stop(); const turn = this.turn, mine = () => turn === this.turn;
    if (!navigator.mediaDevices) return "black";
    if (!id) { let devs = await this.devices();
      if (!devs.length) return "none";
      if (devs.every(d => !d.label)) { let s; try { s = await this.open(null, 1280, 960); } catch (e) { return /NotAllowed|Security/.test(e.name) ? "denied" : "black"; } devs = await this.devices(); s.getTracks().forEach(t => t.stop()); if (!mine()) return "old"; }
      const u = this.usb(devs); if (!u) return "none"; id = u.deviceId; }
    const good = this.live[id], sizes = good ? [good, ...this.SIZES.filter(s => s !== good)] : this.SIZES; let best = null, err = null;
    const take = async s => { let st; try { st = await this.open(id, ...s); } catch (e) { err = e; return false; } if (!mine()) { st.getTracks().forEach(t => t.stop()); return false; } this.stream = st; v.srcObject = st; try { await v.play(); } catch {} return true; };
    const keep = s => { this.live[id] = s; this.id = id; return "ok"; };
    for (const [i, s] of sizes.entries()) {
      if (!mine()) return "old"; if (!await take(s)) { if (!mine()) return "old"; if (err && /NotAllowed|Security/.test(err.name)) return "denied"; continue; }
      if (await this.real(v, i ? 2500 : 3500)) { if (!mine()) return "old"; const got = [v.videoWidth, v.videoHeight], p = this.sharp[id]; if (!p || got[0] * got[1] > p[0] * p[1]) this.sharp[id] = got; const f = await this.fps(v, 1000); if (!mine()) return "old"; if (f >= 20 || i === sizes.length - 1) return keep(s); if (!best || f > best.f) best = { s, f }; }
      if (mine()) this.drop();
    }
    if (!mine()) return "old"; if (best && await take(best.s)) return keep(best.s); return mine() ? "black" : "old";
  },
  grab(v) { const c = document.createElement("canvas"); c.width = v.videoWidth; c.height = v.videoHeight; c.getContext("2d").drawImage(v, 0, 0); return c; },
  async photo(v) {
    let c = this.grab(v); const tr = this.stream.getVideoTracks()[0], big = this.sharp[this.id], now = [v.videoWidth, v.videoHeight], area = now[0] * now[1];
    if (tr.applyConstraints && big && big[0] * big[1] > area * 1.2) {
      try { await this.wait(tr.applyConstraints({ width: { ideal: big[0] }, height: { ideal: big[1] }, frameRate: { ideal: 30 } }), 3000); const t = Date.now(); while (Date.now() - t < 2500 && v.videoWidth * v.videoHeight <= area) await this.nap(40); if (v.videoWidth * v.videoHeight > area && await this.real(v, 1500)) { await this.nap(150); c = this.grab(v); } } catch {}
      try { await this.wait(tr.applyConstraints({ width: { ideal: now[0] }, height: { ideal: now[1] }, frameRate: { ideal: 30 } }), 3000); } catch {}
    }
    return c.toDataURL("image/jpeg", .95);
  },
  focusCanvas: null,
  focus(v) { // how much fine detail the middle of the picture has, 0 to 100
    const c = this.focusCanvas || (this.focusCanvas = document.createElement("canvas")), W = c.width = 240, H = c.height = 160, g = c.getContext("2d", { willReadFrequently: true }), w = v.videoWidth / 3, h = v.videoHeight / 3; g.drawImage(v, w, h, w, h, 0, 0, W, H); const d = g.getImageData(0, 0, W, H).data, L = new Float32Array(W * H); for (let i = 0; i < W * H; i++) L[i] = .299 * d[i * 4] + .587 * d[i * 4 + 1] + .114 * d[i * 4 + 2];
    let s = 0, q = 0, n = 0; for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x, l = 4 * L[i] - L[i - 1] - L[i + 1] - L[i - W] - L[i + W]; s += l; q += l * l; n++; } return clamp(Math.sqrt(q / n - (s / n) ** 2) * 5, 0, 100); },
};
