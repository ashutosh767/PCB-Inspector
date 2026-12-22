// tool.js - shared by the Inspect and Datasets pages: small helpers and the box editor.
"use strict";
const $ = s => document.querySelector(s);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x));
const num = n => n.toLocaleString("en-US"), many = (n, one, more = one + "s") => `${num(n)} ${n === 1 ? one : more}`;
const NAME = { solder_bridge: "Solder bridge", insufficient_solder: "Too little solder", excess_solder: "Too much solder", missing_component: "Missing part", component_shift: "Shifted part",
  lifted_lead: "Lifted lead", cold_joint: "Cold joint", tombstone: "Tombstone", wrong_polarity: "Wrong polarity", solder_ball: "Solder balls" };
const label = k => NAME[k] || k.replaceAll("_", " ");

async function api(path, body) {
  let r;
  try { r = await fetch(path, body === undefined ? undefined : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); }
  catch { throw new Error("The app is not answering. Check that its Terminal window is still open."); }
  let d; try { d = await r.json(); } catch { throw new Error(`The app sent an answer this page can't read (${r.status}).`); }
  if (!r.ok || d.error) throw new Error(d.error || `Something went wrong (${r.status}).`);
  return d;
}
let toastTimer;
function toast(text, undo, bad) {
  const t = $("#toast"), home = document.querySelector("dialog[open]:not(.ask)") || document.body; // a page behind an open dialog can't be clicked
  if (t.parentNode !== home) { home.append(t); if (home !== document.body) home.addEventListener("close", () => document.body.append(t), { once: true }); }
  t.replaceChildren(el("span", "", text)); t.className = "show" + (bad ? " bad" : "");
  if (undo) { const b = el("button", "", "Undo"); b.type = "button"; b.onclick = async () => { t.className = ""; try { await undo(); } catch (e) { toast(e.message, null, true); } }; t.append(b); }
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.className = "", undo || bad ? 9000 : 3500);
}
const oops = e => toast(e.message, null, true);
// ask(): a small question box. Returns the typed / chosen value, true, or null when cancelled.
function ask({ title, text, ok = "OK", field, options, value = "", danger }) {
  return new Promise(done => {
    const d = el("dialog", "ask"), f = el("form"); f.method = "dialog"; f.append(el("h2", "", title)); if (text) f.append(el("p", "", text));
    let inp; if (options) { inp = el("select"); for (const [v, t] of options) { const o = el("option", "", t); o.value = v; inp.append(o); } } else if (field) { inp = el("input"); inp.value = value; inp.required = true; inp.autocomplete = "off"; }
    if (inp) { inp.id = "askField"; const l = el("label", "", field || ""); l.htmlFor = "askField"; f.append(l, inp); }
    const row = el("div", "row"), no = el("button", "btn", "Cancel"), yes = el("button", "btn solid" + (danger ? " danger" : ""), ok); no.type = "button"; no.onclick = () => d.close(); yes.value = "ok"; row.append(no, yes); f.append(row);
    d.append(f); document.body.append(d); d.onclose = () => { done(d.returnValue === "ok" ? (inp ? inp.value.trim() : true) : null); d.remove(); }; d.showModal(); (inp || yes).focus();
  });
}
if (location.protocol === "file:") {
  document.body.classList.add("offline"); const m = el("div", "offmsg"); m.append(el("h1", "", "Start the app first"), el("p", "", "This page works with your camera and your datasets, so it needs the app running. In the PCB_Inspector folder, double-click Start PCB Inspector website.command. This site then opens by itself.")); document.body.append(m);
}

// ---------- box editor ----------
// Boxes are kept as fractions of the photo: {label, x, y, w, h, ...anything else}.
class BoxEditor {
  constructor(root, onChange) {
    this.root = root; this.onChange = onChange || (() => {}); this.boxes = []; this.sel = -1; this.draw = null; this.past = []; this.z = 1; this.tx = this.ty = 0; this.ready = false;
    root.classList.add("ed"); root.tabIndex = 0; this.pic = el("div", "pic"); this.img = el("img"); this.img.alt = ""; this.img.draggable = false; this.layer = el("div", "layer"); this.pic.append(this.img, this.layer); root.append(this.pic);
    root.addEventListener("pointerdown", e => this.down(e)); root.addEventListener("pointermove", e => this.move(e));
    for (const t of ["pointerup", "pointercancel"]) root.addEventListener(t, e => this.up(e));
    root.addEventListener("wheel", e => { if (!this.ready) return; e.preventDefault(); this.zoomAt(e.clientX, e.clientY, Math.exp(-e.deltaY * (e.ctrlKey ? .012 : .0022))); }, { passive: false });
    root.addEventListener("dblclick", e => { if (e.target === root || e.target === this.layer || e.target === this.img) this.fit(); });
    new ResizeObserver(() => this.fit()).observe(root);
  }
  load(src, boxes, alt) {
    this.ready = false; this.boxes = boxes.map(b => ({ ...b })); this.sel = -1; this.past = []; this.setDraw(null); this.layer.replaceChildren(); this.pic.style.visibility = "hidden"; this.img.alt = alt || "";
    return new Promise((ok, no) => { const turn = this.turn = (this.turn || 0) + 1;
      this.img.onload = () => { if (turn !== this.turn) return ok(false); this.ready = true; this.fit(); this.pic.style.visibility = ""; this.render(); ok(true); };
      this.img.onerror = () => turn === this.turn ? no(new Error("That photo could not be opened.")) : ok(false); this.img.src = src; });
  }
  get size() { return [this.img.naturalWidth, this.img.naturalHeight]; }
  // boxes in pixels, the way the app stores them
  pixels() { const [W, H] = this.size; return this.boxes.map(b => ({ label: b.label, box: [b.x * W, b.y * H, b.w * W, b.h * H] })); }
  remember() { this.past.push(JSON.stringify(this.boxes)); if (this.past.length > 100) this.past.shift(); }
  changed() { this.render(); this.onChange(); }
  undo() { if (!this.past.length) return false; this.boxes = JSON.parse(this.past.pop()); this.sel = -1; this.changed(); return true; }
  select(i) { this.sel = i; this.render(); this.onChange(true); }
  remove(i = this.sel) { if (i < 0) return; this.remember(); this.boxes.splice(i, 1); this.sel = -1; this.changed(); }
  relabel(i, k) { this.remember(); this.boxes[i].label = k; this.changed(); }
  clear() { if (!this.boxes.length) return; this.remember(); this.boxes = []; this.sel = -1; this.changed(); }
  setDraw(k) { this.draw = k; this.root.classList.toggle("drawing", !!k); if (this.onDraw) this.onDraw(k); }
  nudge(dx, dy) { const b = this.boxes[this.sel]; if (!b) return; const [W, H] = this.size; this.remember(); b.x = clamp(b.x + dx / W, 0, 1 - b.w); b.y = clamp(b.y + dy / H, 0, 1 - b.h); this.changed(); }
  fit() { if (!this.img.naturalWidth) return; const r = this.root, [W, H] = this.size, k = Math.min(r.clientWidth / W, r.clientHeight / H); if (!k) return; this.pw = W * k; this.ph = H * k; this.pic.style.width = this.pw + "px"; this.pic.style.height = this.ph + "px"; this.z = 1; this.tx = (r.clientWidth - this.pw) / 2; this.ty = (r.clientHeight - this.ph) / 2; this.place(); }
  zoomAt(cx, cy, f) { const r = this.root.getBoundingClientRect(), x = cx - r.left, y = cy - r.top, z = clamp(this.z * f, 1, 10); f = z / this.z; this.tx = x - (x - this.tx) * f; this.ty = y - (y - this.ty) * f; this.z = z; if (z === 1) return this.fit(); this.keep(); this.place(); }
  keep() { const r = this.root, w = this.pw * this.z, h = this.ph * this.z, lim = (t, a, b) => b <= a ? (a - b) / 2 : clamp(t, a - b, 0); this.tx = lim(this.tx, r.clientWidth, w); this.ty = lim(this.ty, r.clientHeight, h); }
  place() { this.pic.style.transform = `translate(${this.tx}px,${this.ty}px) scale(${this.z})`; this.pic.style.setProperty("--z", this.z); }
  at(e) { const r = this.img.getBoundingClientRect(); return [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]; }
  render() {
    this.layer.replaceChildren(...this.boxes.map((b, i) => {
      const d = el("div", "bx" + (i === this.sel ? " sel" : "") + (b.y < .05 ? " in" : "")); d.dataset.i = i; d.style.cssText = `left:${b.x * 100}%;top:${b.y * 100}%;width:${b.w * 100}%;height:${b.h * 100}%`; d.append(el("span", "", label(b.label) + (b.score ? ` ${Math.round(b.score * 100)}%` : "")));
      if (i === this.sel) for (const h of ["nw", "n", "ne", "e", "se", "s", "sw", "w"]) { const k = el("i", h); k.dataset.h = h; d.append(k); }
      return d; }));
  }
  down(e) {
    if (!this.ready || e.button > 0) return; this.root.focus({ preventScroll: true }); this.root.setPointerCapture(e.pointerId); const p = this.at(e), t = e.target;
    if (this.draw) { this.remember(); const x = clamp(p[0]), y = clamp(p[1]); this.boxes.push({ label: this.draw, x, y, w: 0, h: 0, mine: true }); this.sel = this.boxes.length - 1; this.act = { kind: "new", x, y }; this.render(); return; }
    const bx = t.closest && t.closest(".bx");
    if (t.dataset && t.dataset.h) { this.act = { kind: "size", h: t.dataset.h, b0: { ...this.boxes[this.sel] }, p }; return; }
    if (bx) { // clicking again on overlapping boxes picks the smallest one under the pointer
      const under = this.boxes.map((b, i) => [b.w * b.h, i, b]).filter(([, , b]) => p[0] >= b.x && p[0] <= b.x + b.w && p[1] >= b.y && p[1] <= b.y + b.h).sort((a, b) => a[0] - b[0]); const i = t.tagName === "SPAN" || !under.length ? +bx.dataset.i : under[0][1];
      this.select(i); this.act = { kind: "move", b0: { ...this.boxes[i] }, p }; return; }
    this.act = { kind: "pan", x: e.clientX, y: e.clientY, tx: this.tx, ty: this.ty }; if (this.sel >= 0) this.select(-1);
  }
  move(e) {
    const a = this.act; if (!a) return; const p = this.at(e), b = this.boxes[this.sel];
    if (a.kind === "pan") { if (this.z > 1) { this.tx = a.tx + e.clientX - a.x; this.ty = a.ty + e.clientY - a.y; this.keep(); this.place(); } return; }
    if (a.kind === "new") { const x = clamp(p[0]), y = clamp(p[1]); b.x = Math.min(a.x, x); b.y = Math.min(a.y, y); b.w = Math.abs(x - a.x); b.h = Math.abs(y - a.y); return this.render(); }
    const dx = p[0] - a.p[0], dy = p[1] - a.p[1]; if (!a.on) { const r = this.img.getBoundingClientRect(); if (Math.hypot(dx * r.width, dy * r.height) < 3) return; a.on = true; this.remember(); }
    if (a.kind === "move") { b.x = clamp(a.b0.x + dx, 0, 1 - b.w); b.y = clamp(a.b0.y + dy, 0, 1 - b.h); }
    else { let x0 = a.b0.x, y0 = a.b0.y, x1 = x0 + a.b0.w, y1 = y0 + a.b0.h; const m = .004; if (a.h.includes("w")) x0 = clamp(x0 + dx, 0, x1 - m); if (a.h.includes("e")) x1 = clamp(x1 + dx, x0 + m, 1); if (a.h.includes("n")) y0 = clamp(y0 + dy, 0, y1 - m); if (a.h.includes("s")) y1 = clamp(y1 + dy, y0 + m, 1); Object.assign(b, { x: x0, y: y0, w: x1 - x0, h: y1 - y0 }); }
    this.render();
  }
  up() {
    const a = this.act; this.act = null; if (!a) return;
    if (a.kind === "new") { const b = this.boxes[this.sel], [W, H] = this.size; if (b.w * W < 6 || b.h * H < 6) { this.boxes.pop(); this.past.pop(); this.sel = -1; this.render(); } else { this.setDraw(null); this.changed(); } }
    else if (a.on) this.changed();
  }
  key(e) { // returns true when the key was used
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "z") return this.undo(), true;
    if (e.metaKey || e.ctrlKey) return false;
    if (e.key === "Escape" && this.draw) return this.setDraw(null), true;
    if ((e.key === "Delete" || e.key === "Backspace") && this.sel >= 0) return this.remove(), true;
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (d && e.altKey && this.sel >= 0) { const s = e.shiftKey ? 12 : 2; return this.nudge(d[0] * s, d[1] * s), true; }
    return false;
  }
}
// the list of boxes beside a photo: change a type, pick or delete a box
function boxList(ed, ul, classes, note) {
  ul.replaceChildren(...ed.boxes.map((b, i) => {
    const li = el("li", i === ed.sel ? "sel" : ""), s = el("select"), x = el("button", "x", "Delete"); s.setAttribute("aria-label", `Type of box ${i + 1}`); x.type = "button"; x.setAttribute("aria-label", `Delete box ${i + 1}, ${label(b.label)}`);
    for (const c of classes) { const o = el("option", "", label(c)); o.value = c; s.append(o); } s.value = b.label; s.onchange = () => ed.relabel(i, s.value); x.onclick = e => { e.stopPropagation(); ed.remove(i); };
    li.append(s, x); const n = note && note(b); if (n) li.append(el("small", "", n)); li.onclick = e => { if (e.target !== s) ed.select(i); }; return li; }));
}
const typing = e => /^(INPUT|SELECT|TEXTAREA)$/.test(e.target.tagName) || document.querySelector("dialog[open].ask");
