// inspect.js - live microscope, photos checked as they are taken, corrections saved to the training data.
"use strict";
if (location.protocol !== "file:") {
const MAX = 8, v = $("#video"), CLASSES = Object.keys(NAME), photos = []; let cur = null, snapping = false, chain = Promise.resolve();
for (const k of CLASSES) { const o = el("option", "", label(k)); o.value = k; $("#kind").append(o); }

// ---------- camera ----------
const TEXT = { first: ["Connect the microscope", "Plug in the USB microscope and press Start camera. The browser asks once if it may use the camera: choose Allow."], wait: ["Starting the camera", "Finding the biggest picture that still moves smoothly. This takes a few seconds."],
  none: ["No USB camera found", "Plug the microscope straight into the Mac. It starts by itself. To use another camera, pick it in the list below."], denied: ["The camera is blocked", "Allow the camera for this site in the browser’s address bar (Safari: Settings for This Website), then press Start camera."],
  black: ["No picture from the camera", "Turn on the microscope light, close other apps that use the camera (Photo Booth, FaceTime, Zoom), then press Start camera."], lost: ["The microscope was unplugged", "Plug it back in and it starts again by itself."] };
let camState = "first";
function cam(state) { camState = state; const on = state === "on"; if (!on) { $("#camtitle").textContent = TEXT[state][0]; $("#camtext").textContent = TEXT[state][1]; $("#start").hidden = state === "wait"; } view(); }
async function fillCams() { const d = await Camera.devices(), s = $("#cams"); s.replaceChildren(...d.map((x, i) => { const o = el("option", "", x.label || `Camera ${i + 1}`); o.value = x.deviceId; return o; })); if (Camera.id && d.some(x => x.deviceId === Camera.id)) s.value = Camera.id; else { s.prepend(Object.assign(el("option", "", "Choose a camera"), { value: "" })); s.value = ""; } s.disabled = !d.length; Camera.known = d.map(x => x.deviceId); return d; }
async function start(id) { cam("wait"); Camera.id = null; const r = await Camera.start(v, id); if (r === "old") return; if (r === "ok") { const tr = Camera.stream.getVideoTracks()[0]; tr.onended = () => { if (Camera.stream && Camera.stream.getVideoTracks()[0] === tr) lost(); }; } await fillCams(); cam(r === "ok" ? "on" : r); }
function lost() { Camera.stop(); Camera.id = null; cam("lost"); fillCams(); }
async function plugs() { if (camState === "wait" || snapping || Camera.checking) return; Camera.checking = true; try { const d = await Camera.devices(), ids = d.map(x => x.deviceId), was = Camera.known || ids, added = d.filter(x => !was.includes(x.deviceId)); if (Camera.stream && Camera.id && !ids.includes(Camera.id)) return lost(); Camera.known = ids; if (added.length) { const u = Camera.usb(added); if (u && camState !== "first" && camState !== "denied") return start(u.deviceId); fillCams(); } } finally { Camera.checking = false; } }
$("#start").onclick = () => start(); $("#cams").onchange = e => { if (e.target.value) { show(null); start(e.target.value); } };
if (navigator.mediaDevices) { navigator.mediaDevices.addEventListener("devicechange", plugs); setInterval(plugs, 3000); }
setInterval(() => { const f = $("#focus"), on = camState === "on" && !cur && v.videoWidth; const p = on ? Camera.focus(v) : 0; f.classList.toggle("sharp", p > 60); f.querySelector("i").style.width = p + "%"; $("#focustext").textContent = !on ? "no live picture" : p > 60 ? "sharp" : p > 35 ? "almost" : "turn the focus wheel"; }, 400);
addEventListener("pagehide", () => Camera.stop());
addEventListener("pageshow", e => { if (e.persisted) location.reload(); });

async function snap() {
  if (snapping || cur || camState !== "on" || !v.videoWidth) return; if (photos.length >= MAX) return toast(`A board has up to ${MAX} photos. Start a new board to go on.`);
  snapping = true; view(); $("#flash").style.opacity = .75; setTimeout(() => $("#flash").style.opacity = 0, 80);
  try { const url = await Camera.photo(v), t = new Date(), p = n => String(n).padStart(2, "0"); add(`capture_${t.getFullYear()}-${p(t.getMonth() + 1)}-${p(t.getDate())}_${p(t.getHours())}${p(t.getMinutes())}${p(t.getSeconds())}_${photos.length + 1}.jpg`, url); }
  catch (e) { oops(e); } finally { snapping = false; view(); }
}
$("#shutter").onclick = snap;

// ---------- photos and checking ----------
async function files(list) { for (const f of [...list].filter(f => f.type.startsWith("image/"))) { if (photos.length >= MAX) return toast(`A board has up to ${MAX} photos. The rest were not added.`); const url = await new Promise((ok, no) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = no; r.readAsDataURL(f); }); add(f.name, url); } }
document.querySelectorAll(".files").forEach(b => b.onclick = () => $("#file").click()); $("#file").onchange = e => { files(e.target.files); e.target.value = ""; };
addEventListener("dragover", e => { e.preventDefault(); $("#stage").classList.add("drop"); }); addEventListener("dragleave", e => { if (!e.relatedTarget) $("#stage").classList.remove("drop"); }); addEventListener("drop", e => { e.preventDefault(); $("#stage").classList.remove("drop"); files(e.dataTransfer.files); });
function add(name, url) { const p = { name, url, state: "busy", boxes: [], saved: null }; photos.push(p); draw(); chain = chain.then(() => check(p)); }
async function check(p) {
  if (!photos.includes(p)) return; p.state = "busy"; draw();
  try { const r = await api("/api/analyze", { image: p.url, name: p.name, board: "auto", sensitivity: "normal", ai: "off" }); if (r.trimmed_image) p.url = r.trimmed_image; p.res = r; p.boxes = r.findings.map((f, i) => ({ label: f.label, x: f.box[0] / r.width, y: f.box[1] / r.height, w: f.box[2] / r.width, h: f.box[3] / r.height, score: f.score, by: f.sources, id: i, was: f.label })); p.first = JSON.stringify(p.boxes); p.state = "done"; }
  catch (e) { p.state = "error"; p.error = e.message; }
  draw(); if (cur === p) open(p);
}
const bad = p => p.boxes.length > 0;
function draw() {
  $("#strip").replaceChildren(...Array.from({ length: MAX }, (_, i) => { const p = photos[i]; if (!p) return el("div", "slot"); const b = el("button", "slot " + (p.state === "busy" ? "busy" : p.state === "error" ? "" : bad(p) ? "f" : "p")), im = el("img"); b.type = "button"; im.src = p.url; im.alt = ""; const t = p.state === "busy" ? "Checking" : p.state === "error" ? "Try again" : bad(p) ? `FAIL ${p.boxes.length}` : "PASS"; b.append(im, el("b", "", t + (p.saved ? ", saved" : ""))); b.setAttribute("aria-label", `Photo ${i + 1}: ${t}`); b.setAttribute("aria-pressed", p === cur); b.onclick = () => p.state === "error" ? (p.state = "busy", chain = chain.then(() => check(p)), draw()) : show(p); return b; }));
  const done = photos.filter(p => p.state === "done"), busy = photos.filter(p => p.state === "busy").length, f = done.filter(bad), n = {}; done.forEach(p => p.boxes.forEach(b => n[b.label] = (n[b.label] || 0) + 1));
  const V = $("#verdict"); V.className = "big " + (f.length ? "fail" : done.length && !busy ? "pass" : ""); V.textContent = f.length ? "FAIL" : busy ? "Checking" : done.length ? "PASS" : "Ready";
  const err = photos.find(p => p.state === "error");
  $("#summary").textContent = err ? `One photo could not be checked: ${err.error} Click it to try again.` : !photos.length ? "Take four to six photos that cover the board. Each one is checked by the trained model straight away." : `${done.length} of ${many(photos.length, "photo")} checked. ${f.length ? many(f.length, "photo has", "photos have") + " defects." : busy ? "" : "No defects found."}`;
  $("#tally").replaceChildren(...Object.entries(n).sort((a, b) => b[1] - a[1]).map(([k, c]) => { const li = el("li"); li.append(el("span", "", label(k)), el("span", "", c)); return li; }));
  $("#report").disabled = !done.length || busy; $("#fresh").disabled = !photos.length || busy;
}

// ---------- one photo, with its boxes ----------
const ed = new BoxEditor($("#ed"), only => { if (!cur) return; if (!only) { cur.boxes = ed.boxes; cur.touched = true; cur.changed = true; draw(); } side(); }); ed.onDraw = k => { $("#draw").classList.toggle("on", !!k); $("#draw").textContent = k ? "Drag on the photo" : "Draw a box"; };
function show(p) { cur = p; if (p) open(p); view(); draw(); }
function open(p) { ed.load(p.url, p.boxes, "Microscope photo").catch(oops); side(); }
function side() {
  const p = cur; if (!p) return; const done = p.state === "done"; $("#pverdict").textContent = !done ? "Checking" : bad(p) ? "FAIL" : "PASS"; $("#pverdict").className = "big " + (!done ? "" : bad(p) ? "fail" : "pass");
  const q = (p.res && p.res.quality.problems || []).join(" "); $("#pnote").textContent = !done ? "" : [p.boxes.length ? `${many(p.boxes.length, "defect")} boxed.` : "No defects found.", q].join(" ");
  boxList(ed, $("#list"), CLASSES, b => b.mine ? "Drawn by you" : `${(b.by || []).join(" and ")}${(b.by || []).includes("Trained model") ? `, ${Math.round(b.score * 100)}% sure` : ""}${b.was !== b.label ? ", type changed by you" : ""}`);
  const s = $("#save"); s.disabled = !done || p.saving || (p.saved && !p.changed); s.textContent = p.saving ? "Saving" : p.saved ? (p.changed ? "Save changes" : "Saved to training data") : "Save to training data"; $("#draw").disabled = !done;
}
function view() { const one = !!cur; $("#ed").hidden = !one; v.hidden = one || camState !== "on"; $("#cammsg").hidden = one || camState === "on"; $("#one").hidden = !one; $("#board").hidden = one; $("#live").hidden = !one; $("#shutter").disabled = one || camState !== "on" || snapping; }
$("#live").onclick = () => show(null); $("#draw").onclick = () => ed.setDraw(ed.draw ? null : $("#kind").value); $("#kind").onchange = () => { if (ed.draw) ed.setDraw($("#kind").value); };
$("#save").onclick = async () => {
  const p = cur; if (!p || p.saving) return; const a = JSON.parse(p.first), kept = p.boxes.filter(b => !b.mine), moved = b => { const o = a.find(x => x.id === b.id); return o && ["x", "y", "w", "h"].some(k => Math.abs(o[k] - b[k]) > 1e-4); };
  const changes = { right: kept.filter(b => b.was === b.label).length, wrong: a.length - kept.length, renamed: kept.filter(b => b.was !== b.label).length, added: p.boxes.length - kept.length, deleted: 0, moved: kept.filter(moved).length };
  p.saving = true; p.changed = false; side();
  try { const r = await api("/api/labels", { id: p.res.id, boxes: ed.pixels(), board: "board", changes }); p.saved = r; toast(`Saved. ${many(r.since_training, "inspection photo")} waiting for the next training.`); } catch (e) { p.changed = true; oops(e); }
  p.saving = false; draw(); side();
};
const unsaved = () => photos.some(p => p.touched && p.changed);
$("#fresh").onclick = async () => { if (unsaved() && !await ask({ title: "Start a new board?", text: "You corrected boxes that are not saved to the training data yet.", ok: "Start without saving", danger: true })) return; photos.length = 0; show(null); };
addEventListener("beforeunload", e => { if (unsaved()) e.preventDefault(); });
addEventListener("keydown", e => {
  if (typing(e)) return; if (cur && ed.key(e)) return e.preventDefault();
  if (e.key === "Escape" && cur) return show(null);
  if (e.code === "Space" && !cur) { e.preventDefault(); if (!e.repeat) snap(); return; }
  const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (cur && d && !e.altKey) { const n = photos[photos.indexOf(cur) + d]; if (n) { e.preventDefault(); show(n); } }
});

// ---------- report ----------
$("#report").onclick = async () => {
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]), done = photos.filter(p => p.state === "done"), fails = done.filter(bad).length, when = new Date().toLocaleString(); let out = "";
  for (const [i, p] of done.entries()) { const im = new Image(); im.src = p.url; await im.decode(); const c = document.createElement("canvas"), k = Math.min(1, 1400 / im.naturalWidth); c.width = im.naturalWidth * k; c.height = im.naturalHeight * k; const g = c.getContext("2d"); g.drawImage(im, 0, 0, c.width, c.height); g.lineWidth = 3; g.font = "600 17px Helvetica, Arial, sans-serif"; for (const b of p.boxes) { const x = b.x * c.width, y = b.y * c.height, t = label(b.label), w = g.measureText(t).width + 10, ty = y > 24 ? y - 24 : y; g.strokeStyle = g.fillStyle = "#f0702c"; g.strokeRect(x, y, b.w * c.width, b.h * c.height); g.fillRect(x, ty, w, 24); g.fillStyle = "#000"; g.fillText(t, x + 5, ty + 18); }
    out += `<section><h2>Photo ${i + 1}: ${bad(p) ? "FAIL" : "PASS"}</h2><p>${esc(p.name)}${p.touched ? " (corrected by hand)" : ""}. ${p.boxes.length ? esc(p.boxes.map(b => label(b.label)).join(", ")) : "No defects found"}.</p><img alt="" src="${c.toDataURL("image/jpeg", .85)}"></section>`; }
  const html = `<!doctype html><meta charset="utf-8"><title>PCB inspection report</title><style>body{font:16px/1.5 Helvetica,Arial,sans-serif;max-width:960px;margin:30px auto;padding:0 16px;color:#151315}img{width:100%}section{margin:36px 0;break-inside:avoid}h1{font-size:44px;margin:0}</style><h1>${fails ? "FAIL" : "PASS"}</h1><p>${esc(when)}. ${many(done.length, "photo")} checked, ${fails} with defects.</p>${out}`;
  const a = el("a"), t = new Date(); a.href = URL.createObjectURL(new Blob([html], { type: "text/html" })); a.download = `pcb_report_${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, "0")}-${String(t.getDate()).padStart(2, "0")}_${String(t.getHours()).padStart(2, "0")}${String(t.getMinutes()).padStart(2, "0")}.html`; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000);
};

// ---------- begin ----------
cam("first"); draw(); side();
(async () => { await fillCams(); let ok = false; try { ok = (await navigator.permissions.query({ name: "camera" })).state === "granted"; } catch {} if (ok && camState === "first") start(); })();
api("/api/showcase").then(r => { if (!r.model.length) toast("No trained model found in models/. Only the pin check will run until you train one.", null, true); }).catch(oops);
}
