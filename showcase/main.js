// main.js - page behaviour. All project numbers come from data.js (made by build_data.py).
"use strict";
{
const $ = s => document.querySelector(s), D = window.PROJECT, calm = matchMedia("(prefers-reduced-motion:reduce)").matches;
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)), step = (a, b, x) => { x = clamp((x - a) / (b - a)); return x * x * (3 - 2 * x); }, mix = (a, b, t) => a + (b - a) * t;
const NAME = { solder_bridge: "Solder bridge", insufficient_solder: "Too little solder", excess_solder: "Too much solder", missing_component: "Missing part", component_shift: "Shifted part",
  lifted_lead: "Lifted lead", cold_joint: "Cold joint", tombstone: "Tombstone", wrong_polarity: "Wrong polarity", solder_ball: "Solder balls" };
const num = n => n.toLocaleString("en-US"), pc = x => Math.round(x * 100) + "%", S = D.scores, narrow = () => innerWidth <= 900;

// ---------- lettering drawn as circuit tracks: [path, width, via positions] ----------
const G = { P: ["M0 6V0H3L4 1V2L3 3H0", 4, [[0, 6]]], C: ["M4 0H1L0 1V5L1 6H4", 4, [[4, 0], [4, 6]]], B: ["M0 3H3L4 2V1L3 0H0V6H3L4 5V4L3 3", 4, []], I: ["M0 0V6", 0, [[0, 0], [0, 6]]],
  N: ["M0 6V0L4 6V0", 4, [[0, 6], [4, 0]]], S: ["M4 0H1L0 1V2L1 3H3L4 4V5L3 6H0", 4, [[4, 0], [0, 6]]], E: ["M4 0H0V6H4M0 3H3", 4, [[4, 0], [3, 3], [4, 6]]], T: ["M0 0H4M2 0V6", 4, [[2, 6]]],
  O: ["M1 0H3L4 1V5L3 6H1L0 5V1Z", 4, []], R: ["M0 6V0H3L4 1V2L3 3H0M1.6 3L4 5V6", 4, [[0, 6], [4, 6]]], A: ["M0 6V2L2 0L4 2V6M0 4H4", 4, [[0, 6], [4, 6]]], F: ["M4 0H0V6M0 3H3", 4, [[4, 0], [3, 3], [0, 6]]], L: ["M0 0V6H4", 4, [[0, 0], [4, 6]]] };
function letter(svg, word, first = 0) {
  let x = 0; const out = [];
  [...word].forEach((ch, i) => {
    const [d, w, vias] = G[ch];
    out.push(`<g style="--i:${first + i}" transform="translate(${x} 0)"><path pathLength="1" d="${d}"/>${vias.map(v => `<circle cx="${v[0]}" cy="${v[1]}" r=".8"/><circle class="h" cx="${v[0]}" cy="${v[1]}" r=".34"/>`).join("")}</g>`);
    x += w + 1.75;
  });
  svg.setAttribute("viewBox", `-.8 -.8 ${x - 1.75 + 1.6} 7.6`); svg.classList.add("tr"); svg.innerHTML = out.join("");
}
letter($("#t1"), "PCB"); letter($("#t2"), "INSPECTOR", 3); letter($("#t3"), "FAIL"); letter($("#t4"), "PASS");
$("#t1").classList.add("draw"); $("#t2").classList.add("draw");
const onSee = (node, fn, o = { threshold: .25 }) => { const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { fn(); io.disconnect(); } }), o); io.observe(node); };
onSee($("#t4"), () => $("#t4").classList.add("draw"), { threshold: .1 });

// ---------- opening scene ----------
const TAGS = [["mcu", 0, "Chip pins", "bridges, too little solder"], ["jst", 1, "Connector pins", "too little solder"], ["coil", 0, "Inductors", "shifted off their pads"], ["chip", 18, "Small parts", "missing or shifted"], ["sot", 0, "Small chips", "too much solder"]];
const tags = TAGS.map(([g, n, a, b]) => { const d = el("div"); d.append(el("i")); const t = el("b", "", a); t.append(el("em", "", b)); d.append(t); $("#tags").append(d); return d; });
const SEQ = ["component_shift", "missing_component", "excess_solder", "solder_bridge", "insufficient_solder"];
const marks = SEQ.map(k => { const m = el("div", "mark"); m.append(el("span", "", NAME[k])); $("#marks").append(m); const li = el("li"); li.append(el("span", "", NAME[k]), el("span", "", "1")); $("#tally").append(li); return [k, m, li]; });
let board = null; const cv = $("#board"), stage = $(".stage");
try { board = createBoard(cv); } catch (e) { console.error(e); }
if (board) {
  let dpr = Math.min(devicePixelRatio || 1, 2), W, H, spin = 0, tip = 0, vs = 0, grab = null, born = performance.now(), slow = 0, last = 0, px = 0, py = 0, live = true, sp = null, raf = 0;
  const size = () => { W = cv.clientWidth; H = cv.clientHeight; board.resize(W, H, dpr); wake(); };
  cv.addEventListener("pointerdown", e => { grab = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); });
  cv.addEventListener("pointermove", e => { px = e.clientX / W - .5; py = e.clientY / H - .5; if (grab) { vs = (e.clientX - grab[0]) * .007; spin += vs; tip = clamp(tip + (e.clientY - grab[1]) * .004, -.35, .5); grab = [e.clientX, e.clientY]; } });
  for (const t of ["pointerup", "pointercancel"]) cv.addEventListener(t, () => grab = null);
  const frame = now => {
    raf = 0; if (!live) return;
    const dt = Math.min(50, now - last); last = now; const t = calm ? 0 : now / 1000;
    const p = clamp(-stage.getBoundingClientRect().top / (stage.offsetHeight - innerHeight));
    sp = sp == null || calm ? p : mix(sp, p, 1 - Math.exp(-dt / 90));
    if (!grab) { spin += vs; vs *= .94; }
    const nar = narrow(), asp = W / H, fit = Math.max(1, 1.22 / asp);
    const a = step(.1, .3, sp) * (1 - step(.46, .6, sp)), b = step(.5, .66, sp), hold = 1 - b;
    if (b > .5) { spin *= .9; tip *= .9; }
    const idle = calm ? 0 : Math.sin(t * .35) * .14;
    const mx = calm ? 0 : px;
    const st = {
      time: t, drop: calm ? 1 : clamp((now - born - 350) / 2300), explode: a,
      yaw: (mix(-.52, .5, step(.08, .5, sp)) + idle + mx * .25 + spin) * hold, pitch: clamp(mix(mix(.66, .42, a), 1.5, b) + (tip + (calm ? 0 : py) * .08) * hold, .12, 1.52),
      dist: mix(mix(nar ? 98 : 104, nar ? 128 : 134, a), nar ? (asp > .6 ? 112 : 100) : 106, b) * fit, tx: 0, tz: 0,
      ox: nar ? 0 : mix(mix(.06, .26, a), .27, b), oy: mix(mix(nar ? (asp > .6 ? -.46 : -.36) : -.5, nar ? -.32 : -.2, a), nar ? .3 : 0, b),
      ring: step(.58, .68, sp), scan: mix(-30, 30, step(.66, .86, sp)),
    };
    board.draw(st);
    const lead = 1 - step(.03, .13, sp); $(".title").style.transform = `translateY(${-(1 - lead) * 60}vh)`; $(".intro").style.opacity = lead; $(".intro").style.transform = `translateY(${-(1 - lead) * 40}px)`;
    const ca = step(.2, .28, sp) * (1 - step(.44, .5, sp)), cb = step(.62, .68, sp); $(".cap-a").style.opacity = ca; $(".cap-b").style.opacity = cb;
    // labels: the leftmost sits highest, so no label crosses another one's line
    TAGS.map(([g, n], i) => [i, board.anchor(g, n)]).sort((u, v) => u[1][0] - v[1][0]).forEach(([i, q], row) => {
      const top = Math.min((nar ? H * .33 + row * 33 : 78 + row * 54), q[1] - 30), d = tags[i];
      d.style.opacity = step(.26 + row * .012, .3 + row * .012, sp) * (1 - step(.43, .47, sp)); d.style.transform = `translate(${q[0]}px,${top}px)`; d.firstChild.style.height = q[1] - top + "px";
    });
    let n = 0;
    for (const [k, m, li] of marks) {
      const [x, z, hx, hz] = board.defects[k], p0 = board.project(x - hx, .3, z - hz), p1 = board.project(x + hx, .3, z + hz), on = st.scan > z + hz && b > .9;
      n += on; li.classList.toggle("on", on); m.classList.toggle("r", nar && x > 5); m.classList.toggle("d", nar && k === "missing_component");
      const w = p1[0] - p0[0], h = p1[1] - p0[1]; m.style.cssText = `width:${w}px;height:${h}px;transform:translate(${p0[0]}px,${p0[1]}px);opacity:${on ? 1 : 0};transition:opacity .15s`;
    }
    $("#t3").style.opacity = n ? 1 : .12;
    $("#iris").style.clipPath = `circle(${step(.93, 1, sp) * Math.hypot(W, H) * .52}px at 50% 50%)`;
    slow = mix(slow, dt, .05); if (slow > 26 && dpr > 1.1 && now - born > 5000) { dpr = Math.max(1, dpr - .4); slow = 12; board.resize(W, H, dpr); }
    if (!calm || Math.abs(sp - p) > .0004 || grab || Math.abs(vs) > .0005) wake();
  };
  const wake = () => { if (!raf && live) raf = requestAnimationFrame(frame); };
  new IntersectionObserver(e => { live = e[0].isIntersecting; last = performance.now(); wake(); }).observe(stage);
  for (const t of ["scroll", "pointermove"]) addEventListener(t, wake, { passive: true });
  new ResizeObserver(size).observe(cv); size();
} else { stage.style.height = "auto"; stage.querySelectorAll(".cap,#tags,#marks").forEach(e => e.remove()); $(".hint").textContent = "This browser has no WebGL2, so the 3D board can’t be shown."; }

// ---------- defect close-ups ----------
{
  const base = { solder: 1, bridge: 0, excess: 0, cold: 0, lift: 0, balls: 0, miss: 0, tomb: 0, yaw: 0, off: 0, diode: 0, flip: 0 };
  const K = { // [side of the scene, shape when bad, explanation, extra shape in both states]
    solder_bridge: [-8, { bridge: 1 }, "Solder joins two pins that should be separate, so the board has a short circuit."],
    insufficient_solder: [-8, { solder: 0 }, "Too little solder. The bare copper pad shows and the pin has nothing holding it."],
    excess_solder: [-8, { excess: 1 }, "A ball of solder that hides the shape of the pin, so nobody can tell if the joint is sound."],
    missing_component: [8, { miss: 1 }, "Empty pads where a part should be."],
    component_shift: [8, { yaw: .5, off: .9 }, "The part has turned or slid off its pads."],
    lifted_lead: [-8, { lift: 1 }, "One pin is bent up and doesn’t touch its pad."],
    cold_joint: [-8, { cold: 1 }, "A dull, grainy, lumpy joint. The solder never melted properly, so it can crack."],
    tombstone: [8, { tomb: 1 }, "A small part stands up on one end, so the other end isn’t connected."],
    wrong_polarity: [8, { flip: 1 }, "A diode or capacitor is fitted the wrong way round. The stripe must match the line on the board.", { diode: 1 }],
    solder_ball: [-8, { balls: 1 }, "Loose beads of solder on the board. They can roll and cause a short circuit."] };
  const cj = $("#joint"); let J = null, key, bad = true, x = -8, shape = { ...base }, vel = {}, turn = .55, pitch = .62, tt = .55, tp = .62, grab = null, live = false, raf = 0, last = 0, res = .85, ms = 12, timer = 0;
  try { J = createJoint(cj); } catch (e) { console.error(e); }
  const btn = {};
  for (const k in K) { const b = el("button", "", NAME[k]); b.type = "button"; b.onclick = () => pick(k); btn[k] = b; (S.per_class[k] ? $("#known") : $("#unknown")).append(b); }
  const state = v => { bad = v; $("#bad").setAttribute("aria-pressed", v); $("#good").setAttribute("aria-pressed", !v); go(); };
  function pick(k) {
    key = k; for (const n in btn) btn[n].setAttribute("aria-pressed", n === k); $("#what").textContent = K[k][2];
    const s = S.per_class[k], n = D.data.boxes[k] || 0;
    $("#stat").textContent = s ? `${num(n)} labelled examples so far. In the last test the model found ${Math.round(s.recall * s.boxes)} of ${s.boxes}.` :
      k === "lifted_lead" ? "The last training had only four examples, too few to learn from." : "No labelled photos yet, so the model can’t find this one.";
    clearTimeout(timer); if (calm) state(true); else { state(false); timer = setTimeout(() => state(true), 750); }
  }
  $("#good").onclick = () => { clearTimeout(timer); state(false); }; $("#bad").onclick = () => { clearTimeout(timer); state(true); };
  cj.addEventListener("pointerdown", e => { grab = [e.clientX, e.clientY]; cj.setPointerCapture(e.pointerId); });
  cj.addEventListener("pointermove", e => { if (grab) { tt -= (e.clientX - grab[0]) * .008; tp = clamp(tp + (e.clientY - grab[1]) * .006, .18, 1.35); grab = [e.clientX, e.clientY]; go(); } });
  for (const t of ["pointerup", "pointercancel"]) cj.addEventListener(t, () => grab = null);
  const go = () => { if (!raf && live && J) raf = requestAnimationFrame(draw); };
  function draw(now) {
    raf = 0; const dt = Math.min(40, now - last); last = now; const [side, off, , both] = K[key], to = { ...base, ...both, ...(bad ? off : {}) };
    for (const k in base) { // a soft spring, so the solder overshoots a little like a liquid
      if (calm) { shape[k] = to[k]; continue; }
      if (k === "diode") { shape[k] = to[k]; continue; }
      let v = vel[k] || 0; for (let i = 0; i < 4; i++) { v += ((to[k] - shape[k]) * 60 - v * 11) * dt / 4000; shape[k] += v * dt / 4000; } vel[k] = v;
      if (k !== "yaw" && k !== "off" && k !== "flip") shape[k] = Math.max(0, shape[k]);
    }
    x = calm ? side : mix(x, side, 1 - Math.exp(-dt / 130)); turn = mix(turn, tt, .2); pitch = mix(pitch, tp, .2);
    const w = cj.clientWidth, h = cj.clientHeight, q = res * Math.max(1.7, Math.min(devicePixelRatio || 1, 2)); J.size(Math.round(w * q), Math.round(h * q));
    J.draw({ x, turn: turn + (calm ? 0 : Math.sin(now / 2600) * .16) + (side > 0 ? -.15 : 0), pitch, dist: 14.6, time: calm ? 0 : now / 1000, shape });
    ms = mix(ms, dt, .06); if (ms > 25 && res > .42) { res *= .82; ms = 14; }
    if (!calm || Math.abs(turn - tt) + Math.abs(pitch - tp) > .002) go();
  }
  new IntersectionObserver(e => { const was = live; live = e[0].isIntersecting; last = performance.now(); if (live && !was) pick(key); go(); }, { threshold: .2 }).observe(cj);
  new ResizeObserver(go).observe(cj); pick("solder_bridge");
}

// ---------- results ----------
{
  const cls = Object.entries(S.per_class), sorted = [...cls].sort((a, b) => b[1].recall - a[1].recall), worst = sorted.at(-1), ok = sorted.slice(0, -1);
  $("#rhead").textContent = `Strong on ${["zero", "one", "two", "three", "four", "five", "six"][ok.length]} defects, weak on ${NAME[worst[0]].toLowerCase()}s`;
  $("#rsub").textContent = `Measured on ${S.images} photos kept out of training. Averaged over the ${cls.length} defect types, the model found ${pc(S.recall)} of defects, and ${pc(S.precision)} of its boxes were right.`;
  const EXP = { recall: "Of the defects in the test photos, how many the model found.", precision: "Of the boxes the model drew, how many were real defects.", map50: "The standard overall score for finding and placing boxes. 100% is perfect." };
  const rows = sorted.map(([k, v]) => { const d = el("div", "bar"), a = el("span", "", NAME[k]), b = el("span"), i = el("i"), s = el("small"); i.style.setProperty("--v", "0%"); d.append(a, b, i, s); if (k === worst[0]) d.classList.add("low"); $("#bars").append(d); return { k, v, b, i, s }; });
  const set = m => { document.querySelectorAll("#metric button").forEach(b => b.setAttribute("aria-pressed", b.dataset.k === m)); $("#mexp").textContent = EXP[m]; rows.forEach(r => { r.b.textContent = pc(r.v[m]); r.i.style.setProperty("--v", r.v[m] * 100 + "%"); r.s.textContent = m === "recall" ? `${Math.round(r.v.recall * r.v.boxes)} of ${r.v.boxes} test examples` : ""; r.s.hidden = m !== "recall"; }); };
  document.querySelectorAll("#metric button").forEach(b => b.onclick = () => set(b.dataset.k)); set("recall"); rows.forEach(r => r.i.style.setProperty("--v", "0%")); onSee($("#bars"), () => set("recall"));

  const A = D.app; $("#appnote").textContent = `These scores are for photos at ${S.imgsz} px, the size it was trained on. The app ${A.imgsz === S.imgsz ? "checks at the same size" : `currently checks at ${A.imgsz} px`} and reports only what it is at least ${pc(A.conf)} sure of. At those settings it found ${A.test.found} of the ${A.test.total} test defects.`;
  const svg = $("#curve"), C = D.curve, best = C.indexOf(Math.max(...C)); let at = best; const say = i => $("#cread").textContent = `Round ${i + 1}: ${(C[i] * 100).toFixed(1)}%${i === best ? ", the best round" : ""}`;
  svg.setAttribute("aria-label", `Line chart. mAP50 rises from ${pc(C[0])} in round 1 to its best, ${pc(C[best])}, in round ${best + 1}.`);
  const draw = () => {
    const w = svg.clientWidth, h = svg.clientHeight, l = 44, b = 30, X = i => l + i / (C.length - 1) * (w - l - 10), Y = v => 10 + (1 - v / .6) * (h - b - 10);
    svg.innerHTML = [0, .2, .4, .6].map(v => `<line x1="${l}" x2="${w}" y1="${Y(v)}" y2="${Y(v)}" stroke="#15131533"/><text x="0" y="${Y(v) + 5}">${v * 100}%</text>`).join("") + [1, 20, 40, 60].map(n => `<text x="${X(n - 1)}" y="${h - 4}" text-anchor="${n === 60 ? "end" : "middle"}">${n}</text>`).join("") +
      `<polyline points="${C.map((v, i) => X(i) + "," + Y(v)).join(" ")}" fill="none" stroke="#151315" stroke-width="3" stroke-linejoin="round"/><line x1="${X(at)}" x2="${X(at)}" y1="10" y2="${h - b}" stroke="#151315" stroke-dasharray="3 4"/><circle cx="${X(at)}" cy="${Y(C[at])}" r="7" fill="#151315" stroke="#f6a9bd" stroke-width="3"/>`;
    svg.onpointermove = e => { at = clamp(Math.round((e.clientX - svg.getBoundingClientRect().left - l) / (w - l - 10) * (C.length - 1)), 0, C.length - 1); say(at); draw(); };
  };
  svg.onpointerleave = () => { at = best; say(at); draw(); }; svg.onkeydown = e => { const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key]; if (d) { e.preventDefault(); at = clamp(at + d, 0, C.length - 1); say(at); draw(); } };
  new ResizeObserver(draw).observe(svg); say(at);
  const hrs = (new Date(D.training.time) - new Date(D.training.started)) / 36e5;
  for (const [v, t] of [[D.checks.median + " s", "typical time to check one photo"], [num(D.checks.total), `photos checked in the app so far, ${D.checks.fail} of them FAIL`], [hrs.toFixed(1) + " h", `for the last full training: ${D.training.epochs} rounds at ${D.training.imgsz} px`], [num(D.split.train + D.split.val + D.split.test), `photos in that training: ${D.split.train} to learn, ${D.split.val} to validate, ${D.split.test} to test`]]) { const d = el("div"); d.append(el("dt", "", t), el("dd", "", v)); $("#facts").append(d); }
}

// ---------- dataset: every photo is one little board on its panel ----------
{
  const T = D.data, total = Object.values(T.boxes).reduce((a, b) => a + b, 0), BN = { SB: "Solder bridges", MS: "Missing parts", IS: "Too little solder", CS: "Shifted parts", ES: "Too much solder", GPB: "Good boards", CHECKED: "Saved from inspections", INSPECTIONS: "Learned from inspections" };
  $("#dhead").textContent = `${num(T.photos)} photos, ${num(total)} boxes drawn`;
  $("#dsub").textContent = `Each square is one labelled microscope photo in the datasets folder today. Copper squares have defects. Pink squares are the ${T.good} good boards, which teach the model what to leave alone.`;
  for (const b of [...T.batches].sort((a, c) => c.photos - a.photos)) {
    const d = el("a", "panel"), c = el("canvas"), cols = Math.ceil(Math.sqrt(b.photos * 1.15)), rows = Math.ceil(b.photos / cols), s = 12, q = Math.min(devicePixelRatio || 1, 2), x = c.getContext("2d");
    c.width = cols * s * q; c.height = rows * s * q; c.style.width = cols * s + "px"; c.style.height = rows * s + "px"; x.scale(q, q); c.setAttribute("role", "img"); c.setAttribute("aria-label", `${b.photos} photos, ${b.good} good`);
    const paint = n => { x.clearRect(0, 0, 999, 999); for (let i = 0; i < Math.min(n, b.photos); i++) { x.fillStyle = i < b.photos - b.good ? "#f0702c" : "#f6a9bd"; x.fillRect(i % cols * s, Math.floor(i / cols) * s, s - 3, s - 3); } };
    paint(b.photos); if (!calm) onSee(c, () => { const t0 = performance.now(), f = t => { const k = clamp((t - t0) / 900); paint(Math.ceil(b.photos * k)); if (k < 1) requestAnimationFrame(f); }; requestAnimationFrame(f); });
    const p = el("p", "", BN[b.name] || b.name); p.append(el("small", "", `${b.photos} photos`)); p.append(el("small", "", b.boxes ? `${num(b.boxes)} boxes` : "no defects")); d.href = "datasets.html#" + encodeURIComponent(b.name); d.append(c, p); $("#panels").append(d);
  }
  const ks = Object.entries(T.boxes).sort((a, b) => b[1] - a[1]); $("#kinds").style.setProperty("--max", ks[0][1]);
  for (const [k, n] of ks) { const d = el("div"); d.style.setProperty("--n", n); d.append(el("b", "", num(n)), NAME[k]); $("#kinds").append(d); }
}

// ---------- commands ----------
{
  for (const [t, c] of [["Go to the project folder", "cd ~/PCB_Inspector && source env/bin/activate"], ["Open this website with the live pages", "python showcase/server.py"], ["Train again, overnight", "caffeinate -i python train_model.py --epochs 60 --imgsz 960 --batch 2"], ["Update the scores on this page after training", "python showcase/build_data.py"]]) {
    const d = el("div", "cmd"), i = el("div"), b = el("button", "", "Copy"); b.type = "button"; b.setAttribute("aria-label", "Copy: " + t); i.append(el("p", "", t), el("code", "", c)); d.append(i, b); $("#cmds").append(d);
    b.onclick = async () => { let ok = true; try { await navigator.clipboard.writeText(c); } catch { const r = document.createRange(); r.selectNodeContents(i.lastChild); const s = getSelection(); s.removeAllRanges(); s.addRange(r); ok = document.execCommand("copy"); } b.textContent = ok ? "Copied" : "Press ⌘C"; setTimeout(() => b.textContent = "Copy", 1600); };
  }
}

// ---------- opened as a plain file: the live pages need the server ----------
if (location.protocol === "file:") $("#tnote").textContent = "These two pages need the app running. Double-click Start PCB Inspector website.command in the project folder, and this site opens with them switched on.";

// ---------- navigation colour and current section ----------
{
  const secs = [...document.querySelectorAll("[data-nav]")], nav = $("#nav"), COL = { black: "#151315", pink: "#f6a9bd", copper: "#f0702c", white: "#fff" };
  const mark = () => { const s = secs.findLast(e => e.getBoundingClientRect().top <= 72) || secs[0]; nav.classList.toggle("dark", s.dataset.nav === "dark"); const c = Object.keys(COL).find(k => s.classList.contains(k)); nav.style.setProperty("--navbg", c ? COL[c] : "transparent"); nav.querySelectorAll("span a").forEach(a => a.classList.toggle("on", a.hash === "#" + s.id)); };
  addEventListener("scroll", mark, { passive: true }); mark();
}
}
