// board.js - the 3D circuit board at the top of the page, drawn with plain WebGL2 (no libraries).
// Units are millimetres. x = right, y = up, z = towards the viewer. The board's top face is y = 0.
"use strict";
window.createBoard = function (canvas) {
  const gl = canvas.getContext("webgl2", { antialias: true, alpha: true, premultipliedAlpha: true });
  if (!gl) return null;

  // ---------- small vector / matrix helpers ----------
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = a => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const mul = (a, b) => {
    const o = new Float32Array(16);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  };
  const lookAt = (e, t, up) => {
    const z = norm(sub(e, t)), x = norm(cross(up, z)), y = cross(z, x);
    return new Float32Array([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1]);
  };
  const persp = (fov, asp, n, f, ox, oy) => {          // ox, oy move the picture on screen (-1..1)
    const t = 1 / Math.tan(fov / 2);
    return new Float32Array([t / asp, 0, 0, 0, 0, t, 0, 0, -ox, -oy, (f + n) / (n - f), -1, 0, 0, 2 * f * n / (n - f), 0]);
  };
  const ortho = (s, n, f) => new Float32Array([1 / s, 0, 0, 0, 0, 1 / s, 0, 0, 0, 0, -2 / (f - n), 0, 0, 0, -(f + n) / (f - n), 1]);
  const hex = h => [1, 3, 5].map(i => Math.pow(parseInt(h.slice(i, i + 2), 16) / 255, 2.2));

  // ---------- materials: colour, metalness, roughness ----------
  const M = {
    plastic: [hex("#1d1c1f"), 0, .52], cream: [hex("#efe0ba"), 0, .42], tin: [hex("#d9d6d4"), 1, .24],
    solder: [hex("#e6e4e2"), 1, .16], gold: [hex("#e2ae52"), 1, .28], copper: [hex("#e0662a"), 1, .34],
    cap: [hex("#a5835f"), 0, .5], res: [hex("#232126"), 0, .35], ferrite: [hex("#8f8c8b"), 0, .62],
    steel: [hex("#c9c7c8"), 1, .3], edge: [hex("#26231f"), 0, .7], board: [hex("#141416"), 0, .38],
    white: [hex("#f4f1f2"), 0, .4], dark: [hex("#050505"), 0, .8],
  };

  // ---------- geometry ----------
  const verts = [], index = [], parts = [];
  let cur = null, T = { x: 0, z: 0, y: 0, c: 1, s: 0 };
  const place = (x, z, deg = 0, y = 0) => { const a = deg * Math.PI / 180; T = { x, z, y, c: Math.cos(a), s: Math.sin(a) }; };
  const part = (group, x, z, lift, opt = {}) => {
    cur = { id: parts.length, group, x, z, lift, order: Math.random(), ...opt };
    parts.push(cur); return cur;
  };
  function v(p, n, m, uv, tex) {
    const x = p[0] * T.c + p[2] * T.s + T.x, z = -p[0] * T.s + p[2] * T.c + T.z;
    const nx = n[0] * T.c + n[2] * T.s, nz = -n[0] * T.s + n[2] * T.c;
    verts.push(x, p[1] + T.y, z, nx, n[1], nz, ...m[0], m[1], m[2], uv ? uv[0] : 0, uv ? uv[1] : 0, tex || 0, cur.id);
    return verts.length / 15 - 1;
  }
  function poly(ps, n, m, uvs, tex) {
    const i = ps.map((p, k) => v(p, n, m, uvs && uvs[k], tex));
    for (let k = 2; k < i.length; k++) index.push(i[0], i[k - 1], i[k]);
  }
  // box with small bevels, so the edges catch the light. y0 is the underside. top = [u0,v0,u1,v1] picture on top
  function box(cx, y0, cz, sx, sy, sz, b, m, top) {
    const h = [sx / 2, sy / 2, sz / 2], c = [cx, y0 + sy / 2, cz];
    b = Math.min(b, h[0] * .9, h[1] * .9, h[2] * .9);
    const P = (s, ax) => [0, 1, 2].map(i => c[i] + s[i] * (h[i] - (i === ax ? 0 : b)));
    for (let ax = 0; ax < 3; ax++) for (const s of [-1, 1]) {
      const a = (ax + 1) % 3, d = (ax + 2) % 3, n = [0, 0, 0]; n[ax] = s;
      const q = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([i, j]) => { const k = [0, 0, 0]; k[ax] = s; k[a] = i; k[d] = j; return k; });
      const pic = top && ax === 1 && s === 1;
      poly(q.map(k => P(k, ax)), n, m, pic && q.map(k => [k[0] > 0 ? top[2] : top[0], k[2] > 0 ? top[3] : top[1]]), pic ? 2 : 0);
    }
    for (let ax = 0; ax < 3; ax++) {
      const a = (ax + 1) % 3, d = (ax + 2) % 3;
      for (const i of [-1, 1]) for (const j of [-1, 1]) {
        const lo = [0, 0, 0], hi = [0, 0, 0]; lo[ax] = -1; hi[ax] = 1; lo[a] = hi[a] = i; lo[d] = hi[d] = j;
        const n = [0, 0, 0]; n[a] = i * .7071; n[d] = j * .7071;
        poly([P(lo, a), P(hi, a), P(hi, d), P(lo, d)], n, m);
      }
    }
    for (const i of [-1, 1]) for (const j of [-1, 1]) for (const k of [-1, 1])
      poly([0, 1, 2].map(ax => P([i, j, k], ax)), [i * .577, j * .577, k * .577], m);
  }
  function dome(cx, y0, cz, rx, ry, rz, m, full) {
    const R = full ? 10 : 6, S = 14, g = [];
    for (let i = 0; i <= R; i++) {
      const a = (i / R) * (full ? Math.PI : Math.PI / 2), row = [];
      for (let j = 0; j <= S; j++) {
        const b = j / S * 6.28319, d = [Math.sin(a) * Math.cos(b), Math.cos(a), Math.sin(a) * Math.sin(b)];
        row.push(v([cx + d[0] * rx, y0 + d[1] * ry, cz + d[2] * rz], norm([d[0] / rx, d[1] / ry, d[2] / rz]), m));
      }
      g.push(row);
    }
    for (let i = 0; i < R; i++) for (let j = 0; j < S; j++)
      index.push(g[i][j], g[i + 1][j], g[i + 1][j + 1], g[i][j], g[i + 1][j + 1], g[i][j + 1]);
  }
  function cyl(cx, y0, cz, r, h, m, S = 28) {
    const top = [];
    for (let j = 0; j < S; j++) {
      const a = j / S * 6.28319, b = (j + 1) / S * 6.28319, A = [Math.cos(a), Math.sin(a)], B = [Math.cos(b), Math.sin(b)];
      const i = [v([cx + A[0] * r, y0, cz + A[1] * r], [A[0], 0, A[1]], m), v([cx + B[0] * r, y0, cz + B[1] * r], [B[0], 0, B[1]], m),
        v([cx + B[0] * r, y0 + h, cz + B[1] * r], [B[0], 0, B[1]], m), v([cx + A[0] * r, y0 + h, cz + A[1] * r], [A[0], 0, A[1]], m)];
      index.push(i[0], i[1], i[2], i[0], i[2], i[3]);
      top.push([cx + A[0] * r, y0 + h, cz + A[1] * r]);
    }
    poly(top, [0, 1, 0], m);
  }
  // a bent metal strip (chip leg). pts = [distance out, height]; dir turns it round the chip
  function leg(px, pz, dir, pts, w, t, m) {
    const c = Math.cos(dir), s = Math.sin(dir), at = (d, y, k) => [px + c * d - s * k, y, pz + s * d + c * k];
    for (let i = 0; i < pts.length - 1; i++) {
      const [a, b] = [pts[i], pts[i + 1]], l = Math.hypot(b[0] - a[0], b[1] - a[1]), n = [-(b[1] - a[1]) / l, (b[0] - a[0]) / l], h = w / 2;
      const o = [n[0] * t, n[1] * t];
      poly([at(a[0] + o[0], a[1] + o[1], -h), at(b[0] + o[0], b[1] + o[1], -h), at(b[0] + o[0], b[1] + o[1], h), at(a[0] + o[0], a[1] + o[1], h)], [c * n[0], n[1], s * n[0]], m);
      for (const k of [-1, 1]) poly([at(a[0], a[1], k * h), at(b[0], b[1], k * h), at(b[0] + o[0], b[1] + o[1], k * h), at(a[0] + o[0], a[1] + o[1], k * h)], [-s * k, 0, c * k], m);
    }
    const e = pts[pts.length - 1];
    poly([at(e[0], e[1], -w / 2), at(e[0], e[1], w / 2), at(e[0], e[1] + t, w / 2), at(e[0], e[1] + t, -w / 2)], [c, 0, s], m);
  }

  // ---------- the painted board surface ----------
  const HALF = 20, holes = [[-16, -16], [16, -16], [-16, 16], [16, 16]], pads = [], traces = [], silk = [];
  const pad = (x, z, w, h, deg = 0, k = "gold") => pads.push([x, z, w, h, deg, k]);

  // ---------- chip labels (one picture shared by all parts) ----------
  const lab = document.createElement("canvas"); lab.width = lab.height = 1024;
  const lc = lab.getContext("2d"), cell = (i, w = 1, h = 1) => { const x = i % 4, y = i >> 2; return [x / 4 + .002, y / 4 + .002, (x + w) / 4 - .002, (y + h) / 4 - .002]; };
  lc.fillStyle = "#fff"; lc.fillRect(0, 0, 1024, 1024);
  const label = (i, w, h, bg, fg, draw) => {
    lc.save(); lc.translate(i % 4 * 256, (i >> 2) * 256); lc.beginPath(); lc.rect(0, 0, w * 256, h * 256); lc.clip();
    lc.fillStyle = bg; lc.fillRect(0, 0, w * 256, h * 256);
    for (let k = 0; k < 2600 * w * h; k++) { lc.fillStyle = `rgba(${Math.random() < .5 ? "255,255,255" : "0,0,0"},.05)`; lc.fillRect(Math.random() * w * 256, Math.random() * h * 256, 2, 2); }
    lc.fillStyle = lc.strokeStyle = fg; lc.textAlign = "center"; lc.textBaseline = "middle"; draw(lc); lc.restore();
  };
  const F = "'DIN Alternate','Helvetica Neue',Arial,sans-serif";
  label(0, 2, 2, "#2a292c", "#8d898d", c => {
    c.font = `600 62px ${F}`; c.textAlign = "left";
    ["STM32F722", "RET6", "GQ2E7 VQ", "CHN GQ 322"].forEach((t, i) => c.fillText(t, 58, 190 + i * 78));
    c.beginPath(); c.arc(76, 76, 30, 0, 7); c.fillStyle = "#55525a"; c.fill();
  });
  label(2, 1, 2, "#29282b", "#7f7b80", c => { c.translate(128, 256); c.rotate(-Math.PI / 2); c.font = `600 58px ${F}`; c.fillText("AT7456E", 0, -28); c.fillText("FK63C1N", 0, 44); });
  label(3, 1, 1, "#9b9896", "#5f5b5b", c => { c.font = `700 118px ${F}`; c.fillText("330", 128, 134); });
  label(7, 1, 1, "#3a383c", "#b9b4b8", c => { c.font = `600 84px ${F}`; c.fillText("V05", 128, 128); });
  label(8, 1, 1, "#3a383c", "#b9b4b8", c => { c.font = `600 74px ${F}`; c.fillText("4202", 128, 128); });
  label(9, 1, 1, "#232226", "#c9c4c8", c => { c.fillRect(0, 0, 34, 256); c.font = `600 66px ${F}`; c.fillText("SS34", 148, 128); });

  // ---------- parts ----------
  const LEG = [[-.35, .75], [.12, .75], [.42, .1], [1.0, .06]];
  const defects = {};
  function gullChip(group, x, z, w, d, rows, pitch, uv, lift, deg = 0) {
    place(x, z, deg); const p = part(group, x, z, lift);
    box(0, .18, 0, w, 1.25, d, .1, M.plastic, uv);
    for (const [side, n] of rows) for (let i = 0; i < n; i++) {
      const k = (i - (n - 1) / 2) * pitch, a = side * Math.PI / 2;
      const px = side === 0 ? w / 2 : side === 2 ? -w / 2 : k, pz = side === 1 ? d / 2 : side === 3 ? -d / 2 : k;
      leg(px, pz, a, LEG, pitch * .46, .1, M.tin);
      const ex = px + Math.cos(a) * 1.02, ez = pz + Math.sin(a) * 1.02;
      dome(ex, 0, ez, side % 2 ? pitch * .3 : .46, .2, side % 2 ? .46 : pitch * .3, M.solder);
      const r = deg * Math.PI / 180, wx = x + ex * Math.cos(r) + ez * Math.sin(r), wz = z - ex * Math.sin(r) + ez * Math.cos(r);
      pad(wx, wz, side % 2 ? pitch * .58 : 1.3, side % 2 ? 1.3 : pitch * .58, deg);
    }
    return p;
  }
  const chipPart = (x, z, deg, size, m, group = "chip") => {
    const [w, h, d] = size === 2 ? [3.2, 1.2, 1.6] : size === 1 ? [1.6, .8, .85] : [1.05, .5, .55];
    place(x, z, deg); part(group, x, z, 3 + Math.random() * 6);
    box(0, .05, 0, w * .62, h * .96, d * .96, .05, m);
    for (const s of [-1, 1]) {
      box(s * w * .4, .04, 0, w * .23, h, d, .07, M.tin);
      dome(s * w * .54, 0, 0, w * .17, h * .5, d * .46, M.solder);
      const r = deg * Math.PI / 180; pad(x + s * w * .5 * Math.cos(r), z - s * w * .5 * Math.sin(r), w * .46, d * 1.2, deg);
    }
  };

  // the board itself
  place(0, 0); part("board", 0, 0, 0);
  const outline = [], cr = 3.2;
  for (const [sx, sz, a0] of [[1, 1, 0], [-1, 1, 90], [-1, -1, 180], [1, -1, 270]])
    for (let i = 0; i <= 8; i++) { const a = (a0 + i * 11.25) * Math.PI / 180; outline.push([sx * (HALF - cr) + Math.cos(a) * cr, sz * (HALF - cr) + Math.sin(a) * cr]); }
  const uvb = p => [p[0] / (2 * HALF) + .5, p[1] / (2 * HALF) + .5];
  poly(outline.map(p => [p[0], 0, p[1]]), [0, 1, 0], M.board, outline.map(uvb), 1);
  poly(outline.map(p => [p[0], -1.6, p[1]]), [0, -1, 0], M.board, outline.map(uvb), 3);
  outline.forEach((p, i) => { const q = outline[(i + 1) % outline.length], n = norm([q[1] - p[1], 0, p[0] - q[0]]); poly([[p[0], 0, p[1]], [q[0], 0, q[1]], [q[0], -1.6, q[1]], [p[0], -1.6, p[1]]], n, M.edge); });
  for (const [hx, hz] of holes) for (let j = 0; j < 32; j++) {
    const a = j / 32 * 6.28319, b = (j + 1) / 32 * 6.28319, r = 1.95, n = [-Math.cos(a), 0, -Math.sin(a)];
    poly([[hx + Math.cos(a) * r, 0, hz + Math.sin(a) * r], [hx + Math.cos(b) * r, 0, hz + Math.sin(b) * r], [hx + Math.cos(b) * r, -1.6, hz + Math.sin(b) * r], [hx + Math.cos(a) * r, -1.6, hz + Math.sin(a) * r]], n, M.gold);
  }

  gullChip("mcu", -1, -1, 10, 10, [[0, 16], [1, 16], [2, 16], [3, 16]], .56, cell(0, 2, 2), 9);
  // defect: solder bridge across two pins on the near side of the microcontroller
  dome(.84, 0, 5.05, .52, .34, .62, M.solder); defects.solder_bridge = [.84, 5.0, 1.0, 1.0];
  gullChip("osd", 10, 1, 4.4, 9.6, [[0, 14], [2, 14]], .65, cell(2, 1, 2), 7);

  const inductor = (x, z, deg, dx = 0) => {
    pad(x - 2.5, z, 1.7, 5, 0); pad(x + 2.5, z, 1.7, 5, 0);
    place(x + dx, z, deg); part("coil", x, z, 6.5);
    box(0, .1, 0, 5.8, 2.9, 5.8, .34, M.ferrite, cell(3)); box(0, .02, 0, 5.3, .3, 4.6, .05, M.tin);
    silk.push(["rect", x, z, 7, 6.9]);
  };
  inductor(-11.6, -8.6, 0); inductor(-11.6, 8.8, -19, .5); defects.component_shift = [-11.1, 8.8, 4.0, 4.0];

  const jst = (x, z, deg, good) => {
    place(x, z, deg); part("jst", x, z, 5.5);
    box(0, .1, .3, 8, 2.8, 3.9, .16, M.cream); box(0, .5, 2.0, 6.7, 1.7, .7, .05, M.dark);
    for (const s of [-1, 1]) box(s * 4.1, .02, 1.2, .55, 1.1, 1.8, .08, M.tin);
    const r = deg * Math.PI / 180;
    for (let i = 0; i < 6; i++) {
      const k = i - 2.5; box(k, .06, -2.1, .3, .34, 1.4, .05, M.tin);
      if (good) dome(k, 0, -2.65, .3, .3, .62, M.solder);
      const px = k * Math.cos(r) - 2.6 * Math.sin(r), pz = -k * Math.sin(r) - 2.6 * Math.cos(r);
      pad(x + px, z + pz, .62, 1.7, deg, good ? "gold" : "copper");
    }
  };
  jst(-6, -17.2, 180, true); jst(6, -17.2, 180, true); jst(-17.2, 0, -90, true); jst(17.2, 0, 90, false);
  defects.insufficient_solder = [14.6, 0, 1.2, 3.1];

  const sot = (x, z, uv, excess) => {
    place(x, z); part("sot", x, z, 8); box(0, .15, 0, 1.7, 1.1, 2.9, .09, M.plastic, uv);
    for (const s of [0, 2]) for (let i = -1; i < 2; i++) {
      const sg = s ? -1 : 1; leg(sg * .85, i * .95, s * Math.PI / 2, [[-.2, .6], [.08, .6], [.26, .1], [.62, .06]], .42, .1, M.tin);
      dome(sg * 1.5, 0, i * .95, excess && !s ? .5 : .36, excess && !s ? .82 : .2, excess && !s ? .47 : .24, M.solder); pad(x + sg * 1.45, z + i * .95, 1.0, .56);
    }
  };
  sot(1.6, 9.4, cell(7), true); defects.excess_solder = [3.1, 9.4, .85, 1.7]; sot(-11, 0.2, cell(8), false);

  // crystal
  place(-3.4, 9.4); part("xtal", -3.4, 9.4, 10); box(0, .05, 0, 3.4, .55, 2.7, .05, M.gold); box(0, .5, 0, 3, .4, 2.3, .15, M.steel); pad(-3.4, 9.4, 4, 3.2);
  // diode
  place(8.8, -9.9); part("diode", 8.8, -9.9, 6); box(0, .15, 0, 4.2, 2, 2.6, .14, M.plastic, cell(9)); for (const s of [-1, 1]) { box(s * 2.2, .05, 0, .8, .7, 1.5, .08, M.tin); dome(s * 2.7, 0, 0, .4, .45, .75, M.solder); pad(8.8 + s * 2.5, -9.9, 1.5, 2); }
  // reset button
  place(9.4, 13.6); part("button", 9.4, 13.6, 6); box(0, .05, 0, 4, 1.2, 3, .12, M.steel); cyl(0, 1.2, 0, .95, .5, M.plastic); for (const s of [-1, 1]) { box(s * 2.3, .03, 0, .8, .25, 1.4, .05, M.tin); pad(9.4 + s * 2.3, 13.6, 1.3, 1.9); }
  // USB-C socket: a rounded shell with an opening
  place(0, 17.1); part("usb", 0, 17.1, 7);
  box(0, .12, -3.2, 8.9, 3.1, .9, .3, M.steel);
  for (const [bx, by, w, h] of [[0, 2.95, 8.4, .28], [0, .1, 8.4, .28]]) box(bx, by, 0, w, h, 7.2, .1, M.steel);
  for (const s of [-1, 1]) { box(s * 4.32, .42, 0, .28, 2.5, 7.2, .1, M.steel); box(s * 4.5, .02, -1.8, .7, .5, 1.6, .1, M.solder); box(s * 4.5, .02, 1.6, .7, .5, 1.6, .1, M.solder); }
  box(0, 1.35, .4, 6.6, .65, 5.6, .08, M.dark); box(0, .4, -2.6, 8.3, 2.6, .3, .05, M.dark);
  for (let i = 0; i < 12; i++) { const k = (i - 5.5) * .6; box(k, .03, -3.9, .28, .2, .9, .04, M.tin); pad(k, 13, .34, 1.1); }

  // capacitors and resistors
  for (const [x, z, r, s, k] of [[-6.2, -10.4, 90, 1, 0], [-3.9, -10.4, 90, 1, 1], [-1.6, -10.4, 90, 1, 0], [.7, -10.4, 90, 1, 1], [3, -10.4, 90, 1, 0],
    [-6.6, 8.2, 90, 0, 0], [-6.6, 10.6, 90, 0, 1], [5.1, 8, 90, 1, 0], [5.1, 11.4, 90, 1, 1], [14, -7.6, 90, 1, 0], [12.4, -7.6, 90, 1, 1], [10.8, -7.6, 90, 0, 0],
    [7.7, -6.4, 0, 0, 1], [6.1, -8, 90, 0, 0], [-11.4, 3.8, 0, 1, 0], [-11.4, -3.6, 0, 1, 1], [-8.7, 3.6, 90, 0, 0], [-8.4, -3.8, 90, 0, 1], [-10.2, 14.2, 0, 2, 0], [-6.2, 13.6, 90, 1, 1],
    [6.2, 14.6, 90, 1, 0], [13.4, 13, 90, 0, 1], [14, -4.8, 0, 0, 0], [-1, 6.9, 0, 0, 1], [-4.4, 6.9, 0, 0, 0], [3, 6.9, 0, 0, 0], [6.3, 7.4, 0, 0, 1], [-12, -13.3, 0, 1, 0]])
    chipPart(x, z, r, s, k ? M.res : M.cap);
  // defect: missing part - empty pads with leftover solder
  place(11.6, 9.4); part("empty", 11.6, 9.4, 0);
  for (const s of [-1, 1]) { pad(11.6 + s * 1.6, 9.4, 1.5, 2); dome(s * 1.6, 0, 0, .62, .2, .85, M.solder); }
  silk.push(["rect", 11.6, 9.4, 5.4, 2.7]); defects.missing_component = [11.6, 9.4, 2.6, 1.4];

  // copper tracks with 45-degree corners
  const tr = (w, ...p) => traces.push([w, p]);
  for (let i = 0; i < 8; i++) tr(.2, [-5.2 + i * .56, -7.4], [-5.2 + i * .56, -8 - i * .2], [-8.4 + i * .98, -11.6 - i * .16], [-8.4 + i * .98, -14.4]);
  for (let i = 0; i < 6; i++) { tr(.2, [5.4, -4.6 + i * .56], [6 + i * .1, -4.6 + i * .56], [6.6, -3.2 + i * .65]); tr(.24, [13.4, -1.3 + i * .65], [14, -1.3 + i * .65], [14.4, -2.5 + i]); tr(.2, [-7.4, -3 + i * .56], [-9 - i * .1, -3 + i * .56], [-12.4, -2.5 + i], [-14.4, -2.5 + i]); }
  for (let i = 0; i < 5; i++) tr(.2, [-2.2 + i * .56, 5.6], [-2.2 + i * .56, 7.6], [-1.2 + i * .4, 8.6 + i * .1], [-1.2 + i * .4, 12.5]);
  tr(1.3, [-14, -12.5], [-14, -5.8]); tr(1.5, [-9.1, 12], [-9.1, 13.4], [-7, 15.6]); tr(1, [6.3, -9.9], [4.4, -11.8], [4.4, -14]); tr(1.2, [13.4, 9.4], [15.6, 7.2], [15.6, 4]);
  tr(.3, [-1.7, 9.4], [.1, 9.4]); tr(.3, [3.1, 10.4], [4.2, 11.5], [7, 13.6]); tr(.25, [12, 13.6], [14, 11.6], [17, 11.6], [18.4, 10.2], [18.4, 5]);
  const vias = []; for (let i = 0; i < 70; i++) { const x = Math.random() * 36 - 18, z = Math.random() * 36 - 18; if (holes.every(h => Math.hypot(h[0] - x, h[1] - z) > 3.6)) vias.push([x, z]); }
  for (const g of [["J1", -11.6, -16.6], ["J2", 11.9, -16.6], ["C4", 13.2, -10.8], ["Q2", -13.8, .4], ["U1", -7.4, -7.4], ["U2", 13.6, 7], ["Y1", -5.9, 11.6], ["BOOT", 9.4, 16.4], ["L2", -15.8, 12.6], ["L1", -15.8, -12.4]]) silk.push(["text", ...g]);

  function paint(mode) {           // mode 0 = colour, 1 = red: metal, green: height
    const S = 2048, k = S / (2 * HALF), c = document.createElement("canvas"); c.width = c.height = S;
    const x = c.getContext("2d"), pick = (a, b) => mode ? b : a;
    x.fillStyle = pick("#121214", "#000"); x.fillRect(0, 0, S, S);
    if (!mode) for (let i = 0; i < 9000; i++) { x.fillStyle = `rgba(255,255,255,${Math.random() * .02})`; x.fillRect(Math.random() * S, Math.random() * S, 3, 3); }
    x.translate(S / 2, S / 2); x.scale(k, k); x.lineCap = x.lineJoin = "round";
    x.strokeStyle = pick("#25252a", "#006000");
    for (const [w, p] of traces) { x.lineWidth = w; x.beginPath(); p.forEach((q, i) => i ? x.lineTo(q[0], q[1]) : x.moveTo(q[0], q[1])); x.stroke(); }
    for (const [a, b] of vias) { x.fillStyle = pick("#2b2a2f", "#007000"); x.beginPath(); x.arc(a, b, .36, 0, 7); x.fill(); x.fillStyle = pick("#0a0a0b", "#002000"); x.beginPath(); x.arc(a, b, .14, 0, 7); x.fill(); }
    for (const [a, b] of holes) { x.fillStyle = pick("#e2ae52", "#ff5000"); x.beginPath(); x.arc(a, b, 3, 0, 7); x.fill(); }
    for (const [a, b, w, h, d, m] of pads) {
      x.save(); x.translate(a, b); x.rotate(-d * Math.PI / 180);
      x.fillStyle = pick("#08080a", "#001000"); x.beginPath(); x.roundRect(-w / 2 - .1, -h / 2 - .1, w + .2, h + .2, .12); x.fill();
      x.fillStyle = pick(m === "copper" ? "#ea6a28" : "#e2ae52", "#ff6000"); x.beginPath(); x.roundRect(-w / 2, -h / 2, w, h, .08); x.fill(); x.restore();
    }
    x.strokeStyle = x.fillStyle = pick("#efe9ec", "#002000"); x.lineWidth = .16; x.textAlign = "center"; x.textBaseline = "middle"; x.font = `600 1.25px ${F}`;
    for (const s of silk) if (s[0] === "rect") x.strokeRect(s[1] - s[3] / 2, s[2] - s[4] / 2, s[3], s[4]); else x.fillText(s[1], s[2], s[3]);
    x.strokeRect(-7.9, -7.9, 13.8, 13.8);
    return c;
  }

  // ---------- GPU set-up ----------
  const N = parts.length;
  const compile = (vs, fs) => {
    const p = gl.createProgram();
    for (const [t, s] of [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]]) {
      const o = gl.createShader(t); gl.shaderSource(o, "#version 300 es\nprecision highp float;precision highp int;precision highp sampler2DShadow;\n" + s); gl.compileShader(o);
      if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error("board shader: " + gl.getShaderInfoLog(o)); gl.attachShader(p, o);
    }
    gl.linkProgram(p); if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error("board link: " + gl.getProgramInfoLog(p));
    const u = {}; for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) { const n = gl.getActiveUniform(p, i).name; u[n] = gl.getUniformLocation(p, n); }
    return { p, u };
  };
  const VS = `layout(location=0) in vec3 aP;layout(location=1) in vec3 aN;layout(location=2) in vec3 aC;layout(location=3) in vec2 aM;layout(location=4) in vec4 aT;
  uniform sampler2D uParts;uniform mat4 uVP;out vec3 wP,wN,vC,lP;out vec2 vM,vUV;flat out int vTex;
  vec3 rot(vec4 q,vec3 v){return v+2.*cross(q.xyz,cross(q.xyz,v)+q.w*v);}
  void main(){int i=int(aT.w+.5);vec4 a=texelFetch(uParts,ivec2(0,i),0),b=texelFetch(uParts,ivec2(1,i),0),q=texelFetch(uParts,ivec2(2,i),0);
  vec3 p=rot(q,(aP-a.xyz)*a.w)+a.xyz+b.xyz;wP=p;lP=aP;wN=rot(q,aN);vC=aC;vM=aM;vUV=aT.xy;vTex=int(aT.z+.5);gl_Position=uVP*vec4(p,1.);}`;
  const HOLE = `if((vTex==1||vTex==3)&&length(abs(lP.xz)-16.)<1.95)discard;`;
  const main = compile(VS, `in vec3 wP,wN,vC,lP;in vec2 vM,vUV;flat in int vTex;out vec4 o;
  uniform sampler2D uAlb,uMask,uLab;uniform sampler2DShadow uSh;uniform mat4 uLVP;uniform vec3 uEye,uL;uniform float uRing,uScan,uAO;
  const float PI=3.14159;
  float soft(vec3 r,vec3 c,vec3 u,vec3 v,vec2 h,float e){float d=dot(r,c);if(d<=0.)return 0.;vec3 p=r/d;vec2 q=vec2(dot(p,u),dot(p,v));vec2 s=smoothstep(h+e,h-e,abs(q));return s.x*s.y;}
  vec3 env(vec3 r,float g){float e=.05+g*1.1;
    vec3 c=mix(vec3(.34,.15,.2),vec3(.93,.86,.88),smoothstep(-.45,.6,r.y))*.66;
    c+=vec3(1.,.99,.98)*4.8*soft(r,normalize(vec3(-.55,.75,.35)),normalize(vec3(.54,0,.84)),normalize(vec3(.6,.66,-.4)),vec2(.42,.26),e);
    c+=vec3(1.,.9,.93)*2.2*soft(r,normalize(vec3(.8,.45,-.3)),normalize(vec3(.35,0,.93)),vec3(0,1,0),vec2(.7,.12),e);
    float a=acos(clamp(r.y,-1.,1.));float w=.07+g*.45;c+=uRing*vec3(1.,.97,.98)*1.7*exp(-pow((a-.42)/w,2.));
    return c;}
  float shadow(vec3 p,float nl){vec4 s=uLVP*vec4(p,1.);vec3 q=s.xyz*.5+.5;float b=.0009+.002*(1.-nl),t=0.;
    for(int i=0;i<9;i++)t+=texture(uSh,vec3(q.xy+vec2(i%3-1,i/3-1)*.0008,q.z-b));return t/9.;}
  void main(){${HOLE}
    vec3 n=normalize(wN),al=vC;float m=vM.x,g=vM.y;vec3 V=normalize(uEye-wP);
    if(vTex==1||vTex==3){vec2 mk=texture(uMask,vUV).rg;al=pow(texture(uAlb,vUV).rgb,vec3(2.2));if(vTex==3){al=vec3(.007);mk=vec2(0);}
      m=smoothstep(.3,.7,mk.r);g=mix(.36,.3,m);float e=1./2048.;
      float hx=texture(uMask,vUV+vec2(e,0)).g-texture(uMask,vUV-vec2(e,0)).g,hz=texture(uMask,vUV+vec2(0,e)).g-texture(uMask,vUV-vec2(0,e)).g;
      if(vTex==1)n=normalize(n+vec3(-hx,0,-hz)*1.5);}
    else if(vTex==2)al=pow(texture(uLab,vUV).rgb,vec3(2.2));
    float nv=max(dot(n,V),.02),nl=max(dot(n,uL),0.);vec3 H=normalize(V+uL);float nh=max(dot(n,H),0.),vh=max(dot(V,H),0.);
    vec3 F0=mix(vec3(.045),al,m);float a=g*g,a2=a*a,d=nh*nh*(a2-1.)+1.,D=a2/(PI*d*d),k=(g+1.)*(g+1.)/8.;
    float G=1./((nl*(1.-k)+k)*(nv*(1.-k)+k)*4.);vec3 Fr=F0+(1.-F0)*pow(1.-vh,5.);
    float sh=nl>0.?shadow(wP,nl):0.;
    vec3 Fe=F0+(max(vec3(1.-g),F0)-F0)*pow(1.-nv,5.);
    float ao=mix(1.,mix(.5,1.,smoothstep(0.,1.3,lP.y+.12)),uAO*(vTex==1||vTex==3?0.:1.));
    vec3 c=(al*(1.-m)/PI+D*G*Fr)*nl*sh*3.4*vec3(1.,.97,.95);
    c+=al*(1.-m)*mix(vec3(.5,.26,.32),vec3(1.05,.95,.97),n.y*.5+.5)*.55*ao*(.55+.45*sh);
    c+=env(reflect(-V,n),g)*Fe*ao*(.5+.5*sh);
    float z=wP.z-uScan;c+=vec3(1.,.42,.12)*(exp(-z*z*9.)*1.6+exp(-max(z,0.)*.55)*step(0.,z)*.13);
    c=c*(2.51*c+.03)/(c*(2.43*c+.59)+.14);o=vec4(pow(c,vec3(1./2.2)),1.);}`);
  const depth = compile(VS, `in vec3 wP,wN,vC,lP;in vec2 vM,vUV;flat in int vTex;void main(){${HOLE}}`);
  const floor = compile(`layout(location=0) in vec2 aQ;uniform mat4 uVP;uniform float uY;out vec3 wP;void main(){wP=vec3(aQ.x*70.,uY,aQ.y*70.);gl_Position=uVP*vec4(wP,1.);}`,
    `in vec3 wP;out vec4 o;uniform sampler2DShadow uSh;uniform mat4 uLVP;uniform float uA;
    void main(){vec4 s=uLVP*vec4(wP,1.);vec3 q=s.xyz*.5+.5;float t=0.,j=fract(sin(dot(gl_FragCoord.xy,vec2(12.98,78.23)))*43758.5)*6.28;
    for(int i=0;i<24;i++){float r=sqrt((float(i)+.5)/24.)*.045,a=float(i)*2.4+j;t+=1.-texture(uSh,vec3(q.xy+r*vec2(cos(a),sin(a)),min(q.z,.9999)));}
    float e=max(max(abs(q.x-.5),abs(q.y-.5))*2.,0.);t=t/24.*uA*smoothstep(1.,.85,e);o=vec4(vec3(.42,.06,.17)*t,t);}`);

  const vao = gl.createVertexArray(); gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(verts), gl.STATIC_DRAW);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer()); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint32Array(index), gl.STATIC_DRAW);
  [[3, 0], [3, 3], [3, 6], [2, 9], [4, 11]].forEach(([n, o], i) => { gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 60, o * 4); });
  const quad = gl.createVertexArray(); gl.bindVertexArray(quad); gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const count = index.length; verts.length = index.length = 0;

  const aniso = gl.getExtension("EXT_texture_filter_anisotropic");
  const picture = (unit, src) => {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, src);
    gl.generateMipmap(gl.TEXTURE_2D); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR); if (aniso) gl.texParameterf(gl.TEXTURE_2D, aniso.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  };
  picture(0, paint(0)); picture(1, paint(1)); picture(2, lab);
  const SH = 2048, shTex = gl.createTexture(), fbo = gl.createFramebuffer();
  gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, shTex); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.DEPTH_COMPONENT24, SH, SH);
  for (const [k, w] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_COMPARE_MODE, gl.COMPARE_REF_TO_TEXTURE], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, w);
  gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, shTex, 0); gl.drawBuffers([gl.NONE]);
  const pose = new Float32Array(N * 12); gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture()); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 3, N);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);

  const L = norm([-.42, 1, .38]), LVP = mul(ortho(36, 1, 140), lookAt([L[0] * 70, L[1] * 70, L[2] * 70], [0, 0, 0], [0, 0, -1]));
  const ease = t => 1 - Math.pow(1 - Math.min(1, Math.max(0, t)), 3);
  const order = parts.map((p, i) => i).sort((a, b) => Math.hypot(parts[a].x + 14, parts[a].z + 14) - Math.hypot(parts[b].x + 14, parts[b].z + 14)); order.forEach((id, i) => { parts[id].order = i / N; });

  let W = 1, H = 1, VP = null;
  const api = {
    defects, parts: N,
    resize(w, h, dpr) { W = w; H = h; canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr); },
    // a point on the board (mm) -> pixels on screen
    project(x, y, z) { const c = [0, 1, 3].map(r => VP[r] * x + VP[4 + r] * y + VP[8 + r] * z + VP[12 + r]); return [(c[0] / c[2] * .5 + .5) * W, (.5 - c[1] / c[2] * .5) * H]; },
    // where a part group currently floats, for its label
    anchor(group, nth = 0) { const p = parts.filter(q => q.group === group)[nth]; return api.project(p.x + p.dx, p.dy + 1.2, p.z + p.dz); },
    // s: yaw, pitch, dist, tx, tz, ox, oy, drop 0..1, explode 0..1, ring, scan, time
    draw(s) {
      parts.forEach((p, i) => {
        const t = p.group === "board" ? 1 : ease((s.drop * 1.75 - p.order * .95) / .7), e = p.group === "board" || p.group === "empty" ? 0 : s.explode;
        const bob = e * Math.sin(s.time * .9 + p.order * 9) * .35;
        p.dx = p.x * .34 * e; p.dz = p.z * .34 * e; p.dy = (1 - t) * 26 + e * (p.lift * 1.25 + 1) + bob;
        const a = (1 - t) * 2.2 + e * Math.sin(p.order * 40) * .1, b = e * Math.cos(p.order * 31) * .1, k = i * 12;
        pose[k] = p.x; pose[k + 1] = 0; pose[k + 2] = p.z; pose[k + 3] = t <= 0 ? 0 : Math.min(1, .3 + t);
        pose[k + 4] = p.dx; pose[k + 5] = p.dy; pose[k + 6] = p.dz; const l = Math.hypot(a, b, 1e-6) / 2;
        pose[k + 8] = Math.sin(l) * a / (2 * l); pose[k + 9] = 0; pose[k + 10] = Math.sin(l) * b / (2 * l); pose[k + 11] = Math.cos(l);
      });
      gl.activeTexture(gl.TEXTURE4); gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 3, N, gl.RGBA, gl.FLOAT, pose);
      const cp = Math.cos(s.pitch), eye = [s.tx + Math.sin(s.yaw) * cp * s.dist, Math.sin(s.pitch) * s.dist, s.tz + Math.cos(s.yaw) * cp * s.dist];
      // looking straight down, "up" on screen has to come from the yaw
      VP = mul(persp(.44, W / H, 8, 400, s.ox, s.oy), lookAt(eye, [s.tx, 0, s.tz], norm([-Math.sin(s.yaw) * Math.sin(s.pitch), cp + .001, -Math.cos(s.yaw) * Math.sin(s.pitch)])));

      gl.enable(gl.DEPTH_TEST); gl.disable(gl.BLEND);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo); gl.viewport(0, 0, SH, SH); gl.clear(gl.DEPTH_BUFFER_BIT);
      gl.useProgram(depth.p); gl.uniform1i(depth.u.uParts, 4); gl.uniformMatrix4fv(depth.u.uVP, false, LVP); gl.bindVertexArray(vao); gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.viewport(0, 0, canvas.width, canvas.height); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      const u = main.u; gl.useProgram(main.p); gl.uniformMatrix4fv(u.uVP, false, VP); gl.uniformMatrix4fv(u.uLVP, false, LVP);
      gl.uniform1i(u.uAlb, 0); gl.uniform1i(u.uMask, 1); gl.uniform1i(u.uLab, 2); gl.uniform1i(u.uSh, 3); gl.uniform1i(u.uParts, 4);
      gl.uniform3fv(u.uEye, eye); gl.uniform3fv(u.uL, L); gl.uniform1f(u.uRing, s.ring); gl.uniform1f(u.uScan, s.scan); gl.uniform1f(u.uAO, 1 - s.explode);
      gl.drawElements(gl.TRIANGLES, count, gl.UNSIGNED_INT, 0);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      gl.useProgram(floor.p); gl.uniformMatrix4fv(floor.u.uVP, false, VP); gl.uniformMatrix4fv(floor.u.uLVP, false, LVP); gl.uniform1i(floor.u.uSh, 3); gl.uniform1f(floor.u.uY, -11); gl.uniform1f(floor.u.uA, .5);
      gl.bindVertexArray(quad); gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4); gl.depthMask(true);
    },
  };
  return api;
};
