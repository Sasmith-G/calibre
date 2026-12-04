// Minimal, dependency-free SVG charting (linear scales, lines, bands, bars, points).
const NS = "http://www.w3.org/2000/svg";

export function el(tag, attrs = {}, parent) {
  const n = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) n.setAttribute(k, v);
  if (parent) parent.appendChild(n);
  return n;
}

export function scale(d0, d1, r0, r1) {
  const k = d1 === d0 ? 0 : (r1 - r0) / (d1 - d0);
  const f = (v) => r0 + (v - d0) * k;
  f.domain = [d0, d1];
  return f;
}

export function niceTicks(lo, hi, n = 5) {
  if (!isFinite(lo) || !isFinite(hi) || lo === hi) return [lo];
  const span = hi - lo;
  const step0 = Math.pow(10, Math.floor(Math.log10(span / n)));
  const err = (span / n) / step0;
  const step = step0 * (err >= 7.5 ? 10 : err >= 3 ? 5 : err >= 1.5 ? 2 : 1);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}

const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
export const palette = () => [css("--s1"), css("--s2"), css("--s3"), css("--s4"), css("--s5")];

let tipEl;
function tip(evt, html) {
  if (!tipEl) { tipEl = document.createElement("div"); tipEl.className = "tip"; document.body.appendChild(tipEl); }
  if (!html) { tipEl.style.display = "none"; return; }
  tipEl.innerHTML = html;
  tipEl.style.display = "block";
  tipEl.style.left = Math.min(evt.clientX + 12, window.innerWidth - tipEl.offsetWidth - 8) + "px";
  tipEl.style.top = evt.clientY + 12 + "px";
}

/** Frame with axes. Returns {svg, x, y, plot} */
export function frame(container, { width = 520, height = 240, x, y, xTicks, yTicks, xFmt = (v) => v, yFmt = (v) => v, xLabel, yLabel, margin } = {}) {
  container.innerHTML = "";
  const m = Object.assign({ t: 10, r: 14, b: xLabel ? 38 : 26, l: yLabel ? 52 : 44 }, margin || {});
  const svg = el("svg", { viewBox: `0 0 ${width} ${height}`, role: "img" }, container);
  const xs = scale(x[0], x[1], m.l, width - m.r);
  const ys = scale(y[0], y[1], height - m.b, m.t);
  const ax = el("g", { class: "axis" }, svg);
  for (const t of yTicks || niceTicks(y[0], y[1], 5)) {
    el("line", { x1: m.l, x2: width - m.r, y1: ys(t), y2: ys(t), class: "gridline" }, ax);
    el("text", { x: m.l - 6, y: ys(t) + 3.5, "text-anchor": "end" }, ax).textContent = yFmt(t);
  }
  for (const t of xTicks || niceTicks(x[0], x[1], 6)) {
    el("text", { x: xs(t), y: height - m.b + 15, "text-anchor": "middle" }, ax).textContent = xFmt(t);
  }
  el("line", { x1: m.l, x2: width - m.r, y1: height - m.b, y2: height - m.b }, ax);
  if (xLabel) el("text", { x: (m.l + width - m.r) / 2, y: height - 4, "text-anchor": "middle" }, ax).textContent = xLabel;
  if (yLabel) {
    const t = el("text", { x: 12, y: (m.t + height - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 12 ${(m.t + height - m.b) / 2})` }, ax);
    t.textContent = yLabel;
  }
  const plot = el("g", {}, svg);
  return { svg, x: xs, y: ys, plot, m, width, height };
}

export function line(f, pts, { color, width = 2, dash } = {}) {
  let d = "";
  let pen = false;
  for (const [a, b] of pts) {
    if (b === null || b === undefined || !isFinite(b)) { pen = false; continue; }
    d += (pen ? "L" : "M") + f.x(a).toFixed(2) + "," + f.y(b).toFixed(2);
    pen = true;
  }
  return el("path", { d, fill: "none", stroke: color, "stroke-width": width, "stroke-dasharray": dash, "stroke-linejoin": "round" }, f.plot);
}

export function hline(f, v, { color, dash = "4 4", width = 1.2 } = {}) {
  return el("line", { x1: f.m.l, x2: f.width - f.m.r, y1: f.y(v), y2: f.y(v), stroke: color, "stroke-dasharray": dash, "stroke-width": width }, f.plot);
}

export function points(f, pts, { color, r = 3.2, label } = {}) {
  for (const p of pts) {
    const c = el("circle", { cx: f.x(p[0]), cy: f.y(p[1]), r, fill: color }, f.plot);
    if (label) { c.addEventListener("mousemove", (e) => tip(e, label(p))); c.addEventListener("mouseleave", (e) => tip(e, null)); }
  }
}

export function bars(f, items, { color, bw = 0.7, px, label } = {}) {
  const step = items.length > 1 ? Math.abs(f.x(items[1][0]) - f.x(items[0][0])) : 30;
  for (const it of items) {
    const [xv, yv0] = it;
    const yv = Math.max(yv0, f.y.domain[0]); // clamp to the axis floor: never draw below it
    const w = px || step * bw;
    const y0 = f.y(Math.max(f.y.domain[0], 0));
    const r = el("rect", { x: f.x(xv) - w / 2, y: Math.min(f.y(yv), y0), width: w, height: Math.abs(y0 - f.y(yv)), fill: it[2] || color, rx: 2 }, f.plot);
    if (label) { r.addEventListener("mousemove", (e) => tip(e, label(it))); r.addEventListener("mouseleave", (e) => tip(e, null)); }
  }
}

export function legend(container, items) {
  const d = document.createElement("div");
  d.className = "legend";
  d.innerHTML = items.map(([c, t]) => `<span><i style="background:${c}"></i>${t}</span>`).join("");
  container.appendChild(d);
}

/** Horizontal nested-interval "ladder": bands for each level with a point marker. */
export function ladder(container, ivs, point, { unit = "bp", fmt = (v) => v.toFixed(1), labels } = {}) {
  const finite = ivs.flatMap((iv) => iv.range).filter((v) => v !== null && isFinite(v));
  let lo = Math.min(...finite, point), hi = Math.max(...finite, point);
  const pad = (hi - lo) * 0.08 || 1;
  lo -= pad; hi += pad;
  const rowH = 26, width = 560, height = ivs.length * rowH + 34;
  const f = frame(container, { width, height, x: [lo, hi], y: [0, ivs.length], yTicks: [], xFmt: fmt, margin: { l: 46, b: 24, t: 6 } });
  const bandVars = ["--band-1", "--band-2", "--band-3", "--band-4", "--band-5"];
  ivs.forEach((iv, i) => {
    const row = ivs.length - 1 - i;
    const yTop = f.y(row + 0.8), yBot = f.y(row + 0.2);
    let [a, b] = iv.range;
    const unb = a === null || b === null;
    if (a === null) a = lo; if (b === null) b = hi;
    const r = el("rect", { x: f.x(a), y: yTop, width: Math.max(f.x(b) - f.x(a), 1), height: yBot - yTop, rx: 4, fill: css(bandVars[Math.min(i, 4)]) }, f.plot);
    r.addEventListener("mousemove", (e) => tip(e, `${(iv.level * 100).toFixed(0)}%: ${iv.range[0] === null ? "−∞" : fmt(iv.range[0])} … ${iv.range[1] === null ? "+∞" : fmt(iv.range[1])} ${unit}${unb ? " (unbounded)" : ""}`));
    r.addEventListener("mouseleave", (e) => tip(e, null));
    el("text", { x: f.m.l - 6, y: (yTop + yBot) / 2 + 4, "text-anchor": "end", class: "axis", fill: css("--ink-2"), "font-size": 11 }, f.svg).textContent = (labels ? labels[i] : `${Math.round(iv.level * 100)}%`);
  });
  el("line", { x1: f.x(point), x2: f.x(point), y1: f.m.t, y2: f.height - f.m.b, stroke: css("--ink"), "stroke-width": 2 }, f.plot);
  el("circle", { cx: f.x(point), cy: f.m.t + 2, r: 3.5, fill: css("--ink") }, f.plot);
  return f;
}
