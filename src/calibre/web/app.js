import { frame, line, hline, points, bars, legend, ladder, palette, niceTicks } from "/static/charts.js";

const API = "/api/v1";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const fx = (v, d = 2) => (v === null || v === undefined || !isFinite(v) ? "—" : Number(v).toFixed(d));
const pct = (v, d = 1) => (v === null || v === undefined ? "—" : (v * 100).toFixed(d) + "%");
const BANDS = { AAA: "AAA/AA+", "AA+": "AAA/AA+", AA: "AA/AA-", "AA-": "AA/AA-", "A+": "A", A: "A", "A-": "A", "BBB+": "BBB", BBB: "BBB", "BBB-": "BBB" };
const RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-"];
const SECTORS = ["PSU", "BANK", "NBFC", "HFC", "INFRA", "MFG", "POWER"];
const METHOD_LABEL = { calibre: "CALIBRE (Mondrian + ACI)", mondrian_norm: "Mondrian normalised", split_norm: "Split normalised", split_abs: "Split absolute", gaussian: "Gaussian (parametric)" };

const state = { bonds: [], sort: { k: "bond_id", dir: 1 }, selected: null, model: null, blotter: [] };

async function api(path, opts = {}) {
  const r = await fetch(API + path, { headers: { "Content-Type": "application/json" }, ...opts });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) {
    const msg = body.error || (Array.isArray(body.detail) ? body.detail.map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`).join("\n") : body.detail) || r.statusText;
    const e = new Error(msg); e.status = r.status; throw e;
  }
  return body;
}

function toast(msg, ms = 3200) {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
}

// ------------------------------------------------------------------ status bar
function renderStatus(m) {
  state.model = m;
  $("#status").innerHTML = `
    <span class="pill ok"><i class="dot"></i>ready</span>
    <span class="pill">as-of <b>${esc(m.as_of)}</b></span>
    <span class="pill">model <b>${esc(m.model_version)}</b></span>
    <span class="pill">state <b>#${m.state_seq}</b></span>
    <span class="pill">calib <b>${m.calibration_scores.pooled}</b> scores</span>
    ${m.retrain.state === "running" ? '<span class="pill warm"><i class="dot"></i>retraining…</span>' : ""}`;
}

async function refreshModel() { renderStatus(await api("/model")); }

// ------------------------------------------------------------------ desk
function filteredBonds() {
  const q = $("#u-search").value.trim().toUpperCase();
  const sec = $("#f-sector").value, band = $("#f-rating").value, liq = $("#f-liq").value;
  const { k, dir } = state.sort;
  return state.bonds
    .filter((b) => (!q || b.bond_id.includes(q) || b.issuer_id.includes(q) || b.sector.includes(q)) && (!sec || b.sector === sec) && (!band || BANDS[b.rating] === band) && (!liq || b.liquidity === liq))
    .sort((a, b) => {
      const va = k === "rating" ? RATINGS.indexOf(a.rating) : a[k], vb = k === "rating" ? RATINGS.indexOf(b.rating) : b[k];
      if (va === null) return 1; if (vb === null) return -1;
      return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
    });
}

function renderUniverse() {
  const rows = filteredBonds();
  $("#u-count").textContent = `${rows.length} / ${state.bonds.length}`;
  const all = state.bonds.flatMap((b) => [b.lo90_bp, b.hi90_bp]).filter((v) => v !== null);
  const lo = Math.min(...all), hi = Math.max(...all), w = (v) => ((v - lo) / (hi - lo)) * 120;
  $("#u-table tbody").innerHTML = rows.slice(0, 600).map((b) => `
    <tr data-id="${esc(b.bond_id)}" class="${b.bond_id === state.selected ? "sel" : ""}">
      <td><div class="id">${esc(b.bond_id)}</div><div class="muted small">${esc(b.sector)}</div></td>
      <td>${esc(b.rating)}</td>
      <td class="num">${fx(b.ttm_years, 1)}y</td>
      <td class="num">${fx(b.spread_bp, 0)}</td>
      <td><div class="minibar" title="90%: ${fx(b.lo90_bp, 0)}–${fx(b.hi90_bp, 0)} bp"><span style="left:${w(b.lo90_bp ?? lo)}px;width:${Math.max(w(b.hi90_bp ?? hi) - w(b.lo90_bp ?? lo), 2)}px"></span><i style="left:${w(b.spread_bp)}px"></i></div></td>
      <td class="num"><span class="badge ${b.liquidity}">${b.days_since_last_print === null ? "never" : b.days_since_last_print + "d"}</span></td>
    </tr>`).join("");
}

async function selectBond(id) {
  state.selected = id;
  $$("#u-table tbody tr").forEach((tr) => tr.classList.toggle("sel", tr.dataset.id === id));
  const host = $("#detail");
  host.innerHTML = '<div class="empty">Valuing…</div>';
  try {
    const v = await api(`/bonds/${encodeURIComponent(id)}/valuation?cashflows=true`);
    renderValuation(host, v, true);
  } catch (e) { host.innerHTML = `<div class="badbox">${esc(e.message)}</div>`; }
}

function renderValuation(host, v, allowTrade) {
  const p = v.point, iv90 = v.intervals.find((i) => i.level === 0.9) || v.intervals[2];
  const d = v.diagnostics, u = v.uncertainty;
  const title = v.bond_id ? esc(v.bond_id) : "Term sheet";
  host.innerHTML = `
    <div class="d-head">
      <div>
        <div class="d-title">${title}</div>
        <div class="d-sub">${esc(v.issuer_name || v.issuer_id || "First-time issuer")} · ${esc(v.sector)} · ${esc(v.rating)} · ${esc(v.seniority)}</div>
        <div class="chips">
          <span class="chip">${fx(v.coupon * 100, 3)}% ${({ 0: "zero", 1: "annual", 2: "semi-annual", 4: "quarterly", 12: "monthly" })[v.freq]}</span>
          <span class="chip">matures ${esc(v.maturity_date)}</span><span class="chip">${esc(v.day_count)}</span>
          ${v.amortizing ? '<span class="chip">amortising</span>' : ""}
          <span class="chip">settles ${esc(v.settlement)}</span>
          <span class="badge ${d.liquidity_bucket}">${esc(d.liquidity_bucket)}</span>
        </div>
      </div>
      <div class="muted small" style="text-align:right">state #${v.state_seq}<br>model ${esc(v.model_version)}<br>curve ${esc(v.curve_date)}</div>
    </div>
    <div class="kpis">
      <div class="kpi"><div class="k">Fair clean price</div><div class="v">${fx(p.clean_price, 4)}</div><div class="s">90%: ${fx(iv90.clean_price[0], 3)} – ${fx(iv90.clean_price[1], 3)}</div></div>
      <div class="kpi"><div class="k">Yield to maturity</div><div class="v">${fx(p.ytm_pct, 3)}%</div><div class="s">90%: ${fx(iv90.ytm_pct[0], 3)} – ${fx(iv90.ytm_pct[1], 3)}%</div></div>
      <div class="kpi"><div class="k">Z-spread</div><div class="v">${fx(p.spread_bp, 1)} bp</div><div class="s">90%: ${fx(iv90.spread_bp[0], 1)} – ${fx(iv90.spread_bp[1], 1)} bp</div></div>
      <div class="kpi"><div class="k">Uncertainty σ̂(x)</div><div class="v">${fx(u.sigma_bp, 1)} bp</div><div class="s">${esc(u.calibration_group)} bucket · ${u.group_scores} scores</div></div>
    </div>
    <div class="two">
      <div>
        <div class="section"><h4>Calibrated intervals <span class="seg" data-seg><button data-u="spread" class="on">Spread</button><button data-u="price">Price</button><button data-u="ytm">Yield</button></span></h4>
          <div class="chart" data-ladder></div></div>
        <div class="section"><h4>How the estimate is built</h4><div class="chart" data-decomp style="min-height:120px"></div></div>
      </div>
      <div>
        <div class="section"><h4>Risk (per 100 face)</h4><dl class="kv">
          <dt>Dirty / accrued</dt><dd>${fx(p.dirty_price, 4)} / ${fx(p.accrued, 4)}</dd>
          <dt>Modified duration</dt><dd>${fx(p.modified_duration, 3)}</dd>
          <dt>Convexity</dt><dd>${fx(p.convexity, 2)}</dd>
          <dt>DV01</dt><dd>${fx(p.dv01, 4)}</dd>
          <dt>CS01 (spread)</dt><dd>${fx(p.cs01, 4)}</dd>
        </dl></div>
        <div class="section"><h4>Evidence</h4><dl class="kv">
          <dt>Days since last clean print</dt><dd>${d.days_since_last_print === null ? "never" : fx(d.days_since_last_print, 0)}</dd>
          <dt>Last print vs matrix</dt><dd>${fx(d.last_print_residual_bp, 1)} bp</dd>
          <dt>Issuer peer effect</dt><dd>${fx(d.issuer_peer_effect_bp, 1)} bp</dd>
          <dt>Peer weight</dt><dd>${fx(d.issuer_peer_weight, 2)}</dd>
          <dt>Decayed print count</dt><dd>${fx(d.decayed_print_count, 2)}</dd>
          <dt>Rating change since print</dt><dd>${d.notch_change_since_last_print === null ? "—" : fx(d.notch_change_since_last_print, 0) + " notch"}</dd>
          <dt>ACI working α (90%)</dt><dd>${fx(u.working_alpha["0.9"], 4)}</dd>
        </dl>
        ${d.out_of_domain.length ? `<div class="warnbox"><b>Applicability warning.</b> ${d.out_of_domain.map(esc).join("; ")}. Coverage is guaranteed marginally; treat this point with extra care.</div>` : ""}
        </div>
      </div>
    </div>
    ${allowTrade ? `<div class="section"><h4>Record a print for this bond</h4>
      <form class="inline-trade" data-trade>
        <label>Clean price<input name="clean_price" type="number" step="0.0001" value="${fx(p.clean_price, 4)}" required></label>
        <label>Size (₹ cr)<input name="size_cr" type="number" step="0.01" value="5" required></label>
        <button class="btn" type="submit">Ingest</button>
      </form><div data-trade-out class="section"></div></div>` : ""}
    ${v.cashflows ? `<div class="section"><h4>Remaining cash flows</h4><div class="cf"><table class="grid"><thead><tr><th>Pay date</th><th class="num">Amount</th><th class="num">t (yrs)</th></tr></thead><tbody>
      ${v.cashflows.map((c) => `<tr><td>${esc(c.date)}</td><td class="num">${fx(c.amount, 4)}</td><td class="num">${fx(c.time_years, 3)}</td></tr>`).join("")}</tbody></table></div></div>` : ""}`;

  const draw = (unit) => {
    const key = { spread: "spread_bp", price: "clean_price", ytm: "ytm_pct" }[unit];
    const pt = { spread: p.spread_bp, price: p.clean_price, ytm: p.ytm_pct }[unit];
    const fmt = unit === "spread" ? (x) => x.toFixed(0) : unit === "price" ? (x) => x.toFixed(2) : (x) => x.toFixed(2);
    ladder($("[data-ladder]", host), v.intervals.map((i) => ({ level: i.level, range: i[key] })), pt, { unit: unit === "spread" ? "bp" : unit === "price" ? "" : "%", fmt });
  };
  draw("spread");
  $$("[data-seg] button", host).forEach((b) => b.addEventListener("click", () => {
    $$("[data-seg] button", host).forEach((x) => x.classList.toggle("on", x === b)); draw(b.dataset.u);
  }));
  const dec = v.decomposition;
  const items = [["Matrix (rating × sector × tenor)", dec.matrix_bp], ["Model adjustment", dec.model_adjustment_bp], ["Fair spread", p.spread_bp]];
  const decHost = $("[data-decomp]", host);
  const lo = Math.min(0, ...items.map((i) => i[1])), hi = Math.max(...items.map((i) => i[1])) * 1.1;
  const pal = palette();
  const f = frame(decHost, { width: 520, height: 120, x: [-0.5, 2.5], y: [lo, hi], xTicks: [], yFmt: (t) => t.toFixed(0), margin: { b: 30 } });
  bars(f, items.map((it, i) => [i, it[1], [pal[3], pal[1], pal[0]][i]]), { bw: 0.55, label: (it) => `${items[it[0]][0]}: ${it[1].toFixed(1)} bp` });
  items.forEach((it, i) => { const t = document.createElementNS("http://www.w3.org/2000/svg", "text"); t.setAttribute("x", f.x(i)); t.setAttribute("y", f.height - 10); t.setAttribute("text-anchor", "middle"); t.setAttribute("class", "axis"); t.setAttribute("fill", "currentColor"); t.setAttribute("font-size", "11"); t.textContent = `${it[0]}  ${it[1] >= 0 && i === 1 ? "+" : ""}${it[1].toFixed(1)}`; f.svg.appendChild(t); });

  const form = $("[data-trade]", host);
  if (form) form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(form);
    await submitTrade({ bond_id: v.bond_id, clean_price: +fd.get("clean_price"), size_cr: +fd.get("size_cr") }, $("[data-trade-out]", host));
  });
}

async function submitTrade(t, outEl) {
  try {
    const r = (await api("/trades", { method: "POST", body: JSON.stringify({ trades: [t] }) })).results[0];
    state.blotter.unshift(r); renderBlotter();
    const msg = !r.accepted ? `<div class="badbox"><b>Rejected by the print filter</b> — observed ${fx(r.observed_spread_bp, 1)} bp vs predicted ${fx(r.predicted_spread_bp, 1)} bp. Not folded into state or calibration (it will be accepted if another print confirms it).</div>`
      : `<div class="${r.covered["0.9"] ? "okbox" : "warnbox"}">Print at ${fx(r.observed_spread_bp, 1)} bp was ${r.covered["0.9"] ? "<b>inside</b>" : "<b>outside</b>"} the 90% interval issued before it (${fx(r.interval_90_bp[0], 1)}–${fx(r.interval_90_bp[1], 1)} bp). State #${r.state_seq}: carry, issuer peers and ACI updated.</div>`;
    if (outEl) outEl.innerHTML = msg;
    toast(r.accepted ? "Print ingested" : "Print rejected by filter");
    await Promise.all([refreshModel(), loadUniverse(false)]);
    if (state.selected === t.bond_id && outEl) {
      const v = await api(`/bonds/${encodeURIComponent(t.bond_id)}/valuation?cashflows=true`);
      renderValuation($("#detail"), v, true); $("[data-trade-out]", $("#detail")).innerHTML = msg;
    }
    return r;
  } catch (e) { if (outEl) outEl.innerHTML = `<div class="badbox">${esc(e.message)}</div>`; throw e; }
}

async function loadUniverse(reselect = true) {
  state.bonds = (await api("/bonds")).bonds;
  renderUniverse();
  $("#bond-list").innerHTML = state.bonds.map((b) => `<option value="${esc(b.bond_id)}">`).join("");
  if (reselect && !state.selected && state.bonds.length) {
    const illiquid = state.bonds.find((b) => b.liquidity === "illiquid") || state.bonds[0];
    selectBond(illiquid.bond_id);
  }
}

// ------------------------------------------------------------------ pricer
async function initPricer() {
  const iss = (await api("/issuers")).issuers;
  $("#ts-issuer").innerHTML += iss.map((i) => `<option value="${esc(i.issuer_id)}">${esc(i.issuer_id)} · ${esc(i.sector)}</option>`).join("");
  $("#ts-sector").innerHTML = SECTORS.map((s) => `<option>${s}</option>`).join("");
  $("#ts-rating").innerHTML = RATINGS.map((r) => `<option ${r === "A" ? "selected" : ""}>${r}</option>`).join("");
  const asOf = new Date(state.model.as_of + "T00:00:00");
  // Local-component formatting: toISOString() converts to UTC and shifts the date
  // back a day east of Greenwich (e.g. IST, UTC+5:30).
  const iso = (d) => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
  const f = $("#ts-form");
  f.issue_date.value = iso(asOf);
  const mat = new Date(asOf); mat.setFullYear(mat.getFullYear() + 5); f.maturity_date.value = iso(mat);
  $("#ts-issuer").addEventListener("change", () => { const on = !$("#ts-issuer").value; $("#ts-sector").disabled = !on; });
  f.addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(f), err = $("#ts-error");
    err.classList.add("hidden");
    const body = {
      issue_date: fd.get("issue_date"), maturity_date: fd.get("maturity_date"), coupon: +fd.get("coupon") / 100,
      freq: +fd.get("freq"), day_count: fd.get("day_count"), seniority: fd.get("seniority"), issue_size_cr: +fd.get("issue_size_cr"),
    };
    if (body.freq === 0) body.coupon = 0;
    if (fd.get("issuer_id")) { body.issuer_id = fd.get("issuer_id"); body.rating = fd.get("rating"); }
    else { body.sector = fd.get("sector"); body.rating = fd.get("rating"); }
    const am = (fd.get("amortization") || "").trim();
    if (am) body.amortization = am.split(",").map((s) => { const [d, p] = s.trim().split(":"); return { date: d.trim(), percent: +p }; });
    try {
      const v = await api("/valuations/term-sheet", { method: "POST", body: JSON.stringify(body) });
      renderValuation($("#ts-result"), v, false);
    } catch (ex) { err.textContent = ex.message; err.classList.remove("hidden"); }
  });
}

// ------------------------------------------------------------------ lab
async function renderLab() {
  const mon = await api("/monitoring");
  const bt = mon.backtest_prequential, levels = bt.levels, pal = palette();
  const prim = bt.methods.calibre;
  const j90 = levels.indexOf(0.9);
  const covCls = (c, lv) => { const d = Math.abs(c - lv); return d <= 0.01 ? "cov-good" : d <= 0.03 ? "cov-warn" : "cov-bad"; };
  $("#lab-kpis").innerHTML = `
    <div class="kpi"><div class="k">Scored prints</div><div class="v">${bt.n.toLocaleString()}</div><div class="s">walk-forward</div></div>
    <div class="kpi"><div class="k">Coverage @90%</div><div class="v ${covCls(prim.coverage[j90], 0.9)}">${pct(prim.coverage[j90])}</div><div class="s">nominal 90.0%</div></div>
    <div class="kpi"><div class="k">Coverage @99%</div><div class="v ${covCls(prim.coverage[levels.length - 1], 0.99)}">${pct(prim.coverage[levels.length - 1])}</div><div class="s">nominal 99.0%</div></div>
    <div class="kpi"><div class="k">Median 90% width</div><div class="v">${fx(prim.median_width_bp[j90], 1)}</div><div class="s">bp</div></div>`;

  // reliability
  const rel = $("#ch-reliability");
  const f = frame(rel, { width: 420, height: 300, x: [0.45, 1], y: [0.45, 1], xFmt: (v) => Math.round(v * 100) + "%", yFmt: (v) => Math.round(v * 100) + "%", xLabel: "nominal", yLabel: "empirical" });
  line(f, [[0.45, 0.45], [1, 1]], { color: pal[3], dash: "4 4", width: 1.2 });
  const names = Object.keys(bt.methods);
  names.forEach((n, i) => {
    const c = n === "calibre" ? pal[0] : n === "gaussian" ? pal[1] : pal[i % 2 ? 2 : 3];
    line(f, levels.map((lv, k) => [lv, bt.methods[n].coverage[k]]), { color: c, width: n === "calibre" ? 2.5 : 1.4 });
    points(f, levels.map((lv, k) => [lv, bt.methods[n].coverage[k]]), { color: c, r: n === "calibre" ? 3.6 : 2.4, label: (p) => `${METHOD_LABEL[n]}: ${pct(p[1], 2)} at ${pct(p[0], 0)}` });
  });
  legend(rel, [[pal[0], "CALIBRE"], [pal[1], "Gaussian"], [pal[2], "other conformal"]]);

  // rolling coverage
  const days = bt.days, idx = days.map((_, i) => i);
  const roll = $("#ch-rolling");
  const allv = Object.values(bt.daily).flat().filter((v) => v !== null);
  const g = frame(roll, { width: 520, height: 260, x: [0, days.length - 1], y: [Math.min(0.75, ...allv), Math.max(0.97, ...allv)], xTicks: niceTicks(0, days.length - 1, 5).map(Math.round), xFmt: (i) => (days[i] || "").slice(0, 7), yFmt: (v) => Math.round(v * 100) + "%" });
  hline(g, 0.9, { color: pal[3] });
  const series = [["gaussian", pal[1], "Gaussian"], ["mondrian_norm", pal[2], "conformal, no ACI"], ["calibre", pal[0], "CALIBRE (ACI)"]];
  for (const [k, c] of series) if (bt.daily[k]) line(g, idx.map((i) => [i, bt.daily[k][i]]), { color: c, width: k === "calibre" ? 2.4 : 1.4 });
  legend(roll, series.map(([, c, t]) => [c, t]));

  // alpha
  const al = $("#ch-alpha");
  const av = Object.values(bt.aci_alpha_90).flat().filter((v) => v !== null);
  const h = frame(al, { width: 420, height: 260, x: [0, days.length - 1], y: [Math.min(0.05, ...av), Math.max(0.15, ...av)], xTicks: niceTicks(0, days.length - 1, 4).map(Math.round), xFmt: (i) => (days[i] || "").slice(0, 7), yFmt: (v) => v.toFixed(2) });
  hline(h, 0.1, { color: pal[3] });
  const bandKeys = Object.keys(bt.aci_alpha_90);
  bandKeys.forEach((k, i) => line(h, idx.map((d) => [d, bt.aci_alpha_90[k][d]]), { color: pal[i % pal.length], width: 1.8 }));
  legend(al, bandKeys.map((k, i) => [pal[i % pal.length], k]));

  // by liquidity
  const lq = $("#ch-liq");
  const buckets = Object.entries(bt.by_liquidity).filter(([, v]) => v.coverage);
  const k = frame(lq, { width: 420, height: 260, x: [-0.6, buckets.length - 0.4], y: [0.4, 1], xTicks: [], yFmt: (v) => Math.round(v * 100) + "%", margin: { b: 34 } });
  levels.forEach((lv) => hline(k, lv, { color: pal[3], dash: "2 4", width: 0.8 }));
  const slot = (k.x(1) - k.x(0)) * 0.16;
  buckets.forEach(([name, v], bi) => {
    levels.forEach((lv, li) => {
      const x = bi + (li - 2) * 0.16;
      bars(k, [[x, v.coverage[li], pal[0]]], { px: slot * 0.8, label: () => `${name} · nominal ${pct(lv, 0)}: empirical ${pct(v.coverage[li], 2)} (n=${v.n})` });
    });
    const t = document.createElementNS("http://www.w3.org/2000/svg", "text");
    t.setAttribute("x", k.x(bi)); t.setAttribute("y", k.height - 12); t.setAttribute("text-anchor", "middle"); t.setAttribute("class", "axis"); t.setAttribute("fill", "currentColor"); t.setAttribute("font-size", "11");
    t.textContent = `${name} (n=${v.n})`; k.svg.appendChild(t);
  });

  // p-values
  const pv = $("#ch-pval");
  const pf = frame(pv, { width: 420, height: 260, x: [0, 1], y: [0, Math.max(0.15, ...bt.pvalue_hist) * 1.15], xFmt: (v) => v.toFixed(1), yFmt: (v) => v.toFixed(2), xLabel: "conformal p-value" });
  bars(pf, bt.pvalue_hist.map((v, i) => [0.05 + i * 0.1, v]), { color: pal[0], bw: 0.9, label: (it) => `[${(it[0] - 0.05).toFixed(1)}, ${(it[0] + 0.05).toFixed(1)}): ${pct(it[1], 2)}` });
  hline(pf, 0.1, { color: pal[3] });

  // table
  $("#tbl-methods").innerHTML = `<table class="compact"><thead><tr><th>Method</th>${levels.map((l) => `<th>cov ${pct(l, 0)}</th>`).join("")}${levels.map((l) => `<th>width ${pct(l, 0)}</th>`).join("")}</tr></thead><tbody>
    ${names.map((n) => `<tr class="${n === "calibre" ? "primary" : ""}"><td>${esc(METHOD_LABEL[n] || n)}</td>${bt.methods[n].coverage.map((c, i) => `<td class="${covCls(c, levels[i])}">${pct(c, 1)}</td>`).join("")}${bt.methods[n].median_width_bp.map((w) => `<td>${fx(w, 1)}</td>`).join("")}</tr>`).join("")}
    </tbody></table><p class="muted small">Coverage colour: green within 1pp of nominal, amber within 3pp. Widths are medians in bp.</p>`;

  const live = mon.live;
  $("#live-monitor").innerHTML = live.n ? `<table class="compact"><thead><tr><th>Bucket</th><th>n</th>${levels.map((l) => `<th>cov ${pct(l, 0)}</th>`).join("")}</tr></thead><tbody>
    <tr class="primary"><td>all</td><td>${live.n}</td>${live.coverage.map((c) => `<td>${pct(c, 1)}</td>`).join("")}</tr>
    ${Object.entries(live.by_liquidity).filter(([, v]) => v.n).map(([kk, v]) => `<tr><td>${kk}</td><td>${v.n}</td>${v.coverage.map((c) => `<td>${pct(c, 1)}</td>`).join("")}</tr>`).join("")}</tbody></table>` : "No accepted prints ingested in this session yet.";
}

// ------------------------------------------------------------------ curve
async function renderCurve() {
  const c = await api("/curve"), pal = palette();
  $("#curve-meta").textContent = `Curve date ${c.curve_date} · ${c.model} · fit RMSE ${c.fit_rmse_bp.toFixed(3)} bp (yield-equivalent)`;
  c.benchmarks = c.benchmarks.filter((b) => b.ytm_pct !== null && isFinite(b.ytm_pct));
  const zs = c.zero_curve.map((p) => p.zero_pct), bs = c.benchmarks.map((b) => b.ytm_pct);
  const all = zs.concat(bs);
  const f = frame($("#ch-curve"), { width: 900, height: 360, x: [0, 30], y: [Math.min(...all) - 0.15, Math.max(...all) + 0.15], xLabel: "maturity (years)", yLabel: "%", yFmt: (v) => v.toFixed(2) });
  line(f, c.zero_curve.map((p) => [p.t, p.zero_pct]), { color: pal[0], width: 2.4 });
  points(f, c.benchmarks.map((b) => [b.maturity_years, b.ytm_pct, b.bond_id]), { color: pal[1], r: 4, label: (p) => `${p[2]}: YTM ${p[1].toFixed(3)}% @ ${p[0].toFixed(2)}y` });
  legend($("#ch-curve"), [[pal[0], "NSS zero rate (cont. comp.)"], [pal[1], "benchmark YTM (semi-annual)"]]);
  $("#curve-params").innerHTML = `<dl class="kv">${Object.entries(c.params).map(([k, v]) => `<dt>${k}</dt><dd>${k.startsWith("tau") ? v.toFixed(3) : (v * 100).toFixed(3) + "%"}</dd>`).join("")}</dl>
    <p class="muted small">z(t) = β₀ + β₁L₁ + β₂(L₁ − e^(−t/τ₁)) + β₃(L₂ − e^(−t/τ₂)), fitted daily to benchmark prices with duration-weighted residuals and a warm start from the previous day.</p>`;
}

// ------------------------------------------------------------------ blotter
function renderBlotter() {
  $("#blotter tbody").innerHTML = state.blotter.map((r) => `<tr>
    <td>#${r.state_seq}</td><td class="id">${esc(r.bond_id)}</td><td class="num">${fx(r.clean_price, 4)}</td>
    <td class="num">${fx(r.observed_spread_bp, 1)}</td><td class="num">${fx(r.predicted_spread_bp, 1)}</td>
    <td>${fx(r.interval_90_bp[0], 1)} – ${fx(r.interval_90_bp[1], 1)}</td>
    <td>${r.accepted ? (r.covered["0.9"] ? '<span class="badge liquid">inside</span>' : '<span class="badge semi">outside</span>') : "—"}</td>
    <td>${r.accepted ? '<span class="badge liquid">accepted</span>' : '<span class="badge illiquid">rejected</span>'}</td></tr>`).join("") || '<tr><td colspan="8" class="muted">No prints yet.</td></tr>';
}

// ------------------------------------------------------------------ wiring
const loaded = {};
function show(view) {
  if (!document.getElementById("view-" + view)) view = "desk";
  if (location.hash.slice(1) !== view) history.replaceState(null, "", "#" + view);
  $$(".tabs button").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
  $$(".view").forEach((v) => v.classList.toggle("hidden", v.id !== "view-" + view));
  const loaders = { lab: renderLab, curve: renderCurve };
  if (loaders[view] && !loaded[view]) { loaded[view] = true; loaders[view]().catch((e) => toast(e.message)); }
  if (view === "lab" && loaded.lab) renderLab().catch(() => {});
}

async function waitReady() {
  for (;;) {
    try {
      const h = await api("/health");
      if (h.status === "ok") return;
      if (h.status === "failed") { $("#warming h2").textContent = "Engine build failed"; $("#warming p").textContent = h.error || ""; throw new Error(h.error); }
    } catch (e) { if (e.status && e.status >= 500 && e.status !== 503) throw e; }
    $("#warming").classList.remove("hidden"); $$(".view").forEach((v) => v.classList.add("hidden"));
    $("#status").innerHTML = '<span class="pill warm"><i class="dot"></i>warming up</span>';
    await new Promise((r) => setTimeout(r, 1500));
  }
}

async function main() {
  await waitReady();
  $("#warming").classList.add("hidden");
  $("#view-desk").classList.remove("hidden");
  await refreshModel();
  $("#f-sector").innerHTML += SECTORS.map((s) => `<option>${s}</option>`).join("");
  await loadUniverse();
  initPricer().catch((e) => toast(e.message));
  renderBlotter();
  $$(".tabs button").forEach((b) => b.addEventListener("click", () => show(b.dataset.view)));
  window.addEventListener("hashchange", () => show(location.hash.slice(1)));
  show(location.hash.slice(1) || "desk");
  ["#u-search", "#f-sector", "#f-rating", "#f-liq"].forEach((s) => $(s).addEventListener("input", renderUniverse));
  $("#u-table tbody").addEventListener("click", (e) => { const tr = e.target.closest("tr"); if (tr) selectBond(tr.dataset.id); });
  $$("#u-table th[data-k]").forEach((th) => th.addEventListener("click", () => {
    const k = th.dataset.k; state.sort = { k, dir: state.sort.k === k ? -state.sort.dir : 1 }; renderUniverse();
  }));
  $("#tr-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fd = new FormData(e.target), err = $("#tr-error"); err.classList.add("hidden");
    try { await submitTrade({ bond_id: fd.get("bond_id").trim(), clean_price: +fd.get("clean_price"), size_cr: +fd.get("size_cr") || 5 }, null); }
    catch (ex) { err.textContent = ex.message; err.classList.remove("hidden"); }
  });
  $("#btn-retrain").addEventListener("click", async (e) => {
    const b = e.currentTarget; b.disabled = true;
    try {
      const r = await api("/model/retrain", { method: "POST" });
      toast(r.started ? "Retraining in the background — valuations keep serving the current model" : "A retrain is already running");
      for (;;) { await new Promise((res) => setTimeout(res, 1200)); const m = await api("/model"); renderStatus(m); if (m.retrain.state !== "running") { toast(m.retrain.state === "idle" ? `Swapped to model ${m.model_version}` : "Retrain failed: " + m.retrain.error, 4500); break; } }
      await loadUniverse(false); if (state.selected) selectBond(state.selected); loaded.lab = false;
    } catch (ex) { toast(ex.message); } finally { b.disabled = false; }
  });
  $("#btn-close").addEventListener("click", async () => {
    try { const r = await api("/market/close", { method: "POST" }); toast(`Closed ${r.closed}; valuing for ${r.as_of}`); await refreshModel(); await loadUniverse(false); if (state.selected) selectBond(state.selected); }
    catch (ex) { toast(ex.message); }
  });
}

main().catch((e) => { console.error(e); toast("Error: " + e.message, 8000); });
