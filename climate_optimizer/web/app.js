import { ChartGroup, curveChart, barChart, fmtTime, fmtDay } from './chart.js';

// ---- basics -------------------------------------------------------------------
const $ = (sel, root = document) => root.querySelector(sel);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const SLOTS = ['--s1', '--s2', '--s3', '--s4', '--s5', '--s6', '--s7', '--s8'];
const slot = i => css(SLOTS[i % SLOTS.length]);
const num = (v, d = 1) => (v === null || v === undefined || !isFinite(v)) ? '–' : Number(v).toFixed(d);
const H = 36e5, MIN = 6e4;
const avg = a => { const v = (a || []).filter(x => x !== null && x !== undefined && isFinite(x)); return v.length ? v.reduce((p, c) => p + c, 0) / v.length : null; };

function token() { try { return localStorage.getItem('co-token') || ''; } catch { return ''; } }
async function api(path, opts = {}) {
  const headers = { 'Content-Type': opts.raw ? 'application/octet-stream' : 'application/json', ...(opts.headers || {}) };
  const t = token();
  if (t) headers.Authorization = 'Bearer ' + t;
  let r;
  try {
    r = await fetch('api/' + path, { ...opts, headers });
  } catch {  // no answer at all: offline, or away from the network it serves (the installed app opens anyway)
    throw new Error(navigator.onLine === false ? 'No connection: the optimizer cannot be reached.' : 'The optimizer cannot be reached.');
  }
  if (r.status === 401) {
    const t2 = prompt('This optimizer needs its API token:');
    if (t2) { try { localStorage.setItem('co-token', t2); } catch { } return api(path, opts); }
    throw new Error('token required');
  }
  if (!r.ok) {
    let msg = r.statusText;
    try { const j = await r.json(); msg = j.detail || msg; } catch { }
    throw new Error(typeof msg === 'string' ? msg : JSON.stringify(msg));
  }
  return opts.blob ? r.blob() : r.json();
}

// ---- entity pickers ---------------------------------------------------------------
// which entities fit a field: its domains, and the ones that most likely are meant listed first
const KINDS = {
  temp: { domains: ['sensor'], likely: e => e.device_class === 'temperature' || /°/.test(e.unit || '') },
  humidity: { domains: ['sensor'], likely: e => e.device_class === 'humidity' || e.unit === '%' },
  // an energy meter (kWh) or a power sensor (W): the meter first, its readings give the more exact power
  power: { domains: ['sensor'], groups: [['Energy meters (kWh), the more exact', e => isEnergy(e)],
    ['Power sensors (W)', e => e.device_class === 'power' || /^[kM]?W$/.test(e.unit || '')]] },
  opening: { domains: ['binary_sensor'], likely: e => ['door', 'window', 'opening', 'garage_door'].includes(e.device_class) },
  climate: { domains: ['climate'] },
  switch: { domains: ['switch', 'input_boolean'] },
  weather: { domains: ['weather'] },
  price: { domains: ['sensor'], likely: e => /kwh/i.test(e.unit || '') || e.device_class === 'monetary' },
  calendar: { domains: ['calendar'] },
};
const isEnergy = e => e.device_class === 'energy' || /^[kM]?Wh$/i.test(e.unit || '');
function entityOptions(kind, value, none = '— none —') {
  const k = KINDS[kind];
  const all = (S.entities || []).filter(e => k.domains.includes(e.id.split('.')[0]))
    .sort((a, b) => (a.name || a.id).localeCompare(b.name || b.id));
  const opt = e => `<option value="${esc(e.id)}" ${e.id === value ? 'selected' : ''}>${esc(e.name ? `${e.name} (${e.id})` : e.id)}</option>`;
  let html = none === null ? '' : `<option value="">${none}</option>`;
  if (value && !all.some(e => e.id === value)) html += `<option value="${esc(value)}" selected>${esc(value)} (not in Home Assistant)</option>`;
  const groups = k.groups || (k.likely ? [['Likely', k.likely]] : []);
  const placed = new Set();
  const parts = groups.map(([label, pred]) => {
    const hit = all.filter(e => !placed.has(e) && pred(e));
    hit.forEach(e => placed.add(e));
    return [label, hit];
  }).filter(([, hit]) => hit.length);
  const other = all.filter(e => !placed.has(e));
  if (parts.length && (other.length || parts.length > 1)) {
    for (const [label, hit] of parts) html += `<optgroup label="${esc(label)}">${hit.map(opt).join('')}</optgroup>`;
    if (other.length) html += `<optgroup label="Other">${other.map(opt).join('')}</optgroup>`;
  } else html += all.map(opt).join('');
  return html;
}
// under power fields: what the optimizer makes of the entity picked
function powerCheck(sel) {
  const hint = sel.parentElement.querySelector('.kind-hint') || sel.insertAdjacentElement('afterend', Object.assign(document.createElement('div'), { className: 'hint kind-hint' }));
  const e = (S.entities || []).find(x => x.id === sel.value);
  hint.textContent = !e ? '' : isEnergy(e) ? 'energy meter: the power comes from its readings'
    : 'power sensor: works; the same device’s energy meter, if it has one, is more exact';
}
const entitySelect = (path, kind, value) => `<select data-path="${path}" data-kind="${kind}" style="width:100%">${entityOptions(kind, value)}</select>`;
const entityMulti = (path, kind, values) => `<div class="multi" data-path="${path}" data-kind="${kind}" data-multi="${esc(JSON.stringify(values || []))}"></div>`;
function initMulti(box) {
  let vals = JSON.parse(box.dataset.multi || '[]');
  const name = id => (S.entities || []).find(e => e.id === id)?.name || id;
  const render = () => {
    box.dataset.multi = JSON.stringify(vals);
    box.innerHTML = vals.map((v, i) => `<span class="chip active" title="${esc(v)}">${esc(name(v))}<button type="button" class="x" data-i="${i}" aria-label="Remove ${esc(name(v))}">×</button></span>`).join('')
      + `<select class="add" aria-label="Add">${entityOptions(box.dataset.kind, '', vals.length ? 'add another…' : 'add…')}</select>`;
    box.querySelectorAll('.x').forEach(b => b.onclick = () => { vals.splice(+b.dataset.i, 1); render(); });
    box.querySelector('.add').onchange = e => { const v = e.target.value; if (v && !vals.includes(v)) vals.push(v); render(); };
  };
  render();
}

const S = { config: null, status: null, plan: null, history: null, entities: null, tz: undefined, zoneSel: 'all' };

function zoneColor(zid) {
  const zones = S.config?.layout?.zones || [];
  const i = zones.findIndex(z => z.id === zid);
  return slot(i < 0 ? 0 : i);
}
function zoneName(zid) { return (S.config?.layout?.zones || []).find(z => z.id === zid)?.name || zid; }
function unitOf(uid) { return (S.config?.layout?.units || []).find(u => u.id === uid); }
function fnName(id) { return String(id).startsWith('override') ? 'Override' : (S.config?.functions || []).find(f => f.id === id)?.name || id; }
// today's date where the apartment is (UTC's would be yesterday after midnight, and flip "every 2 weeks")
function localDate() { return new Date().toLocaleDateString('en-CA', { timeZone: S.tz }); }
function ago(ms) {
  if (!ms) return 'never';
  const s = (Date.now() - ms) / 1000;
  if (s < 90) return Math.round(s) + ' s ago';
  if (s < 5400) return Math.round(s / 60) + ' min ago';
  if (s < 172800) return Math.round(s / 3600) + ' h ago';
  return Math.round(s / 86400) + ' days ago';
}

// ---- routing ------------------------------------------------------------------
const pages = {};

// simple or advanced: per browser, simple to start with; the advanced shows what is marked .adv
function mode() { try { return localStorage.getItem('co-mode') || 'simple'; } catch { return 'simple'; } }
function setMode(m) {
  try { localStorage.setItem('co-mode', m); } catch { }
  document.body.classList.toggle('simple', m === 'simple');
  document.querySelectorAll('#mode-switch [data-mode]').forEach(b => { b.classList.toggle('active', b.dataset.mode === m); b.setAttribute('aria-pressed', b.dataset.mode === m); });
}
setMode(mode());
document.querySelectorAll('#mode-switch [data-mode]').forEach(b => b.onclick = () => {
  if (b.dataset.mode === mode()) return;
  setMode(b.dataset.mode);
  // charts drawn while hidden had no width to go by (and came out stretched, their text too): drawn again
  if (current === 'model') pages.model().catch(() => { });
  else if (current === 'comfort') pages.comfort(true).catch(() => { });
});
let current = null;
function route() {
  const name = (location.hash || '#dashboard').slice(1);
  const page = pages[name] ? name : 'dashboard';
  document.querySelectorAll('nav a').forEach(a => a.classList.toggle('active', a.dataset.page === page));
  document.querySelectorAll('section.page').forEach(s => s.classList.toggle('active', s.id === 'page-' + page));
  current = page;
  pages[page]().catch(showError(page));
}
const showError = page => e => {
  const root = $('#page-' + page);
  root.insertAdjacentHTML('afterbegin', `<div class="msg err">${esc(e.message || e)}</div>`);
  console.error(e);
};
window.addEventListener('hashchange', route);
let resizeTimer;
// Charts are drawn for a width: redraw them when it changes. Only then: on a
// phone the keyboard changes the height, and redrawing a form under it would
// take the focus and what was typed.
const CHART_PAGES = new Set(['dashboard', 'history', 'energy', 'model']);
let lastWidth = window.innerWidth;
window.addEventListener('resize', () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => {
    if (window.innerWidth === lastWidth) return;
    lastWidth = window.innerWidth;
    const typing = document.activeElement?.matches?.('input, select, textarea');
    if (current && CHART_PAGES.has(current) && !typing) pages[current](true).catch(() => { });
  }, 250);
});

async function loadBase() {
  [S.config, S.status] = await Promise.all([api('config'), api('status')]);
  S.statusAt = Date.now();
  pills();
}

function pills() {
  const st = S.status;
  if (!st) return;
  const p = [];
  p.push(`<span class="pill"><span class="dot ${st.ha.connected ? 'good' : 'critical'}"></span>${st.ha.connected ? 'Home Assistant' : 'Not connected'}</span>`);
  p.push(`<span class="pill"><span class="dot ${st.shadow ? 'warning' : 'good'}"></span>${st.shadow ? 'Shadow mode' : 'Controlling'}</span>`);
  const age = st.plan.created ? (Date.now() - st.plan.created) / MIN : null;
  const run = st.plan.running;
  if (run) {
    // the plan under way: how long so far (counted on here between polls), at what, and the solver's limit
    const secs = Math.max(0, (Date.now() - (S.statusAt || Date.now())) / 1000 + (run.seconds || 0));
    const stage = { fetching: 'fetching prices and forecast', building: 'building the problem', solving: 'solving' }[run.stage] || run.stage;
    const tip = `${stage} · the solver may take up to ${num(st.plan.time_limit_s, 0)} s per solve, and a plan solves a few times (heating, cooling, a start check per unit)`
      + (st.plan.took_s ? ` · the last plan took ${num(st.plan.took_s, 1)} s` : '') + (st.plan.waiting ? ` · ${st.plan.waiting} more asked for` : '')
      + (st.plan.created ? ` · last plan ${ago(st.plan.created)}` : '');
    p.push(`<span class="pill" title="${esc(tip)}"><span class="dot accent pulse"></span>Planning… ${num(secs, 0)} s · ${esc(run.stage)}${secs > st.plan.time_limit_s ? ` (limit ${num(st.plan.time_limit_s, 0)} s per solve)` : ''}</span>`);
  } else {
    p.push(`<span class="pill" title="${st.plan.took_s ? `took ${num(st.plan.took_s, 1)} s` : ''}"><span class="dot ${st.plan.error ? 'critical' : age !== null && age < 11 ? 'good' : 'warning'}"></span>Plan ${st.plan.created ? ago(st.plan.created) : 'none'}</span>`);
  }
  p.push(`<span class="pill"><span class="dot ${st.model.trained ? 'good' : 'warning'}"></span>${st.model.training ? 'Training…' : st.model.trained ? 'Model trained' : 'Model untrained'}</span>`);
  $('#pills').innerHTML = p.join('');
}

// ---- overview -----------------------------------------------------------------
pages.dashboard = async (redraw) => {
  const root = $('#page-dashboard');
  if (!redraw || !S.plan) {
    await loadBase();
    [S.plan, S.history, S.energyToday] = await Promise.all([api('plan'), api('history?hours=12'), api('energy/days?days=1').catch(() => null)]);
  }
  const st = S.status, P = S.plan?.plan, info = S.plan?.info || {};
  let html = '';
  if (!st.ha.connected) html += `<div class="msg err">Home Assistant: ${esc(st.ha.error || 'not connected')}. Check <a href="#settings">Settings</a>.</div>`;
  if (S.plan?.error) html += `<div class="msg err">Planning: ${esc(S.plan.error)}</div>`;
  const away = st.away;
  const fnName = id => (S.config.functions || []).find(f => f.id === id)?.name || id;
  html += away
    ? `<div class="msg away-msg"><span>Away until ${fmtDay(away.until, S.tz)} ${fmtTime(away.until, S.tz)} · every room ${esc(fnName(away.function))}, warm again by then</span><span class="spacer"></span><button data-away-change>Change…</button><button class="primary" data-away-end>I'm back</button></div>`
    : `<div class="row away-row"><span class="spacer"></span><button data-away-change>Away…</button></div>`;
  for (const n of info.notes || []) html += `<div class="msg">${esc(n)}</div>`;
  if (st.shadow) html += `<div class="msg">Shadow mode: the optimizer plans and shows what it would do, but the proxies keep their own thermostats. Switch it off in <a href="#settings">Settings</a> once the plans look right.</div>`;

  // one card per unit
  html += '<div class="grid-cards">';
  const layout = S.config.layout;
  // what the plans add for a room beyond the model (Model page): a badge, the why on hover
  const corrW = c => `${c.kw > 0 ? '+' : '−'}${num(Math.abs(c.kw) * 1000, 0)} W`;
  const corrOf = z => { const c = info.correction?.[z]; return c && Math.abs(c.kw) >= 0.02 ? c : null; };
  const corrWhy = c => `Planned with ${corrW(c)} beyond the model` + (Number.isFinite(c.miss) && Math.abs(c.miss) >= 0.05
    ? `: run over the last hour with what the units really did, the model alone ends the room ${num(Math.abs(c.miss), 1)} K too ${c.miss > 0 ? 'warm' : 'cold'}` : '');
  for (const u of layout.units) {
    const z = st.zones[u.zone] || {};
    const us = st.units[u.id] || {};
    const ui = info.units?.[u.id] || {};
    const k = 0;
    const share = P?.share?.[u.id]?.[k] ?? 0;
    const heat = P?.heat?.[u.id]?.[k] ?? 0;
    const fnId = info.schedule?.function?.[u.zone]?.[0];
    const comfort = P?.comfort?.[u.zone]?.[0];
    let state = '<span class="badge">off</span>';
    if (share >= 0.5) state = `<span class="badge ${heat < 0 ? 'cool' : 'on'}">${heat < 0 ? 'cooling' : 'heating'} ${num(Math.abs(heat), 1)} kW${us.decision?.level !== undefined ? ' · level ' + us.decision.level : ''}</span>`;
    let next = '';
    if (P && P.share[u.id]) {
      const on = P.share[u.id];
      const now0 = on[0] >= 0.5;
      const j = on.findIndex((v, i) => i > 0 && (v >= 0.5) !== now0 && (now0 || v > 0.05));
      if (j > 0) next = `${now0 ? 'off' : 'on'} at ${fmtTime(P.t[j], S.tz)}`;
    }
    const notes = [];
    if (ui.note) notes.push(`<span class="badge warn">${esc(ui.note)}</span>`);
    if (ui.anyway && st.shadow) notes.push('<span class="badge">planned anyway</span>');
    if ((z.windows_open || []).length) notes.push('<span class="badge warn">window open</span>');
    const corr = corrOf(u.zone);
    if (corr) notes.push(`<a class="badge" href="#model" title="${esc(corrWhy(corr))}">corrected ${corrW(corr)}</a>`);
    const opt = us.proxy_attrs?.optimizer === 'following' ? '' : us.proxy_attrs?.optimizer;  // following: as it should be
    const ovs = st.overrides || [];
    const zo = ovs.find(o => o.kind === 'target' && o.zone === u.zone);
    const ru = ovs.find(o => o.kind === 'run' && o.unit === u.id);
    const ovLine = [zo ? `<span class="badge on">${esc(overrideText(zo))}<button class="x" data-ov-cancel="${zo.id}" title="Cancel">×</button></span>` : '',
      ru ? `<span class="badge on">running until ${fmtTime(ru.end, S.tz)}${levelText(ru)}<button class="x" data-ov-cancel="${ru.id}" title="Stop">×</button></span>` : ''].join(' ');
    html += `<div class="card unit-card">
      <div class="top"><span class="name"><i style="background:${zoneColor(u.zone)}"></i>${esc(u.name)}</span>${state}</div>
      <div class="temp">${num(Number.isFinite(z.temperature) ? z.temperature : z.last_reading?.[1], 1)} °C<small>${!Number.isFinite(z.temperature) && z.last_reading ? `last reading ${fmtTime(z.last_reading[0], S.tz)} · ` : ''}${comfort !== undefined ? `comfort ${num(comfort, 1)} °C` : 'no comfort cost'}</small></div>
      <div class="line">${comfort !== undefined && fnId ? (String(fnId).startsWith('override') ? esc(info.schedule.source?.[u.zone]?.[0] || 'Override')
        : esc(fnName(fnId)) + (info.schedule.source?.[u.zone]?.[0] && info.schedule.source[u.zone][0] !== 'default' ? ' · ' + esc(info.schedule.source[u.zone][0]) : ''))
        + (P?.comfort_cost?.[u.zone] >= 0.005 ? ` · ${num(P.comfort_cost[u.zone], 2)} € off comfort` : '')
        : info.no_comfort?.[u.zone] ? 'not the plan’s to heat while the unit is off' : 'no comfort temperature'}${next ? ' · ' + next : ''}</div>
      <div class="line">${esc(us.proxy || 'no proxy')}${us.proxy_state ? ' · ' + esc(us.proxy_state) : ''}${opt ? ' · ' + esc(opt) : ''} ${notes.join(' ')}</div>
      ${ovLine.trim() ? `<div class="line">${ovLine}</div>` : ''}
      <div class="row card-actions"><button data-ov-zone="${u.zone}" data-ov-unit="${u.id}">Override…</button><button data-run-unit="${u.id}">Run…</button></div>
    </div>`;
  }
  html += '</div>';
  const withUnit = new Set(layout.units.map(u => u.zone));
  const rest = layout.zones.filter(z => !withUnit.has(z.id) && corrOf(z.id));
  if (rest.length) html += `<p class="hint" style="margin:-6px 0 12px">${rest.map(z => `<span title="${esc(corrWhy(corrOf(z.id)))}">${esc(z.name)} corrected ${corrW(corrOf(z.id))}</span>`).join(' · ')} · <a href="#model">Model</a></p>`;

  if (P) {
    const c = P.cost;
    const hours = (P.t[P.t.length - 1] - P.t[0]) / H;
    const dt = P.t.slice(1).map((t, i) => (t - P.t[i]) / H);
    const kwh = P.electric.reduce((a, v, i) => a + v * dt[i], 0);
    html += `<div class="stats" style="margin-bottom:14px">
      <div class="stat"><div class="k">Plan</div><div class="v">${P.mode === 'cool' ? 'Cooling' : 'Heating'}</div><div class="s">${num(hours, 0)} h ahead · ${ago(S.plan.created)}</div></div>
      <div class="stat"><div class="k">Electricity</div><div class="v">${num(c.energy, 2)} €</div><div class="s">${num(kwh, 1)} kWh over the plan</div></div>
      <div class="stat"><div class="k">Comfort cost</div><div class="v">${num(c.comfort, 2)} €</div><div class="s">${(() => {
        const top = Object.entries(P.comfort_cost || {}).filter(([, v]) => v >= 0.01).sort((a, b) => b[1] - a[1]).slice(0, 2);
        return top.length ? 'mostly ' + top.map(([z, v]) => `${esc(zoneName(z))} ${num(v, 2)} €`).join(', ') : 'deviations, as priced';
      })()}</div></div>
      <div class="stat"><div class="k">Starts</div><div class="v">${num(c.starts, 2)} €</div><div class="s">compressor wear</div></div>
      ${airTile(P, info)}
      ${todayTile(P)}
      <div class="stat"><div class="k">Heat missing at the end</div><div class="v">${num(c.terminal, 2)} €</div><div class="s">planned in ${num(S.plan?.info?.plan_seconds ?? S.plan?.info?.solve_seconds ?? P.seconds, 1)} s · ${esc(P.status)}${st?.plan_lead_s ? ` · starts ${num(st.plan_lead_s, 0)} s before each 5-minute mark` : ''}</div></div>
    </div>`;
  }
  html += `<div class="card"><div class="toolbar"><h3 style="margin:0">Next hours</h3><span class="spacer"></span><div class="chips" id="zone-chips"></div></div><div id="dash-chart"></div></div>`;
  root.innerHTML = html;
  root.querySelectorAll('[data-ov-zone]').forEach(b => b.onclick = () => overrideDialog(b.dataset.ovZone, b.dataset.ovUnit));
  root.querySelectorAll('[data-run-unit]').forEach(b => b.onclick = () => runDialog(b.dataset.runUnit));
  root.querySelectorAll('[data-close-later]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    await api('windows/later', { method: 'POST', body: JSON.stringify({ minutes: +b.dataset.closeLater }) }).catch(() => null);
    setTimeout(() => { if (current === 'dashboard') pages.dashboard(); }, 2500);
  });
  root.querySelectorAll('[data-air-skip]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    await api('airing/skip', { method: 'POST', body: JSON.stringify({ skip: b.dataset.airSkip }) }).catch(() => null);
    setTimeout(() => { if (current === 'dashboard') pages.dashboard(); }, 2500);
  });
  root.querySelectorAll('[data-away-change]').forEach(b => b.onclick = () => awayDialog(st.away));
  root.querySelectorAll('[data-away-end]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    await api('away', { method: 'DELETE' }).catch(() => null);
    afterOverride();
  });
  root.querySelectorAll('[data-ov-cancel]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    await api('overrides?id=' + encodeURIComponent(b.dataset.ovCancel), { method: 'DELETE' }).catch(() => null);
    afterOverride();
  });
  if (!P) { $('#dash-chart').innerHTML = '<p class="hint">No plan yet.</p>'; return; }
  zoneChips($('#zone-chips'), () => pages.dashboard(true));
  drawTimeline($('#dash-chart'), P, info, S.history);
};

function airTile(P, info) {
  const w = info.windows || {};
  const vp = (info.venting?.periods || []).filter(p => p[1] > Date.now());
  // open windows: until when, and why then; open to cool now, the opening under way says so itself
  const when = t => t <= Date.now() + MIN ? 'now' : (fmtDay(t, S.tz) !== fmtDay(Date.now(), S.tz) ? fmtDay(t, S.tz).split(',')[0] + ' ' : '') + fmtTime(t, S.tz);
  const soon = w.close_at && w.close_at <= Date.now() + MIN;
  const head = w.venting && !w.close_at ? 'Open to cool' : w.venting && !soon ? `Open to cool until ${when(w.close_at)}. Then close them`
    : w.close_at ? `Close the windows ${soon ? 'now' : 'at ' + when(w.close_at)}` : 'The windows may stay open';
  const closeLine = w.open?.length ? `<div class="s">${esc(head)}${w.reason ? ': ' + esc(w.reason) : ''}.</div>
    <div class="row card-actions" style="gap:6px;margin-top:6px"><button data-close-later="5">5 min longer</button></div>` : '';
  const ahead = vp.filter(p => !(w.venting && w.open?.length && p[0] <= Date.now()));
  const span = p => p[0] <= Date.now() ? `now until ${when(p[1])}` : `${when(p[0])} to ${when(p[1])}`;
  const ventLine = !S.config.airing?.venting ? '' : !vp.length ? '<div class="s">Opening the windows to cool: none planned.</div>'
    : ahead.length ? `<div class="s">Open the windows to cool: ${ahead.slice(0, 2).map(span).join(', then ')}.</div>` : '';
  const ai = info.airing;
  if (!S.config.airing?.enabled || !ai) {
    return closeLine || ventLine ? `<div class="stat"><div class="k">Windows</div>${ventLine}${closeLine}</div>` : '';
  }
  const sug = ai.suggested || P.airing?.[0];
  const later = (P.airing || []).filter(a => !sug || a[0] > sug[0]);
  const now = Date.now();
  let v, sub;
  if (sug && sug[0] <= now && now < sug[1]) {
    v = 'Now';
    sub = `until ${fmtTime(sug[1], S.tz)}`;
  } else if (sug) {
    v = fmtTime(sug[0], S.tz);
    const day = fmtDay(sug[0], S.tz) !== fmtDay(now, S.tz) ? fmtDay(sug[0], S.tz) + ' · ' : '';
    const c = P.airing_cost;
    // what it adds; when the rooms are warmer than wanted (or it cools), it saves instead
    const cost = c === null || c === undefined ? '' : c >= 0.005 ? ` · costs ${num(c, 2)} €` : c <= -0.005 ? ` · saves ${num(-c, 2)} €` : ' · costs next to nothing';
    sub = `${day}${num(ai.duration_min, 0)} min${cost}`;
  } else {
    v = '—';
    sub = ai.skipped_until ? `skipped until ${fmtTime(ai.skipped_until, S.tz)}` : ai.none || 'none in the plan';
  }
  if (later.length) sub += ` · then ${later.map(a => (fmtDay(a[0], S.tz) !== fmtDay(now, S.tz) ? fmtDay(a[0], S.tz).split(',')[0] + ' ' : '') + fmtTime(a[0], S.tz)).join(', ')}`;
  sub += ai.done_today >= ai.per_day ? ' · done for today' : ai.done_today ? ` · ${ai.done_today} of ${ai.per_day} done today` : '';
  const acts = ai.skipped_until
    ? `<button data-air-skip="">Suggest again</button>`
    : `<button data-air-skip="2h">Skip 2 h</button><button data-air-skip="today">Skip today</button>`;
  return `<div class="stat"><div class="k">Airing</div><div class="v">${esc(v)}</div><div class="s">${esc(sub)}</div>
    <div class="row card-actions" style="gap:6px;margin-top:6px">${acts}</div>${ventLine}${closeLine}</div>`;
}

// ---- overrides: a room to a temperature, a unit to run a while -------------------
function overrideText(o) {
  const t = `→ ${num(o.target, 1)} °C`;
  if (o.reached) return `${t} · reached, held until ${fmtTime(o.ends_at, S.tz)}`;
  const by = o.ready_at ? ` by ${fmtTime(o.ready_at, S.tz)}` : '';
  const then = o.until ? `, held until ${fmtTime(o.until, S.tz)}` : o.hold_min ? `, then held ${o.hold_min >= 60 ? num(o.hold_min / 60, 1) + ' h' : num(o.hold_min, 0) + ' min'}` : ', then back to the plan';
  const planned = !o.until && o.planned_until ? ` · planned until ${fmtTime(o.planned_until, S.tz)}` : '';
  return t + by + then + planned + levelText(o);
}
function levelText(o) {
  if (o.max_level === null || o.max_level === undefined) return '';
  const uid = o.unit || S.config.layout.units.find(u => u.zone === o.zone && u.kind === 'ac')?.id;
  return ` · fan at most ${esc(fanModes(uid)[o.max_level] ?? 'level ' + o.max_level)}`;
}
function afterOverride() {
  // the plan follows in a moment: show the override now, the plan when it is there
  api('status').then(st => { S.status = st; S.statusAt = Date.now(); pills(); if (current === 'dashboard') pages.dashboard(true); }).catch(() => { });
  setTimeout(() => { if (current === 'dashboard') pages.dashboard(); }, 2500);
}
function dialog(html) {
  const d = document.createElement('dialog');
  d.className = 'ov-dialog';
  d.innerHTML = html;
  document.body.appendChild(d);  // outside the page, so a redraw of the page leaves it alone
  d.addEventListener('close', () => d.remove());
  d.querySelector('[data-close]')?.addEventListener('click', () => d.close());
  d.showModal();
  return d;
}
// away: every room in one comfort function until a time; the plan has them warm again by then
function awayDialog(cur) {
  const fns = S.config.functions || [];
  const def = cur?.function || (fns.some(f => f.id === 'frost') ? 'frost' : fns.some(f => f.id === 'relaxed') ? 'relaxed' : fns[0]?.id);
  const local = ms => { const d = new Date(ms); d.setMinutes(d.getMinutes() - d.getTimezoneOffset()); return d.toISOString().slice(0, 16); };
  const tomorrow = new Date(); tomorrow.setDate(tomorrow.getDate() + 1); tomorrow.setHours(18, 0, 0, 0);
  const d = dialog(`<form method="dialog"><h3 style="margin-top:0">Away</h3>
    <div class="fields">
      <label class="field">Every room<select name="function">${fns.map(f => `<option value="${esc(f.id)}" ${f.id === def ? 'selected' : ''}>${esc(f.name)}</option>`).join('')}</select></label>
      <label class="field">Back at<input type="datetime-local" name="until" value="${local(cur?.until || tomorrow.getTime())}" required></label>
    </div>
    <div class="row" style="gap:6px;flex-wrap:wrap;margin:4px 0 8px">${[['3 h', 3], ['1 day', 24], ['3 days', 72], ['1 week', 168]].map(([l, h]) => `<button type="button" data-plus="${h}">${l}</button>`).join('')}</div>
    <p class="hint">Until then every room keeps only to this comfort function (no airing suggested); calendar and rules wait, an override asked for meanwhile still holds. The plan has the rooms warm again by the time you are back.</p>
    <div class="row" style="justify-content:flex-end;gap:8px"><span class="hint" data-msg></span><button type="button" data-close>Cancel</button><button class="primary" value="ok">${cur ? 'Change' : 'Away'}</button></div></form>`);
  const f = d.querySelector('form');
  d.querySelectorAll('[data-plus]').forEach(b => b.onclick = () => { f.until.value = local(Date.now() + +b.dataset.plus * H); });
  f.onsubmit = async e => {
    e.preventDefault();
    try {
      await api('away', { method: 'POST', body: JSON.stringify({ function: f.function.value, until: f.until.value }) });
      d.close();
      afterOverride();
    } catch (err) { d.querySelector('[data-msg]').textContent = err.message; }
  };
}

// the defrosts found in the recorded time, shaded behind every chart, and named in the first one's legend
function markDefrosts(g, panel, hist, info) {
  const ev = (hist?.defrosts || []).filter(([a, b]) => b > g.x0 && a < g.now);
  if (ev.length) {
    g.mark(ev.map(([t0, t1, kind]) => ({ t0, t1, cls: 'defrost', label: kind === 'stop' ? 'defrosting after the units stopped' : 'outdoor unit defrosting' })));
    panel.legendItem('Defrosting', css('--defrost-key'));
  }
  // and those to come, as the frost on the outdoor unit grows with the plan
  const ex = (info?.frost?.defrosts || []).filter(([a, b]) => b > g.now && a < g.x1);
  if (ex.length) {
    g.mark(ex.map(([t0, t1]) => ({ t0: Math.max(t0, g.now), t1, cls: 'defrost expected', label: 'defrost expected: the frost on the outdoor unit as the plan grows it' })));
    panel.legendItem('Defrost expected', css('--defrost-key'));
  }
}

// The frost on the outdoor unit's coil, as the frost model has it (model/frost.py): grown while it
// heats, melted while it is off above 0 °C, cleared at each defrost found; then as the plan grows it.
function frostPanel(g, hist, info, now) {
  const fr = info?.frost, hf = hist?.frost;
  if (!fr && !hf?.t?.length) return null;
  const fp = g.add({ title: 'Frost on the outdoor unit (%, estimated): at 100 % it defrosts', unit: '%', height: 90, yMin: 0, yMax: 100, fmt: v => v.toFixed(0) });
  const color = slot(6);
  if (hf?.t?.length) {
    const t = [], y = [];
    hf.t.forEach((x, i) => { if (x <= now) { t.push(x); y.push(hf.level[i] === null ? null : hf.level[i] * 100); } });
    fp.line({ name: 'Frost', color, t, y, width: 1.5 });
  }
  if (fr?.t?.length) {
    const pts = fr.t.map((x, i) => [x, fr.level[i] * 100]);
    for (const [a, b] of fr.defrosts || []) pts.push([a, 100], [a + 1, 0], [b, 0]);
    pts.sort((p, q) => p[0] - q[0]);
    fp.line({ name: 'Frost (plan)', legendKey: 'Frost', color, t: pts.map(p => p[0]), y: pts.map(p => p[1]), dash: true, width: 1.5, noLegend: !!hf?.t?.length });
  }
  return fp;
}

// the outdoor unit's defrosts, as found in its phase's draw: to be checked before the plans count on them
function drawDefrost(d) {
  const box = $('#defrost');
  if (!box) return;
  if (d.error) { box.innerHTML = `<p class="hint">${esc(d.error)}</p>`; return; }
  const bands = (d.bands || []).filter(b => b.running_h >= 1 || b.count);
  const often = bands.filter(b => b.count && b.per_running_h).sort((a, b) => b.per_running_h - a.per_running_h).slice(0, 2);
  let html = `<p class="simple-only" style="margin-top:0">${d.count
    ? `In the last ${d.days} days the outdoor unit defrosted about ${d.count} times${d.after_stop ? ` (${d.after_stop} of them right after the units stopped)` : ''}, ` + often.map(b => `at ${num(b.from, 0)} to ${num(b.to, 0)} °C outside about every ${num(1 / b.per_running_h, 1)} hours of running`).join(', ') + '.'
    : `No defrosting found in the last ${d.days} days.`}</p>`;
  const inRun = d.count - (d.after_stop || 0);
  const loaded = (d.events || []).filter(e => e.loaded).length;
  html += `<p class="hint adv" style="margin-top:0">In the last ${d.days} days, ${inRun} times with an AC unit heating (${num(d.running_h, 0)} h in all) the outdoor unit's phase dropped to a fraction for a few minutes and came back${loaded ? ` (of the last ${(d.events || []).length}, ${loaded} with another load on the phase: it fell by the unit's part, and the outdoor unit's thermometer warmed with it)` : ''}; ${d.after_stop || 0} times, right after the units stopped, it rose again to a few hundred watts for two or three minutes before resting. Both most likely defrosting. Check the times against when you heard the unit go quiet and hiss, or saw steam over it.</p>`;
  const fr = d.frost;
  if (fr) {
    const every = (fr.every || []).filter(([, m]) => m);
    const fitted = fr.fitted ? `Learned from ${fr.events} defrosts found` : `Too few defrosts found yet to learn from (${fr.events}), so usual values`;
    html += `<p style="margin-top:0">${fitted}: running, the outdoor unit defrosts ${every.length ? every.map(([x, m]) => `after about ${m} min at ${num(x, 0)} °C`).join(', ') : 'hardly at all'} outside (at ${Math.round(fr.rh * 100)} % humidity, the usual while it ran), and above about ${num(fr.coil_dk, 0)} °C not at all.${fr.rms_log ? ` The defrosts found came within about ±${Math.round((Math.exp(fr.rms_log) - 1) * 100)} % of the frost model's time.` : ''} The overview shows the frost on the unit as the plan grows it, and the defrosts to be expected.</p>
      <p class="hint adv" style="margin-top:0">The frost model: while the unit heats, its coil runs ${num(fr.coil_dk, 0)} K colder than the air; below 0 °C the water in the air freezes on it, the faster the damper the air (humidity from the weather, or a hygrometer outside in Settings → Outside &amp; power). Off and above 0 °C, it melts. Each defrost found clears it; it is learned anew with the model every night.</p>`;
  }
  if (bands.length) {
    html += `<div class="table-wrap adv"><table><tr><th>Outside (weather)</th><th class="num">Running</th><th class="num">Found</th><th class="num">After a stop</th><th class="num">Per running hour</th><th class="num">Lasting</th><th class="num">After a run of</th></tr>`;
    for (const b of bands) html += `<tr><td>${num(b.from, 0)} to ${num(b.to, 0)} °C</td><td class="num">${num(b.running_h, 0)} h</td><td class="num">${b.count}</td><td class="num">${b.after_stop || '–'}</td>
      <td class="num">${b.per_running_h === null ? '–' : num(b.per_running_h, 2)}</td><td class="num">${b.minutes === null ? '–' : num(b.minutes, 0) + ' min'}</td><td class="num">${b.ran_min === null ? '–' : num(b.ran_min, 0) + ' min'}</td></tr>`;
    html += '</table></div>';
  }
  const ev = (d.events || []).slice(-12).reverse();
  if (ev.length) {
    html += `<details class="set-more adv"><summary>The last ${ev.length}</summary><div class="table-wrap"><table><tr><th>When</th><th>Found</th><th class="num">Minutes</th><th class="num">Phase before → low</th><th class="num">Outside</th><th class="num">Ran before</th></tr>`;
    for (const e of ev) html += `<tr><td>${fmtDay(e.start, S.tz)} ${fmtTime(e.start, S.tz)}</td><td>${e.kind === 'stop' ? 'after a stop' : 'in a run'}</td><td class="num">${e.minutes}</td><td class="num">${num(e.before_kw, 1)} → ${num(e.low_kw, 1)}${e.kind === 'stop' ? ` ↗ ${num(e.peak_kw, 1)}` : ''} kW${e.loaded || (e.kind === 'stop' && e.rest_kw >= 0.3) ? ' <span class="hint" title="with another load on the phase">+ load</span>' : ''}</td><td class="num">${e.tout === null ? '–' : num(e.tout, 1) + ' °C'}</td><td class="num">${e.ran_min} min</td></tr>`;
    html += '</table></div></details>';
  }
  box.innerHTML = html;
}

// a comfort function in a sentence, for the simple view
function fnSentence(f) {
  const b = f.below || {}, a = f.above || {};
  const ct = x => num((x || 0) * 100, 0);
  let s = `Up to ${num(b.deadband ?? 0, 1)} K below the comfort temperature costs nothing`;
  s += b.linear || b.quadratic ? `, beyond it about ${ct((b.linear || 0) + (b.quadratic || 0))} ct an hour for the first K` : '';
  if (b.limit) s += `, never more than ${num(b.limit, 1)} K below`;
  if (a && (a.linear || a.quadratic)) s += `; above it, free up to ${num(a.deadband ?? 0, 1)} K`;
  return s + '.';
}

// a comfort function in short, for its folded head
function fnShort(f) {
  const b = f.below || {}, a = f.above || {};
  const ct = x => num((x || 0) * 100, 0);
  let cold = `too cold: ${num(b.deadband ?? 0, 1)} K free`;
  if (b.linear || b.quadratic) cold += `, then ${ct((b.linear || 0) + (b.quadratic || 0))} ct/h for the first K`;
  if (b.limit) cold += `, never past ${num(b.limit, 1)} K`;
  let warm = a.linear || a.quadratic ? `too warm: ${num(a.deadband ?? 0, 1)} K free` : 'too warm: free';
  if (a.limit) warm += `, never past ${num(a.limit, 1)} K`;
  return cold + ' · ' + warm;
}

// a select of the fan levels the units allow, for "no higher than" (empty: any)
function levelSelect(unitIds) {
  const ac = S.config.layout.units.filter(u => unitIds.includes(u.id) && u.kind === 'ac');
  if (!ac.length) return '';
  const names = fanModes(ac[0].id);
  const n = Math.max(...ac.map(u => u.levels));
  return `<label class="field">Fan level at most<select name="max_level"><option value="">any</option>${Array.from({ length: n }, (_, i) =>
    `<option value="${i}">${esc(names[i] ?? 'level ' + i)}</option>`).join('')}</select></label>`;
}
function overrideDialog(zone, unit) {
  const z = S.config.layout.zones.find(x => x.id === zone);
  const cur = S.status.zones?.[zone]?.temperature;
  const comfort = S.plan?.plan?.comfort?.[zone]?.[0];
  const start = Math.round(((Number.isFinite(comfort) ? comfort : Number.isFinite(cur) ? cur : 21) + 1) * 2) / 2;
  const d = dialog(`<form method="dialog"><h3 style="margin-top:0">Bring ${esc(z?.name || zone)} to</h3>
    <div class="fields">
      <label class="field">Temperature (°C)<input type="number" name="target" step="0.5" min="5" max="30" value="${start}" required></label>
      <label class="field">Ready<select name="when"><option value="now">as soon as it can</option><option value="at">by …</option></select></label>
      <label class="field" data-show="at" hidden>By<input type="time" name="at"></label>
      <label class="field">Then<select name="hold"><option value="0">back to the plan once reached</option><option value="30">hold 30 min</option><option value="60">hold 1 h</option><option value="120">hold 2 h</option><option value="240">hold 4 h</option><option value="until">hold until …</option></select></label>
      <label class="field" data-show="until" hidden>Until<input type="time" name="until"></label>
      ${levelSelect(S.config.layout.units.filter(u => u.zone === zone).map(u => u.id))}
    </div>
    <p class="hint">${Number.isFinite(cur) ? `Now ${num(cur, 1)} °C. ` : ''}The plan reaches it whatever electricity costs, and keeps rules and calendar lockouts from stopping the units here; with a time it heats ahead when that is cheapest.</p>
    <div class="row" style="justify-content:flex-end;gap:8px"><span class="hint" data-msg></span><button type="button" data-close>Cancel</button><button class="primary" value="ok">Start</button></div></form>`);
  const f = d.querySelector('form');
  const show = () => {
    f.querySelector('[data-show=at]').hidden = f.when.value !== 'at';
    f.querySelector('[data-show=until]').hidden = f.hold.value !== 'until';
  };
  f.when.onchange = f.hold.onchange = show;
  f.onsubmit = async e => {
    e.preventDefault();
    const body = { zone, target: +f.target.value, source: 'ui' };
    if (f.when.value === 'at') body.at = f.at.value;
    if (f.hold.value === 'until') body.until = f.until.value; else body.hold_min = +f.hold.value;
    if (f.max_level?.value) body.max_level = +f.max_level.value;
    try {
      await api('overrides', { method: 'POST', body: JSON.stringify(body) });
      d.close();
      afterOverride();
    } catch (err) { d.querySelector('[data-msg]').textContent = err.message; }
  };
}
function runDialog(unit) {
  const u = S.config.layout.units.find(x => x.id === unit);
  const d = dialog(`<h3 style="margin-top:0">Run ${esc(u?.name || unit)}</h3>
    <p class="hint">On at once and for this long, whatever the temperature; then back to the plan.</p>
    ${levelSelect([unit]) ? `<form class="fields" style="margin-bottom:10px">${levelSelect([unit])}</form>` : ''}
    <div class="row" style="gap:8px;flex-wrap:wrap">${[10, 15, 30, 60].map(m => `<button class="${m === 15 ? 'primary' : ''}" data-min="${m}">${m} min</button>`).join('')}</div>
    <div class="row" style="justify-content:flex-end;gap:8px;margin-top:12px"><span class="hint" data-msg></span><button data-close>Cancel</button></div>`);
  d.querySelectorAll('[data-min]').forEach(b => b.onclick = async () => {
    try {
      const lv = d.querySelector('[name=max_level]')?.value;
      await api('overrides', { method: 'POST', body: JSON.stringify({ unit, run_min: +b.dataset.min, source: 'ui', ...(lv ? { max_level: +lv } : {}) }) });
      d.close();
      afterOverride();
    } catch (err) { d.querySelector('[data-msg]').textContent = err.message; }
  });
}

function zoneChips(box, redraw) {
  const zones = S.config.layout.zones;
  const items = [{ id: 'all', name: 'All rooms' }, ...zones];
  box.innerHTML = items.map(z => `<button class="chip ${S.zoneSel === z.id ? 'active' : ''}" data-z="${z.id}">${z.id !== 'all' ? `<i style="background:${zoneColor(z.id)}"></i>` : ''}${esc(z.name)}</button>`).join('');
  box.querySelectorAll('button').forEach(b => b.onclick = () => { S.zoneSel = b.dataset.z; redraw(); });
}

function comfortBand(P, info, z) {
  const fns = Object.fromEntries((S.config.functions || []).map(f => [f.id, f]));
  const ids = info.schedule?.function?.[z] || [];
  const tc = P.comfort[z];
  if (!tc) return null;
  const lo = [], hi = [];
  for (let k = 0; k < tc.length; k++) {
    const f = fns[ids[k]] || {};
    lo.push(tc[k] - (f.below?.deadband ?? 0));
    hi.push(tc[k] + (f.above?.deadband ?? 0));
  }
  lo.push(lo[lo.length - 1]); hi.push(hi[hi.length - 1]);
  return { t: P.t, lo, hi };
}

function drawTimeline(box, P, info, hist) {
  box.innerHTML = '';
  const now = P.t[0];
  const x0 = hist?.t?.length ? Math.max(hist.t[0], now - 12 * H) : now - H;
  const g = new ChartGroup(box, { x0, x1: P.t[P.t.length - 1], now, tz: S.tz });
  const zones = S.config.layout.zones.filter(z => S.zoneSel === 'all' || z.id === S.zoneSel);
  // temperatures
  const tp = g.add({ title: 'Room temperature (°C): measured, then planned', unit: '°C', height: 220 });
  markDefrosts(g, tp, hist, info);
  if (S.zoneSel !== 'all') {
    const b = comfortBand(P, info, S.zoneSel);
    if (b) tp.band({ ...b, color: zoneColor(S.zoneSel), opacity: 0.14 });
    if (P.comfort[S.zoneSel]) tp.line({ name: 'Comfort', color: css('--muted'), t: P.t, y: [...P.comfort[S.zoneSel], P.comfort[S.zoneSel].at(-1)], step: true, width: 1, noLegend: true });
  }
  for (const z of zones) {
    const c = zoneColor(z.id);
    if (hist?.temp?.[z.id]) tp.line({ name: z.name, color: c, t: hist.t, y: hist.temp[z.id] });
    if (P.temp[z.id]) tp.line({ name: z.name + ' (plan)', legendKey: z.name, color: c, t: P.t, y: P.temp[z.id], dash: true });
  }
  // units
  const rows = S.config.layout.units.map(u => {
    const spans = [];
    if (hist?.t) {
      const step = 5 * MIN;
      const hu = hist.units?.[u.id], hh = hist.heater?.[u.id];
      hist.t.forEach((t, i) => {
        const v = hu ? (hu.heat[i] || 0) + (hu.cool[i] || 0) : (hh ? (hh[i] > 0.05 ? 1 : 0) : 0);
        if (v > 0.01 && t < now) spans.push({ t0: t, t1: Math.min(now, t + step), v, label: hu ? `ran ${Math.round(v * 100)} %${hu.level[i] !== null ? ', level ' + num(hu.level[i], 1) : ''}` : `${num(hh[i], 2)} kW` });
      });
    }
    (P.share[u.id] || []).forEach((v, k) => spans.push({ t0: P.t[k], t1: P.t[k + 1], v, label: v > 0.01 ? `${num(Math.abs(P.heat[u.id][k]), 2)} kW${v < 0.99 ? ', ' + Math.round(v * 100) + ' % of the step' : ''}` : 'off' }));
    return { name: u.name, short: u.name.split(' ')[0], color: zoneColor(u.zone), spans };
  });
  if (S.config.airing?.enabled || S.config.airing?.venting || hist?.open) {
    // windows: open as recorded (any window room), then the airing planned
    const spans = [];
    const zs = Object.keys(hist?.open || {});
    if (zs.length && hist?.t) hist.t.forEach((t, i) => {
      const v = Math.max(...zs.map(z => hist.open[z][i] || 0));
      if (v > 0.01 && t < now) spans.push({ t0: t, t1: Math.min(now, t + 5 * MIN), v, label: `open ${Math.round(v * 100)} % of the 5 minutes: ${zs.filter(z => hist.open[z][i] > 0.01).map(zoneName).join(', ')}` });
    });
    const planned = [...(P.airing || [])];
    const sug = info.airing?.suggested;
    if (sug && !planned.some(a => a[0] === sug[0])) planned.unshift(sug);
    for (const [a, b] of planned) if (b > now) spans.push({ t0: Math.max(a, now), t1: b, v: 1, label: `airing suggested ${fmtTime(a, S.tz)}–${fmtTime(b, S.tz)}` });
    if (P.vent) P.vent.forEach((v, k) => { if (v > 0.01 && P.t[k + 1] > now) spans.push({ t0: Math.max(P.t[k], now), t1: P.t[k + 1], v, label: `open to cool${v < 0.99 ? ', ' + Math.round(v * 100) + ' % of the step' : ''}` }); });
    if (spans.length || S.config.airing?.enabled || S.config.airing?.venting) rows.push({ name: 'Windows', short: 'Windows', color: css('--muted'), spans });
  }
  g.add({ title: 'Units: recorded, then planned (height: share of each step running)' }).gantt(rows);
  // electricity, then its price, on the same time axis (two panels: one scale each)
  const prices = (info.prices || []).filter(p => p[1] > x0).sort((a, b) => a[0] - b[0]);
  const past = (hist?.prices || []).filter(p => p[0] < (prices[0]?.[0] ?? Infinity));
  const all = [...past, ...prices];
  elecPanel(g, hist, P, all, now);
  const pp = g.add({ title: 'Electricity price (ct/kWh)', unit: 'ct', height: 120, fmt: v => v.toFixed(0) });
  if (all.length) pp.line({ name: 'Price', color: slot(6), t: all.map(p => p[0]), y: all.map(p => p[2] * 100), step: true, tEnd: all.at(-1)[1] });
  pp.fmt = v => v.toFixed(v < 10 ? 1 : 0);
  // outdoor
  const op = g.add({ title: 'Outdoor temperature (°C): measured, then forecast', unit: '°C', height: 110 });
  if (hist?.tout) op.line({ name: 'Outdoor', color: slot(0), t: hist.t, y: hist.tout });
  const mids = P.t.slice(0, -1).map((t, i) => (t + P.t[i + 1]) / 2);
  if (info.tout) op.line({ name: 'Outdoor (forecast)', legendKey: 'Outdoor', color: slot(0), t: mids, y: info.tout, dash: true, noLegend: true });
  copPanel(g, hist, P, info, now);
  frostPanel(g, hist, info, now);
  sunPanel(g, hist, info.ghi ? { t: mids, ghi: info.ghi, cloud: info.cloud } : null);
  g.panels.forEach(p => p.draw());
}

// The outdoor unit's efficiency as the model has it: where the AC units ran (recorded) or are to run
// (the plan), their heat over what the outdoor unit draws for it; and at a middling heat throughout,
// to see how it goes with the weather.
function copPanel(g, hist, P, info, now) {
  const ref = info?.cop_ref || hist?.cop_ref;
  const has = a => (a || []).some(v => v !== null && v !== undefined);
  if (!has(hist?.cop) && !has(P?.cop) && !has(ref?.cop) && !has(hist?.cop_ref?.cop)) return null;
  const cp = g.add({ title: 'Heat pump efficiency (COP), as the model estimates it' + (P ? ': recorded, then planned' : ''), unit: '', height: 110, fmt: v => v.toFixed(1) });
  const color = slot(2), muted = css('--muted');
  const refName = `At ${num(ref?.kw, 1)} kW`;
  if (hist?.t && has(hist.cop_ref?.cop)) cp.line({ name: refName, color: muted, t: hist.t, y: hist.cop_ref.cop, width: 1 });
  if (P?.t && has(info?.cop_ref?.cop)) {
    const mids = P.t.slice(0, -1).map((t, i) => (t + P.t[i + 1]) / 2);
    cp.line({ name: refName + ' (forecast)', legendKey: refName, color: muted, t: mids, y: info.cop_ref.cop, width: 1, dash: true, noLegend: true });
  }
  if (hist?.t && has(hist.cop)) cp.line({ name: 'COP', color, t: hist.t.filter(t => t < now), y: hist.cop.filter((v, i) => hist.t[i] < now), step: true, width: 2 });
  if (P?.cop && has(P.cop)) cp.line({ name: 'COP (plan)', legendKey: 'COP', color, t: P.t, y: [...P.cop, P.cop.at(-1)], step: true, dash: true, width: 2, noLegend: has(hist?.cop) });
  return cp;
}

// What the units draw: as measured (the units' part of the phase, and the heaters' plugs), then
// the plan; what it costs an hour at the price of the moment, in the tooltip.
function elecPanel(g, hist, P, prices, now) {
  const ep = g.add({ title: 'Electricity (kW): measured on the phase and plugs, then planned', unit: 'kW', height: 110, yMin: 0, fmt: v => v.toFixed(1) });
  const priceAt = t => { const p = prices.find(p => p[0] <= t && t < p[1]); return p ? p[2] : null; };
  const color = slot(7);
  const ct = (t, v) => { const p = priceAt(t); return v === null || p === null ? null : v * p * 100; };
  if (hist?.t && hist.phase) {
    const heat = Object.values(hist.heater || {});
    const ac = hist.units_kw || hist.phase;  // the units' part, as the energy figures count it
    const t = [], y = [];
    hist.t.forEach((x, i) => {
      if (x >= now) return;
      const v = ac[i];
      t.push(x);
      y.push(v === null || v === undefined ? null : v + heat.reduce((a, arr) => a + (arr[i] || 0), 0));
    });
    ep.line({ name: 'Electricity', color, t, y, step: true, fill: true, width: 1.5 });
    ep.line({ name: 'Cost', color: css('--muted'), t, y: t.map((x, i) => ct(x, y[i])), tipOnly: true, unit: 'ct/h', fmt: v => v.toFixed(0) });
  }
  if (P?.electric) {
    const y = [...P.electric, P.electric.at(-1)];
    ep.line({ name: 'Electricity (plan)', legendKey: 'Electricity', color, t: P.t, y, step: true, dash: true, fill: true, width: 1.5, noLegend: true });
    ep.line({ name: 'Cost (plan)', color: css('--muted'), t: P.t, y: P.t.map((x, i) => ct(x, y[i])), tipOnly: true, unit: 'ct/h', fmt: v => v.toFixed(0) });
  }
  return ep;
}

// How the measured figures are counted (energy.py)
const ENERGY_AFTER_MIN = 10;
const ENERGY_MEASURED = `the outdoor unit's phase while an AC unit runs and ${ENERGY_AFTER_MIN} min after, less what the phase draws at that hour with every unit off, at most the learned electric limit (once reached)`;

// The day so far: measured against what its first plan expected for those hours; what is left, as planned now.
function todayTile(P) {
  const d = S.energyToday?.[0];
  if (!d) return '';
  const now = Date.now();
  const done = d.hours.filter(r => r[0] + H <= now);
  const meas = done.reduce((a, r) => a + (r[2] || 0), 0);
  const both = done.filter(r => r[1] !== null && r[2] !== null);
  const plannedThen = both.reduce((a, r) => a + r[1], 0), measThen = both.reduce((a, r) => a + r[2], 0);
  let rest = 0;
  if (P) {
    const midnight = d.start + 24 * H;
    P.electric.forEach((v, k) => { const a = P.t[k], b = Math.min(P.t[k + 1], midnight); if (b > a) rest += v * (b - a) / H; });
  }
  const sub = both.length ? `the day's first plan (${fmtTime(d.forecast_made, S.tz)}) expected ${num(plannedThen, 1)} kWh for those hours (${num(measThen, 1)} measured)` : 'no plan from the start of the day';
  return `<div class="stat" title="Measured: ${esc(ENERGY_MEASURED)}, plus the heaters' plugs."><div class="k">Today</div><div class="v">${num(meas, 1)} kWh</div><div class="s">so far · ${sub} · ${num(rest, 1)} kWh more planned</div></div>`;
}

// Sun on the ground after the clouds, the way the model sees it; cloud cover in the tooltip.
// Its own panel: a second scale on the temperature chart would invent a relation.
function sunPanel(g, hist, plan) {
  const sp = g.add({ title: 'Sun (W/m², after clouds)' + (plan ? ': recorded weather, then forecast' : ''), unit: 'W/m²', height: 90, yMin: 0, fmt: v => v.toFixed(0) });
  const sun = slot(3);
  if (hist?.ghi) {
    sp.line({ name: 'Sun', color: sun, t: hist.t, y: hist.ghi, fill: true, width: 1.5 });
    if (hist.cloud) sp.line({ name: 'Clouds', color: css('--muted'), t: hist.t, y: hist.cloud, tipOnly: true, unit: '%' });
  }
  if (plan) {
    sp.line({ name: 'Sun (forecast)', color: sun, t: plan.t, y: plan.ghi, fill: true, dash: true, width: 1.5, noLegend: true });
    if (plan.cloud) sp.line({ name: 'Clouds (forecast)', color: css('--muted'), t: plan.t, y: plan.cloud, tipOnly: true, unit: '%' });
  }
  return sp;
}

// ---- history ------------------------------------------------------------------
pages.history = async (redraw) => {
  const root = $('#page-history');
  S.histHours = S.histHours || 48;
  if (!redraw || !S.histLong) {
    await loadBase();
    S.histLong = await api('history?hours=' + S.histHours);
  }
  const h = S.histLong;
  root.innerHTML = `<div class="toolbar"><h2 style="margin:0">History</h2><span class="spacer"></span>
    <div class="chips" id="hist-range">${[24, 48, 168, 336].map(x => `<button class="chip ${S.histHours === x ? 'active' : ''}" data-h="${x}">${x < 168 ? x + ' h' : x / 24 + ' days'}</button>`).join('')}</div>
    <div class="chips" id="hist-zones"></div></div>
    ${h.error ? `<div class="msg err">${esc(h.error)}</div>` : ''}
    <div class="card"><div id="hist-chart"></div></div>
    <div class="card"><h3>How long the plans took</h3><div id="took-chart"></div></div>
    <div class="card"><h3>Energy and cost</h3><div id="hist-sum"></div><p class="hint">Per day, month and year: the <a href="#energy">Energy</a> page.</p></div>`;
  root.querySelectorAll('#hist-range button').forEach(b => b.onclick = () => { S.histHours = +b.dataset.h; S.histLong = null; pages.history(); });
  zoneChips($('#hist-zones'), () => pages.history(true));
  drawPlanTook(h);
  if (!h.t) { $('#hist-sum').innerHTML = '<p class="hint">Nothing recorded for this time yet.</p>'; return; }
  const g = new ChartGroup($('#hist-chart'), { x0: h.start, x1: h.end, now: h.end, tz: S.tz });
  const zones = S.config.layout.zones.filter(z => S.zoneSel === 'all' || z.id === S.zoneSel);
  const tp = g.add({ title: 'Room temperature (°C): measured, and what the plans predicted an hour earlier', unit: '°C', height: 220 });
  markDefrosts(g, tp, h);
  for (const z of zones) {
    tp.line({ name: z.name, color: zoneColor(z.id), t: h.t, y: h.temp[z.id] });
    const pr = h.predicted_1h?.[z.id];
    if (pr?.length && S.zoneSel !== 'all') tp.line({ name: z.name + ' (predicted 1 h ahead)', legendKey: 'predicted 1 h ahead', color: css('--muted'), t: pr.map(p => p[0]), y: pr.map(p => p[1]), dash: true });
  }
  const rows = S.config.layout.units.map(u => {
    const hu = h.units?.[u.id], hh = h.heater?.[u.id];
    const spans = h.t.map((t, i) => {
      const v = hu ? (hu.heat[i] || 0) + (hu.cool[i] || 0) : (hh && hh[i] > 0.05 ? 1 : 0);
      return { t0: t, t1: t + 5 * MIN, v, label: hu ? `${Math.round(v * 100)} %${hu.level[i] !== null && v > 0 ? ', level ' + num(hu.level[i], 1) : ''}` : `${num(hh?.[i], 2)} kW` };
    });
    return { name: u.name, short: u.name.split(' ')[0], color: zoneColor(u.zone), spans };
  });
  g.add({ title: 'Units running (height: share of each 5 minutes)' }).gantt(rows);
  if (h.phase?.some(v => v !== null)) {
    const pp = g.add({ title: 'Outdoor unit phase (kW): as recorded, and the AC units’ part of it', unit: 'kW', height: 110, fmt: v => v.toFixed(1) });
    pp.line({ name: 'Phase', color: slot(6), t: h.t, y: h.phase });
    if (h.units_kw) pp.line({ name: 'Of it, the AC units', color: slot(7), t: h.t, y: h.units_kw, step: true, fill: true, width: 1 });
  }
  const pr = h.prices || [];
  if (pr.length) g.add({ title: 'Electricity price (ct/kWh)', unit: 'ct', height: 110, fmt: v => v.toFixed(0) }).line({ name: 'Price', color: slot(6), t: pr.map(p => p[0]), y: pr.map(p => p[2] * 100), step: true, tEnd: pr.at(-1)[1] });
  g.add({ title: 'Outdoor temperature (°C)', unit: '°C', height: 100 }).line({ name: 'Outdoor', color: slot(0), t: h.t, y: h.tout });
  copPanel(g, h, null, null, h.end);
  frostPanel(g, h, null, h.end);
  sunPanel(g, h, null);
  g.panels.forEach(p => p.draw());

  // energy: the AC units' part of the phase (as the Energy page counts it) and the heaters' plugs,
  // priced with the recorded prices; the phase as recorded for comparison
  const priceAt = t => { const p = pr.find(p => p[0] <= t && t < p[1]); return p ? p[2] : null; };
  const sum = arr => { let kwh = 0, eur = 0; if (arr) h.t.forEach((t, i) => { const v = arr[i]; if (v !== null && v !== undefined) { kwh += v / 12; const p = priceAt(t); if (p !== null) eur += v / 12 * p; } }); return [kwh, eur]; };
  const [acKwh, acEur] = sum(h.units_kw), [phKwh] = sum(h.phase);
  const heaters = Object.values(h.heater || {}), [heKwh, heEur] = sum(h.t.map((_, i) => heaters.reduce((a, arr) => a + (arr[i] || 0), 0)));
  $('#hist-sum').innerHTML = `<div class="stats">
    ${h.units_kw ? `<div class="stat"><div class="k">AC units</div><div class="v">${num(acKwh, 1)} kWh</div><div class="s">${num(acEur, 2)} € at the recorded prices · the outdoor unit's phase while a unit runs (and ${ENERGY_AFTER_MIN} min after), less the other loads there</div></div>` : ''}
    <div class="stat"><div class="k">Heaters</div><div class="v">${num(heKwh, 1)} kWh</div><div class="s">${num(heEur, 2)} € · from their plugs</div></div>
    <div class="stat"><div class="k">Outdoor unit phase</div><div class="v">${num(phKwh, 1)} kWh</div><div class="s">as recorded, other loads on that phase included</div></div>
  </div>`;
};

// How long each plan took, all in: a dot per plan, big where a solve ran into the solver's
// limit (it took what it had found by then), a ring where no plan came of it.
function drawPlanTook(h) {
  const box = $('#took-chart');
  const P = (h.plan_took || []).filter(p => p[0] >= h.start);
  if (!P.length) { box.innerHTML = '<p class="hint">No plan recorded how long it took in this time yet (they do from this version on).</p>'; return; }
  const g = new ChartGroup(box, { x0: h.start, x1: h.end, now: h.end, tz: S.tz });
  const unitName = id => S.config.layout.units.find(u => u.id === id)?.name || id;
  const what = w => w.startsWith('start ') ? 'start ' + unitName(w.slice(6)) + ' now' : w;
  const hit = p => p[3].some(x => String(x[2]).startsWith('time limit'));
  const bad = css('--critical'), ok = css('--accent');
  const secs = P.map(p => p[1]).sort((a, b) => a - b);
  const q = f => secs[Math.min(secs.length - 1, Math.floor(f * secs.length))];
  const nHit = P.filter(hit).length, nFail = P.filter(p => p[4]).length;
  const title = `Seconds per plan: median ${num(q(0.5), 1)} s, 95 % within ${num(q(0.95), 1)} s, slowest ${num(secs.at(-1), 1)} s`
    + ` · ${nHit ? `${nHit} of ${P.length} ran into the solver's limit` : `none of ${P.length} ran into the solver's limit`}${nFail ? ` · ${nFail} failed` : ''}`;
  const pp = g.add({ title, unit: 's', height: 130, yMin: 0, fmt: v => v.toFixed(0) });
  pp.dots({
    name: 'Plan', color: ok, t: P.map(p => p[0]), y: P.map(p => p[1]),
    colors: P.map(p => hit(p) || p[4] ? bad : ok),
    marks: P.map(p => p[4] ? 'ring' : hit(p) ? 'big' : null),
    labels: P.map(p => {
      const parts = p[3].map(x => `${what(x[0])} ${num(x[1], 1)} s${x[3] === 'warm' ? ' from the last plan' : ''}${x[2] === 'optimal' ? '' : ' (' + x[2] + ')'}`);
      return `${num(p[1], 1)} s${p[5] ? ` · ${p[5][0]} steps, ${p[5][1]} on/off` : ''}${p[4] ? ' · failed: ' + p[4] : ''}${parts.length ? ' · ' + parts.join(', ') : ''}`;
    }),
  });
  pp.line({ name: "Solver's limit per solve", color: css('--muted'), t: P.map(p => p[0]), y: P.map(p => p[2] ?? null), step: true, tEnd: g.x1, dash: true, width: 1, fmt: v => v.toFixed(0) });
  pp.legendItem('Ran into the limit (bigger)', bad);
  if (nFail) pp.legendItem('No plan came of it (ring)', bad);
  pp.draw();
  box.insertAdjacentHTML('beforeend', `<p class="hint">Each dot is a plan, from fetching prices and forecast to the last solve. A plan solves a few times (heating, cooling, starting a unit now rather than later, the airing's cost); the solver's limit holds for each solve, so a plan can take longer than the limit without any of them running into it. One that does plans with what it had found by then, which may be a worse plan. Hover or tap a dot for its solves.</p>`);
}

// Per day: what the day's first plan expected the units to draw, against what they drew, over
// the same hours; the bars side by side, the numbers beside them (a table, readable without color).
// ---- tariffs compared: the household's use of the last days at other prices ----------------
// ---- energy ------------------------------------------------------------------------
// Expected and measured by day, month or year (kept per day, energy.py), the last fortnight's
// days in detail, and the tariffs compared.
const EN_VIEWS = { month: 'Month', year: 'Year', all: 'All years' };
pages.energy = async (redraw) => {
  const root = $('#page-energy');
  if (!S.enView) { try { S.enView = localStorage.getItem('co-energy-view') || 'month'; } catch { S.enView = 'month'; } }
  if (!EN_VIEWS[S.enView]) S.enView = 'month';
  if (redraw && S.enData) { drawEnergyBars(); return; }
  await loadBase();
  root.innerHTML = `<div class="toolbar"><h2 style="margin:0">Energy</h2></div>
    <div class="card"><div class="toolbar"><h3 style="margin:0">Electricity: expected and measured</h3><span class="spacer"></span>
      <div class="chips" id="en-view">${Object.entries(EN_VIEWS).map(([k, v]) => `<button class="chip ${S.enView === k ? 'active' : ''}" data-v="${k}">${v}</button>`).join('')}</div></div>
      <div class="toolbar en-nav"><button class="chip" id="en-prev" aria-label="Before">‹</button><b id="en-title"></b><button class="chip" id="en-next" aria-label="After">›</button></div>
      <div id="en-bars"><p class="hint">Loading…</p></div>
      <p class="en-detail" id="en-detail" aria-live="polite"></p>
      <p class="hint">Expected: what each day's first plan reckoned the units would draw that day. Measured: ${ENERGY_MEASURED}, plus the heaters' plugs. Each day is kept once over, so the months and years stay when the recorded readings are pruned (after ${S.config.history_days + 5} days).</p></div>
    <div class="card"><h3>The last fortnight, day by day</h3><div id="energy-days"><p class="hint">Loading…</p></div></div>
    <div class="card"><div class="toolbar"><h3 style="margin:0">Tariffs compared</h3><span class="spacer"></span><div class="chips" id="tariff-days">${[14, 30, 60].map(x => `<button class="chip ${(S.tariffDays || 30) === x ? 'active' : ''}" data-d="${x}">${x} days</button>`).join('')}</div></div><div id="tariffs"><p class="hint">Loading…</p></div></div>`;
  root.querySelectorAll('#en-view button').forEach(b => b.onclick = () => {
    S.enView = b.dataset.v; S.enAt = null;
    try { localStorage.setItem('co-energy-view', S.enView); } catch { }
    root.querySelectorAll('#en-view button').forEach(x => x.classList.toggle('active', x === b));
    loadEnergyBars();
  });
  $('#en-prev').onclick = () => { if (S.enData?.prev) { S.enAt = S.enData.prev; loadEnergyBars(); } };
  $('#en-next').onclick = () => { if (S.enData?.next) { S.enAt = S.enData.next; loadEnergyBars(); } };
  api('energy/days?days=14').then(drawEnergyDays).catch(e => { const b = $('#energy-days'); if (b) b.innerHTML = `<p class="hint">${esc(e.message)}</p>`; });
  root.querySelectorAll('#tariff-days button').forEach(b => b.onclick = () => { S.tariffDays = +b.dataset.d; root.querySelectorAll('#tariff-days button').forEach(x => x.classList.toggle('active', x === b)); drawTariffs(); });
  drawTariffs();
  await loadEnergyBars();
};

async function loadEnergyBars() {
  const q = `energy/bars?view=${S.enView}${S.enAt ? '&at=' + S.enAt : ''}`;
  try {
    S.enData = await api(q);
  } catch (e) {
    const b = $('#en-bars'); if (b) b.innerHTML = `<p class="hint">${esc(e.message)}</p>`;
    return;
  }
  S.enAt = S.enData.at;
  drawEnergyBars();
}

// a period's key as words: "Mon 15 Dec", "December 2026", "2026"
function enName(view, key, long = false) {
  if (view === 'all' || key.length === 4) return key;
  const d = new Date(key.length === 7 ? key + '-01T12:00:00' : key + 'T12:00:00');
  if (key.length === 7) return d.toLocaleDateString([], { month: long ? 'long' : 'short', year: long ? 'numeric' : undefined });
  return d.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' });
}

// one bar (or the period's total) in words; a day's counts its hours measured, a longer time its days
function enLine(b, title, day) {
  if (!b.days) return `<b>${esc(title)}</b>: nothing recorded`;
  const kwh = (v, e) => `${num(v, 1)} kWh${e !== null && e !== undefined ? ` (${num(e, 2)} €)` : ''}`;
  const parts = [];
  // over a longer time, on how many days each (the plans' expectations are kept since an update)
  const on = n => !day && n < b.days ? ` on ${n} day${n === 1 ? '' : 's'}` : '';
  parts.push(b.exp !== undefined && b.exp !== null ? `expected ${kwh(b.exp, b.exp_eur)}${on(b.exp_days)}` : 'no plan');
  parts.push(b.meas !== undefined && b.meas !== null ? `measured ${kwh(b.meas, b.meas_eur)}${on(b.meas_days)}` : 'not measured');
  if (b.exp_c && b.meas_c !== undefined && b.meas_c !== null) {
    const d = (b.meas_c - b.exp_c) / b.exp_c * 100;
    parts.push(`${d > 0 ? '+' : ''}${num(d, 0)} % over the ${b.hc} h both have`);
  }
  if (day) { if (b.h < b.n) parts.push(`measured ${b.h} of ${b.n} h`); }
  else parts.push(`${b.days} day${b.days === 1 ? '' : 's'} recorded`);
  return `<b>${esc(title)}${b.so_far ? ' (so far)' : ''}</b>: ${parts.join(' · ')}`;
}

function drawEnergyBars() {
  const box = $('#en-bars'), D = S.enData;
  if (!box || !D) return;
  const view = D.view;
  const title = view === 'month' ? enName('month', D.at, true) : view === 'year' ? D.at : 'All years';
  $('#en-title').textContent = title;
  $('#en-prev').disabled = !D.prev;
  $('#en-next').disabled = !D.next;
  const c = slot(7);
  const name = b => view === 'month' ? enName('day', b.key) : view === 'year' ? enName('year', b.key, true) : b.key;
  const labels = D.bars.map(b => view === 'month' ? String(+b.key.slice(8)) : view === 'year' ? enName('year', b.key) : b.key);
  const short = labels.map(l => view === 'year' ? l.slice(0, 1) : l);
  const soFar = D.bars.some(b => b.so_far && b.days);
  const detail = $('#en-detail');
  const showTotal = () => { detail.innerHTML = D.total?.days ? enLine({ ...D.total, so_far: soFar }, title, false) : 'Nothing recorded in this time yet.'; };
  box.innerHTML = '<div class="legend" style="margin:0 0 6px"></div><div></div>';
  const svg = barChart(box.lastElementChild, {
    bands: D.bars.map(b => ({ a: b.exp ?? null, b: b.meas ?? null, faint: !!b.so_far })),
    labels, short, color: c, height: 210, yFmt: v => num(v, v % 1 ? 1 : 0),
    names: D.bars.map(b => enLine(b, name(b), view === 'month').replace(/<[^>]+>/g, '')),
    onHover: i => { if (i === null) showTotal(); else detail.innerHTML = enLine(D.bars[i], name(D.bars[i]), view === 'month'); },
    onPick: i => {
      const b = D.bars[i];
      if (view === 'month' || !b.days) { detail.innerHTML = enLine(b, name(b), view === 'month'); return; }
      S.enView = view === 'year' ? 'month' : 'year';
      S.enAt = b.key;
      $('#page-energy').querySelectorAll('#en-view button').forEach(x => x.classList.toggle('active', x.dataset.v === S.enView));
      loadEnergyBars();
    },
  });
  // the expected as an outlined column beside, or (narrow) as a mark across the measured one
  const exp = svg?.dataset.mode === 'mark'
    ? `<i style="background:${css('--ink')};height:2px;width:12px"></i>`
    : `<i style="border:1.5px solid ${c};background:transparent;height:10px;width:10px;box-sizing:border-box"></i>`;
  box.firstElementChild.innerHTML = `<span>${exp}expected by the day's first plan</span><span><i style="background:${c};height:10px;width:10px"></i>measured</span>${soFar ? `<span><i style="background:${c};opacity:.45;height:10px;width:10px"></i>so far</span>` : ''}`;
  showTotal();
}

async function drawTariffs() {
  const box = $('#tariffs');
  if (!box) return;
  const days = S.tariffDays || 30;
  const draft = S.tariffDraft = S.tariffDraft || JSON.parse(JSON.stringify(S.config.tariffs || []));
  let res = null, err = null;
  try { res = await api('tariffs/compare?days=' + days); } catch (e) { err = e.message; }
  if (!$('#tariffs')) return;
  let html = '';
  if (err) html += `<p class="hint">${esc(err)}</p>`;
  if (res) {
    html += `<p class="hint" style="margin-top:0">${num(res.kwh, 0)} kWh in ${num(res.days, 1)} days with every one of the ${res.phases} phases and the price recorded (${num(res.kwh_per_day, 1)} kWh a day, ${Math.round((res.night_share || 0) * 100)} % between 22:00 and 06:00; ${num(res.outdoor_phase_kwh, 0)} kWh on the outdoor unit's phase).</p>
      <div class="table-wrap"><table><tr><th>Tariff</th><th class="num">A month</th><th class="num">Against now</th><th class="num">Per kWh, fees in</th><th class="num">These ${num(res.days, 0)} days</th></tr>
      ${res.tariffs.map(t => `<tr${t.current ? ' style="font-weight:600"' : ''}><td>${esc(t.name)}</td><td class="num">${num(t.month_eur, 2)} €</td>
        <td class="num">${t.current ? '' : `<span style="color:${t.diff_month_eur < 0 ? 'var(--ok, #2a8)' : 'var(--err, #c44)'}">${t.diff_month_eur > 0 ? '+' : ''}${num(t.diff_month_eur, 2)} €</span>`}</td>
        <td class="num">${num(t.ct_per_kwh, 1)} ct</td><td class="num">${num(t.energy_eur, 2)} € + ${num(t.fee_eur, 2)} €</td></tr>`).join('')}</table></div>`;
  }
  html += `<h4 style="margin:14px 0 6px">Tariffs to compare</h4>
    <div class="fields"><label class="field">Monthly fee now (€)<input type="number" step="0.01" id="fee-now" value="${S.config.prices.monthly_fee ?? 0}"></label></div>
    ${draft.map((t, i) => `<div class="card" data-ti="${i}" style="margin:8px 0">
      <div class="fields"><label class="field">Name<input data-tk="name" value="${esc(t.name || '')}"></label>
        <label class="field">Price (€/kWh)<input type="number" step="0.001" data-tk="price" value="${t.price ?? 0.3}"></label>
        <label class="field">Monthly fee (€)<input type="number" step="0.01" data-tk="monthly_fee" value="${t.monthly_fee ?? 0}"></label></div>
      ${(t.periods || []).length ? '' : '<p class="hint" style="margin:0 0 6px">One price at all hours.</p>'}
      <div class="table-wrap"${(t.periods || []).length ? '' : ' hidden'}><table data-periods><tr><th>From</th><th>To</th><th>€/kWh</th><th>Days (none: every day)</th><th></th></tr>${(t.periods || []).map(tariffRow).join('')}</table></div>
      <button type="button" data-add-time="${i}">Add a time with its own price</button> <button type="button" data-drop="${i}">Remove this tariff</button></div>`).join('')}
    <div class="toolbar"><button type="button" id="tariff-new">Add a tariff</button><span class="spacer"></span><span class="hint" id="tariff-msg"></span><button class="primary" id="tariff-save">Save and compare</button></div>
    <p class="hint">What was used, as it was used, at each tariff's prices: with a day and night rate the plan would heat more in the night, with one price all day it would shift less, and a car could charge when it is cheapest. The monthly fees count for the days covered. "Now" is priced with the prices recorded for each quarter hour (Tibber's include taxes and grid fees; its monthly fee and the meter's go in "Monthly fee now").</p>`;
  box.innerHTML = html;
  const collect = () => {
    box.querySelectorAll('[data-ti]').forEach(b => {
      const t = draft[+b.dataset.ti];
      t.name = b.querySelector('[data-tk="name"]').value.trim() || 'Tariff';
      t.price = +b.querySelector('[data-tk="price"]').value;
      t.monthly_fee = +b.querySelector('[data-tk="monthly_fee"]').value || 0;
      t.periods = readTariffRows(b.querySelector('[data-periods]'));
    });
  };
  box.querySelectorAll('[data-tariff-del]').forEach(b => b.onclick = () => { b.closest('tr').remove(); });
  box.querySelectorAll('[data-add-time]').forEach(b => b.onclick = () => { collect(); draft[+b.dataset.addTime].periods.push({ start: '22:00', end: '06:00', price: 0.25, days: [] }); drawTariffs(); });
  box.querySelectorAll('[data-drop]').forEach(b => b.onclick = () => { collect(); draft.splice(+b.dataset.drop, 1); drawTariffs(); });
  $('#tariff-new').onclick = () => { collect(); draft.push({ name: draft.length ? 'Day and night' : 'Fixed price', price: 0.30, monthly_fee: 0, periods: [] }); drawTariffs(); };
  $('#tariff-save').onclick = async () => {
    collect();
    if ([...box.querySelectorAll('[data-tk="price"], [data-k="price"]')].some(i => i.value === '')) { $('#tariff-msg').textContent = 'Every tariff and time needs a price'; return; }
    try {
      S.config = await api('config', { method: 'PUT', body: JSON.stringify({ tariffs: draft, prices: { ...S.config.prices, monthly_fee: +$('#fee-now').value || 0 } }) });
      S.tariffDraft = null;
      drawTariffs();
    } catch (e) { $('#tariff-msg').textContent = 'Not saved: ' + e.message; }
  };
}

function drawEnergyDays(days) {
  const box = $('#energy-days');
  if (!box) return;
  const rows = days.slice().reverse();
  const max = Math.max(0.1, ...rows.map(d => Math.max(d.planned_kwh || 0, d.measured_kwh ?? d.measured_day_kwh ?? 0)));
  // the bars compare like with like: the hours both have, else the day as measured
  const bar = (v, color, dash) => v === null || v === undefined ? '' : `<span class="ebar" style="width:${Math.max(1, 100 * v / max).toFixed(1)}%;background:${dash ? 'transparent' : color};border-color:${color}"></span>`;
  const c = slot(7);
  let html = `<div class="legend" style="margin:0 0 8px"><span><i style="border:1.5px solid ${c};background:transparent;height:10px;width:10px;box-sizing:border-box"></i>expected by the day's first plan</span><span><i style="background:${c};height:10px;width:10px"></i>measured</span></div>
    <div class="table-wrap"><table class="energy-days"><tr class="head"><th>Day</th><th style="width:38%"></th><th class="num">Expected</th><th class="num">Measured</th><th class="num">Difference</th><th class="num">Whole day</th><th class="num">Cost</th></tr>`;
  for (const d of rows) {
    const diff = d.planned_kwh && d.measured_kwh !== null ? (d.measured_kwh - d.planned_kwh) / d.planned_kwh * 100 : null;
    const hrs = d.compared_hours;
    const part = d.measured_hours < d.hours.length ? ` (${d.measured_hours} h)` : '';
    const pct = diff !== null ? (diff > 0 ? '+' : '') + num(diff, 0) + ' %' : '';
    const some = hrs < d.hours.length;
    // a phone shows the plan against the measured as a line under the bars instead of three columns
    const sum = d.planned_kwh === null ? '' : `expected ${num(d.planned_kwh, 1)}${d.measured_kwh !== null ? `, measured ${num(d.measured_kwh, 1)}` : ''} kWh${some ? ` over ${hrs} h` : ''}${pct ? ` <b>${pct}</b>` : ''}`;
    html += `<tr><td class="e-day">${fmtDay(d.start + 12 * H, S.tz)}</td>
      <td class="e-bars"><div class="ebars">${bar(d.planned_kwh, c, true)}${bar(d.measured_kwh ?? d.measured_day_kwh, c, false)}</div></td>
      <td class="num" title="${d.forecast_made ? `plan of ${fmtTime(d.forecast_made, S.tz)}, ${hrs} h compared, ${num(d.planned_day_kwh, 1)} kWh for the whole day` : ''}">${d.planned_kwh !== null ? num(d.planned_kwh, 1) + ' kWh' : '–'}${d.planned_kwh !== null && some ? `<div class="hint">${hrs} h</div>` : ''}</td>
      <td class="num">${d.measured_kwh !== null ? num(d.measured_kwh, 1) + ' kWh' : '–'}</td>
      <td class="num">${pct}</td>
      <td class="num e-whole">${d.measured_day_kwh !== null ? num(d.measured_day_kwh, 1) + ' kWh' + part : '–'}</td>
      <td class="num e-cost">${d.measured_eur !== null ? (d.planned_eur !== null ? num(d.planned_eur, 2) + ' → ' : '') + num(d.measured_eur, 2) + ' €' : '–'}</td>
      <td class="e-sum">${sum}</td></tr>`;
  }
  const other = rows.reduce((a, d) => a + (d.other_kwh || 0), 0) / Math.max(1, rows.length);
  html += `</table></div><p class="hint">Expected: what the day's first plan reckoned the units would draw, for the hours it reached and that were measured. Measured: ${ENERGY_MEASURED}, plus the heaters' plugs; about ${num(other, 1)} kWh a day on that phase left out as other loads.</p>`;
  box.innerHTML = html;
}

// ---- comfort and schedules ----------------------------------------------------
const DAYS = ['MO', 'TU', 'WE', 'TH', 'FR', 'SA', 'SU'];
const sideCost = (s, d) => {
  const x = Math.max(0, d - (s.deadband || 0));
  let c = (s.linear || 0) * x + (s.quadratic || 0) * x * x;
  if (s.limit !== null && s.limit !== undefined && s.limit !== '' && d > s.limit) c += 50 * (d - s.limit);
  return c;
};

pages.comfort = async (redraw) => {
  const root = $('#page-comfort');
  // drawn again after a change: stay where you were (the page is empty for a moment,
  // and the browser would scroll to the top while the two-week preview loads)
  const keepY = redraw ? window.scrollY : null;
  if (redraw) root.style.minHeight = root.offsetHeight + 'px';
  if (!redraw || !S.draft) {
    await loadBase();
    if (!S.entities) S.entities = await api('entities').catch(() => []);
    S.draft = JSON.parse(JSON.stringify({ functions: S.config.functions, defaults: S.config.defaults, comfort: S.config.comfort, rules: S.config.rules, calendar: S.config.calendar, airing: S.config.airing }));
    S.openRules = new Set(); S.openFns = new Set();  // folded, to start with; kept open through the redraws an edit asks for
  }
  const D = S.draft, L = S.config.layout;
  const fnOpts = sel => D.functions.map(f => `<option value="${esc(f.id)}" ${f.id === sel ? 'selected' : ''}>${esc(f.name)}</option>`).join('');
  let html = `<div class="toolbar"><h2 style="margin:0">Comfort &amp; schedules</h2><span class="spacer"></span>
    <span id="cf-msg" class="hint"></span><button id="cf-reset">Discard changes</button><button class="primary" id="cf-save">Save</button></div>
    <p class="hint">What being off the comfort temperature is worth, in euros per hour. The optimizer weighs this against electricity: a cheap deviation is taken when it saves more than it costs. Inside the deadband nothing is paid; the limit is not crossed unless it can't be helped.</p>`;
  html += `<div class="card simple-only"><h3>Comfort functions</h3>${D.functions.map(f => `<div class="fn-line"><b>${esc(f.name)}</b> <span class="hint">${esc(fnSentence(f))}</span></div>`).join('')}
    <p class="hint" style="margin-bottom:0">Which one a room keeps to is set below, by rules and by the calendar. How strict each is can be changed in the advanced view.</p></div>`;
  html += `<div class="card adv"><div class="toolbar"><h3 style="margin:0">Comfort functions</h3><span class="spacer"></span><button id="fn-add">Add comfort function</button></div>
    <p class="hint" style="margin-top:0">Open one to change what being too cold or too warm costs in it.</p><div id="fn-list"></div></div>`;
  // zones
  html += `<div class="card"><h3>Rooms</h3><div class="table-wrap"><table><tr><th>Room</th><th>Comfort function when no rule applies</th><th>Comfort temperature</th></tr>`;
  for (const z of L.zones) {
    const hasProxy = L.units.some(u => u.zone === z.id && S.config.mapping?.units?.[u.id]?.proxy);
    html += `<tr><td><span class="name"><i style="display:inline-block;width:10px;height:10px;border-radius:3px;background:${zoneColor(z.id)};margin-right:6px"></i>${esc(z.name)}</span></td>
      <td><select data-default="${z.id}"><option value="">Standard default</option>${fnOpts(D.defaults[z.id])}</select></td>
      <td>${hasProxy ? '<span class="hint">the proxy’s target temperature</span> ' : ''}<input type="number" step="0.5" style="width:90px" data-comfort="${z.id}" value="${D.comfort[z.id] ?? ''}" placeholder="${hasProxy ? 'fallback' : 'none'}"> °C</td></tr>`;
  }
  html += '</table></div><p class="hint">Rooms without a comfort temperature carry no comfort cost (the hallway, usually).</p></div>';
  // rules
  html += `<div class="card"><div class="toolbar"><h3 style="margin:0">Rules</h3><span class="spacer"></span><button id="rule-add">Add rule</button></div>
    <p class="hint">A rule switches a room to another comfort function, moves its comfort temperature, keeps units off, limits their fan level (quiet at night), or keeps airing from being suggested, at recurring times. Where rules overlap, the higher priority wins; at equal priority, the one further down the list (↑ ↓ to move). "Every other week, Monday to Thursday evenings": weekly, every 2 weeks, those four days, 18:00–23:00, starting on a Monday of an "on" week.</p>
    <div id="rule-list"></div></div>`;
  html += `<div class="card"><h3>Calendar</h3><div class="fields"><label class="field">Calendar entity<select id="cal">${entityOptions('calendar', D.calendar, '— no calendar —')}</select></label></div>
    <p class="hint">Events override every rule for their time. The title says what: <code>Wohnzimmer: Relaxed</code> picks a comfort function, <code>Schlafzimmer: aus</code> keeps the units there off, <code>Alle: +1</code> raises every comfort temperature by 1 K, <code>Wohnzimmer: 23 °C</code> has the room at 23 °C from the event's start to its end (heated ahead), <code>Schlafzimmer: Stufe 1</code> (or <code>leise</code> for the quietest) limits the fan level there, <code>Lüften: aus</code> suggests no airing then. Rooms match by their name, id, the usual German names (Büro, Schlafzimmer, Wohnzimmer, Küche, Bad, Flur) or the names given in Settings; functions by name or id, and Normal, Entspannt, Streng, Frostschutz.</p></div>`;
  const A = D.airing, windowRooms = L.zones.filter(z => z.windows && (S.config.mapping?.zones?.[z.id]?.windows || []).length);
  const notAired = new Set(A.not_aired || []), airedRooms = windowRooms.filter(z => !notAired.has(z.id));
  const airRule = D.rules.some(r => r.action === 'no_airing' && r.enabled);
  html += `<div class="card"><h3>Airing</h3>
    <label class="check"><input type="checkbox" id="air-on" ${A.enabled ? 'checked' : ''}> Suggest when to air the whole apartment</label>
    <div class="fields" style="margin-top:10px">
      <label class="field">Minutes, all windows open<input type="number" min="2" max="60" step="1" data-air="duration_min" value="${A.duration_min}"></label>
      <label class="field">Times a day<input type="number" min="1" max="4" step="1" data-air="per_day" value="${A.per_day}"></label>
      <label class="field adv">At least apart (h)<input type="number" min="0.5" max="12" step="0.5" data-air="min_gap_h" value="${A.min_gap_h}"></label>
      <label class="field adv">Sensor in Home Assistant<input data-air="sensor" value="${esc(A.sensor)}" placeholder="none"></label>
    </div>
    ${windowRooms.length > 1 ? `<div class="row" style="margin-top:10px"><span class="hint" style="margin:0">Rooms aired:</span><div class="days">${windowRooms.map(z => `<label><input type="checkbox" data-aired="${z.id}" ${notAired.has(z.id) ? '' : 'checked'}>${esc(z.name)}</label>`).join('')}</div></div>
    <p class="hint" style="margin-top:4px">A room left out (a bathroom aired after a shower, say) is not opened with the others, for an airing or to cool, and its units are not held off for it; open, its window still lets heat out and keeps its units off.</p>` : ''}
    <label class="check adv" style="margin-top:12px"><input type="checkbox" id="vent-on" ${A.venting ? 'checked' : ''}> Also open the windows to cool, for as long as it pays (summer nights)</label>
    <div class="fields adv" style="margin-top:10px">
      <label class="field">Opening them is worth avoiding (€ each time)<input type="number" min="0" max="5" step="0.05" data-air="vent_hassle_eur" value="${A.vent_hassle_eur ?? 0.1}"></label>
      <label class="field">Sensor: when to open them<input data-air="vent_sensor" value="${esc(A.vent_sensor || '')}"></label>
      <label class="field">Sensor: when to close open windows<input data-air="close_sensor" value="${esc(A.close_sensor || '')}"></label>
    </div>
    <p class="hint adv">To cool, the plan opens every room aired at once for as long as the outside air does better than the units, over night too, and as often as it pays for the bother priced above; the units there stay off meanwhile. A <b>No venting</b> rule keeps it from those times. The close sensor says when open windows are best closed, whoever opened them: at the end of an airing or a venting, after the airing minutes when it heats, at once when it cools and it is warmer outside.</p>
    <p class="hint">The plan puts it where the heat let out and heated back costs least (when cooling: where the outside air cools best), with the units in the rooms aired off meanwhile, on the hour or half hour. Not when a <b>No airing</b> rule or a <code>Lüften: aus</code> event says so. Airings done today are seen at the window sensors${airedRooms.length ? ' (' + airedRooms.map(z => esc(z.name)).join(', ') + ')' : ''}. Home Assistant gets the next one as a timestamp sensor, with its end and extra cost as attributes, to notify with.</p>
    ${A.enabled && !windowRooms.length ? '<div class="msg">No room has window sensors yet: set them in <a href="#settings">Settings</a>, the plan airs the rooms that have them.</div>' : ''}
    ${A.enabled && !airRule ? '<div class="row"><span class="hint">No rule keeps it from the night.</span><button id="air-night">Add “No airing at night”</button></div>' : ''}
  </div>`;
  html += `<div class="card"><div class="toolbar"><h3 style="margin:0">The next two weeks</h3><span class="spacer"></span>
    <span class="hint" id="cal-status"></span><button id="cal-reload" ${D.calendar ? '' : 'disabled'}>Reload calendar</button></div>
    <p class="hint" style="margin-top:0">Saved rules and the calendar’s events. Hatched: units kept off; underlined: fan level limited; outlined: set by a calendar event.</p>
    <div id="preview"></div></div>`;
  root.innerHTML = html;

  // functions
  const list = $('#fn-list');
  D.functions.forEach((f, i) => {
    const card = document.createElement('details');
    card.className = 'fold fn';
    card.dataset.fnId = f.id;
    card.open = S.openFns.has(f.id);
    card.addEventListener('toggle', () => { if (card.open) S.openFns.add(f.id); else S.openFns.delete(f.id); });
    const side = (key, label) => {
      const s = f[key] || {};
      const inp = (prop, step, hint) => `<label>${hint}<input type="number" step="${step}" min="0" data-fn="${i}" data-side="${key}" data-prop="${prop}" value="${s[prop] ?? ''}" placeholder="${prop === 'limit' ? 'none' : '0'}"></label>`;
      return `<fieldset><legend>${label}</legend>${inp('deadband', 0.1, 'Deadband (K)')}${inp('linear', 0.01, 'Linear (€/K·h)')}${inp('quadratic', 0.01, 'Quadratic (€/K²·h)')}${inp('limit', 0.1, 'Limit (K)')}</fieldset>`;
    };
    card.innerHTML = `<summary><span class="head"><b data-sum-name></b><span class="what" data-sum-what></span></span></summary><div class="fold-body"><div class="fn-card"><div>
        <div class="row" style="margin-bottom:8px"><input data-fn="${i}" data-prop="name" value="${esc(f.name)}" style="font-weight:600;flex:1">
        <span class="hint">id ${esc(f.id)}</span><button class="danger" data-del-fn="${i}" ${D.functions.length < 2 ? 'disabled' : ''}>Delete</button></div>
        <div class="sides">${side('below', 'Too cold')}${side('above', 'Too warm')}</div></div>
      <div><div class="curve"></div><p class="hint" style="margin:4px 0 0">Cost per hour against the deviation from the comfort temperature (K): left too cold, right too warm. Past a limit every further kelvin costs 50 € an hour.</p></div></div></div>`;
    list.appendChild(card);
    const head = () => {
      card.querySelector('[data-sum-name]').textContent = f.name || f.id;
      card.querySelector('[data-sum-what]').textContent = fnShort(f);
    };
    head();
    const draw = () => {
      const lim = s => (s?.limit === null || s?.limit === undefined || s?.limit === '') ? null : +s.limit;
      const lb = lim(f.below), la = lim(f.above);
      // the soft part only: past a limit the cost is prohibitive, shown as a marker
      const xs = Array.from({ length: 121 }, (_, k) => -6 + k * 0.1).filter(x => x >= -(lb ?? 99) - 1e-9 && x <= (la ?? 99) + 1e-9);
      const ys = xs.map(x => x < 0 ? sideCost({ ...f.below, limit: null }, -x) : sideCost({ ...f.above, limit: null }, x));
      const marks = [];
      if (lb !== null) marks.push({ x: -lb, label: 'limit' });
      if (la !== null) marks.push({ x: la, label: 'limit' });
      curveChart(card.querySelector('.curve'), { series: [{ x: xs, y: ys, color: slot(i) }], marks, domain: [-6, 6], xFmt: v => (v > 0 ? '+' : '') + v, yFmt: v => v.toFixed(2) + ' €', height: 170 });
    };
    draw();
    card.querySelectorAll('input[data-fn]').forEach(inp => inp.oninput = () => {
      const prop = inp.dataset.prop;
      if (prop === 'name') { f.name = inp.value; head(); return; }
      const v = inp.value === '' ? (prop === 'limit' ? null : 0) : +inp.value;
      f[inp.dataset.side] = { ...(f[inp.dataset.side] || {}), [prop]: v };
      draw();
      head();
    });
  });
  root.querySelectorAll('[data-del-fn]').forEach(b => b.onclick = () => { D.functions.splice(+b.dataset.delFn, 1); pages.comfort(true); });
  $('#fn-add').onclick = () => {
    let n = D.functions.length + 1, id = 'custom' + n;
    while (D.functions.some(f => f.id === id)) id = 'custom' + (++n);
    D.functions.push({ id, name: 'Custom ' + n, below: { deadband: 0.5, linear: 0.1, quadratic: 0.05, limit: null }, above: { deadband: 1, linear: 0.05, quadratic: 0, limit: null } });
    S.openFns.add(id);
    S.scrollTo = `.fold.fn[data-fn-id="${CSS.escape(id)}"]`;
    pages.comfort(true);
  };
  root.querySelectorAll('[data-default]').forEach(s => s.onchange = () => { if (s.value) D.defaults[s.dataset.default] = s.value; else delete D.defaults[s.dataset.default]; });
  root.querySelectorAll('[data-comfort]').forEach(s => s.oninput = () => { if (s.value === '') delete D.comfort[s.dataset.comfort]; else D.comfort[s.dataset.comfort] = +s.value; });
  $('#cal').onchange = e => { D.calendar = e.target.value; };
  const nightRule = () => ({ id: 'night-no-airing', name: 'No airing at night', action: 'no_airing', zones: [], units: [], function: null, offset: 0, rrule: 'FREQ=DAILY', dtstart: localDate(), start: '22:00', end: '07:00', priority: 10, enabled: true });
  $('#vent-on').onchange = e => { A.venting = e.target.checked; };
  root.querySelectorAll('[data-aired]').forEach(b => b.onchange = () => {
    A.not_aired = [...root.querySelectorAll('[data-aired]')].filter(x => !x.checked).map(x => x.dataset.aired);
  });
  $('#air-on').onchange = e => {
    A.enabled = e.target.checked;
    if (A.enabled && !D.rules.some(r => r.action === 'no_airing')) D.rules.unshift(nightRule());  // nights off, to start with
    pages.comfort(true);
  };
  root.querySelectorAll('[data-air]').forEach(i => i.oninput = () => { A[i.dataset.air] = i.type === 'number' ? +i.value : i.value.trim(); });
  if ($('#air-night')) $('#air-night').onclick = () => { D.rules.unshift(nightRule()); pages.comfort(true); };

  // rules
  const rl = $('#rule-list');
  D.rules.forEach((r, i) => rl.appendChild(ruleEditor(r, i, D, fnOpts)));
  if (!D.rules.length) rl.innerHTML = '<p class="hint">No rules: every room uses its default all the time.</p>';
  $('#rule-add').onclick = () => {
    const id = 'rule' + Date.now().toString(36);
    D.rules.push({ id, name: 'New rule', action: 'comfort', zones: [], units: [], function: D.functions[0].id, offset: 0, rrule: 'FREQ=DAILY', dtstart: localDate(), start: '22:00', end: '06:00', priority: 10, enabled: true });
    S.openRules.add(id);  // open, and in view, to be filled in
    S.scrollTo = `.fold.rule[data-rule-id="${CSS.escape(id)}"]`;
    pages.comfort(true);
  };
  $('#cf-reset').onclick = () => { S.draft = null; pages.comfort(); };
  $('#cf-save').onclick = async () => {
    const msg = $('#cf-msg');
    try {
      S.config = await api('config', { method: 'PUT', body: JSON.stringify(D) });
      msg.textContent = 'Saved. The next plan uses it.';
      $('#cal-reload').disabled = !S.config.calendar;
      drawPreview();
    } catch (e) { msg.textContent = 'Not saved: ' + e.message; }
  };
  if (keepY !== null) window.scrollTo(0, keepY);
  if (S.keepAt) {  // a rule just moved: where it was on the screen
    const el = root.querySelector(S.keepAt.sel);
    if (el) {
      window.scrollBy(0, el.getBoundingClientRect().top - S.keepAt.top);
      const b = el.querySelector(`[data-move="${S.keepAt.move}"]`);
      (b && !b.disabled ? b : el.querySelector('[data-move]:not(:disabled)'))?.focus({ preventScroll: true });
    }
    S.keepAt = null;
  }
  if (S.scrollTo) {  // a rule or function just added: its top just below the header that stays
    const el = root.querySelector(S.scrollTo);
    if (el) window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - ($('header')?.offsetHeight || 0) - 8);
    S.scrollTo = null;
  }
  drawPreview().finally(() => { root.style.minHeight = ''; });
  $('#cal-reload').onclick = async () => {
    const b = $('#cal-reload');
    b.disabled = true;
    try { await drawPreview(true); $('#cal-status').textContent += ' · the plan is being recomputed'; }
    catch (e) { $('#cal-status').textContent = e.message; }
    b.disabled = false;
  };
};

// a unit's fan modes, quietest first: as set in Settings, else as its proxy reports them
function fanModes(uid) {
  const st = S.status?.units?.[uid] || {};
  if (st.power_control === 'setpoint' && st.levels?.length) return st.levels;  // "+2 K": setpoints past the AC's reading
  const m = S.config?.mapping?.units?.[uid] || {};
  if (m.fan_modes?.length) return m.fan_modes;
  const attrs = S.status?.units?.[uid]?.proxy_attrs || {};
  return attrs.source_fan_modes || [];
}

function parseRrule(s) {
  const o = {};
  for (const part of (s || '').replace(/^RRULE:/i, '').split(';')) { const [k, v] = part.split('='); if (k) o[k.toUpperCase()] = v || ''; }
  return o;
}
function buildRrule(o) { return Object.entries(o).filter(([, v]) => v !== '' && v !== undefined).map(([k, v]) => `${k}=${v}`).join(';'); }

// the days of a rule in short: runs of three or more as a range (Mo–Fr), others listed (Sa, Su)
function daysText(days) {
  const idx = DAYS.map((d, i) => days.includes(d) ? i : -1).filter(i => i >= 0);
  const name = i => DAYS[i][0] + DAYS[i][1].toLowerCase();
  const out = [];
  for (let k = 0; k < idx.length;) {
    let j = k;
    while (j + 1 < idx.length && idx[j + 1] === idx[j] + 1) j++;
    out.push(j - k >= 2 ? `${name(idx[k])}–${name(idx[j])}` : idx.slice(k, j + 1).map(name).join(', '));
    k = j + 1;
  }
  return out.join(', ');
}

// a rule in a line, for its folded head: what it does, where, when
function ruleSummary(r, D) {
  const L = S.config.layout;
  const byUnit = r.action === 'lockout' || r.action === 'max_level';
  const names = (ids, list, all) => ids?.length ? ids.map(id => list.find(x => x.id === id)?.name || id).join(', ') : all;
  let level = '';
  if (r.action === 'max_level') {
    const u = (r.units?.length ? r.units : L.units.filter(x => x.kind === 'ac').map(x => x.id))[0];
    const m = u ? fanModes(u)[r.level ?? 0] : null;
    level = `fan level at most ${r.level ?? 0}${m ? ' (' + m + ')' : ''}`;
  }
  const what = {
    comfort: D.functions.find(f => f.id === r.function)?.name || r.function, offset: `comfort temperature ${r.offset > 0 ? '+' : ''}${r.offset} K`,
    lockout: 'units off', max_level: level, no_airing: 'no airing', no_venting: 'no windows open to cool',
  }[r.action] || r.action;
  const where = r.action === 'no_airing' || r.action === 'no_venting' ? '' : byUnit ? names(r.units, L.units, 'all units') : names(r.zones, L.zones, 'all rooms');
  const rr = parseRrule(r.rrule);
  const iv = +rr.INTERVAL || 1;
  const days = (rr.BYDAY || '').split(',').filter(Boolean);
  const freq = rr.FREQ || 'DAILY';
  const every = iv > 1 ? `every ${iv} ${{ DAILY: 'days', WEEKLY: 'weeks', MONTHLY: 'months' }[freq] || ''}`
    : days.length && freq !== 'MONTHLY' ? '' : { DAILY: 'daily', WEEKLY: 'weekly', MONTHLY: 'monthly' }[freq] || '';
  const when = [every, daysText(days), `${r.start}–${r.end}`].filter(Boolean).join(' ');
  return [what, where, when].filter(Boolean).join(' · ');
}

function ruleEditor(r, i, D, fnOpts) {
  const L = S.config.layout;
  const box = document.createElement('details');
  box.className = 'fold rule';
  box.dataset.ruleId = r.id;
  box.open = S.openRules.has(r.id);
  box.addEventListener('toggle', () => { if (box.open) S.openRules.add(r.id); else S.openRules.delete(r.id); });
  const rr = parseRrule(r.rrule);
  const freq = rr.FREQ || 'DAILY';
  const byday = (rr.BYDAY || '').split(',').filter(Boolean);
  const byUnit = r.action === 'lockout' || r.action === 'max_level';
  const targets = r.action === 'no_airing' || r.action === 'no_venting' ? '' : byUnit
    ? (r.action === 'max_level' ? L.units.filter(u => u.kind === 'ac') : L.units).map(u => `<label class="check"><input type="checkbox" data-unit="${u.id}" ${r.units.includes(u.id) ? 'checked' : ''}>${esc(u.name)}</label>`).join(' ')
    : L.zones.map(z => `<label class="check"><input type="checkbox" data-zone="${z.id}" ${r.zones.includes(z.id) ? 'checked' : ''}>${esc(z.name)}</label>`).join(' ');
  box.innerHTML = `<summary><input type="checkbox" data-k="enabled" ${r.enabled ? 'checked' : ''} title="on" aria-label="rule on">
      <span class="head"><b data-sum-name></b><span class="what" data-sum-what></span></span><span class="off">off</span>
      <span class="move"><button type="button" data-move="-1" ${i === 0 ? 'disabled' : ''} aria-label="Move up" title="Move up">↑</button><button type="button" data-move="1" ${i === D.rules.length - 1 ? 'disabled' : ''} aria-label="Move down" title="Move down: wins over the rules above it at equal priority">↓</button></span></summary>
    <div class="fold-body"><div class="row" style="margin-bottom:8px">
      <input data-k="name" value="${esc(r.name)}" style="font-weight:600;flex:1;min-width:160px">
      <select data-k="action"><option value="comfort" ${r.action === 'comfort' ? 'selected' : ''}>Comfort function</option><option value="offset" ${r.action === 'offset' ? 'selected' : ''}>Comfort temperature ±</option><option value="lockout" ${r.action === 'lockout' ? 'selected' : ''}>Keep units off</option><option value="max_level" ${r.action === 'max_level' ? 'selected' : ''}>Limit the fan level</option><option value="no_airing" ${r.action === 'no_airing' ? 'selected' : ''}>No airing suggested</option><option value="no_venting" ${r.action === 'no_venting' ? 'selected' : ''}>No windows open to cool</option></select>
      ${r.action === 'comfort' ? `<select data-k="function">${fnOpts(r.function)}</select>` : ''}
      ${r.action === 'offset' ? `<input type="number" step="0.5" data-k="offset" value="${r.offset}" style="width:80px"> K` : ''}
      ${r.action === 'max_level' ? `<span class="hint">at most</span><input type="number" min="0" max="9" step="1" data-k="level" value="${r.level ?? 0}" style="width:70px">` : ''}
      <button class="danger" data-del>Delete</button></div>
    ${targets ? `<div class="row" style="margin-bottom:8px"><span class="hint">${byUnit ? 'Units (none ticked: all)' : 'Rooms (none ticked: all)'}:</span> ${targets}</div>` : ''}
    ${r.action === 'max_level' ? `<p class="hint" style="margin:0 0 8px">Fan levels count from 0, the quietest: at most 1 leaves the two quietest. ${L.units.filter(u => u.kind === 'ac').map(u => { const fm = fanModes(u.id); return fm.length ? `${esc(u.name)}: ${fm.map((m, i) => `${i} ${esc(m)}`).join(', ')}` : ''; }).filter(Boolean).join(' · ')}</p>` : ''}
    <div class="fields">
      <label class="field">Repeats<select data-r="FREQ"><option value="DAILY" ${freq === 'DAILY' ? 'selected' : ''}>daily</option><option value="WEEKLY" ${freq === 'WEEKLY' ? 'selected' : ''}>weekly</option><option value="MONTHLY" ${freq === 'MONTHLY' ? 'selected' : ''}>monthly</option></select></label>
      <label class="field">Every<input type="number" min="1" data-r="INTERVAL" value="${rr.INTERVAL || 1}"></label>
      <label class="field">From<input type="time" data-k="start" value="${r.start === '24:00' ? '23:59' : r.start}"></label>
      <label class="field">To<input type="time" data-k="end" value="${r.end === '24:00' ? '00:00' : r.end}"></label>
      <label class="field">Counting from<input type="date" data-k="dtstart" value="${r.dtstart}"></label>
      <label class="field">Priority<input type="number" data-k="priority" value="${r.priority}"></label>
    </div>
    <div class="row" style="margin-top:8px"><span class="hint">On:</span><div class="days">${DAYS.map(d => `<label><input type="checkbox" data-day="${d}" ${byday.includes(d) ? 'checked' : ''}>${d[0] + d[1].toLowerCase()}</label>`).join('')}</div>
      <span class="hint">(none: every day)</span><span class="spacer"></span><label class="field" style="flex-direction:row;align-items:center;gap:6px">RRULE<input data-k="rrule" value="${esc(r.rrule)}" style="width:280px;max-width:100%"></label></div></div>`;
  const head = () => {
    box.querySelector('[data-sum-name]').textContent = r.name || 'Rule';
    box.querySelector('[data-sum-what]').textContent = ruleSummary(r, D);
    box.classList.toggle('disabled', !r.enabled);
    box.querySelector('.off').hidden = !!r.enabled;
  };
  head();
  const sync = () => {
    const o = parseRrule(r.rrule);
    o.FREQ = box.querySelector('[data-r=FREQ]').value;
    const iv = +box.querySelector('[data-r=INTERVAL]').value || 1;
    o.INTERVAL = iv > 1 ? iv : '';
    const days = [...box.querySelectorAll('[data-day]')].filter(c => c.checked).map(c => c.dataset.day);
    o.BYDAY = days.join(',');
    r.rrule = buildRrule({ FREQ: o.FREQ, INTERVAL: o.INTERVAL, BYDAY: o.BYDAY, ...Object.fromEntries(Object.entries(o).filter(([k]) => !['FREQ', 'INTERVAL', 'BYDAY'].includes(k))) });
    box.querySelector('[data-k=rrule]').value = r.rrule;
    head();
  };
  box.querySelectorAll('[data-r], [data-day]').forEach(e => e.onchange = sync);
  box.querySelectorAll('[data-k]').forEach(e => e.onchange = () => {
    const k = e.dataset.k;
    if (k === 'enabled') r.enabled = e.checked;
    else if (k === 'priority') r.priority = +e.value;
    else if (k === 'offset') r.offset = +e.value;
    else if (k === 'level') r.level = Math.max(0, Math.round(+e.value || 0));
    else if (k === 'start' || k === 'end') r[k] = e.value || '00:00';
    else r[k] = e.value;
    if (k === 'action') {
      if (r.action === 'comfort' && !r.function) r.function = D.functions[0].id;
      if (r.action === 'max_level' && r.level === undefined) r.level = 0;
      pages.comfort(true);
    }
    if (k === 'rrule') pages.comfort(true);
    head();
  });
  box.querySelector('[data-k=name]').oninput = e => { r.name = e.target.value; head(); };
  box.querySelectorAll('[data-zone]').forEach(c => c.onchange = () => { r.zones = [...box.querySelectorAll('[data-zone]')].filter(x => x.checked).map(x => x.dataset.zone); head(); });
  box.querySelectorAll('[data-unit]').forEach(c => c.onchange = () => { r.units = [...box.querySelectorAll('[data-unit]')].filter(x => x.checked).map(x => x.dataset.unit); head(); });
  box.querySelector('[data-del]').onclick = () => { D.rules.splice(i, 1); pages.comfort(true); };
  box.querySelectorAll('[data-move]').forEach(b => b.onclick = e => {
    e.preventDefault();  // a button in the summary: no folding
    const j = i + +b.dataset.move;
    if (j < 0 || j >= D.rules.length) return;
    [D.rules[i], D.rules[j]] = [D.rules[j], D.rules[i]];
    // the rule stays where it was on the screen, its button under the finger (or the keyboard's focus)
    S.keepAt = { sel: `.fold.rule[data-rule-id="${CSS.escape(r.id)}"]`, top: box.getBoundingClientRect().top, move: b.dataset.move };
    pages.comfort(true);
  });
  return box;
}

async function drawPreview(refresh = false) {
  const box = $('#preview');
  if (!box) return;
  const pv = await api('schedule/preview?days=14&step_min=30' + (refresh ? '&refresh=true' : ''));
  const cal = pv.calendar || {};
  const status = $('#cal-status');
  if (status) status.textContent = !cal.entity ? 'no calendar set' : cal.error ? `calendar: ${cal.error}` : cal.fetched ? `calendar read ${ago(cal.fetched)}` : '';
  const L = S.config.layout;
  const fnIdx = Object.fromEntries(S.config.functions.map((f, i) => [f.id, i]));
  const per = 24 * 60 / pv.step_min;
  let html = `<div class="legend" style="margin:0 0 8px">${S.config.functions.map((f, i) => `<span><i style="background:${slot(i)};height:10px;width:10px"></i>${esc(f.name)}</span>`).join('')}<span><i style="background:var(--ink-2);height:10px;width:10px"></i>a set temperature (calendar)</span></div>`;
  if (S.config.airing?.enabled && pv.no_airing) {
    // when the plan may suggest airing: the rules' and the calendar's "no airing" times
    const evAir = (cal.events || []).filter(e => e.understood && e.effect === 'no airing suggested');
    html += `<div style="margin-bottom:12px"><h3 style="margin:6px 0">Airing</h3><div class="legend" style="margin:0 0 6px"><span><i style="background:var(--good);opacity:.55;height:10px;width:10px"></i>may be suggested</span><span><i style="background:var(--grid);height:10px;width:10px"></i>not then</span></div><div class="heat">`;
    for (let d = 0; d < pv.no_airing.length / per; d++) {
      html += `<div class="heat-row"><span>${fmtDay(pv.start + d * 864e5 + 6 * H, S.tz)}</span><div class="heat-cells" style="grid-template-columns:repeat(${per},1fr)">`;
      for (let k = d * per; k < (d + 1) * per; k++) {
        const t = pv.start + k * pv.step_min * MIN, no = pv.no_airing[k];
        const ev = no && evAir.some(e => e.start < t + pv.step_min * MIN && e.end > t);
        html += `<span class="${ev ? 'ev' : ''}" style="background:${no ? 'var(--grid)' : 'color-mix(in srgb, var(--good) 55%, transparent)'}" title="${fmtTime(t, S.tz)} ${no ? 'no airing' + (ev ? ' (calendar)' : '') : 'airing may be suggested'}"></span>`;
      }
      html += `</div></div>`;
    }
    html += `<div class="heat-row"><span></span><div class="row hint" style="justify-content:space-between"><span>0:00</span><span>6:00</span><span>12:00</span><span>18:00</span><span>24:00</span></div></div></div></div>`;
  }
  html += `<div class="two">`;
  for (const z of L.zones) {
    const fn = pv.function[z.id];
    const lockUnits = L.units.filter(u => u.zone === z.id).map(u => pv.locked[u.id]);
    const hasComfort = L.units.some(u => u.zone === z.id && S.config.mapping?.units?.[u.id]?.proxy) || S.config.comfort?.[z.id] !== undefined;
    if (!hasComfort) { html += `<div><h3 style="margin:6px 0">${esc(z.name)}</h3><p class="hint">No comfort temperature: no comfort cost here.</p></div>`; continue; }
    html += `<div><h3 style="margin:6px 0">${esc(z.name)}</h3><div class="heat">`;
    for (let d = 0; d < fn.length / per; d++) {
      const day = fmtDay(pv.start + d * 864e5 + 6 * H, S.tz);
      html += `<div class="heat-row"><span>${day}</span><div class="heat-cells" style="grid-template-columns:repeat(${per},1fr)">`;
      for (let k = d * per; k < (d + 1) * per; k++) {
        const locked = lockUnits.some(l => l?.[k]);
        const caps = L.units.filter(u => u.zone === z.id).map(u => pv.max_level?.[u.id]?.[k]).filter(c => c !== null && c !== undefined);
        const cap = caps.length ? Math.min(...caps) : null;
        const fromEvent = pv.event_zone?.[z.id]?.[k] || L.units.some(u => u.zone === z.id && pv.event_unit?.[u.id]?.[k]);
        const off = pv.offset[z.id][k];
        const tg = pv.target?.[z.id]?.[k];
        const t = pv.start + k * pv.step_min * MIN;
        html += `<span class="${locked ? 'locked' : ''} ${fromEvent ? 'ev' : ''} ${cap !== null && !locked ? 'capped' : ''}" style="background:${tg !== null && tg !== undefined ? 'var(--ink-2)' : slot(fnIdx[fn[k]] ?? 0)}" title="${fmtTime(t, S.tz)} ${tg !== null && tg !== undefined ? num(tg, 1) + ' °C' : esc(fnName(fn[k]))}${off ? ' ' + (off > 0 ? '+' : '') + off + ' K' : ''}${locked ? ' · units off' : cap !== null ? ' · fan level at most ' + cap : ''} (${esc(pv.source[z.id][k])})"></span>`;
      }
      html += `</div></div>`;
    }
    html += `<div class="heat-row"><span></span><div class="row hint" style="justify-content:space-between"><span>0:00</span><span>6:00</span><span>12:00</span><span>18:00</span><span>24:00</span></div></div></div></div>`;
  }
  html += '</div>';
  if (cal.entity) {
    const evs = cal.events || [];
    html += `<h3 style="margin:16px 0 6px">Calendar events</h3>`;
    html += evs.length ? `<div class="table-wrap"><table><tr><th>When</th><th>Title</th><th>What the optimizer makes of it</th></tr>${evs.map(e => {
      const sameDay = fmtDay(e.start, S.tz) === fmtDay(e.end - 1, S.tz);
      const when = `${fmtDay(e.start, S.tz)} ${fmtTime(e.start, S.tz)}–${sameDay ? '' : fmtDay(e.end, S.tz) + ' '}${fmtTime(e.end, S.tz)}`;
      return `<tr><td>${esc(when)}</td><td>${esc(e.summary)}</td><td>${e.understood ? esc(e.effect) : '<span class="hint">not understood, ignored (expected for example “Wohnzimmer: Relaxed”)</span>'}</td></tr>`;
    }).join('')}</table></div>` : '<p class="hint">No events in the next two weeks.</p>';
  }
  box.innerHTML = html;
}

// ---- model ----------------------------------------------------------------------
const STAGES = {
  export: 'Reading the recorded history',
  grid: 'Laying it onto a 5-minute grid',
  fit: 'Fitting the model to it',
  check: 'Predicting the held-back days',
  refit: 'Learning once more, with the held-back days',
};
function trainingProgress(pg) {
  // a share for the bar: the fit's evaluation budget is an upper bound, it often stops early
  const share = !pg ? 0 : pg.stage === 'export' ? 0.02 : pg.stage === 'grid' ? 0.05
    : pg.stage === 'fit' ? 0.05 + 0.75 * Math.min(1, (pg.evaluations || 0) / (pg.budget || 1))
    : pg.stage === 'refit' ? 0.82 + 0.15 * Math.min(1, (pg.evaluations || 0) / (pg.budget || 1)) : 0.8;
  const el = pg?.elapsed_s ?? 0;
  const detail = (pg?.stage === 'fit' || pg?.stage === 'refit') && pg.budget ? ` · ${pg.evaluations} of at most ${pg.budget} model runs` : '';
  return `<div class="progress"><span style="width:${Math.round(share * 100)}%"></span></div>
    <p class="hint" style="margin:6px 0 0">${esc(STAGES[pg?.stage] || 'Starting')}${detail} · ${Math.floor(el / 60)}:${String(Math.floor(el % 60)).padStart(2, '0')} min</p>`;
}

let modelPoll = null;
pages.model = async () => {
  const root = $('#page-model');
  clearTimeout(modelPoll);
  await loadBase();
  const m = await api('model');
  const rep = m.report;
  const L = S.config.layout;
  let html = `<div class="toolbar"><h2 style="margin:0">Model</h2><span class="spacer"></span>
    <button id="diag" title="The recorded history, settings without secrets, the model and its report, as one file">Download diagnostics</button>
    <button id="train" ${m.training ? 'disabled' : ''}>Retrain now</button>
    <button id="train-fresh" class="adv" ${m.training ? 'disabled' : ''}>Train from scratch</button></div>
    <div id="diag-msg"></div>`;
  if (m.training) html += `<div class="card" id="train-card"><h3>Training</h3><div id="train-progress">${trainingProgress(m.progress)}</div></div>`;
  if (S.trainDone) { html += `<div class="msg ok">${esc(S.trainDone)}</div>`; S.trainDone = null; }
  if (m.error) html += `<div class="msg err">Last training failed: ${esc(m.error)}</div>`;
  if (!rep) {
    html += `<div class="msg">Not trained yet${m.training ? ' — training is running' : ''}. The optimizer uses a generic apartment until then. Training reads the recorded history (up to ${S.config.history_days} days) and runs every night at ${S.config.retrain_hour}:00.</div>`;
  } else {
    const days = rep.days || {};
    html += `<div class="stats" style="margin-bottom:14px">
      <div class="stat"><div class="k">Trained</div><div class="v">${ago(rep.finished || rep.trained_at * 1000)}</div><div class="s">${(days.train || []).length} days to learn, ${(days.val || []).length} to check${rep.refit?.used ? `, then all ${rep.refit.days} learned` : ''} · ${num(rep.seconds, 0)} s</div></div>
      <div class="stat"><div class="k">Heat pump efficiency</div><div class="v">COP ${num(rep.cop7, 1)}</div><div class="s">at 7 °C outside, 21 °C inside</div></div>
      <div class="stat"><div class="k">Room temperatures</div><div class="v">± ${num(avg(rep.rmse_val), 1)} K</div><div class="s">how far the model was off, predicting whole check days from midnight</div></div>
      <div class="stat"><div class="k">Electricity on check days</div><div class="v">${num(rep.energy?.sim, 1)} kWh</div><div class="s">${rep.energy?.observed ? 'measured ' + num(rep.energy.obs, 1) + ' kWh' : 'no phase measurement'}</div></div>
    </div>`;
    for (const w of rep.warnings || []) html += `<div class="msg">${esc(w)}</div>`;
    if (rep.outdoor_fit) {
      const of = rep.outdoor_fit, sides = ['diffuse', 'east', 'south', 'west'];
      const sun = of.sun.map((c, i) => [c, sides[i]]).filter(([c]) => c > 0.05).map(([c, s]) => `${num(c / 10, 1)} K per 100 W/m² of ${s} sun`).join(', ');
      html += `<div class="msg adv">Outside temperature: the outdoor unit’s thermometer reads ${num(of.offset, 1)} K ${of.offset >= 0 ? 'above' : 'below'} the other in the dark (learned from ${num(of.dark / 12, 0)} h); the other reads high in the sun by ${sun || 'nothing to speak of'} (from ${num(of.lit / 12, 0)} h). Planned and trained with both, as fits.</div>`;
    }
    if (rep.power_note) html += `<div class="msg">${esc(rep.power_note)}</div>`;
    if (m.kept) html += `<div class="msg">Planning with an earlier model, chosen ${ago(m.kept)}. Nightly training waits until you retrain by hand.</div>`;
    const corr = S.status?.correction || {}, corrUsed = S.config?.settings?.plan_correction !== false;
    html += `<div class="card adv"><h3>Rooms</h3><div class="table-wrap"><table><tr><th>Room</th><th class="num">Size</th><th class="num">Error on check days</th><th class="num">Bias</th><th class="num">Heat stored</th><th class="num">Heat loss</th><th class="num">Time constant</th><th class="num">Model an hour on</th><th class="num">${corrUsed ? 'Correction' : 'Correction (not used)'}</th></tr>`;
    L.zones.forEach((z, i) => {
      const zs = rep.zones?.[z.id] || {}, c = corr[z.id];
      html += `<tr><td>${esc(z.name)}</td><td class="num">${z.area_m2 ? `${num(z.area_m2, 0)} m² × ${num(z.height_m || 2.5, 1)} m` : '–'}</td><td class="num">${num(rep.rmse_val?.[i], 2)} K</td><td class="num">${num(rep.bias_val?.[i], 2)} K</td><td class="num">${num(zs.C, 1)} kWh/K</td><td class="num">${num((zs.Hloss || 0) * 1000, 0)} W/K</td><td class="num">${num(zs.tau_h, 0)} h</td>
        <td class="num">${c && c.miss !== undefined ? (c.miss > 0 ? '+' : '') + num(c.miss, 2) + ' K' : '–'}</td><td class="num">${c ? (c.kw > 0 ? '+' : '') + num(c.kw * 1000, 0) + ' W' : '–'}</td></tr>`;
    });
    html += `</table></div><p class="hint">Error: how far whole days predicted from midnight, from nothing but weather and what the units did, stayed from the thermometers. Model an hour on: run over the last hour from where each room was, with what the units really did and the weather as it was, how much warmer (+) than measured the model ends it, lately. Correction: the heat the plans add for it, beyond the model (minus: the room loses more than the model knows), taken up within a couple of hours and fading within a day once the misses stop (Settings). What was planned or decided meanwhile (a comfort temperature changed, a run, a rule) plays no part.${corrUsed ? '' : ' Switched off in Settings: learned all the same, so that it is up to date once switched on, but the plans leave it out.'}</p></div>`;
    html += `<div class="card adv"><h3>Units</h3><div class="table-wrap"><table><tr><th>Unit</th><th>Heat per fan level</th><th class="num">Rated</th></tr>`;
    for (const u of L.units) {
      const p = m.params.units[u.id] || {};
      html += `<tr><td>${esc(u.name)}</td><td>${p.heat ? p.heat.map((v, i) => `level ${i}: ${num(v, 2)} kW`).join(' · ') : num(p.kw, 2) + ' kW'}</td><td class="num">${u.rated_kw ? num(u.rated_kw, 1) + ' kW' : '–'}</td></tr>`;
    }
    html += `</table></div><p class="hint">Heating output at 7 °C outside, as the rated capacity on a datasheet (given in Settings, Rooms & units: the top level starts there and keeps near it); it falls ${num((m.params.plant.cap_slope || 0) * 100, 1)} % per kelvin colder.</p></div>`;
    const pc = rep.plant;
    if (pc) {
      const pl = m.params.plant;
      html += `<div class="card adv"><h3>Outdoor unit</h3><div class="two"><div>
        <div class="stats" style="grid-template-columns:repeat(auto-fill,minmax(120px,1fr))">
          <div class="stat"><div class="k">Base while running</div><div class="v">${num(pl.base ?? pl.standby, 2)} kW</div></div>
          <div class="stat"><div class="k">Most heat</div><div class="v">${num(pl.Qmax ?? 7, 1)} kW</div><div class="s">${L.outdoor_kw ? 'at +7 °C, its datasheet’s' : 'at +7 °C, assumed: its datasheet’s goes in Settings, Outside &amp; power'}</div></div>
          <div class="stat"><div class="k">Electric limit</div><div class="v">${pl.Pmax ? num(pl.Pmax, 2) + ' kW' : '–'}</div><div class="s">${pc.hours_at_limit > 0.5 ? `reached for ${num(pc.hours_at_limit, 1)} h` : 'not reached yet: at least this'}</div></div>
          <div class="stat"><div class="k">Extra at high load</div><div class="v">${num((pl.kq || 0) * 1000, 1)} W/kW²</div></div>
          <div class="stat"><div class="k">Each start</div><div class="v">${num((pl.Estart || 0) * 1000, 0)} Wh</div><div class="s">${pc.starts_per_day !== undefined ? `${num(pc.starts_per_day, 1)} starts a day` : 'beyond running'}</div></div>
          <div class="stat"><div class="k">Warm-up</div><div class="v">${num(pl.lag_out || 0, 1)} min</div><div class="s">little heat after the outdoor unit starts; ${num(pl.lag_in || 0, 1)} min when a unit joins it running</div></div>
        </div>
        <p class="hint">What all units together draw on the phase, against the heat they deliver: a base whenever the outdoor unit runs at all, the heat over the efficiency, and an extra that grows with the square of the total, up to the limit; and a little energy for each start (the spike when it comes on), which has the plan run it fewer, longer times. Little heat is dear by the base, a lot by the extra; the plan bundles heating where it can and keeps clear of full load. The dots are five-minute steps the phase measured, with heat as the model reckons it (it is not measured).</p>
      </div><div><div id="plant-chart"></div><p class="hint" style="margin:4px 0 0">Electricity (kW) against heat (kW), at 7 °C outside and 21 °C inside.</p></div></div></div>`;
    }
    if (rep.validation?.length) {
      const rf = rep.refit;
      const rfNote = !rf ? '' : rf.used
        ? `Predicted by the model learned without them. Once checked, it learned again from all ${rf.days} days, the check days included, and that model plans (error on the other days ${num(rf.rmse_before, 2)} → ${num(rf.rmse_after, 2)} K).`
        : `Not learned again with them: ${esc(rf.reason)}. The model checked here plans.`;
      html += `<div class="card adv"><div class="toolbar"><h3 style="margin:0">Check days: predicted from midnight against measured</h3><span class="spacer"></span><div class="chips" id="val-days"></div></div>
        ${rfNote ? `<p class="hint" style="margin-top:0">${rfNote}</p>` : ''}
        <div class="toolbar"><div class="chips" id="val-zones"></div></div><div id="val-chart"></div></div>`;
    }
  }
  const ex = m.explore;
  html += `<div class="card adv"><div class="toolbar"><h3 style="margin:0">Every level</h3><span class="spacer"></span>
    ${ex ? `<button id="explore-stop">Stop</button>` : `<label class="field" style="margin:0">Days <input type="number" id="explore-days" min="1" max="14" value="3" style="width:60px"></label><button id="explore">Try every level</button>`}</div>
    <p class="hint" style="margin-bottom:0">${ex
      ? `Trying every level until ${fmtDay(ex.until, S.tz)} ${fmtTime(ex.until, S.tz)}: for each AC unit the highest level allowed takes turns every 3 hours, another one the next day at the same hour.`
      : `The plan mostly reaches for the highest level, so training rarely sees what the lower ones do (and after a change of the proxies' power control, not at all). For a few days, each AC unit then runs no higher than a level that takes turns every 3 hours. It may cost a little comfort; the nightly training after it learns from those days.`}</p></div>`;
  html += `<div class="card"><h3>Defrosting</h3><div id="defrost"><p class="hint">Looking…</p></div></div>`;
  if ((m.models || []).length > 1) {
    html += `<div class="card adv"><h3>Earlier models</h3><div class="table-wrap"><table><tr><th>Trained</th><th class="num">Days</th><th class="num">Error on check days</th><th>Heat per level (kW)</th><th></th></tr>`;
    for (const e of m.models) {
      const heat = Object.entries(e.heat || {}).map(([u, h]) => `${esc(unitOf(u)?.name || u)}: ${h.map(v => num(v, 1)).join(' / ')}`).join('<br>');
      html += `<tr><td>${fmtDay(e.trained, S.tz)} ${fmtTime(e.trained, S.tz)}${e.note ? `<div class="hint" style="margin:0">${esc(e.note)}</div>` : ''}</td>
        <td class="num">${e.days}</td><td class="num">${num(e.rmse_val, 2)} K</td><td style="font-size:12px">${heat}</td>
        <td>${e.current ? '<b>planning</b>' : `<button data-use="${esc(e.id)}" ${m.training ? 'disabled' : ''}>Use</button>`}</td></tr>`;
    }
    html += `</table></div><p class="hint">The last ten trained models. Going back to one plans with it from the next plan on; nightly training then waits until you retrain by hand, so it stays. The error compares models only roughly: each was checked on its own days.</p></div>`;
  }
  root.innerHTML = html;
  api('defrost?days=14').then(drawDefrost).catch(e => { const b = $('#defrost'); if (b) b.innerHTML = `<p class="hint">${esc(e.message)}</p>`; });
  const exploreSet = days => api('model/explore', { method: 'POST', body: JSON.stringify({ days }) }).then(() => pages.model()).catch(e => alert(e.message));
  if ($('#explore')) $('#explore').onclick = () => exploreSet(+$('#explore-days').value || 3);
  if ($('#explore-stop')) $('#explore-stop').onclick = () => exploreSet(0);
  root.querySelectorAll('[data-use]').forEach(b => b.onclick = async () => {
    b.disabled = true;
    try { await api('model/use/' + b.dataset.use, { method: 'POST' }); S.trainDone = 'Planning with the earlier model now.'; }
    catch (e) { S.trainDone = null; alert(e.message); }
    pages.model();
  });
  $('#train').onclick = () => api('model/train', { method: 'POST' }).then(() => pages.model()).catch(e => alert(e.message));
  $('#train-fresh').onclick = () => api('model/train?fresh=true', { method: 'POST' }).then(() => pages.model()).catch(e => alert(e.message));
  $('#diag').onclick = async () => {
    const b = $('#diag'), box = $('#diag-msg');
    b.disabled = true;
    box.innerHTML = '<div class="msg">Collecting…</div>';
    try {
      const blob = await api('diagnostics?days=' + S.config.history_days, { blob: true });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `climate-optimizer-diagnostics-${new Date().toISOString().slice(0, 10)}.json.gz`;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(a.href), 10000);
      box.innerHTML = `<div class="msg ok">Saved ${(blob.size / 1e6).toFixed(1)} MB. It holds the recorded temperatures, unit states and power, the settings without tokens, and the model.</div>`;
    } catch (e) { box.innerHTML = `<div class="msg err">${esc(e.message)}</div>`; }
    b.disabled = false;
  };
  if (m.training) {
    // follow the training, and show the new model when it is done
    const poll = async () => {
      if (current !== 'model') return;
      try {
        const n = await api('model');
        if (n.training) {
          const box = $('#train-progress');
          if (box) box.innerHTML = trainingProgress(n.progress);
          modelPoll = setTimeout(poll, 2000);
        } else {
          S.trainDone = n.error ? null : `Training finished.`;
          pages.model();
        }
      } catch { modelPoll = setTimeout(poll, 5000); }
    };
    modelPoll = setTimeout(poll, 2000);
  }
  if (rep?.plant && $('#plant-chart')) {
    const pc = rep.plant;
    const xs = pc.points.map(p => p[0]), ys = pc.points.map(p => p[1]);
    const xmax = Math.max(1, ...xs, ...pc.q) * 1.05;
    curveChart($('#plant-chart'), {
      series: [{ x: pc.q, y: pc.p, color: slot(0) }],
      dots: [{ x: xs, y: ys, color: css('--ink-2') }],
      hlines: pc.pmax ? [{ y: pc.pmax, label: 'limit' }] : [],
      domain: [0, xmax], height: 200, xFmt: v => v + ' kW', yFmt: v => v.toFixed(1),
    });
  }
  if (rep?.validation?.length) {
    S.valZone = S.valZone || L.zones[0].id;
    const nd = rep.validation.length;
    S.valDay = Math.min(S.valDay ?? nd - 1, nd - 1);
    const zi = L.zones.findIndex(z => z.id === S.valZone);
    const rmse = d => {
      let s2 = 0, n = 0;
      d.pred.forEach((r, k) => { const mv = d.meas[k]?.[zi]; if (mv !== null && mv !== undefined) { s2 += (r[zi] - mv) ** 2; n++; } });
      return n ? Math.sqrt(s2 / n) : null;
    };
    const dchips = $('#val-days');
    dchips.innerHTML = rep.validation.map((d, i) => `<button class="chip ${S.valDay === i ? 'active' : ''}" data-d="${i}">${fmtDay(d.t0 + 12 * H, S.tz)} · ${num(rmse(d), 2)} K</button>`).join('');
    dchips.querySelectorAll('button').forEach(b => b.onclick = () => { S.valDay = +b.dataset.d; pages.model(); });
    const chips = $('#val-zones');
    chips.innerHTML = L.zones.map(z => `<button class="chip ${S.valZone === z.id ? 'active' : ''}" data-z="${z.id}"><i style="background:${zoneColor(z.id)}"></i>${esc(z.name)}</button>`).join('');
    chips.querySelectorAll('button').forEach(b => b.onclick = () => { S.valZone = b.dataset.z; pages.model(); });
    const day = rep.validation[S.valDay];
    const t = day.pred.map((_, k) => day.t0 + k * 5 * MIN);
    const g = new ChartGroup($('#val-chart'), { x0: t[0], x1: t[t.length - 1], now: t[t.length - 1] + 1, tz: S.tz });
    g.add({ title: `${zoneName(S.valZone)} (°C)`, unit: '°C', height: 200 })
      .line({ name: 'Measured', color: css('--muted'), t, y: day.meas.map(r => r?.[zi] ?? null) })
      .line({ name: 'Predicted', color: zoneColor(S.valZone), t, y: day.pred.map(r => r[zi]) });
    g.panels.forEach(p => p.draw());
  }
};

// ---- settings ---------------------------------------------------------------------
// a small (i) beside a label: its text in a popover, instead of paragraphs under each section
const infoBtn = text => text ? `<button type="button" class="info" data-info="${esc(text)}" aria-label="About this setting">i</button>` : '';
const lab = (label, info) => `<span class="lab">${label}${infoBtn(info)}</span>`;
function infoPopovers(root) {
  let pop = document.getElementById('info-pop');
  if (!pop) {
    pop = Object.assign(document.createElement('div'), { id: 'info-pop', className: 'info-pop', hidden: true });
    pop.setAttribute('role', 'tooltip');
    document.body.appendChild(pop);
    const close = () => { pop.hidden = true; document.querySelectorAll('.info[aria-expanded="true"]').forEach(b => b.setAttribute('aria-expanded', 'false')); };
    document.addEventListener('click', e => { if (!e.target.closest('.info') && !e.target.closest('.info-pop')) close(); });
    document.addEventListener('keydown', e => { if (e.key === 'Escape') close(); });
    window.addEventListener('resize', close);
    pop.close = close;
  }
  root.querySelectorAll('.info').forEach(b => b.onclick = e => {
    e.preventDefault(); e.stopPropagation();  // a button in a label: not a click on its input
    const open = b.getAttribute('aria-expanded') === 'true';
    pop.close();
    if (open) return;
    pop.textContent = b.dataset.info;
    pop.hidden = false;
    b.setAttribute('aria-expanded', 'true');
    const r = b.getBoundingClientRect(), w = pop.offsetWidth;
    pop.style.left = Math.max(8, Math.min(window.scrollX + r.left - 12, window.scrollX + document.documentElement.clientWidth - w - 8)) + 'px';
    pop.style.top = (window.scrollY + r.bottom + 6) + 'px';
  });
}

const SETTINGS_TABS = [
  ['connection', 'Connection'], ['rooms', 'Rooms & units'], ['power', 'Outside & power'],
  ['prices', 'Prices'], ['planning', 'Planning'], ['model', 'Model & data'],
];
// the optimizer's own settings, grouped: [key, label, step, what it does]
// planning precision in one choice: the numbers each sets (the advanced view shows them)
const PLAN_PRESETS = {
  quick: { name: 'Quick', binary_h: 0.25, fine_h: 2, mid_h: 6, time_limit_s: 20, stall_s: 10 },
  balanced: { name: 'Balanced', binary_h: 1, fine_h: 2, mid_h: 6, time_limit_s: 30, stall_s: 10 },
  thorough: { name: 'Thorough', binary_h: 2.5, fine_h: 3, mid_h: 6, time_limit_s: 60, stall_s: 10 },
};
const PRESET_KEYS = ['binary_h', 'fine_h', 'mid_h', 'time_limit_s', 'stall_s'];
function presetOf(v) {
  return Object.keys(PLAN_PRESETS).find(p => PRESET_KEYS.every(k => Math.abs(+v[k] - PLAN_PRESETS[p][k]) < 1e-9)) || 'custom';
}
const PLAN_GROUPS = () => [
  ['How far ahead', [
    ['horizon_min_h', 'Plan at least (h)', 1, 'Past the last known price the plan takes the prices of the day before. It plans at least this long, so its end, where it lets rooms cool because heat there is of no use to it any more, lies past the day it plans for.'],
    ['horizon_max_h', 'Plan at most (h)', 1, 'However many prices are known, no further than this: longer plans take longer to solve.'],
    ['terminal_quantile', 'Value heat left at the end at this price quantile', 0.05, 'Heat still in the rooms where the plan ends is worth what electricity costs at this quantile of the plan’s prices (0.25: a cheap hour), so the plan neither empties the rooms towards its end nor stocks them up.'],
  ]],
  ['How exactly, and when', [
    ['fine_h', '5-minute steps for (h)', 0.25, 'From now the plan goes in five-minute steps for this long, then in 15-minute steps, then in 30-minute steps to its end. Finer steps follow the prices and the rooms more closely, but each step is more for the solver to decide: the plans take longer. 2 by default.'],
    ['mid_h', '15-minute steps up to (h)', 0.5, 'After the five-minute steps, 15-minute steps up to this many hours from now; after that, 30-minute steps to the end of the plan. 6 by default.'],
    ['binary_h', 'On/off planned exactly for (h)', 0.05, 'For this long the plan decides each unit on or off at every step; after that, what share of each step it runs (a third, say), which the units do in pulses, so the plan shows the average and the room swings around it. Longer shows the pulses in the plan, but every plan takes longer, and only its first step is ever done: the next plan decides anew. Reaching past the five-minute steps, a unit runs a whole 15- or 30-minute step there or not at all. 0.25 by default.'],
    ['plan_lead_s', 'Start each plan before the 5-minute mark (s)', 5, `Each plan on the clock decides the step from the next five-minute mark and starts this long before it. 0: by itself, as long before as the slower plans of late took, half as much again and half a minute (1 to 4.5 minutes; now ${num(S.status?.plan_lead_s, 0)} s). Sooner, it decides on older readings; later, it may not be done in time.`],
    ['mip_gap', 'Solver gap (0.01: 1 %)', 0.005, 'How close to the best possible a plan must be proven before a solve ends by itself (before the time limit or the stop above). Smaller: closer, longer.'],
    ['time_limit_s', 'Solver time limit (s)', 1, 'The most each solve may take; the best plan found by then is used, and the overview says "time limit". A plan solves several times (heating, maybe cooling, a check per unit whether to start now), so it can take a few times this long.'],
    ['stall_s', 'Stop a solve once its plan has not improved for (s)', 1, 'The solver mostly finds its plan within seconds, then spends the rest proving that none is better, which within the 1 % asked it often cannot before the time limit. Stopped once its plan has not improved for this long, it takes that plan ("stopped early"): plans come sooner, perhaps a little short of the best. The solver looks whether to stop only now and then, so a solve can run past this. 0: only the time limit. 10 by default.'],
  ]],
  ['Outdoor unit (compressor)', [
    ['min_run_min', 'Minimum run (min)', 1, 'Once started, the outdoor unit runs at least this long: some indoor unit stays on, and they may take turns meanwhile. Short runs waste the minutes it takes to warm up. 15 by default.'],
    ['min_off_min', 'Minimum pause (min)', 1, 'Once stopped (no indoor unit running), it stays off at least this long: no indoor unit starts meanwhile. 10 by default.'],
    ['start_cost', 'Wear per start (€)', 0.01, 'What a start of the outdoor unit costs beyond its electricity (that, the spike when it comes on, is learned with the model): so the plan does not start the compressor for a few cents.'],
  ]],
  ['Indoor units (AC)', [
    ['indoor_min_run_min', 'Minimum run (min)', 1, 'Once on, an indoor unit runs at least this long, while the outdoor unit keeps its own minimum run. The plan switches at the five-minute marks, so less than 5 makes no difference. 5 by default.'],
    ['indoor_min_off_min', 'Minimum pause (min)', 1, 'Once off, an indoor unit stays off at least this long (and longer while the outdoor unit pauses). 5 by default.'],
    ['indoor_start_cost', 'Cost per start (€)', 0.005, 'A little cost to each start of an indoor unit, so the plan does not switch a room on and off for a fraction of a cent. The first minute of little heat after a start is in the model already. 0.01 by default.'],
  ]],
  ['Heaters', [
    ['heater_min_run_min', 'Minimum run (min)', 1, 'A heater has no compressor to spare: no cost to a start, and its own short minimum run.'],
    ['heater_min_off_min', 'Minimum pause (min)', 1, 'Once off, a heater stays off at least this long.'],
    ['heater_off_after_run_min', 'Off after a run (min)', 0.5, 'After a run asked for by a button ends, the heater stays off this long, so the button feels like a switch.'],
  ]],
  ['Windows', [
    ['window_open_after_min', 'An opened window counts once open (min)', 0.5, 'The plan takes an opened window into account only once it has been open this long: stepping onto the balcony changes nothing.'],
    ['window_assume_open_min', 'An open window closes after (min)', 1, 'An open window is planned as open for this long from now, the units in its room off meanwhile; then as closed again.'],
  ]],
  ['Overrides', [
    ['override_reached_k', 'A room’s target counts as reached within (K)', 0.05, 'An override to a temperature is over (or starts its hold) once the room is this near it. The plan aims there too.'],
    ['override_give_up_h', 'A target not reached is dropped after (h)', 0.5, 'Should the room not get there (a window left open, too little heat), the override goes after this long.'],
    ['override_margin_min', 'The plan holds a target past its expected arrival (min)', 5, 'The plan keeps a target this much longer than it expects the room to need, then the hold asked for; after that, the room’s rules again. Each plan, five minutes on, holds it longer should it take longer.'],
  ]],
  ['Fan levels', [
    ['level_hold_min', 'Keep a fan level at least (min)', 0.5, 'A level set is kept at least this long before the next: a target between two levels is met by turns, but not every minute.'],
    ['explore_block_h', '“Every level”: each level’s turn lasts (h)', 0.5, 'While trying every level (Model page), the highest level allowed changes this often.'],
  ]],
  ['Heating or cooling', [
    ['heat_below_outdoor', 'Heat only if colder outside than (°C)', 0.5, 'With the season on auto: heating is considered only when it gets colder than this outside within a day.'],
    ['cool_above_outdoor', 'Cool only if warmer outside than (°C)', 0.5, 'With the season on auto: cooling is considered only when it gets warmer than this outside within a day.'],
  ]],
];

// A plan's steps as the planner makes them (mpc.step_grid), for the next plan on the clock
// (it starts its lead before the next 5-minute mark): where each starts (h from the plan's
// start), and which are decided on or off rather than as a share.
function planSteps(v, hours, t0 = Math.ceil(Date.now() / (5 * MIN)) * 5 * MIN - (S.status?.plan_lead_s || 150) * 1000) {
  const M5 = 5 * MIN, end = t0 + hours * H;
  const t = [t0, Math.ceil((t0 + MIN) / M5) * M5];
  for (const [span, step] of [[v.fine_h, 5], [v.mid_h, 15], [null, 30]]) {
    const g = step * MIN;
    const lim = span === null ? Math.ceil(end / g) * g : Math.min(end, t0 + span * H);
    while (t.at(-1) < lim) {
      const nxt = Math.ceil((t.at(-1) + 1) / g) * g;
      if (nxt > lim) break;
      t.push(nxt);
    }
    if (t.at(-1) >= end) break;
  }
  return t.slice(0, -1).map(x => ({ h: (x - t0) / H, onoff: x - t0 < v.binary_h * H }));
}
function stepsSummary(v, last) {
  const lo = Math.min(v.horizon_min_h, v.horizon_max_h), hi = v.horizon_max_h;
  const row = hours => {
    const st = planSteps(v, hours), on = st.filter(x => x.onoff).length;
    const n5 = st.filter(x => x.h < v.fine_h).length, n15 = st.filter(x => x.h >= v.fine_h && x.h < v.mid_h).length;
    return `<tr><td>${num(hours, 0)} h${hi > lo ? (hours === lo ? ' <span class="hint">(no later prices)</span>' : ' <span class="hint">(more known)</span>') : ''}</td>
      <td class="num"><b>${st.length}</b></td><td class="num">${n5} / ${n15} / ${st.length - n5 - n15}</td><td class="num"><b>${on}</b></td><td class="num">${st.length - on}</td></tr>`;
  };
  const st = planSteps(v, hi), on = st.filter(x => x.onoff), coarse = on.filter(x => x.h >= v.fine_h).length;
  let html = `<div class="table-wrap"><table class="steps-table"><tr><th>Next plan</th><th class="num">Steps</th><th class="num">5 / 15 / 30 min</th><th class="num">On/off</th><th class="num">As shares</th></tr>
    ${row(lo)}${hi > lo ? row(hi) : ''}</table></div>`;
  const notes = [];
  if (coarse) notes.push(`${coarse} of the on/off steps are past the 5-minute steps: there a unit runs a whole step or not at all.`);
  if (last) notes.push(`The last plan: ${last[0]} steps, ${last[1]} on/off.`);
  if (notes.length) html += `<p class="hint">${notes.join(' ')}</p>`;
  return html;
}

pages.settings = async () => {
  const root = $('#page-settings');
  await loadBase();
  if (!S.entities) S.entities = await api('entities').catch(() => []);
  const C = JSON.parse(JSON.stringify(S.config));
  const L = C.layout;
  const M = C.mapping = C.mapping || {};
  M.zones = M.zones || {}; M.units = M.units || {};
  let tab = S.setTab;
  if (!tab) { try { tab = localStorage.getItem('co-settings-tab'); } catch { } }
  if (!SETTINGS_TABS.some(([k]) => k === tab)) tab = 'connection';
  const A = adv => adv ? ' adv' : '';  // shown only in the advanced view
  const field = (label, path, kind, info, adv) => `<label class="field${A(adv)}">${lab(label, info)}${entitySelect(path, kind, get(C, path) || '')}</label>`;
  const multi = (label, path, kind, info, adv) => `<label class="field${A(adv)}">${lab(label, info)}${entityMulti(path, kind, get(C, path))}</label>`;
  const numIn = (label, path, step, info, attrs = '', adv) => `<label class="field${A(adv)}">${lab(label, info)}<input type="number" step="${step}" data-path="${path}" value="${get(C, path) ?? ''}" ${attrs}></label>`;
  const group = (title, body, info, adv) => `<div class="set-group${A(adv)}"><h4>${title}${infoBtn(info)}</h4>${body}</div>`;
  const section = (key, body) => `<section class="set-tab" data-tab="${key}" ${key === tab ? '' : 'hidden'}>${body}</section>`;
  const optimizerUrl = location.origin + location.pathname.replace(/\/$/, '');

  const build = S.status?.build ? `<span class="hint" title="when the optimizer’s files were last changed: after an update, the time of the update">version of ${fmtDay(S.status.build, S.tz)} ${fmtTime(S.status.build, S.tz)}</span>` : '';
  let html = `<div class="toolbar"><h2 style="margin:0">Settings</h2>${build}</div>
    <div class="chips set-tabs" role="tablist">${SETTINGS_TABS.map(([k, t]) => `<button type="button" role="tab" class="chip ${k === tab ? 'active' : ''}" data-tab="${k}" aria-selected="${k === tab}">${t}</button>`).join('')}</div>`;

  // Connection
  html += section('connection', `<div class="card">
    ${group('Home Assistant', `<div class="fields wide">
      <label class="field">${lab('URL', 'Where the optimizer reaches Home Assistant. Changing it asks for the token again, so a token never goes to another address.')}<input data-path="ha.url" value="${esc(C.ha.url)}" placeholder="http://homeassistant.local:8123" ${C.env?.ha_url ? 'disabled' : ''}>${C.env?.ha_url ? '<span class="hint">set by the container’s HA_URL</span>' : ''}</label>
      <label class="field">${lab('Long-lived access token', 'From your Home Assistant profile, Security, Long-lived access tokens.')}<input type="password" data-path="ha.token" value="${esc(C.ha.token)}" ${C.env?.ha_token ? 'disabled' : ''}>${C.env?.ha_token ? '<span class="hint">set by the container’s HA_TOKEN</span>' : ''}</label></div>
      <label class="check adv" style="margin-top:8px"><input type="checkbox" data-path="ha.verify_ssl" ${C.ha.verify_ssl ? 'checked' : ''}> Verify TLS certificate</label>
      <p class="hint">${S.status.ha.connected ? 'Connected to Home Assistant ' + esc(S.status.ha.version) + '.' : 'Not connected: ' + esc(S.status.ha.error || '') + '. The entity lists fill once it is.'}</p>`)}
    ${group('The proxies and this page', `<div class="fields wide">
      <label class="field adv">${lab('API token', 'Asked from the proxies (as optimizer_token) and from this page. Without one, anyone on your network can change these settings.')}<input type="password" data-path="api_token" value="${esc(C.api_token)}" placeholder="none"></label>
      <label class="field">${lab('Address for the proxies', 'Set each proxy to auto, with this as its optimizer_url.')}<input readonly value="${esc(optimizerUrl)}" onclick="this.select()"></label></div>
      ${C.api_token ? '' : '<p class="hint">No API token set: anyone on your network can change these settings.</p>'}`)}
    ${group('Shadow mode', `<label class="check"><input type="checkbox" data-path="shadow" ${C.shadow ? 'checked' : ''}> Plan and show, but let the proxies’ own thermostats decide</label>
      <details class="set-more adv"><summary>Watching beside another automation</summary>
      <div class="set-rows">${L.units.map((u, i) => {
        const first = L.units.findIndex(v => v.zone === u.zone) === i;
        return `<div class="set-row"><b>${esc(u.name)}</b>
          <label class="check"><input type="checkbox" data-shadow-unit="${u.id}" ${(C.shadow_units || []).includes(u.id) ? 'checked' : ''}> plan it even when its proxy is off</label>
          ${first ? `<label class="check">comfort <input type="number" step="0.5" style="width:80px" data-shadow-comfort="${u.zone}" value="${C.shadow_comfort?.[u.zone] ?? ''}" placeholder="proxy’s"> °C in ${esc(zoneName(u.zone))}</label>` : ''}</div>`;
      }).join('')}</div></details>`, 'In shadow mode the optimizer answers the proxies "follow: false". To watch it beside another automation that switches the units and moves their setpoints, it can plan units whose proxy is off, with comfort temperatures of its own instead of the proxies’ targets.')}
  </div>`);

  // Rooms & units: a table (each setting in its column) on a wide screen, a block per row on a phone
  const head = cols => `<thead><tr>${cols.map(([t, i, adv]) => `<th${adv ? ' class="adv"' : ''}>${lab(t, i)}</th>`).join('')}</tr></thead>`;
  const cell = (label, info, body, adv) => `<td${adv ? ' class="adv"' : ''}><span class="cell-lab">${lab(label, info)}</span>${body}</td>`;
  const I = {
    thermo: 'The room’s air temperature.',
    windows: 'Open, they let heat out (the model knows how much), and the units in the room stay off. Any room can have them: a room’s first one makes the model reckon with its windows (from the next training it knows how much).',
    facades: 'Where the room gets its sun from. Ticked, the model looks for direct sun only from those sides (north gets none), which it learns much sooner; none ticked, it looks everywhere. Retrain after changing it.',
    aliases: 'Other names for the room in calendar events, comma separated, e.g. "Wohnzimmer, Küche".',
    size: 'Floor area (m²) and ceiling height (m; empty: 2.5). With them the model starts from heat stores of the room’s size (a big room with a high ceiling holds more heat, and takes more to warm) and keeps near that; without, from a typical room of its kind. The next training uses it; “Train from scratch” on the Model page starts over from it.',
    rated: 'The unit’s rated heating capacity from its datasheet, in kW (nominal, at +7 °C outside). The model starts its top fan level there and keeps near it, the lower levels below it; without, 3 kW (4 kW in the living room). The next training uses it; “Train from scratch” on the Model page starts over from it.',
    proxy: 'The proxy climate entity: the optimizer answers it.',
    device: 'The device under the proxy: an AC’s own climate entity (its history tells the model what the unit did), or a heater’s switch or plug.',
    fans: 'For an AC: the device’s fan modes the proxy uses (its source_fan_modes), quietest first, comma separated; level 0 is the first. Empty: the list the proxy sends. For a heater: its plug’s energy (kWh) or power (W), what it draws.',
  };
  let rooms = `<div class="table-wrap"><table class="set-table rooms">${head([['Room'], ['Thermometer', I.thermo], ['Window and door sensors', I.windows], ['Floor area × ceiling', I.size], ['Windows face', I.facades, true], ['Names in calendar events', I.aliases, true]])}<tbody>`;
  for (const z of L.zones) {
    M.zones[z.id] = M.zones[z.id] || {};
    const fac = z.facades || [];
    rooms += `<tr><th scope="row">${esc(z.name)}</th>
      ${cell('Thermometer', I.thermo, entitySelect(`mapping.zones.${z.id}.thermometer`, 'temp', M.zones[z.id].thermometer || ''))}
      ${cell('Window and door sensors', I.windows, entityMulti(`mapping.zones.${z.id}.windows`, 'opening', M.zones[z.id].windows || []))}
      ${cell('Floor area × ceiling', I.size, `<div class="size-in"><input type="number" step="0.5" min="1" max="500" data-area="${z.id}" value="${z.area_m2 ?? ''}" placeholder="–" aria-label="floor area"> m² ×
        <input type="number" step="0.05" min="1.5" max="10" data-height="${z.id}" value="${z.height_m ?? ''}" placeholder="2.5" aria-label="ceiling height"> m</div>`)}
      ${cell('Windows face', I.facades, z.solar === false ? '<span class="hint">no windows</span>' : `<div class="days" style="flex-wrap:nowrap">${['N', 'E', 'S', 'W'].map(f => `<label><input type="checkbox" data-facade="${z.id}" value="${f}" ${fac.includes(f) ? 'checked' : ''}>${f}</label>`).join('')}</div>`, true)}
      ${cell('Names in calendar events', I.aliases, `<input data-alias="${z.id}" value="${esc((z.aliases || []).join(', '))}" placeholder="${esc({ office: 'Büro', bedroom: 'Schlafzimmer', living: 'Wohnzimmer, Küche', bath: 'Bad', hall: 'Flur' }[z.id] || 'more names')}">`, true)}</tr>`;
  }
  rooms += `</tbody></table></div>`;
  let units = `<div class="table-wrap"><table class="set-table units">${head([['Unit'], ['Proxy', I.proxy], ['Device under the proxy', I.device], ['Rated heating (kW)', I.rated], ['Fan modes, quietest first / heater power', I.fans, true]])}<tbody>`;
  for (const u of L.units) {
    M.units[u.id] = M.units[u.id] || {};
    units += `<tr><th scope="row">${esc(u.name)}<div class="hint">${u.kind === 'ac' ? u.levels + ' fan levels' : 'heater'}</div></th>
      ${cell('Proxy', I.proxy, entitySelect(`mapping.units.${u.id}.proxy`, 'climate', M.units[u.id].proxy || ''))}
      ${cell('Device under the proxy', I.device, entitySelect(`mapping.units.${u.id}.source`, u.kind === 'ac' ? 'climate' : 'switch', M.units[u.id].source || ''))}
      ${cell('Rated heating (kW)', I.rated, u.kind === 'ac'
        ? `<input type="number" step="0.1" min="0.5" max="20" data-rated="${u.id}" value="${u.rated_kw ?? ''}" placeholder="datasheet">`
        : '<span class="hint">its plug measures it</span>')}
      ${u.kind === 'ac'
        ? cell('Fan modes, quietest first', I.fans, `<input data-path="mapping.units.${u.id}.fan_modes" data-list="1" data-fan-for="${u.id}" value="${esc((M.units[u.id].fan_modes || []).join(', '))}"><div class="hint" data-fan-hint="${u.id}"></div>`, true)
        : cell('Energy (kWh) or power (W)', I.fans, entitySelect(`mapping.units.${u.id}.power`, 'power', M.units[u.id].power || ''), true)}</tr>`;
  }
  units += `</tbody></table></div>`;
  html += section('rooms', `<div class="card">${group('Rooms', rooms)}</div><div class="card">${group('Units', units)}</div>`);

  // Outside & power
  html += section('power', `<div class="card">
    ${group('Outside', `<div class="fields wide">
      ${field('Outdoor thermometer', 'mapping.outdoor', 'temp', 'Best one in the shade: one in the sun reads high in the afternoon (on a south balcony up to 5 K), and the model takes that for warm weather. Without one, the weather entity’s temperature is used.')}
      ${field('Outdoor unit’s thermometer', 'mapping.outdoor_unit', 'temp', 'The outdoor unit’s own, if Home Assistant has it: it reports only while the unit runs. Then, once the unit has run a few minutes, its reading is the outside temperature (less what its own air adds, learned against the thermometer above in the dark); otherwise the thermometer above, less what the sun adds to it (learned where both read in daylight). Learned at each training; until there is enough of both, the thermometer above as it is.', true)}
      ${field('Outdoor hygrometer (optional)', 'mapping.outdoor_humidity', 'humidity', 'The relative humidity read with the outdoor thermometer above (the same device): how much frost grows on the outdoor unit. Without one, the weather’s humidity.', true)}
      ${field('Weather (forecast)', 'mapping.weather', 'weather', 'For the hours ahead: the outdoor temperature and the clouds, from which the sun on each side of the apartment is reckoned, and the humidity, for the frost on the outdoor unit.')}
      <label class="field adv">${lab('Latitude', 'For the sun’s path. Empty: Home Assistant’s.')}<input type="number" step="0.1" id="lat" value="${C.location?.lat ?? ''}"></label>
      <label class="field adv">${lab('Longitude', 'For the sun’s path. Empty: Home Assistant’s.')}<input type="number" step="0.1" id="lon" value="${C.location?.lon ?? ''}"></label></div>`)}
    ${group('Power', `<div class="fields wide">
      ${field('Phase with the outdoor unit', 'mapping.phase', 'power', 'What the outdoor unit draws is learned from this phase: energy (kWh) or power (W). An energy meter is better where there is one: the power over each five minutes comes from the difference of its readings, which counts everything; a power sensor’s reports miss what happens between them.')}
      <label class="field">${lab('Outdoor unit: most heat (kW)', 'The outdoor unit’s maximum heating capacity from its datasheet, at +7 °C outside (often given as min / nominal / max: the max). The plan never asks the AC units together for more, less as it gets colder outside, and the model reckons the heat they gave with it. Empty: 7 kW.')}<input type="number" step="0.1" min="1" max="40" id="outdoor-kw" value="${L.outdoor_kw ?? ''}" placeholder="datasheet"></label>
      ${multi('On that phase, metered on their own', 'mapping.phase_subtract', 'power', 'Loads on the same phase with a meter of their own (a plug): taken off it, so less of what is not the units is left.', true)}
      ${multi('Other phases', 'mapping.phases_other', 'power', 'For the whole household (tariffs compared) and to tell three-phase car charging, which is left out of the power fit.', true)}
      ${field('Car charger (optional)', 'mapping.car', 'power', 'What the car draws, left out of the power fit.', true)}</div>`)}
  </div>`);

  // Prices
  const src = C.prices.source;
  html += section('prices', `<div class="card">
    ${group('Where prices come from', `<div class="fields wide">
      <label class="field">${lab('Prices from', 'tibber_prices: the get_price action of the Tibber Prices integration. A sensor’s attributes: any list of entries with a start time and a price (Nord Pool, EPEX Spot, Tibber); cents are recognised. A fixed tariff: below.')}<select data-path="prices.source" id="price-src"><option value="tibber_prices" ${src === 'tibber_prices' ? 'selected' : ''}>tibber_prices.get_price</option><option value="attributes" ${src === 'attributes' ? 'selected' : ''}>a sensor's attributes</option><option value="fixed" ${src === 'fixed' ? 'selected' : ''}>a fixed tariff</option></select></label>
      <label class="field adv" data-when-src="tibber_prices">${lab('tibber_prices entry id', 'Only if the Tibber Prices integration is set up more than once.')}<input data-path="prices.entry_id" value="${esc(C.prices.entry_id || '')}" placeholder="only if several"></label>
      ${field('Price sensor', 'prices.sensor', 'price', 'With "a sensor’s attributes", the sensor listing the prices. Also recorded, for the price history.')}</div>`)}
    <div data-when-src="fixed">${group('Fixed tariff', `<div class="fields"><label class="field">${lab('Price (€/kWh)', 'Whenever none of the times below holds.')}<input type="number" step="0.001" data-path="prices.fixed_price" value="${C.prices.fixed_price ?? 0.3}"></label></div>
      <div class="table-wrap"><table id="tariff"><tr><th>From</th><th>To</th><th>€/kWh</th><th>Days (none: every day)</th><th></th></tr>
        ${(C.prices.fixed_periods || []).map(tariffRow).join('')}</table></div>
      <button id="tariff-add" type="button">Add a time with its own price</button>`, 'For a day and night rate: the day price above and 22:00 to 06:00 at the night price. For a cheaper weekend: 00:00 to 00:00 (the whole day) on Sa and Su. A time ending before it starts runs past midnight, on the nights it starts; where times overlap, the lower one in the list wins. With one price at all hours the plan has no cheap hours to heat ahead into, but still bundles heating and heats when the heat pump works best.')}</div>
  </div>`);

  // Planning
  const st = C.settings;
  const preset = presetOf(st);
  html += section('planning', `<div class="card">
    ${group('Planning precision', `<div class="fields"><label class="field">${lab('How exactly to plan', 'Quick: each unit decided on or off for the next quarter of an hour, a plan in seconds. Balanced: for the next hour. Thorough: for the next two and a half hours, in finer steps; plans take longer (the History page shows how long). In the advanced view, the numbers each sets.')}
      <select id="plan-preset">${Object.entries(PLAN_PRESETS).map(([k, p]) => `<option value="${k}" ${k === preset ? 'selected' : ''}>${p.name}</option>`).join('')}<option value="custom" ${preset === 'custom' ? 'selected' : ''} disabled>Own values</option></select></label></div>`)}
    ${PLAN_GROUPS().map(([title, rows]) => group(title, `<div class="fields">${rows.map(([k, label, step, info]) => numIn(label, `settings.${k}`, step, info, '', true)).join('')}
      ${title === 'How exactly, and when' ? `<label class="check span-all"><input type="checkbox" data-path="settings.warm_start" ${st.warm_start !== false ? 'checked' : ''}> Start each solve from the last plan${infoBtn('Each solve starts from the plan before, moved on five minutes, so it has a good plan from the first moment and looks only for a better one; with the stop above, that is what makes it quick. Not after an override or a run asked for, nor from a plan older than a quarter of an hour: those start afresh. On the History page each solve says whether it started from the last plan.')}</label>
      <div class="steps-sum" id="steps-sum" aria-live="polite"></div>` : ''}
      ${title === 'Heating or cooling' ? `<label class="field">${lab('Season', 'auto: heating or cooling as the coming day needs (see the two temperatures); heat or cool: only that.')}<select data-path="settings.season">${['auto', 'heat', 'cool'].map(v => `<option ${st.season === v ? 'selected' : ''}>${v}</option>`).join('')}</select></label>` : ''}</div>`, undefined, title !== 'Heating or cooling')).join('')}
    ${group('Corrections', `<label class="check"><input type="checkbox" data-path="settings.plan_correction" ${st.plan_correction !== false ? 'checked' : ''}> Correct the plans by what the model kept getting wrong</label>
      <div class="fields" style="margin-top:8px">
        ${numIn('At most this extra heat per room (kW)', 'settings.correction_limit_kw', 0.05, 'However much the model misses a room by, no more heat than this either way goes into the plans for it.')}
        ${numIn('A miss taken up within about (h)', 'settings.correction_take_up_h', 0.1, 'How fast what the model keeps missing goes into the plans: shorter follows a change sooner, and a passing miss too.')}
        ${numIn('Fading by half once the misses stop (h)', 'settings.correction_half_life_h', 1, 'When the model stops missing a room, the correction fades away: by half in this long.')}</div>`, 'Every five minutes the model is run again over the last hour with what the units really did, and held against the thermometers; what it keeps missing a room by goes into the plans as heat the room gains or loses beyond the model. The Model page shows it per room.', true)}
  </div>`);

  // Model & data
  html += section('model', `<div class="card">
    ${group('Training', `<div class="fields">
      ${numIn('Retrain every night at (hour)', 'retrain_hour', 1, 'The model is fitted anew every night at this hour, from the history below.', 'min="0" max="23"')}
      ${numIn('History kept and trained on (days)', 'history_days', 1, 'How many days are kept, trained on and shown.', 'min="3" max="365"')}
      ${numIn('Models kept to go back to', 'settings.models_kept', 1, 'The last trained models, listed on the Model page to plan with one of them again.', 'min="1" max="50"', true)}
      ${numIn('Share of days to check the model on', 'settings.check_share', 0.05, 'Of the whole days, the latest this share are held back: the model is learned without them and checked on them, then learned again with them.', 'min="0.1" max="0.5"', true)}
      ${numIn('Training effort (model runs at most)', 'settings.training_effort', 10, 'How many times at most training runs the model over the days while fitting it. More: slower (on a small computer, minutes), sometimes a little better.', 'min="20" max="300"', true)}
      ${numIn('After a change of power control, days before training on them alone', 'settings.power_min_days', 1, 'After a proxy goes over to setpoint power control, its levels mean something else: once there are this many days of it, training uses only those.', 'min="1" max="14"', true)}
      ${numIn('Left out after a time not to train on (h)', 'settings.exclude_after_h', 1, 'The heat a gas heating left in walls and floors fades: this long after each time below is left out too.', 'min="0" max="48"', true)}</div>`)}
    ${group('Not to train on', `<div class="table-wrap"><table id="excl"><tr><th>From</th><th>To</th><th>Why</th><th></th></tr>
        ${(C.train_exclude || []).map(exclRow).join('')}</table></div>
      <button id="excl-add" type="button">Add a time not to train on</button>`, 'Times when something heated or cooled the rooms that the model does not know of (the gas heating, a fan heater, a party): left out of training, and six hours after each too, while the heat it left in walls and floors fades. Retrain on the Model page afterwards.')}
    ${group('Defrost detection', `<div class="fields">
      ${numIn('The phase drops below (share of before)', 'settings.defrost_drop', 0.05, 'With an AC unit heating, the outdoor unit’s phase falling below this share of what it drew the ten minutes before…', 'min="0.1" max="0.9"')}
      ${numIn('…and back within (min)', 'settings.defrost_max_min', 1, 'Longer than this is the units easing off, not defrosting.', 'min="3" max="60"')}
      ${numIn('Having drawn at least (kW)', 'settings.defrost_min_kw', 0.1, 'What the phase drew before, at least: a unit easing off at a trickle is no defrost.', 'min="0.1" max="5"')}
      ${numIn('With another load: falling by (kW)', 'settings.defrost_dip_kw', 0.1, 'With a car charging or the oven on the same phase, the phase does not fall to a fraction, only by the outdoor unit’s part: a fall by this much that comes back counts too…', 'min="0.2" max="5"')}
      ${numIn('…with the outdoor unit’s thermometer warming by (K)', 'settings.defrost_warm_k', 0.1, '…but only where the outdoor unit’s own thermometer (Settings → Outside & power) warmed by this meanwhile: melting the coil warms the air at it, a unit easing off does not. Where it stays put, a fall to a fraction is not counted either.', 'min="0.1" max="5"')}</div>`, 'How the Model page finds the outdoor unit’s defrosts in what its phase draws.', true)}
    ${group('Import', `<div class="row"><label class="field">${lab('Load an export', 'The browser snippet’s export or a diagnostics file: its history goes into the store, for training on more days than Home Assistant’s recorder keeps.')}<input type="file" id="import-file" accept=".json,.gz,application/json,application/gzip"></label><span id="import-msg" class="hint"></span></div>`, undefined, true)}
    <details class="set-more adv"><summary>Layout</summary><p class="hint">Rooms, how they connect, and which units heat them, as JSON. Changing it means retraining.</p>
      <textarea id="layout-json" rows="14">${esc(JSON.stringify(C.layout, null, 2))}</textarea></details>
  </div>`);

  html += `<div class="savebar"><span id="st-msg" class="hint"></span><span class="spacer"></span><button class="primary" id="st-save">Save</button></div>`;
  root.innerHTML = html;
  document.documentElement.style.setProperty('--hdr', (document.querySelector('header')?.offsetHeight || 0) + 'px');
  infoPopovers(root);
  root.querySelectorAll('.set-tabs [data-tab]').forEach(b => b.onclick = () => {
    S.setTab = b.dataset.tab;
    try { localStorage.setItem('co-settings-tab', b.dataset.tab); } catch { }
    root.querySelectorAll('.set-tabs [data-tab]').forEach(x => { x.classList.toggle('active', x === b); x.setAttribute('aria-selected', x === b); });
    root.querySelectorAll('section.set-tab').forEach(sec => { sec.hidden = sec.dataset.tab !== b.dataset.tab; });
    b.scrollIntoView({ block: 'nearest', inline: 'center' });
  });
  // how many steps a plan made now has, with the step settings as typed
  const stepInputs = ['fine_h', 'mid_h', 'binary_h', 'horizon_min_h', 'horizon_max_h'];
  const showSteps = () => {
    const v = {};
    for (const k of stepInputs) {
      const x = parseFloat(root.querySelector(`[data-path="settings.${k}"]`)?.value);
      v[k] = isFinite(x) ? x : st[k];
    }
    $('#steps-sum').innerHTML = stepsSummary(v, S.status?.plan?.steps);
  };
  stepInputs.forEach(k => root.querySelector(`[data-path="settings.${k}"]`)?.addEventListener('input', showSteps));
  showSteps();
  // the precision chosen sets its numbers; numbers set by hand: "own values"
  const presetSel = $('#plan-preset');
  const presetInput = k => root.querySelector(`[data-path="settings.${k}"]`);
  presetSel.onchange = () => {
    const p = PLAN_PRESETS[presetSel.value];
    if (!p) return;
    for (const k of PRESET_KEYS) { const i = presetInput(k); if (i) i.value = p[k]; }
    showSteps();
  };
  PRESET_KEYS.forEach(k => presetInput(k)?.addEventListener('input', () => {
    presetSel.value = presetOf(Object.fromEntries(PRESET_KEYS.map(x => [x, presetInput(x)?.value])));
  }));
  const showSrc = () => root.querySelectorAll('[data-when-src]').forEach(el => { el.hidden = el.dataset.whenSrc !== $('#price-src').value; });
  $('#price-src').addEventListener('change', showSrc);
  showSrc();
  root.querySelectorAll('[data-multi]').forEach(initMulti);
  root.querySelectorAll('select[data-kind="power"]').forEach(sel => { powerCheck(sel); sel.addEventListener('change', () => powerCheck(sel)); });
  // what each AC device offers, next to its fan modes
  const fanHint = uid => {
    const src_ = root.querySelector(`[data-path="mapping.units.${uid}.source"]`)?.value;
    const offered = (S.entities || []).find(e => e.id === src_)?.fan_modes;
    const inp = root.querySelector(`[data-fan-for="${uid}"]`);
    const hint = root.querySelector(`[data-fan-hint="${uid}"]`);
    inp.placeholder = 'empty: as the proxy reports them';
    hint.innerHTML = offered?.length ? `The device offers: ${offered.map(esc).join(', ')}` : '';
  };
  for (const u of L.units.filter(u => u.kind === 'ac')) {
    fanHint(u.id);
    root.querySelector(`[data-path="mapping.units.${u.id}.source"]`).addEventListener('change', () => fanHint(u.id));
  }

  $('#import-file').onchange = async e => {
    const f = e.target.files[0];
    if (!f) return;
    $('#import-msg').textContent = 'Loading…';
    try {
      const r = await api('import', { method: 'POST', body: await f.arrayBuffer(), raw: true });
      $('#import-msg').textContent = `${r.rows} rows loaded. Retrain on the Model page.`;
    } catch (err) { $('#import-msg').textContent = 'Failed: ' + err.message; }
  };
  const excl = $('#excl');
  const exclDel = () => excl.querySelectorAll('[data-excl-del]').forEach(b => b.onclick = () => b.closest('tr').remove());
  $('#excl-add').onclick = () => { excl.insertAdjacentHTML('beforeend', exclRow()); exclDel(); };
  exclDel();
  const tariff = $('#tariff');
  const tariffDel = () => tariff.querySelectorAll('[data-tariff-del]').forEach(b => b.onclick = () => b.closest('tr').remove());
  $('#tariff-add').onclick = () => { tariff.insertAdjacentHTML('beforeend', tariffRow()); tariffDel(); };
  tariffDel();
  $('#st-save').onclick = async () => {
    const msg = $('#st-msg');
    root.querySelectorAll('[data-path]').forEach(inp => {
      if (inp.dataset.multi !== undefined) { set(C, inp.dataset.path, JSON.parse(inp.dataset.multi)); return; }
      if (inp.disabled) return;
      if (inp.type === 'number' && inp.value === '') return;  // left empty: keeps its value (or the default)
      let v = inp.type === 'checkbox' ? inp.checked : inp.type === 'number' ? +inp.value : inp.value.trim();
      if (inp.dataset.list) v = String(v).split(',').map(s => s.trim()).filter(Boolean);
      set(C, inp.dataset.path, v);
    });
    try {
      C.layout = JSON.parse($('#layout-json').value);
    } catch (e) { msg.textContent = 'Layout is not valid JSON'; return; }
    for (const z of C.layout.zones || []) {
      if ((C.mapping?.zones?.[z.id]?.windows || []).length) z.windows = true;  // a window sensor: the room has windows
      const boxes = [...root.querySelectorAll(`[data-facade="${z.id}"]`)];
      if (boxes.length) z.facades = boxes.filter(b => b.checked).map(b => b.value);
      const al = root.querySelector(`[data-alias="${z.id}"]`);
      if (al) z.aliases = al.value.split(',').map(x => x.trim()).filter(Boolean);
      for (const [k, sel] of [['area_m2', 'data-area'], ['height_m', 'data-height']]) {
        const inp = root.querySelector(`[${sel}="${z.id}"]`);
        if (!inp) continue;
        if (inp.value === '') delete z[k]; else z[k] = +inp.value;
      }
    }
    const okw = $('#outdoor-kw')?.value ?? '';
    if (okw === '') delete C.layout.outdoor_kw; else C.layout.outdoor_kw = +okw;
    for (const u of C.layout.units || []) {
      const inp = root.querySelector(`[data-rated="${u.id}"]`);
      if (!inp) continue;
      if (inp.value === '') delete u.rated_kw; else u.rated_kw = +inp.value;
    }
    if ([...root.querySelectorAll('[data-tariff] [data-k="price"]')].some(i => i.value === '')) { msg.textContent = 'Not saved: a tariff time without a price'; return; }
    C.prices.fixed_periods = readTariffRows(root.querySelector('#tariff'));
    C.train_exclude = [...root.querySelectorAll('[data-excl]')].map(r => ({ start: r.querySelector('[data-k="start"]').value,
      end: r.querySelector('[data-k="end"]').value, note: r.querySelector('[data-k="note"]').value.trim() })).filter(x => x.start && x.end);
    C.shadow_units = [...root.querySelectorAll('[data-shadow-unit]')].filter(b => b.checked).map(b => b.dataset.shadowUnit);
    C.shadow_comfort = Object.fromEntries([...root.querySelectorAll('[data-shadow-comfort]')].filter(i => i.value !== '').map(i => [i.dataset.shadowComfort, +i.value]));
    const lat = $('#lat').value, lon = $('#lon').value;
    C.location = lat !== '' && lon !== '' ? { lat: +lat, lon: +lon } : null;
    try {
      S.config = await api('config', { method: 'PUT', body: JSON.stringify(C) });
      msg.textContent = 'Saved.';
      setTimeout(() => { if (current === 'settings') pages.settings(); }, 800);
    } catch (e) { msg.textContent = 'Not saved: ' + e.message; }
  };
};

const WEEKDAYS = ['mo', 'tu', 'we', 'th', 'fr', 'sa', 'su'];
function tariffRow(p = {}) {
  const days = p.days || [];
  return `<tr data-tariff><td><input type="time" data-k="start" value="${esc(p.start || '22:00')}"></td><td><input type="time" data-k="end" value="${esc(p.end === '24:00' ? '23:59' : (p.end || '06:00'))}"></td>
    <td><input type="number" step="0.001" data-k="price" value="${p.price ?? 0.25}" style="width:80px"></td>
    <td>${WEEKDAYS.map(d => `<label class="check" style="margin-right:6px"><input type="checkbox" data-day="${d}" ${days.includes(d) ? 'checked' : ''}>${d[0].toUpperCase() + d[1]}</label>`).join('')}</td>
    <td><button type="button" data-tariff-del>✕</button></td></tr>`;
}

function exclRow(p = {}) {
  return `<tr data-excl><td><input type="datetime-local" data-k="start" value="${esc(p.start || '')}"></td><td><input type="datetime-local" data-k="end" value="${esc(p.end || '')}"></td>
    <td><input data-k="note" value="${esc(p.note || '')}" placeholder="gas heating"></td><td><button type="button" data-excl-del>✕</button></td></tr>`;
}

function readTariffRows(container) {
  return [...container.querySelectorAll('[data-tariff]')].map(r => {
    const end = r.querySelector('[data-k="end"]').value;
    return { start: r.querySelector('[data-k="start"]').value, end: end === '23:59' ? '24:00' : end,
             price: +r.querySelector('[data-k="price"]').value, days: [...r.querySelectorAll('[data-day]')].filter(b => b.checked).map(b => b.dataset.day) };
  });
}

function get(o, path) { return path.split('.').reduce((a, k) => a?.[k], o); }
function set(o, path, v) {
  const ks = path.split('.');
  let a = o;
  for (const k of ks.slice(0, -1)) a = a[k] = a[k] || {};
  a[ks.at(-1)] = v;
}

// ---- start ----------------------------------------------------------------------
(async () => {
  try {
    await loadBase();
    S.tz = undefined;
    try {
      const hc = S.status?.tz;
      if (hc) S.tz = hc;
    } catch { }
  } catch (e) { console.error(e); }
  route();
  // the status every 5 s (a plan under way shows), every 2 s while one is (its seconds counted on here each second)
  let lastPoll = 0;
  setInterval(async () => {
    const running = !!S.status?.plan?.running;
    if (running) pills();
    if (Date.now() - lastPoll < (running ? 2000 : 5000)) return;
    lastPoll = Date.now();
    try {
      S.status = await api('status');
      S.statusAt = Date.now();
      pills();
      if (current === 'dashboard' && S.plan && S.status.plan.created && S.status.plan.created !== S.plan.created) pages.dashboard();
    } catch { }
  }, 1000);
})();

// installable on a phone (manifest.webmanifest): browsers allow a service worker over HTTPS (or on localhost) only
if ('serviceWorker' in navigator && window.isSecureContext) navigator.serviceWorker.register('sw.js').catch(() => { });
