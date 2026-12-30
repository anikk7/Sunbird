/* Kestrel — UI */
'use strict';
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const h = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === 'class') e.className = v; else if (k === 'style') e.style.cssText = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v); else if (v !== undefined && v !== null && v !== false) e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k !== null && k !== undefined && k !== false) e.append(k.nodeType ? k : document.createTextNode(k));
  return e;
};
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
const debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
const deep = o => JSON.parse(JSON.stringify(o));
async function api(url, body) {
  const r = await fetch(url, body === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m; } catch (e) {} throw new Error(m); }
  return r.headers.get('content-type')?.includes('json') ? r.json() : r.blob();
}
function toast(msg, ms = 3200, action) {
  const t = h('div', { class: 'toast' }, msg);
  if (action) { const b = h('button', { style: 'margin-left:12px', onclick: () => { action.fn(); t.remove(); } }, action.label); t.append(b); }
  document.body.append(t); setTimeout(() => t.remove(), ms);
}
const thumbUrl = (p, s = 480) => `/api/thumb?path=${encodeURIComponent(p)}&size=${s}`;
// lazy <img> so a card with thousands of photos only loads the thumbnails that are on screen
const thumbImg = (p, s = 480) => h('img', { class: 'th', src: thumbUrl(p, s), loading: 'lazy', decoding: 'async', alt: '' });
async function pollJob(id, onTick) {
  for (;;) {
    const j = await api(`/api/jobs/${id}?results=false`);
    onTick && onTick(j);
    if (j.status !== 'running') return api(`/api/jobs/${id}`);
    await new Promise(r => setTimeout(r, 450));
  }
}
const setProg = (el, j) => { el.classList.remove('hidden'); el.firstElementChild.style.width = `${(100 * j.done / Math.max(1, j.total)).toFixed(1)}%`; };

const S = {
  status: null, settings: {},
  imp: { root: null, items: [], byId: {}, an: {}, sel: new Set(), filter: 'all', sort: 'time', analyzed: false, dateFrom: '', dateTo: '' },
  lib: { folder: null, items: [], sel: new Set(), filter: 'all' },
  dev: { path: null, list: [], P: null, defaults: null, selMask: null, cmp: 'off', overlay: false, tool: null,
         autoBase: null, summary: null, hist: [], hi: -1, look: 'auto', warmth: 'neutral', split: 0.5, exif: {} },
};

/* ============================================================ role/model helpers & status */
function fillDatalist(id, models) {
  const dl = $('#' + id); if (!dl) return;
  dl.innerHTML = '';
  for (const m of (models || [])) dl.append(h('option', { value: m }));
}
function fillModelSelect(selEl, provider, currentVal, isReviewer = false) {
  if (!selEl) return;
  const catalog = (S.status?.ai?.models || {})[provider] || [];
  selEl.innerHTML = '';
  if (!provider || provider === 'off' || provider === 'auto' || provider === 'same') {
    const lbl = provider === 'same' ? '(same as architect)' : provider === 'off' ? '(off)' : '(auto default)';
    selEl.append(h('option', { value: '' }, lbl));
    selEl.value = '';
    selEl.disabled = true;
    return;
  }
  selEl.disabled = false;
  const defKey = { claude: 'claude_model', codex: 'codex_model', gemini: 'gemini_model', gemma: 'gemma_model' }[provider];
  const defName = S.settings?.[defKey] || catalog[0] || '';
  selEl.append(h('option', { value: '' }, defName ? `Default (${defName})` : 'Provider default'));
  const seen = new Set(['']);
  for (const m of catalog) {
    if (!seen.has(m)) { selEl.append(h('option', { value: m }, m)); seen.add(m); }
  }
  if (currentVal && !seen.has(currentVal)) selEl.append(h('option', { value: currentVal }, currentVal));
  selEl.value = currentVal || '';
}
const PROV_LABEL = { auto: 'Auto', claude: 'Claude', codex: 'Codex', gemini: 'Gemini', gemma: 'Ollama', same: 'Same', off: 'Off' };
function updateRoleSummaries() {
  const fmt = (pId, mId) => {
    const p = $('#' + pId)?.value || 'auto', m = $('#' + mId)?.value || '';
    return m ? `${PROV_LABEL[p] || p} (${m})` : (PROV_LABEL[p] || p);
  };
  const imp = $('#imp-ai-summary'); if (imp) imp.textContent = fmt('imp-j-prov', 'imp-j-mod');
  const b = $('#b-ai-summary'); if (b) b.textContent = `${fmt('b-engine', 'b-model')} · ${fmt('b-rev-engine', 'b-rev-model')}`;
  const ae = $('#ae-ai-summary'); if (ae) ae.textContent = `${fmt('ae-engine', 'ae-model')} · ${fmt('ae-rev-engine', 'ae-rev-model')}`;
}
function bindRolePair(provId, modId, isReviewer = false) {
  const pe = $('#' + provId), me = $('#' + modId);
  if (!pe || !me || pe.dataset.bound) return;
  pe.dataset.bound = '1';
  pe.onchange = () => {
    fillModelSelect(me, pe.value, '', isReviewer);
    if (provId === 'imp-j-prov') {
      const jc = $('#ai-judge');
      if (jc) jc.checked = (pe.value !== 'off');
    }
    updateBatchWarn();
    updateRoleSummaries();
  };
  me.onchange = updateRoleSummaries;
}
function updateBatchWarn() {
  const w = $('#b-claude-warn'); if (!w || !S.status) return;
  const eng = $('#b-engine')?.value;
  const st = S.status.ai?.[eng];
  if (eng && ['claude', 'codex', 'gemini'].includes(eng) && st && (!st.installed || st.ok === false)) {
    w.classList.remove('hidden');
    w.textContent = !st.installed ? `⚠︎ ${eng} CLI not found.` : `⚠︎ ${st.error || `${eng} is not ready.`}`;
  } else {
    w.classList.add('hidden');
  }
}
function syncRoleSelectorsFromSettings() {
  const s = S.settings || {};
  const archP = s.architect_provider || s.ai_engine || 'auto';
  const archM = s.architect_model || '';
  const revP = s.reviewer_provider || 'same';
  const revM = s.reviewer_model || '';
  const jP = s.judge_provider || s.ai_engine || 'auto';
  const jM = s.judge_model || '';
  for (const [pId, mId, pv, mv, isRev] of [
    ['imp-j-prov', 'imp-j-mod', jP, jM, false],
    ['b-engine', 'b-model', archP, archM, false],
    ['b-rev-engine', 'b-rev-model', revP, revM, true],
    ['ae-engine', 'ae-model', archP, archM, false],
    ['ae-rev-engine', 'ae-rev-model', revP, revM, true],
  ]) {
    const pe = $('#' + pId), me = $('#' + mId);
    if (pe && !pe.dataset.userSet) pe.value = pv;
    fillModelSelect(me, pe ? pe.value : pv, pe?.dataset.userSet ? me?.value : mv, isRev);
    bindRolePair(pId, mId, isRev);
  }
  const jc = $('#ai-judge');
  if (jc && !jc.dataset.userSet) jc.checked = (($('#imp-j-prov')?.value || jP) !== 'off');
  const dc = $('#imp-detect');
  if (dc && !dc.dataset.userSet) dc.checked = Boolean(S.status?.ai?.gemma?.ok);
  updateBatchWarn();
  updateRoleSummaries();
}
for (const id of ['imp-j-prov', 'b-engine', 'b-rev-engine', 'ae-engine', 'ae-rev-engine']) {
  $('#' + id)?.addEventListener('change', e => { e.target.dataset.userSet = '1'; });
}
$('#ai-judge')?.addEventListener('change', e => {
  e.target.dataset.userSet = '1';
  const jp = $('#imp-j-prov');
  if (e.target.checked && jp && jp.value === 'off') {
    jp.value = 'auto';
    jp.dataset.userSet = '1';
    fillModelSelect($('#imp-j-mod'), 'auto', '', false);
    updateRoleSummaries();
    toast('Judge AI set to Auto — pick a specific provider below or in ⚙ Settings', 4000);
  }
});
$('#imp-detect')?.addEventListener('change', e => { e.target.dataset.userSet = '1'; });

function setChip(id, info, label) {
  const el = $('#' + id); if (!el || !info) return;
  const dot = $('.dot', el);
  if (info.limit) {
    dot.className = 'dot warn';
    el.title = `${label}: session limit reached · resets ${info.limit.reset_str}`;
    return;
  }
  dot.className = 'dot ' + (!info.installed ? 'err' : info.ok === false ? 'err' : info.ok ? 'ok' : 'warn');
  el.title = !info.installed ? `${label}: CLI not found` : info.error ? `${label}: ${info.error}` : info.ok ? `${label} ready` : `${label} installed (click Settings ⚙︎ to test)`;
}

async function loadStatus() {
  const st = await api('/api/status');
  S.status = st; S.settings = st.settings;
  setChip('chip-claude', st.ai.claude, 'Claude Code');
  setChip('chip-codex', st.ai.codex, 'OpenAI Codex (GPT)');
  setChip('chip-gemini', st.ai.gemini, 'Gemini 4 Neon (agy)');
  const g = st.ai.gemma;
  $('#chip-gemma .dot').className = 'dot ' + (g.ok ? 'ok' : 'err');
  $('#chip-gemma').title = g.ok ? `Ollama: ${st.settings.gemma_model}` : 'Ollama not reachable or model missing';
  $('#chip-seg .dot').className = 'dot ' + (st.segmenter && st.depth ? 'ok' : st.segmenter ? 'warn' : 'err');
  $('#chip-seg').title = `IS-Net: ${st.segmenter ? 'ready' : 'missing'} · Depth Anything V2: ${st.depth ? 'ready' : 'missing'}`;
  $('#dst-root').value ||= st.settings.library_root;
  $('#dst-tpl').value ||= st.settings.folder_template;
  updateDestPreview();
  const lookSel = $('#b-look');
  const prevLook = lookSel.value;
  lookSel.innerHTML = '';
  lookSel.append(h('option', { value: 'auto' }, 'Auto (photo-adaptive)'));
  for (const [k, v] of Object.entries(st.looks)) lookSel.append(h('option', { value: k }, v));
  if (prevLook) lookSel.value = prevLook;
  buildLooks();
  syncRoleSelectorsFromSettings();
}

function validModelForProvider(provider, model) {
  const m = (model || '').trim();
  if (!m) return true;
  if (!['claude', 'codex', 'gemini', 'gemma'].includes(provider)) return false;
  const catalog = (S.status?.ai?.models || {})[provider] || [];
  if (catalog.includes(m)) return true;
  const ml = m.toLowerCase();
  if (provider === 'claude') return ['sonnet', 'opus', 'haiku'].includes(ml) || ml.startsWith('claude-');
  if (provider === 'codex') return ml.startsWith('gpt-') || /^o[1-9]/.test(ml) || ml.includes('codex');
  if (provider === 'gemini') return ml.startsWith('gemini-');
  if (provider === 'gemma') return ml.includes(':') || !ml.startsWith('claude-') && !ml.startsWith('gpt-') && !ml.startsWith('gemini-');
  return false;
}
function syncSettingsDatalists(clearInvalid = false) {
  const ms = S.status?.ai?.models || {};
  fillDatalist('dl-claude', ms.claude);
  fillDatalist('dl-codex', ms.codex);
  fillDatalist('dl-gemini', ms.gemini);
  const roleSync = (pId, dlId, mId) => {
    const p = $('#' + pId).value;
    const inp = $('#' + mId);
    fillDatalist(dlId, ms[p] || []);
    const noMod = (p === 'off' || p === 'auto' || p === 'same');
    inp.disabled = noMod;
    if (clearInvalid && (noMod || !validModelForProvider(p, inp.value))) inp.value = '';
    inp.placeholder = p === 'same' ? '(same as architect)' : p === 'off' ? '(disabled)' : p === 'auto' ? '(uses provider defaults)' : `(default: ${S.settings[p + '_model'] || (ms[p] || [])[0] || ''})`;
  };
  roleSync('s-arch-prov', 'dl-arch', 's-arch-mod');
  roleSync('s-rev-prov', 'dl-rev', 's-rev-mod');
  roleSync('s-judge-prov', 'dl-judge', 's-judge-mod');
}
for (const id of ['s-arch-prov', 's-rev-prov', 's-judge-prov']) {
  $('#' + id).onchange = () => syncSettingsDatalists(true);
}

function toggleSettings(forceOpen) {
  const p = $('#settings'), bg = $('#settings-bg');
  const open = forceOpen !== undefined ? forceOpen : p.classList.contains('hidden');
  p.classList.toggle('hidden', !open);
  bg?.classList.toggle('hidden', !open);
  if (!open) return;
  const s = S.settings;
  $('#s-arch-prov').value = s.architect_provider || s.ai_engine || 'auto';
  $('#s-arch-mod').value = s.architect_model || '';
  $('#s-rev-prov').value = s.reviewer_provider || 'same';
  $('#s-rev-mod').value = s.reviewer_model || '';
  $('#s-judge-prov').value = s.judge_provider || s.ai_engine || 'auto';
  $('#s-judge-mod').value = s.judge_model || '';
  $('#s-claude-model').value = s.claude_model || 'sonnet';
  $('#s-codex-model').value = s.codex_model || '';
  $('#s-gemini-model').value = s.gemini_model || 'gemini-4-neon-high';
  const gs = $('#s-gemma-model'); gs.innerHTML = '';
  for (const m of (S.status?.ai?.models?.gemma || [s.gemma_model])) gs.append(h('option', { value: m }, m));
  gs.value = s.gemma_model;
  syncSettingsDatalists();
}
$('#btn-settings').onclick = () => toggleSettings();
$('#s-close')?.addEventListener('click', () => toggleSettings(false));
$('#settings-bg')?.addEventListener('click', () => toggleSettings(false));
$$('[data-open-settings]').forEach(el => el.addEventListener('click', () => toggleSettings(true)));
$('#s-save').onclick = async () => {
  const cleanRoleMod = (p, m) => (['claude', 'codex', 'gemini', 'gemma'].includes(p) && validModelForProvider(p, m)) ? m.trim() : '';
  const archP = $('#s-arch-prov').value, revP = $('#s-rev-prov').value, jP = $('#s-judge-prov').value;
  const patch = {
    ai_engine: archP,
    architect_provider: archP,
    architect_model: cleanRoleMod(archP, $('#s-arch-mod').value),
    reviewer_provider: revP,
    reviewer_model: cleanRoleMod(revP, $('#s-rev-mod').value),
    judge_provider: jP,
    judge_model: cleanRoleMod(jP, $('#s-judge-mod').value),
    claude_model: $('#s-claude-model').value.trim() || 'sonnet',
    codex_model: $('#s-codex-model').value.trim(),
    gemini_model: $('#s-gemini-model').value.trim() || 'gemini-4-neon-high',
    gemma_model: $('#s-gemma-model').value,
  };
  S.settings = await api('/api/settings', patch);
  // Reset quick-picker overrides so saved defaults take effect immediately
  for (const id of ['imp-j-prov', 'b-engine', 'b-rev-engine', 'ae-engine', 'ae-rev-engine', 'ai-judge']) delete $('#' + id)?.dataset.userSet;
  toggleSettings(false); loadStatus(); toast('AI roles & models saved');
};
$$('#settings button[data-test]').forEach(btn => {
  btn.onclick = async () => {
    const prov = btn.dataset.test;
    const modEl = { claude: '#s-claude-model', codex: '#s-codex-model', gemini: '#s-gemini-model', gemma: '#s-gemma-model' }[prov];
    const mod = $(modEl)?.value?.trim() || '';
    $('#s-test-msg').textContent = `Testing ${prov}${mod ? ` (${mod})` : ''}…`;
    btn.disabled = true;
    try {
      const r = await api('/api/ai/test', { provider: prov, model: mod || null });
      const mLbl = r.model || mod || 'default';
      $('#s-test-msg').textContent = r.ok ? `✓ ${prov} (${mLbl}) works!` : `✗ ${prov}: ${r.error}`;
      loadStatus();
    } catch (e) { $('#s-test-msg').textContent = `✗ ${prov}: ${e.message}`; }
    btn.disabled = false;
  };
});

/* ============================================================ tabs */
function showView(v) {
  $$('.tabs button').forEach(b => b.classList.toggle('on', b.dataset.view === v));
  $$('.view').forEach(s => s.classList.toggle('hidden', s.id !== 'view-' + v));
  if (v === 'library' && !S.lib.loaded) loadFolders();
  if (v === 'develop') requestAnimationFrame(drawOverlay);
}
$$('.tabs button').forEach(b => b.onclick = () => showView(b.dataset.view));

/* ============================================================ IMPORT */
async function loadSources() {
  const r = await api('/api/sources');
  const box = $('#src-cards'); box.innerHTML = '';
  if (!r.cards.length) box.append(h('div', { class: 'hint', style: 'margin-bottom:8px' }, 'No memory card detected. Insert an SD card or choose a folder below.'));
  for (const c of r.cards) {
    box.append(h('div', { class: 'card-src', onclick: () => { $('#src-path').value = c.path; scan(c.path); } },
      h('span', { style: 'font-size:20px' }, '💾'),
      h('div', {}, h('div', { class: 'nm' }, c.name), h('div', { class: 'hint' }, `${c.free_gb} GB free of ${c.total_gb} GB`))));
  }
  const rec = $('#src-recent'); rec.innerHTML = '';
  if (r.recent.length) {
    rec.append('Recent: ');
    r.recent.slice(0, 4).forEach((p, i) => { rec.append(h('a', { href: '#', style: 'color:var(--tx2)', onclick: e => { e.preventDefault(); $('#src-path').value = p; scan(p); } }, p.split('/').slice(-2).join('/'))); if (i < Math.min(3, r.recent.length - 1)) rec.append(' · '); });
  }
  if (r.cards.length === 1 && !S.imp.root) { $('#src-path').value = r.cards[0].path; scan(r.cards[0].path); }
}
$('#btn-refresh-src').onclick = loadSources;
$('#btn-browse-src').onclick = async () => {
  const b = $('#btn-browse-src');
  const prev = b.textContent;
  b.disabled = true; b.textContent = 'Opening Finder…';
  try {
    const r = await api('/api/pick-folder', { kind: 'source', initial: $('#src-path').value.trim() });
    if (r.path) { $('#src-path').value = r.path; scan(r.path); }
  } catch (e) { toast('Could not open Finder: ' + e.message); }
  finally { b.disabled = false; b.textContent = prev; }
};
$('#btn-browse-dst').onclick = async () => {
  const b = $('#btn-browse-dst');
  b.disabled = true;
  try {
    const r = await api('/api/pick-folder', { kind: 'library', initial: $('#dst-root').value.trim() });
    if (r.path) {
      $('#dst-root').value = r.path;
      updateDestPreview();
    }
  } catch (e) { toast('Could not open Finder: ' + e.message); }
  finally { b.disabled = false; }
};
$('#btn-scan').onclick = () => scan($('#src-path').value.trim());
$('#src-path').onkeydown = e => { if (e.key === 'Enter') scan(e.target.value.trim()); };

function itemDate(it) {
  if (it?.datetime && typeof it.datetime === 'string' && it.datetime.length >= 10) return it.datetime.slice(0, 10);
  if (it?.timestamp) {
    const d = new Date(it.timestamp * 1000);
    const pad = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  }
  return '';
}
function impDateFiltered() {
  const f = S.imp.dateFrom, t = S.imp.dateTo;
  if (!f && !t) return S.imp.items;
  return S.imp.items.filter(it => {
    const d = itemDate(it);
    if (!d) return false;
    if (f && d < f) return false;
    if (t && d > t) return false;
    return true;
  });
}
function renderDateFilter() {
  const sec = $('#sec-date-filter');
  if (!S.imp.items.length) { sec.classList.add('hidden'); return; }
  sec.classList.remove('hidden');
  const counts = {};
  for (const it of S.imp.items) { const d = itemDate(it); if (d) counts[d] = (counts[d] || 0) + 1; }
  const dates = Object.keys(counts).sort().reverse();
  const box = $('#date-chips'); box.innerHTML = '';
  const allOn = !S.imp.dateFrom && !S.imp.dateTo;
  box.append(h('button', { class: allOn ? 'on' : '', onclick: () => applyDateFilter('', '') }, `All (${S.imp.items.length})`));
  for (const d of dates.slice(0, 12)) {
    const on = S.imp.dateFrom === d && S.imp.dateTo === d;
    box.append(h('button', { class: on ? 'on' : '', onclick: () => applyDateFilter(d, d) }, `${d} (${counts[d]})`));
  }
  $('#date-from').value = S.imp.dateFrom;
  $('#date-to').value = S.imp.dateTo;
  const sub = impDateFiltered();
  $('#date-msg').textContent = allOn
    ? `All ${S.imp.items.length} photos across ${dates.length} date${dates.length === 1 ? '' : 's'}`
    : `Filtered: ${sub.length} of ${S.imp.items.length} photos (${S.imp.dateFrom || '…'} → ${S.imp.dateTo || '…'})`;
  $('#btn-analyze').disabled = !sub.length;
}
function applyDateFilter(from, to) {
  S.imp.dateFrom = from || '';
  S.imp.dateTo = to || '';
  // Keep selection strictly scoped to the active date filter so out-of-range photos are never imported
  const allowed = new Set(impDateFiltered().map(i => i.id));
  S.imp.sel = new Set([...S.imp.sel].filter(id => allowed.has(id)));
  if (!S.imp.analyzed && S.imp.sel.size === 0 && allowed.size > 0) {
    for (const id of allowed) S.imp.sel.add(id);
  }
  renderDateFilter();
  renderImportGrid();
  updateDestPreview();
}
$('#date-from').onchange = () => applyDateFilter($('#date-from').value, $('#date-to').value);
$('#date-to').onchange = () => applyDateFilter($('#date-from').value, $('#date-to').value);
$('#btn-date-clear').onclick = () => applyDateFilter('', '');

async function scan(path) {
  if (!path) return;
  $('#imp-grid').innerHTML = '<div class="empty"><h2>Scanning…</h2></div>';
  try {
    const r = await api('/api/scan', { path });
    S.imp = { ...S.imp, root: r.root, items: r.items, byId: Object.fromEntries(r.items.map(i => [i.id, i])), an: {}, sel: new Set(r.items.map(i => i.id)), analyzed: false, dateFrom: '', dateTo: '' };
    $('#btn-analyze').disabled = !r.items.length;
    const restored = restoreCull();
    renderDateFilter();
    renderImportGrid(); updateDestPreview();
    if (r.items.length && !restored) toast(`${r.items.length} photos found — filter by date or run ✨ Analyze`);
  } catch (e) { $('#imp-grid').replaceChildren(h('div',{class:'empty'},h('h2',{},'Scan failed'),e.message)); }
}

function scoreClass(s) { return s >= 70 ? 'g' : s >= 50 ? 'm' : 'b'; }
const GOOD_FLAGS = new Set(['Tack sharp', 'Crisp eye', 'Best of burst', 'AI: burst pick', 'AI: great moment', 'AI: beautiful light', 'AI: stunning subject', 'Clean background', 'Great moment: softness forgiven', 'Dark: recoverable', 'AI: action', 'AI: interaction', 'AI: behaviour', 'AI: flight']);
const isGood = f => GOOD_FLAGS.has(f) || /subjects: interaction/.test(f);
function impVisible() {
  let items = [...impDateFiltered()];
  if (S.imp.filter === 'picks') items = items.filter(i => S.imp.sel.has(i.id));
  if (S.imp.filter === 'rejects') items = items.filter(i => !S.imp.sel.has(i.id));
  if (S.imp.sort === 'score') items.sort((a, b) => (S.imp.an[b.id]?.score ?? -1) - (S.imp.an[a.id]?.score ?? -1));
  return items;
}
function renderImportGrid() {
  const g = $('#imp-grid'); g.innerHTML = '';
  const items = impVisible();
  if (!S.imp.items.length) { g.innerHTML = '<div class="empty"><h2>No photos here</h2>Pick another folder.</div>'; updateImportButton(); return; }
  if (!impDateFiltered().length) { g.innerHTML = '<div class="empty"><h2>No photos on these dates</h2>Clear or widen the date filter on the left.</div>'; updateImportButton(); return; }
  for (const it of items) g.append(importTile(it));
  updateImportButton();
}
function importTile(it) {
  const a = S.imp.an[it.id];
  const sel = S.imp.sel.has(it.id);
  const t = h('div', { class: 'tile' + (sel ? ' sel' : '') + (S.imp.analyzed && a && !sel ? ' rej' : ''), 'data-id': it.id });
  const im = h('div', { class: 'im' }, thumbImg(it.path));
  im.append(h('div', { class: 'check' }, sel ? '✓' : ''));
  if (a) {
    im.append(h('div', { class: 'score ' + scoreClass(a.score), title: 'Keeper score' }, Math.round(a.score)));
    const fl = h('div', { class: 'flags' });
    for (const f of [...(a.flags || [])].sort((x, y) => isGood(y) - isGood(x)).slice(0, 3)) fl.append(h('span', { class: 'flag ' + (isGood(f) ? 'good' : 'bad') }, f));
    if (a.intent) fl.append(h('span', { class: 'flag' }, a.intent));
    if (a.ai?.species) fl.append(h('span', { class: 'flag', title: 'Unverified AI suggestion' }, a.ai.species + ' ?'));
    im.append(fl);
    if (a.burst_size > 1) im.append(h('div', { class: 'burst', style: `background:hsl(${(a.burst * 137.5) % 360} 70% 55%)`, title: `Burst #${a.burst + 1}: ${a.burst_rank + 1} of ${a.burst_size}` }));
  }
  t.append(im, h('div', { class: 'meta' }, h('span', { class: 'nm' }, it.name),
    a?.burst_size > 1 ? h('span', { class: 'badge' }, `${a.burst_rank + 1}/${a.burst_size}`) : null,
    it.exif?.shutter ? h('span', {}, `${it.exif.shutter} ƒ${it.exif.fnumber ?? ''}`) : null,
    h('button', { class: 'zoom', title: 'Full-size preview (double-click or Space)', onclick: e => { e.stopPropagation(); openLoupe(it.id); } }, '🔍')));
  t.onmouseenter = () => { hoverId = it.id; };
  t.onclick = () => { toggleSel(it.id); };
  t.ondblclick = () => openLoupe(it.id);
  return t;
}
/* picks & analysis survive a reload / app update: saved per card folder in localStorage */
let hoverId = null;
const CULL_KEY = 'kestrel.cull';
function compactAn(an) {
  const o = {};
  for (const [k, v] of Object.entries(an || {})) {
    const { m, ...r } = v;
    o[k] = { ...r, m: m && { sharp: m.sharp, focus_ratio: m.focus_ratio, coherence: m.coherence, area: m.area } };
  }
  return o;
}
let saveT = null;
function saveCull() {
  clearTimeout(saveT);
  saveT = setTimeout(() => {
    if (!S.imp.root) return;
    try {
      localStorage.setItem(CULL_KEY, JSON.stringify({ v: 3, root: S.imp.root, sel: [...S.imp.sel], an: compactAn(S.imp.an),
        analyzed: !!S.imp.analyzed, dateFrom: S.imp.dateFrom, dateTo: S.imp.dateTo, saved_at: Date.now() }));
    } catch (e) { console.warn('[kestrel] could not save cull state', e); }
  }, 300);
}
function restoreCull() {
  let st; try { st = JSON.parse(localStorage.getItem(CULL_KEY) || 'null'); } catch { st = null; }
  if (!st || st.root !== S.imp.root) return false;
  const ids = new Set(S.imp.items.map(i => i.id));
  S.imp.dateFrom = st.dateFrom || '';
  S.imp.dateTo = st.dateTo || '';
  S.imp.sel = new Set((st.sel || []).filter(id => ids.has(id)));
  S.imp.an = Object.fromEntries(Object.entries(st.v === 3 ? st.an || {} : {}).filter(([id]) => ids.has(id)));
  S.imp.analyzed = !!st.analyzed && Object.keys(S.imp.an).length > 0;
  const when = st.saved_at ? new Date(st.saved_at).toLocaleString() : 'earlier';
  toast(`Restored your selection: ${S.imp.sel.size} of ${S.imp.items.length} picked (saved ${when})`, 6000);
  return true;
}
window.addEventListener('beforeunload', () => { clearTimeout(saveT); if (S.imp.root) try { localStorage.setItem(CULL_KEY, JSON.stringify({ v: 3, root: S.imp.root, sel: [...S.imp.sel], an: compactAn(S.imp.an), analyzed: !!S.imp.analyzed, dateFrom: S.imp.dateFrom, dateTo: S.imp.dateTo, saved_at: Date.now() })); } catch { } });

function toggleSel(id, v) {
  const s = S.imp.sel; (v ?? !s.has(id)) ? s.add(id) : s.delete(id);
  const t = $(`#imp-grid .tile[data-id="${CSS.escape(id)}"]`);
  if (t) t.replaceWith(importTile(S.imp.byId[id]));
  updateImportButton();
}
function updateImportButton() {
  saveCull();
  const scoped = impDateFiltered();
  const scopedIds = new Set(scoped.map(i => i.id));
  const n = [...S.imp.sel].filter(id => scopedIds.has(id)).length;
  const b = $('#btn-import'); b.textContent = `Import ${n} photo${n === 1 ? '' : 's'}`; b.disabled = !n;
  const anScoped = scoped.filter(i => S.imp.an[i.id]).length;
  const dateTag = (S.imp.dateFrom || S.imp.dateTo) ? ` (of ${S.imp.items.length})` : '';
  $('#imp-count').textContent = scoped.length ? `${scoped.length} photos${dateTag} · ${n} selected` + (anScoped ? ` · ${scoped.length - n} rejected` : '') : '';
}
$$('#imp-filter button').forEach(b => b.onclick = () => { $$('#imp-filter button').forEach(x => x.classList.toggle('on', x === b)); S.imp.filter = b.dataset.f; renderImportGrid(); });
$$('#imp-sort button').forEach(b => b.onclick = () => { $$('#imp-sort button').forEach(x => x.classList.toggle('on', x === b)); S.imp.sort = b.dataset.s; renderImportGrid(); });
$('#btn-sel-all').onclick = () => { impDateFiltered().forEach(i => S.imp.sel.add(i.id)); renderImportGrid(); };
$('#btn-sel-none').onclick = () => { impDateFiltered().forEach(i => S.imp.sel.delete(i.id)); renderImportGrid(); };
$('#imp-size').oninput = e => $('#imp-grid').style.setProperty('--cell', e.target.value + 'px');

function autoSelect() {
  const thr = +$('#thr').value, pb = +$('#pb').value;
  const scoped = impDateFiltered();
  const scopedIds = new Set(scoped.map(i => i.id));
  const groups = {};
  for (const it of scoped) {
    const a = S.imp.an[it.id];
    if (a) (groups[a.groupKey ?? a.burst] ||= []).push([it.id, a]);
  }
  const sel = new Set();
  for (const g of Object.values(groups)) {
    g.sort((x, y) => y[1].score - x[1].score || (x[0] < y[0] ? -1 : 1));
    const best = g[0][1].score;
    const picked = [];
    for (const [id, a] of g) {
      if (picked.length >= pb) break;
      if (a.score < thr || a.score < best - 9 || a.flags.includes('No subject')) continue;
      if (picked.some(p => (a.duplicates || []).includes(p))) continue;
      sel.add(id);
      picked.push(id);
    }
  }
  for (const it of scoped) if (!S.imp.an[it.id] && S.imp.sel.has(it.id)) sel.add(it.id);
  // Keep selection strictly scoped to date-filtered photos
  S.imp.sel = new Set([...sel].filter(id => scopedIds.has(id)));
  renderImportGrid();
}
for (const [id, out] of [['thr', 'thr-v'], ['pb', 'pb-v']]) $('#' + id).oninput = e => { $('#' + out).textContent = e.target.value; if (S.imp.analyzed) autoSelect(); };

$('#btn-analyze').onclick = async () => {
  const scoped = impDateFiltered();
  if (!scoped.length) return;
  const items = scoped.map(i => ({ id: i.id, path: i.path, timestamp: i.timestamp }));
  const btn = $('#btn-analyze'); btn.disabled = true;
  const jProv = $('#imp-j-prov')?.value || 'auto';
  const jMod = $('#imp-j-mod')?.value || null;
  const useAi = $('#ai-judge').checked && jProv !== 'off';
  const root = S.imp.root;
  try {
    const { job } = await api('/api/analyze', { items, subject_mode: $('#imp-subject').value, ai: useAi, detect: $('#imp-detect').checked, ai_limit: Math.max(0, Math.floor(+$('#imp-limit').value || 0)), engine: jProv, model: jMod, threshold: +$('#thr').value, per_burst: +$('#pb').value });
    const t0 = Date.now();
    const res = await pollJob(job, j => {
      setProg($('#an-prog'), j);
      const rate = j.done / Math.max(0.1, (Date.now() - t0) / 1000);
      $('#an-msg').textContent = j.message || `Analyzing ${j.done}/${j.total} · ${rate.toFixed(1)} photos/s`;
    });
    if (S.imp.root !== root) return;
    if (res.status !== 'done' || !Object.values(res.results).every(a => Array.isArray(a.flags))) {
      $('#an-msg').textContent = res.errors[0] || 'Analysis stopped. Previous picks retained.';
      $('#an-prog').classList.add('hidden'); btn.disabled = false; return;
    }
    // Store results strictly for the analyzed date-filtered subset
    // Burst numbers are local to one analysis job.
    for (const a of Object.values(res.results)) a.groupKey = job + '/' + a.burst;
    S.imp.an = { ...S.imp.an, ...res.results };
    S.imp.analyzed = true;
    autoSelect();
    btn.disabled = false;
    const nb = new Set(Object.values(res.results).map(a => a.burst)).size;
    $('#an-msg').textContent = `${S.imp.sel.size} keepers from ${items.length} filtered photos in ${nb} bursts` + (res.errors.length ? ` · ${res.errors.length} errors` : '');
    $('#an-prog').classList.add('hidden');
    S.imp.sort = 'time';
  } catch (error) {
    $('#an-msg').textContent = 'Analysis failed. ' + error.message;
  } finally {
    $('#an-prog').classList.add('hidden');
    btn.disabled = !impDateFiltered().length;
  }
};

function updateDestPreview() {
  const tpl = $('#dst-tpl').value || '{year}/{date} {event}';
  const scoped = impDateFiltered();
  const it = scoped[0] || S.imp.items[0];
  const d = it?.datetime ? new Date(it.datetime) : new Date();
  const pad = n => String(n).padStart(2, '0');
  const date = `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  const rel = tpl.replace('{year}', d.getFullYear()).replace('{month}', pad(d.getMonth() + 1)).replace('{day}', pad(d.getDate())).replace('{date}', date).replace('{event}', $('#dst-event').value).trim();
  $('#dst-preview').textContent = '→ ' + ($('#dst-root').value || '') + '/' + rel;
}
['dst-tpl', 'dst-event', 'dst-root'].forEach(id => $('#' + id).oninput = updateDestPreview);

$('#btn-import').onclick = async () => {
  const items = impDateFiltered().filter(i => S.imp.sel.has(i.id)).map(i => {
    const a = S.imp.an[i.id];
    return { path: i.path, pair: i.pair, timestamp: i.timestamp, cull: a ? { score: a.score, flags: a.flags, burst: a.burst, ai: a.ai || null } : null };
  });
  $('#btn-import').disabled = true;
  const { job } = await api('/api/import', { items, dest_root: $('#dst-root').value, event: $('#dst-event').value, template: $('#dst-tpl').value, pairs: $('#dst-pairs').checked });
  const res = await pollJob(job, j => { setProg($('#im-prog'), j); $('#im-msg').textContent = `Copying ${j.done}/${j.total}…`; });
  const copied = Object.values(res.results).filter(r => r.status === 'copied').length;
  const skipped = Object.values(res.results).filter(r => r.status === 'skipped').length;
  $('#im-msg').textContent = `✓ ${copied} imported${skipped ? `, ${skipped} already there` : ''}${res.errors.length ? `, ${res.errors.length} failed` : ''}`;
  $('#im-prog').classList.add('hidden'); $('#btn-import').disabled = false;
  const dest = res.dest?.[0];
  S.lib.loaded = false;
  toast(`Imported ${copied} photos`, 6000, dest ? { label: 'Open in Library →', fn: () => { showView('library'); openFolder(dest); } } : null);
};

/* ============================================================ LOUPE */
let lpId = null;
function openLoupe(id) {
  lpId = id; const it = S.imp.byId[id]; const a = S.imp.an[id];
  $('#loupe').classList.remove('hidden');
  $('#lp-name').textContent = it.name;
  const e = it.exif || {};
  $('#lp-exif').textContent = [e.model, e.lens, e.focal && `${e.focal}mm`, e.shutter, e.fnumber && `ƒ/${e.fnumber}`, e.iso && `ISO ${e.iso}`].filter(Boolean).join(' · ');
  $('#lp-img').src = `/api/preview?path=${encodeURIComponent(it.path)}&size=2400`;
  $('#lp-focusimg').src = `/api/focusmap?path=${encodeURIComponent(it.path)}`;
  $('#lp-focusimg').classList.toggle('hidden', !$('#lp-focus').checked);
  const info = $('#lp-info'); info.innerHTML = '';
  if (a) {
    info.append(h('div', {}, h('b', { style: `color:var(--${a.score >= 70 ? 'good' : a.score >= 50 ? 'mid' : 'bad'})` }, `Keeper score ${Math.round(a.score)}`), S.imp.sel.has(id) ? ' · ✓ picked' : ' · rejected'));
    if (a.tech != null) info.append(h('div', { class: 'muted' }, `Technical ${a.tech} (focus, blur, clipping: what editing can't fix) · Potential ${a.appeal} (subject, moment, composition after editing)`));
    info.append(h('div', { class: 'muted' }, `Head acutance ${(a.m.head_acutance ?? a.m.acutance ?? a.m.sharp).toFixed(2)} · sharpness ${a.m.sharp.toFixed(2)} · subj/bg ×${a.m.focus_ratio.toFixed(1)} · motion ${(a.m.coherence * 100).toFixed(0)}% · subject ${(a.m.area * 100).toFixed(1)}%`));
    if (a.flags.length) info.append(h('div', {}, a.flags.join(' · ')));
    if (a.ai) {
      info.append(h('div', {}, `🤖 ${a.ai.species || ''}${a.ai.keeper_type ? ' · ' + a.ai.keeper_type : ''}: ${a.ai.comment || ''} (appeal ${a.ai.aesthetic ?? '–'}/10)`));
      if (a.ai.rubric) info.append(h('div', { class: 'muted' }, Object.entries(a.ai.rubric).map(([k, v]) => `${k} ${v}`).join(' · ')));
    }
  } else info.append(h('div', { class: 'muted' }, 'Not analyzed yet'));
  syncLoupeImgs();
}
function syncLoupeImgs() {
  const img = $('#lp-img'), f = $('#lp-focusimg');
  const fit = () => { const r = img.getBoundingClientRect(), b = $('#lp-body').getBoundingClientRect(); Object.assign(f.style, { left: r.left - b.left + 'px', top: r.top - b.top + 'px', width: r.width + 'px', height: r.height + 'px', maxWidth: 'none', maxHeight: 'none' }); };
  img.onload = fit; fit();
}
window.addEventListener('resize', () => { if (!$('#loupe').classList.contains('hidden')) syncLoupeImgs(); });
const closeLoupe = () => { $('#loupe').classList.add('hidden'); lpId = null; };
$('#lp-close').onclick = closeLoupe;
$('#lp-focus').onchange = () => { $('#lp-focusimg').classList.toggle('hidden', !$('#lp-focus').checked); syncLoupeImgs(); };
$('#lp-pick').onclick = () => { toggleSel(lpId, true); loupeStep(1); };
$('#lp-rej').onclick = () => { toggleSel(lpId, false); loupeStep(1); };
function loupeStep(d) {
  const vis = impVisible(); const i = vis.findIndex(x => x.id === lpId);
  const n = vis[clamp(i + d, 0, vis.length - 1)]; if (n) openLoupe(n.id);
}

/* ============================================================ LIBRARY */
async function loadFolders() {
  const r = await api('/api/folders');
  S.lib.loaded = true;
  $('#lib-root').textContent = r.root;
  const box = $('#lib-folders'); box.innerHTML = '';
  if (!r.folders.length) box.append(h('div', { class: 'hint' }, 'No imported folders yet.'));
  for (const f of r.folders) box.append(h('div', { class: 'card-src' + (S.lib.folder === f.path ? ' on' : ''), onclick: () => openFolder(f.path) },
    h('span', {}, '📁'), h('div', { class: 'grow' }, h('div', { class: 'nm' }, f.name)), h('span', { class: 'muted' }, f.count)));
  if (!S.lib.folder && r.folders[0]) openFolder(r.folders[0].path);
}
$('#btn-lib-refresh').onclick = loadFolders;
$('#btn-lib-open').onclick = () => openFolder($('#lib-open').value.trim());
async function openFolder(path) {
  if (!path) return;
  S.lib.folder = path; S.lib.sel = new Set();
  $('#lib-title').textContent = path.split('/').slice(-2).join(' / ');
  $('#lib-grid').innerHTML = '<div class="empty"><h2>Loading…</h2></div>';
  const r = await api(`/api/folder?path=${encodeURIComponent(path)}`);
  S.lib.items = r.items; renderLibGrid();
  $$('#lib-folders .card-src').forEach(c => c.classList.toggle('on', c.textContent.includes(path.split('/').pop())));
}
function libVisible() {
  if (S.lib.filter === 'pending') return S.lib.items.filter(i => !i.exported);
  if (S.lib.filter === 'exported') return S.lib.items.filter(i => i.exported);
  return S.lib.items;
}
function renderLibGrid() {
  const g = $('#lib-grid'); g.innerHTML = '';
  const vis = libVisible();
  if (!S.lib.items.length) g.innerHTML = '<div class="empty"><h2>Empty folder</h2>No supported photos in this folder.</div>';
  else if (!vis.length) g.innerHTML = `<div class="empty"><h2>No ${S.lib.filter} photos</h2>Switch filter above to view all ${S.lib.items.length} photos.</div>`;
  for (const it of vis) {
    const sel = S.lib.sel.has(it.path);
    const t = h('div', { class: 'tile' + (sel ? ' sel' : '') });
    const im = h('div', { class: 'im' }, thumbImg(it.path), h('div', { class: 'check' }, sel ? '✓' : ''));
    if (it.score != null) im.append(h('div', { class: 'score ' + scoreClass(it.score) }, Math.round(it.score)));
    if (it.edited || it.exported) {
      const fl = h('div', { class: 'flags' });
      if (it.exported) fl.append(h('span', { class: 'flag good' }, '✓ exported'));
      if (it.edited) fl.append(h('span', { class: 'flag good' }, it.look ? `✨ ${it.look}` : '✎ edited'));
      im.append(fl);
    }
    t.append(im, h('div', { class: 'meta' }, h('span', { class: 'nm' }, it.name), it.exif?.shutter ? h('span', {}, it.exif.shutter) : null));
    t.onclick = e => { sel ? S.lib.sel.delete(it.path) : S.lib.sel.add(it.path); renderLibGrid(); };
    t.ondblclick = () => openDevelop(it.path, S.lib.items.map(i => i.path));
    g.append(t);
  }
  const n = S.lib.sel.size;
  const nExp = S.lib.items.filter(i => i.exported).length;
  $('#lib-count').textContent = `${S.lib.items.length} photos${nExp ? ` · ${nExp} exported` : ''}${n ? ` · ${n} selected` : ''}`;
  $('#btn-batch-edit').disabled = !n; $('#btn-export').disabled = !n;
  $('#btn-batch-edit').textContent = `✨ Auto-edit ${n || ''} selected`;
  $('#btn-export').textContent = `Export ${n || ''} selected → /Edited`;
}
$$('#lib-filter button').forEach(b => b.onclick = () => {
  $$('#lib-filter button').forEach(x => x.classList.toggle('on', x === b));
  S.lib.filter = b.dataset.f;
  renderLibGrid();
});
$('#btn-lib-all').onclick = () => { libVisible().forEach(i => S.lib.sel.add(i.path)); renderLibGrid(); };
$('#btn-lib-none').onclick = () => { libVisible().forEach(i => S.lib.sel.delete(i.path)); renderLibGrid(); };
$('#btn-lib-develop').onclick = () => {
  const paths = S.lib.items.map(i => i.path); if (!paths.length) return;
  const first = [...S.lib.sel][0] || paths[0]; openDevelop(first, paths);
};
$$('#b-warm button').forEach(b => b.onclick = () => $$('#b-warm button').forEach(x => x.classList.toggle('on', x === b)));
$('#x-q').oninput = e => $('#x-q-v').textContent = e.target.value;
let activeBatchJob = null;
$('#btn-batch-cancel').onclick = async () => {
  if (!activeBatchJob) return;
  $('#btn-batch-cancel').disabled = true;
  $('#be-msg').textContent = 'Stopping after current photo… (progress is saved — click Auto-edit again to resume)';
  try { await api(`/api/jobs/${activeBatchJob}/cancel`, {}); } catch {}
};
$('#btn-batch-edit').onclick = async () => {
  const paths = [...S.lib.sel];
  $('#btn-batch-edit').disabled = true;
  const doExport = $('#b-export')?.checked ?? true;
  const doResume = $('#b-resume')?.checked ?? true;
  let job;
  try {
    const eng = $('#b-engine').value;
    $('#be-msg').textContent = ['claude', 'codex', 'gemini'].includes(eng) ? `Checking ${eng}…` : '';
    ({ job } = await api('/api/batch/autoedit', {
      paths, look: $('#b-look').value, warmth: $('.on', $('#b-warm')).dataset.w,
      engine: eng, architect_model: $('#b-model')?.value || null,
      reviewer_engine: $('#b-rev-engine')?.value || 'same', reviewer_model: $('#b-rev-model')?.value || null,
      ...wildlifeOptions('b'), crop: $('#b-crop').checked,
      auto_export: doExport,
      resume: doResume,
      export_long_edge: +$('#x-size').value,
      export_quality: +$('#x-q').value,
    }));
  } catch (e) { $('#be-msg').textContent = '⚠︎ ' + e.message; $('#btn-batch-edit').disabled = false; loadStatus(); return; }
  activeBatchJob = job;
  $('#btn-batch-cancel').classList.remove('hidden');
  $('#btn-batch-cancel').disabled = false;
  const res = await pollJob(job, j => { setProg($('#be-prog'), j); $('#be-msg').textContent = j.message || `${doExport ? 'Editing & exporting' : 'Editing'} ${j.done}/${j.total}…`; });
  activeBatchJob = null;
  $('#btn-batch-cancel').classList.add('hidden');
  const vals = Object.values(res.results || {});
  const protectedCnt = vals.filter(r => r?.protected).length;
  const skippedCnt = vals.filter(r => r?.status === 'skipped').length;
  const freshVals = vals.filter(r => r?.status !== 'skipped');
  const freshExp = freshVals.map(r => r?.exported).filter(Boolean);
  const allExp = vals.map(r => r?.exported).filter(Boolean);
  const stopTag = res.status === 'cancelled' ? 'Stopped · ' : '✓ ';
  const skipTag = skippedCnt ? ` · ${skippedCnt} resumed/skipped` : '';
  if (!freshVals.length && skippedCnt) {
    $('#be-msg').textContent = `✓ ${skippedCnt} skipped (uncheck Resume to re-edit)`;
  } else {
    $('#be-msg').textContent = `${stopTag}${freshVals.length} ${freshExp.length ? `edited & exported` : 'edited'}${skipTag}` + (res.errors.length ? `, ${res.errors.length} failed: ${res.errors[0].slice(0, 200)}` : '');
  }
  if (protectedCnt) $('#be-msg').textContent += ' · ' + protectedCnt + ' manual, reset or legacy versions protected';
  const warnings = freshVals.filter(v => v.inspection?.status === 'check edges').length;
  if (warnings) $('#be-msg').textContent += ' · inspect edges on ' + warnings;
  if (freshExp[0] || allExp[0]) toast(`${freshExp.length ? `Edited & exported ${freshExp.length}` : `${allExp.length} already exported`} JPEG${(freshExp.length || allExp.length) > 1 ? 's' : ''} → /Edited`, 6000, { label: 'Show in Finder', fn: () => api('/api/reveal', { path: freshExp[0] || allExp[0] }) });
  $('#btn-batch-edit').disabled = false;
  $('#be-prog').classList.add('hidden');
  loadStatus();
  openFolder(S.lib.folder);
};
async function exportPaths(paths, msgEl, progEl) {
  const { job } = await api('/api/export', { paths, long_edge: +$('#x-size').value, quality: +$('#x-q').value });
  const res = await pollJob(job, j => { if (progEl) setProg(progEl, j); if (msgEl) msgEl.textContent = `Rendering full-res ${j.done}/${j.total}…`; });
  progEl && progEl.classList.add('hidden');
  const outs = Object.values(res.results).map(r => r.out);
  if (msgEl) msgEl.textContent = `✓ Exported ${outs.length}` + (res.errors.length ? ` · ${res.errors.join('; ')}` : '');
  if (outs[0]) toast(`Exported ${outs.length} JPEG${outs.length > 1 ? 's' : ''}`, 6000, { label: 'Show in Finder', fn: () => api('/api/reveal', { path: outs[0] }) });
  return outs;
}
$('#btn-export').onclick = () => exportPaths([...S.lib.sel], $('#x-msg'), $('#x-prog'));

/* ============================================================ DEVELOP: sliders */
function getP(o, path) { return path.split('.').reduce((a, k) => (a == null ? a : a[k]), o); }
function setP(o, path, v) {
  const ks = path.split('.'); let a = o;
  for (const k of ks.slice(0, -1)) { if (a[k] == null) a[k] = {}; a = a[k]; }
  a[ks.at(-1)] = v;
}
let refreshers = [];
function slider(target, path, label, min, max, step = 1, track, def = 0) {
  const r = h('input', { type: 'range', min, max, step });
  const n = h('input', { type: 'number', min, max, step });
  const lb = h('label', { title: 'Double-click to reset' }, label);
  const row = h('div', { class: 'sl' }, lb, r, n);
  if (track) r.style.setProperty('--trk', track);
  const read = () => { const v = getP(target(), path); return v == null ? def : +v; };
  const refresh = () => { const v = read(); r.value = v; n.value = step < 1 ? (+v).toFixed(2) : Math.round(v); row.classList.toggle('changed', Math.abs(v - def) > 1e-6); };
  const set = (v, commitNow) => { setP(target(), path, +v); refresh(); onParamInput(!commitNow); if (commitNow) commit(); };
  r.oninput = () => set(r.value, false);
  r.onchange = () => commit();
  n.onchange = () => set(clamp(+n.value, min, max), true);
  lb.ondblclick = () => set(def, true);
  refresh(); refreshers.push(refresh);
  return row;
}
const P = () => S.dev.P;
const T_TEMP = 'linear-gradient(90deg,#3d73d6,#9aa3ad 50%,#e2a93c)';
const T_TINT = 'linear-gradient(90deg,#3cae62,#9aa3ad 50%,#cf55c0)';
const T_HUE = 'linear-gradient(90deg,#f33,#fa3,#ff3,#3f3,#3ff,#33f,#f3f,#f33)';
const HSL_COL = { red: '#e94848', orange: '#f08c2e', yellow: '#e8d23a', green: '#4fbf4b', aqua: '#3fc7c7', blue: '#3f6ff0', purple: '#8f52e6', magenta: '#df4fb7' };

function panel(title, open, ...kids) {
  const d = h('details', { class: 'panel' }, h('summary', {}, ...[].concat(title)), ...kids);
  if (open) d.open = true; return d;
}
let hslMode = 1;
function buildGlobalPanels(box) {
  const autoBtn = h('button', { class: 'ghost small r', onclick: async e => { e.preventDefault(); const r = await api('/api/auto/basic', { subject_mode: $('#ae-subject').value, path: S.dev.path }); Object.assign(P(), r); refreshAll(); commit(); scheduleRender(); toast('Auto tone & white balance applied'); } }, 'Auto');
  box.append(panel(['Basic', autoBtn], true,
    h('div', { class: 'subhead' }, 'White balance'),
    slider(P, 'temp', 'Temp', -100, 100, 1, T_TEMP), slider(P, 'tint', 'Tint', -100, 100, 1, T_TINT),
    h('div', { class: 'subhead' }, 'Tone'),
    slider(P, 'exposure', 'Exposure', -5, 5, 0.01), slider(P, 'contrast', 'Contrast', -100, 100),
    slider(P, 'highlights', 'Highlights', -100, 100), slider(P, 'shadows', 'Shadows', -100, 100),
    slider(P, 'whites', 'Whites', -100, 100), slider(P, 'blacks', 'Blacks', -100, 100),
    h('div', { class: 'subhead' }, 'Presence'),
    slider(P, 'texture', 'Texture', -100, 100), slider(P, 'clarity', 'Clarity', -100, 100), slider(P, 'dehaze', 'Dehaze', -100, 100),
    slider(P, 'vibrance', 'Vibrance', -100, 100), slider(P, 'saturation', 'Saturation', -100, 100), slider(P, 'glow', 'Glow', 0, 100)));
  box.append(panel('Tone curve', false,
    slider(P, 'tone_curve.highlights', 'Highlights', -50, 50), slider(P, 'tone_curve.lights', 'Lights', -50, 50),
    slider(P, 'tone_curve.darks', 'Darks', -50, 50), slider(P, 'tone_curve.shadows', 'Shadows', -50, 50),
    slider(P, 'tone_curve.black_crush', 'Black anchor', -25, 45)));
  box.append(panel('Color calibration', false,
    h('div', { class: 'subhead' }, 'Red primary'),
    slider(P, 'calibration.red_hue', 'Hue', -50, 50, 1, T_HUE), slider(P, 'calibration.red_sat', 'Saturation', -50, 50),
    h('div', { class: 'subhead' }, 'Green primary'),
    slider(P, 'calibration.green_hue', 'Hue', -50, 50, 1, T_HUE), slider(P, 'calibration.green_sat', 'Saturation', -50, 50),
    h('div', { class: 'subhead' }, 'Blue primary'),
    slider(P, 'calibration.blue_hue', 'Hue', -50, 50, 1, T_HUE), slider(P, 'calibration.blue_sat', 'Saturation', -50, 50),
    h('div', { class: 'subhead' }, 'Shadows'),
    slider(P, 'calibration.shadow_tint', 'Tint', -30, 30, 1, T_TINT)));
  const hslBox = h('div');
  const seg = h('div', { class: 'seg full', style: 'margin:4px 0 6px' }, ...['Hue', 'Saturation', 'Luminance'].map((t, i) => h('button', { class: i === hslMode ? 'on' : '', onclick: e => { e.preventDefault(); hslMode = i; rebuildHsl(); } }, t)));
  const rebuildHsl = () => {
    $$('button', seg).forEach((b, i) => b.classList.toggle('on', i === hslMode));
    hslBox.innerHTML = '';
    for (const [band, col] of Object.entries(HSL_COL)) hslBox.append(slider(P, `hsl.${band}.${hslMode}`, band[0].toUpperCase() + band.slice(1), -100, 100, 1, hslMode === 0 ? T_HUE : `linear-gradient(90deg,#777,${col})`));
  };
  rebuildHsl();
  box.append(panel('Color mixer', false, seg, hslBox));
  box.append(panel('Color grading', false,
    ...['shadows', 'midtones', 'highlights'].flatMap(z => [h('div', { class: 'subhead' }, z), slider(P, `grade.${z}.0`, 'Hue', 0, 360, 1, T_HUE), slider(P, `grade.${z}.1`, 'Saturation', 0, 100)]),
    h('div', { class: 'subhead' }, 'Balance'), slider(P, 'grade.balance', 'Balance', -100, 100)));
  box.append(panel('Detail', false,
    slider(P, 'detail.sharpen', 'Sharpening', 0, 150, 1, null, 35), slider(P, 'detail.radius', 'Radius', 0.5, 3, 0.1, null, 1),
    slider(P, 'detail.masking', 'Masking', 0, 100, 1, null, 20), h('div', { class: 'subhead' }, 'Noise reduction'),
    slider(P, 'detail.nr_luma', 'Luminance', 0, 100), slider(P, 'detail.nr_color', 'Color', 0, 100, 1, null, 25)));
  box.append(panel('Effects', false,
    slider(P, 'vignette.amount', 'Vignette', -100, 100), slider(P, 'vignette.midpoint', 'Midpoint', 0, 100, 1, null, 50),
    slider(P, 'vignette.feather', 'Feather', 0, 100, 1, null, 60)));
}

const MASK_ICON = { subject: '🦅', support: '🪵', background: '🌫', depth_bg: '🏔', depth_fg: '🌿', radial: '◯', linear: '▤', brush: '🖌', luminance: '◐' };
function selMask() { return (P()?.masks || []).find(m => m.id === S.dev.selMask) || null; }
function buildMaskPanel(box, m) {
  const M = () => selMask();
  const head = h('div', { class: 'mask-head' }, h('span', {}, MASK_ICON[m.type]), h('b', { class: 'grow' }, m.name),
    h('button', { class: 'ghost small', onclick: () => selectMask(null) }, '✕ Done'));
  box.append(head);
  const shape = [];
  if (m.type === 'subject' || m.type === 'background') shape.push(slider(M, 'expand', 'Expand', -50, 50), slider(M, 'feather', 'Feather', 0, 100, 1, null, 50));
  if (m.type === 'depth_bg' || m.type === 'depth_fg' || m.type === 'support') shape.push(slider(M, 'feather', 'Depth transition', 0, 100, 1, null, 55));
  if (m.type === 'radial') shape.push(slider(M, 'feather', 'Feather', 0, 100, 1, null, 50), slider(M, 'geom.angle', 'Angle', -90, 90));
  if (m.type === 'brush') {
    shape.push(slider(() => BR, 'size', 'Brush size', 0.005, 0.2, 0.005, null, 0.04), slider(() => BR, 'feather', 'Brush feather', 0, 100, 1, null, 60),
      slider(() => BR, 'flow', 'Flow', 5, 100, 1, null, 100),
      h('label', { class: 'chk', style: 'margin:4px 0' }, h('input', { type: 'checkbox', onchange: e => BR.erase = e.target.checked, ...(BR.erase ? { checked: true } : {}) }), 'Erase'),
      h('div', { class: 'hint' }, 'Paint on the photo. Each stroke is saved non-destructively.'));
  }
  const refine = h('div', { class: 'row wrap', style: 'margin:6px 0' },
    h('label', { class: 'chk' }, h('input', { type: 'checkbox', ...(m.invert ? { checked: true } : {}), onchange: e => { M().invert = e.target.checked; commit(); scheduleRender(); refreshMaskOverlay(); } }), 'Invert'),
    h('span', { class: 'muted' }, 'Limit to'),
    (() => { const s = h('select', { onchange: e => { M().intersect = e.target.value || null; commit(); scheduleRender(); refreshMaskOverlay(); } }, h('option', { value: '' }, 'everything'), h('option', { value: 'subject' }, 'subject'), h('option', { value: 'support' }, 'perch/support'), h('option', { value: 'depth_bg' }, '3D depth background'), h('option', { value: 'depth_fg' }, '3D depth foreground'), h('option', { value: 'background' }, '2D background')); s.value = m.intersect || ''; return s; })());
  const lumChk = h('label', { class: 'chk' }, h('input', { type: 'checkbox', ...(m.range ? { checked: true } : {}), onchange: e => { M().range = e.target.checked ? { lo: 50, hi: 100, soft: 15 } : null; rebuildPanels(); commit(); scheduleRender(); refreshMaskOverlay(); } }), 'Luminance range');
  const lum = m.range ? [slider(M, 'range.lo', 'From', 0, 100), slider(M, 'range.hi', 'To', 0, 100, 1, null, 100), slider(M, 'range.soft', 'Smoothness', 1, 50, 1, null, 15)] : [];
  const hueChk = h('label', { class: 'chk' }, h('input', { type: 'checkbox', ...(m.hue_range ? { checked: true } : {}), onchange: e => { M().hue_range = e.target.checked ? { hue: 110, width: 40, min_sat: 0.12 } : null; rebuildPanels(); commit(); scheduleRender(); refreshMaskOverlay(); } }), 'Color range');
  const hue = m.hue_range ? [slider(M, 'hue_range.hue', 'Hue', 0, 360, 1, T_HUE), slider(M, 'hue_range.width', 'Width', 10, 120, 1, null, 40), slider(M, 'hue_range.min_sat', 'Min. saturation', 0.02, 0.6, 0.01, null, 0.12)] : [];
  box.append(panel('Mask shape', true, ...shape, refine, lumChk, ...lum, hueChk, ...hue, slider(M, 'opacity', 'Amount', 0, 100, 1, null, 100)));
  box.append(panel('Light', true, slider(M, 'adj.exposure', 'Exposure', -4, 4, 0.01), slider(M, 'adj.contrast', 'Contrast', -100, 100),
    slider(M, 'adj.highlights', 'Highlights', -100, 100), slider(M, 'adj.shadows', 'Shadows', -100, 100),
    slider(M, 'adj.whites', 'Whites', -100, 100), slider(M, 'adj.blacks', 'Blacks', -100, 100)));
  box.append(panel('Color', true, slider(M, 'adj.temp', 'Temp', -100, 100, 1, T_TEMP), slider(M, 'adj.tint', 'Tint', -100, 100, 1, T_TINT),
    slider(M, 'adj.saturation', 'Saturation', -100, 100), slider(M, 'adj.vibrance', 'Vibrance', -100, 100),
    slider(M, 'adj.hue_shift', 'Hue shift', -45, 45, 1, T_HUE),
    h('div', { class: 'subhead' }, 'Color tint'), slider(M, 'color.hue', 'Hue', 0, 360, 1, T_HUE), slider(M, 'color.amount', 'Amount', 0, 100)));
  box.append(panel('Effects', true, slider(M, 'adj.texture', 'Texture', -100, 100), slider(M, 'adj.clarity', 'Clarity', -100, 100),
    slider(M, 'adj.dehaze', 'Dehaze', -100, 100), slider(M, 'adj.sharpness', 'Sharpness', -100, 100), slider(M, 'adj.glow', 'Glow', 0, 100),
    slider(M, 'adj.noise', 'Noise reduction', 0, 100)));
}
function rebuildPanels() {
  refreshers = [];
  const box = $('#panels'); box.innerHTML = '';
  if (!P()) return;
  const m = selMask();
  if (m) buildMaskPanel(box, m); else buildGlobalPanels(box);
  if (S.dev.tool === 'crop') box.prepend(cropPanel());
}
function refreshAll() { refreshers.forEach(f => f()); }

/* ============================================================ DEVELOP: open / save / history */
function wildlifeOptions(prefix) {
  return { subject_mode: $('#' + prefix + '-subject').value, detect: $('#' + prefix + '-detect').checked, personalize: $('#' + prefix + '-taste').checked,
    compare: $('#' + prefix + '-compare').checked };
}
function setVersions(generated, alternatives) {
  S.dev.generated = generated;
  $('#restore-ai').classList.toggle('hidden', !generated);
  const options = $('#compare-options');
  options.replaceChildren();
  for (const v of alternatives || []) {
    options.append(h('button', {class: 'ghost small', onclick: () => {
      S.dev.autoBase = deep(v.params); $('#ae-str').disabled = false; $('#ae-str').value = 100; $('#ae-str-v').textContent = '100%';
      S.dev.P = deep(v.params); S.dev.selMask = null;
      S.dev.summary = {...(generated?.summary || {}), look_name: v.name};
      showNotes(S.dev.summary); rebuildPanels(); renderMaskList(); commit();
    }}, v.name));
  }
}
$('#restore-ai').onclick = () => {
  const g = S.dev.generated; if (!g) return;
  S.dev.P = deep(g.params); S.dev.summary = deep(g.summary); S.dev.selMask = null;
  S.dev.autoBase = deep(g.params); $('#ae-str').disabled = false; $('#ae-str').value = 100; $('#ae-str-v').textContent = '100%';
  showNotes(g.summary); rebuildPanels(); renderMaskList(); commit();
};
$$('#taste-actions button').forEach(button => button.onclick = async () => {
  const path = S.dev.path; if (!path) return;
  await saveNow();
  const action = button.dataset.action;
  await api('/api/feedback', {path, action});
  if (path === S.dev.path) $('#taste-state').textContent = action === 'forget' ? '' : action;
  toast(action === 'forget' ? 'Rating removed' : 'Saved locally for similar photos');
});
async function openDevelop(path, list) {
  if (S.dev.path) await saveNow();
  showView('develop');
  S.dev.P = null; S.dev.dirty = false; S.dev.path = path; if (list) S.dev.list = list;
  S.dev.selMask = null; S.dev.tool = null; S.dev.autoBase = null; S.dev.beforeKey = null;
  $('#dev-empty').classList.add('hidden');
  const r = await api(`/api/edit?path=${encodeURIComponent(path)}`);
  if (S.dev.path !== path) return;
  setVersions(r.generated, r.generated?.alternatives);
  $('#taste-state').textContent = r.feedback || '';
  S.dev.P = r.params; S.dev.defaults = r.defaults; S.dev.summary = r.auto; S.dev.exif = r.exif;
  S.dev.hist = [JSON.stringify(r.params)]; S.dev.hi = 0;
  const e = r.exif || {};
  $('#exif').textContent = [e.model, e.focal && `${e.focal}mm`, e.shutter, e.fnumber && `ƒ/${e.fnumber}`, e.iso && `ISO ${e.iso}`].filter(Boolean).join(' · ');
  $('#ae-str').disabled = true; $('#btn-refine').disabled = !(r.params.masks || []).length;
  showNotes(r.auto);
  rebuildPanels(); renderMaskList(); buildFilm();
  $('#img-after').removeAttribute('src');
  scheduleRender(false);
  if (S.dev.cmp !== 'off') loadBefore();
}
let saveTimer, saveQueue = Promise.resolve();
function saveNow() {
  clearTimeout(saveTimer);
  const {path, P, summary} = S.dev;
  if (!path || !P || !S.dev.dirty) return saveQueue;
  S.dev.dirty = false;
  const body = deep({path, params:P, auto:summary ?? null});
  saveQueue = saveQueue.catch(() => {}).then(() => api('/api/edit/save',body)).catch(e => {
    if (path === S.dev.path) S.dev.dirty = true;
    toast('Save failed: ' + e.message); throw e;
  });
  return saveQueue;
}
function autosave() {
  S.dev.dirty = true;
  clearTimeout(saveTimer); saveTimer = setTimeout(saveNow, 700);
}
function commit() {
  const s = JSON.stringify(S.dev.P);
  if (S.dev.hist[S.dev.hi] !== s) { S.dev.hist = S.dev.hist.slice(0, S.dev.hi + 1); S.dev.hist.push(s); S.dev.hi++; }
  autosave(); scheduleRender(false); renderMaskList();
}
function onParamInput(fast) { scheduleRender(fast); if (S.dev.overlay && selMask()) refreshMaskOverlay(); }
function undo(d) {
  const i = clamp(S.dev.hi + d, 0, S.dev.hist.length - 1); if (i === S.dev.hi) return;
  S.dev.hi = i; S.dev.P = JSON.parse(S.dev.hist[i]);
  if (!selMask()) S.dev.selMask = null;
  rebuildPanels(); renderMaskList(); autosave(); scheduleRender(false); drawOverlay();
}
$('#btn-undo').onclick = () => undo(-1); $('#btn-redo').onclick = () => undo(1);
$('#btn-reset').onclick = () => { S.dev.P = deep(S.dev.defaults); S.dev.selMask = null; S.dev.autoBase = null; S.dev.summary = null; showNotes(null); rebuildPanels(); commit(); drawOverlay(); };
$('#btn-export-one').onclick = async () => { await saveNow(); toast('Exporting full resolution…'); exportPaths([S.dev.path]); };

function buildFilm() {
  const f = $('#film'); f.innerHTML = '';
  for (const p of S.dev.list) {
    const d = h('div', { class: 'f' + (p === S.dev.path ? ' on' : ''), style: `background-image:url("${thumbUrl(p, 240)}")`, title: p.split('/').pop(), onclick: () => openDevelop(p) });
    f.append(d);
  }
  $('.f.on', f)?.scrollIntoView({ block: 'nearest', inline: 'center' });
}

/* ============================================================ DEVELOP: render */
const R = { inflight: false, pending: null, url: null, beforeUrl: null };
function viewCrop() { return S.dev.tool !== 'crop' && !selMask(); }
function fullSize() { const st = $('#stage').getBoundingClientRect(); return Math.round(clamp(Math.max(st.width, st.height * 1.5) * (window.devicePixelRatio || 1), 1000, 2600)); }
function scheduleRender(fast) {
  if (!S.dev.path) return;
  R.pending = (R.pending === 'full' || !fast) ? 'full' : 'fast';
  if (!R.inflight) doRender();
}
async function doRender() {
  const mode = R.pending; R.pending = null; R.inflight = true;
  $('#spin').classList.remove('hidden');
  const path = S.dev.path;
  try {
    const t = performance.now();
    const res = await fetch('/api/render', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ path, params: S.dev.P, size: mode === 'fast' ? 1100 : fullSize(), crop: viewCrop() }) });
    if (!res.ok) throw new Error((await res.json()).detail);
    const blob = await res.blob();
    if (path === S.dev.path) {
      const url = URL.createObjectURL(blob);
      const img = $('#img-after');
      await new Promise(r => { img.onload = r; img.onerror = r; img.src = url; });
      if (R.url) URL.revokeObjectURL(R.url); R.url = url;
      $('#render-ms').textContent = `${res.headers.get('X-Render-Ms')} ms render · ${Math.round(performance.now() - t)} ms total`;
      if (mode === 'full') drawHist(img);
      drawOverlay();
      if (S.dev.cmp !== 'off') loadBefore();
    }
  } catch (e) { toast('Render failed: ' + e.message); }
  R.inflight = false; $('#spin').classList.add('hidden');
  if (R.pending) doRender();
}
async function loadBefore() {
  const crop = viewCrop();
  const key = `${S.dev.path}|${crop}|${JSON.stringify(S.dev.P.crop)}`;
  if (S.dev.beforeKey === key) return;
  S.dev.beforeKey = key;
  const params = deep(S.dev.defaults); params.crop = S.dev.P.crop;
  const blob = await api('/api/render', { path: S.dev.path, params, size: fullSize(), crop });
  if (S.dev.beforeKey !== key) return;
  const url = URL.createObjectURL(blob);
  const img = $('#img-before');
  await new Promise(r => { img.onload = r; img.onerror = r; img.src = url; });
  if (R.beforeUrl) URL.revokeObjectURL(R.beforeUrl);
  R.beforeUrl = url;
  layoutCompare();
}
function drawHist(img) {
  const c = $('#hist'), ctx = c.getContext('2d');
  const oc = document.createElement('canvas'); const w = 320, hh = Math.round(320 * img.naturalHeight / img.naturalWidth);
  oc.width = w; oc.height = hh; const o = oc.getContext('2d'); o.drawImage(img, 0, 0, w, hh);
  const d = o.getImageData(0, 0, w, hh).data; const bins = [new Float32Array(256), new Float32Array(256), new Float32Array(256)];
  for (let i = 0; i < d.length; i += 4) { bins[0][d[i]]++; bins[1][d[i + 1]]++; bins[2][d[i + 2]]++; }
  const mx = Math.max(...bins.flatMap(b => [...b.slice(2, 254)])) || 1;
  ctx.clearRect(0, 0, c.width, c.height); ctx.globalCompositeOperation = 'lighter';
  const cols = ['rgba(235,70,70,.75)', 'rgba(70,210,90,.7)', 'rgba(70,120,255,.8)'];
  bins.forEach((b, ch) => {
    ctx.fillStyle = cols[ch]; ctx.beginPath(); ctx.moveTo(0, c.height);
    for (let i = 0; i < 256; i++) ctx.lineTo(i / 255 * c.width, c.height - Math.min(1, b[i] / mx) * (c.height - 6));
    ctx.lineTo(c.width, c.height); ctx.fill();
  });
  ctx.globalCompositeOperation = 'source-over';
  const n = d.length / 4, clipHi = (bins[0][255] + bins[1][255] + bins[2][255]) / n, clipLo = (bins[0][0] + bins[1][0] + bins[2][0]) / n;
  ctx.fillStyle = clipHi > 0.004 ? '#ff6b6b' : '#444'; ctx.fillRect(c.width - 14, 4, 10, 10);
  ctx.fillStyle = clipLo > 0.004 ? '#6b9bff' : '#444'; ctx.fillRect(4, 4, 10, 10);
}
window.addEventListener('resize', debounce(() => { if (S.dev.path) { scheduleRender(false); drawOverlay(); layoutCompare(); } }, 250));

/* ============================================================ DEVELOP: compare */
$$('#cmp button').forEach(b => b.onclick = () => setCompare(b.dataset.c));
function setCompare(c) {
  S.dev.cmp = c; $$('#cmp button').forEach(x => x.classList.toggle('on', x.dataset.c === c));
  if (c !== 'off') loadBefore();
  layoutCompare();
}
function imgRect() {
  const img = $('#img-after'), st = $('#stage').getBoundingClientRect(), r = img.getBoundingClientRect();
  return { x: r.left - st.left, y: r.top - st.top, w: r.width, h: r.height };
}
function layoutCompare() {
  const c = S.dev.cmp, lb = $('#ly-before'), sp = $('#split');
  lb.classList.toggle('hidden', c === 'off');
  sp.classList.toggle('hidden', c !== 'split');
  $('#tag-before').classList.toggle('hidden', c === 'off'); $('#tag-after').classList.toggle('hidden', c !== 'split');
  if (c === 'before') { lb.style.clipPath = 'none'; return; }
  if (c === 'split') {
    const r = imgRect(); const x = r.x + r.w * S.dev.split;
    sp.style.left = (x - 1) + 'px';
    const st = $('#stage').getBoundingClientRect();
    lb.style.clipPath = `inset(0 ${Math.max(0, st.width - x - 18)}px 0 0)`;
  }
}
$('#split').onpointerdown = e => {
  e.preventDefault();
  const mv = ev => { const r = imgRect(), st = $('#stage').getBoundingClientRect(); S.dev.split = clamp((ev.clientX - st.left - r.x) / r.w, 0, 1); layoutCompare(); };
  const up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); };
  addEventListener('pointermove', mv); addEventListener('pointerup', up);
};

/* ============================================================ DEVELOP: masks */
function renderMaskList() {
  const box = $('#mask-list'); box.innerHTML = '';
  for (const m of (P()?.masks || [])) {
    const on = m.id === S.dev.selMask;
    const nAdj = Object.values(m.adj || {}).filter(v => v).length + (m.color?.amount ? 1 : 0);
    box.append(h('div', { class: 'mask-item' + (on ? ' on' : ''), onclick: () => selectMask(on ? null : m.id), onmouseenter: () => { if (!S.dev.overlay) showMaskOverlay(m); }, onmouseleave: () => { if (!S.dev.overlay) hideMaskOverlay(); } },
      h('span', { class: 'ic' }, MASK_ICON[m.type]), h('span', { class: 'nm' }, m.name), h('span', { class: 'muted small' }, nAdj ? `${nAdj} adj` : ''),
      h('button', { class: 'ghost', title: m.enabled === false ? 'Show' : 'Hide', onclick: e => { e.stopPropagation(); m.enabled = m.enabled === false; commit(); } }, m.enabled === false ? '◌' : '●'),
      h('button', { class: 'ghost', title: 'Delete', onclick: e => { e.stopPropagation(); P().masks = P().masks.filter(x => x !== m); if (S.dev.selMask === m.id) selectMask(null); commit(); } }, '🗑')));
  }
  if (!(P()?.masks || []).length) box.append(h('div', { class: 'hint', style: 'margin-bottom:6px' }, 'No masks yet. ✨ Auto edit creates subject, background, light and eye masks for you.'));
}
function selectMask(id) {
  const prevGeom = !viewCrop();
  S.dev.selMask = id; if (id && S.dev.tool === 'crop') S.dev.tool = null;
  rebuildPanels(); renderMaskList();
  $('#stage').classList.toggle('brush', selMask()?.type === 'brush');
  if (prevGeom !== !viewCrop()) scheduleRender(false);
  if (S.dev.overlay && selMask()) refreshMaskOverlay(); else hideMaskOverlay();
  if (S.dev.overlay && selMask()) showMaskOverlay(selMask());
  drawOverlay();
}
$$('.mask-add button').forEach(b => b.onclick = () => {
  if (!P()) return;
  const t = b.dataset.add, id = 'm' + Math.random().toString(36).slice(2, 8);
  const m = { id, name: { subject: 'Subject', support: 'Perch / Support', background: 'Background', depth_bg: '3D Depth BG', depth_fg: '3D Depth FG', radial: 'Radial', linear: 'Linear gradient', brush: 'Brush', luminance: 'Luminance range' }[t],
    type: t, enabled: true, invert: false, opacity: 100, feather: t === 'radial' ? 70 : (t === 'depth_bg' || t === 'depth_fg' || t === 'support') ? 55 : 50, expand: 0, intersect: null, range: null, adj: {}, color: null };
  if (t === 'radial') m.geom = { cx: 0.5, cy: 0.45, rx: 0.22, ry: 0.3, angle: 0 };
  if (t === 'linear') m.geom = { x1: 0.5, y1: 0.0, x2: 0.5, y2: 0.35 };
  if (t === 'brush') m.geom = { strokes: [] };
  if (t === 'luminance') m.range = { lo: 60, hi: 100, soft: 15 };
  P().masks.push(m); commit(); selectMask(id);
  S.dev.overlay = true; showMaskOverlay(m);
});
const refreshMaskOverlay = debounce(() => { const m = selMask(); if (m && S.dev.overlay) showMaskOverlay(m); }, 120);
let maskSeq = 0;
async function showMaskOverlay(m) {
  if (!S.dev.path) return;
  const seq = ++maskSeq;
  const blob = await api('/api/mask', { path: S.dev.path, mask: m, animals: P()._animals, size: 900 });
  if (seq !== maskSeq) return;
  const img = $('#img-mask'); const old = img.src; img.src = URL.createObjectURL(blob); if (old) URL.revokeObjectURL(old);
  $('#ly-mask').classList.toggle('hidden', !!P().crop && viewCrop());
}
function hideMaskOverlay() { maskSeq++; $('#ly-mask').classList.add('hidden'); }

/* ============================================================ DEVELOP: on-image overlay (handles) */
// drag helper: listeners live on window so the SVG can be redrawn mid-drag
function dragWin(move, end) {
  const mv = ev => move(ev);
  const up = ev => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); end && end(ev); };
  addEventListener('pointermove', mv); addEventListener('pointerup', up);
}
const BR = { size: 0.04, feather: 60, flow: 100, erase: false };
const SVGNS = 'http://www.w3.org/2000/svg';
const sv = (tag, a = {}) => { const e = document.createElementNS(SVGNS, tag); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
function drawOverlay() {
  const svg = $('#ovl'); svg.innerHTML = '';
  if (!S.dev.path || !$('#img-after').src) return;
  const r = imgRect();
  const m = selMask();
  const X = x => r.x + x * r.w, Y = y => r.y + y * r.h;
  const handle = (cx, cy, onDrag, cur = 'grab') => {
    const c = sv('circle', { cx, cy, r: 7, fill: '#fff', stroke: '#000', 'stroke-width': 1.5, class: 'h', style: `cursor:${cur}` });
    c.onpointerdown = e => {
      e.preventDefault(); e.stopPropagation();
      const st = $('#stage').getBoundingClientRect();
      dragWin(ev => { onDrag((ev.clientX - st.left - r.x) / r.w, (ev.clientY - st.top - r.y) / r.h, ev); drawOverlay(); if (S.dev.tool !== 'crop') onParamInput(true); },
        () => { commit(); refreshMaskOverlay(); });
    };
    svg.append(c); return c;
  };
  if (S.dev.tool === 'crop') return drawCrop(svg, r, X, Y, handle);
  if (!m || !m.geom) return;
  if (m.type === 'radial') {
    const g = m.geom, ang = g.angle || 0, rad = ang * Math.PI / 180;
    const cx = X(g.cx), cy = Y(g.cy), rx = g.rx * r.w, ry = g.ry * r.h;
    svg.append(sv('ellipse', { cx, cy, rx, ry, transform: `rotate(${ang} ${cx} ${cy})`, fill: 'none', stroke: '#fff', 'stroke-width': 1.5, 'stroke-dasharray': '5 4' }));
    const inner = 1 - Math.max(0.02, (m.feather ?? 50) / 100);
    svg.append(sv('ellipse', { cx, cy, rx: rx * inner, ry: ry * inner, transform: `rotate(${ang} ${cx} ${cy})`, fill: 'none', stroke: '#fff8', 'stroke-width': 1 }));
    handle(cx, cy, (x, y) => { g.cx = clamp(x, -0.2, 1.2); g.cy = clamp(y, -0.2, 1.2); }, 'move');
    handle(cx + Math.cos(rad) * rx, cy + Math.sin(rad) * rx, (x, y) => { const dx = (x - g.cx) * r.w, dy = (y - g.cy) * r.h; g.rx = Math.max(0.01, (dx * Math.cos(rad) + dy * Math.sin(rad)) / r.w); }, 'ew-resize');
    handle(cx - Math.sin(rad) * ry, cy + Math.cos(rad) * ry, (x, y) => { const dx = (x - g.cx) * r.w, dy = (y - g.cy) * r.h; g.ry = Math.max(0.01, (-dx * Math.sin(rad) + dy * Math.cos(rad)) / r.h); }, 'ns-resize');
  } else if (m.type === 'linear') {
    const g = m.geom;
    const x1 = X(g.x1), y1 = Y(g.y1), x2 = X(g.x2), y2 = Y(g.y2);
    const dx = x2 - x1, dy = y2 - y1, L = Math.hypot(dx, dy) || 1, px = -dy / L * 2000, py = dx / L * 2000;
    for (const [ax, ay, op] of [[x1, y1, 1], [x2, y2, 0.5]]) svg.append(sv('line', { x1: ax - px, y1: ay - py, x2: ax + px, y2: ay + py, stroke: `rgba(255,255,255,${op})`, 'stroke-width': 1.5, 'stroke-dasharray': '6 5' }));
    svg.append(sv('line', { x1, y1, x2, y2, stroke: '#fff', 'stroke-width': 1 }));
    handle(x1, y1, (x, y) => { g.x1 = x; g.y1 = y; });
    handle(x2, y2, (x, y) => { g.x2 = x; g.y2 = y; });
    const mid = handle((x1 + x2) / 2, (y1 + y2) / 2, (x, y) => { const cx = (g.x1 + g.x2) / 2, cy = (g.y1 + g.y2) / 2; g.x1 += x - cx; g.x2 += x - cx; g.y1 += y - cy; g.y2 += y - cy; }, 'move');
    mid.setAttribute('r', 5);
  } else if (m.type === 'brush') {
    for (const s of m.geom.strokes) {
      if (s.pts.length) svg.append(sv('polyline', { points: s.pts.map(p => `${X(p[0])},${Y(p[1])}`).join(' '), fill: 'none', stroke: s.erase ? '#f66a' : '#fff6', 'stroke-width': Math.max(2, s.size * r.w * 2), 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
    }
  }
}
// brush painting
$('#stage').addEventListener('pointerdown', e => {
  const m = selMask(); if (!m || m.type !== 'brush' || e.button !== 0) return;
  const st = $('#stage').getBoundingClientRect(), r = imgRect();
  const pt = ev => [(ev.clientX - st.left - r.x) / r.w, (ev.clientY - st.top - r.y) / r.h];
  const stroke = { pts: [pt(e)], size: BR.size, feather: BR.feather, flow: BR.flow, erase: BR.erase };
  m.geom.strokes.push(stroke); drawOverlay();
  const mv = ev => { stroke.pts.push(pt(ev).map(v => +v.toFixed(4))); drawOverlay(); };
  const up = () => { removeEventListener('pointermove', mv); removeEventListener('pointerup', up); commit(); refreshMaskOverlay(); };
  addEventListener('pointermove', mv); addEventListener('pointerup', up);
});
$('#stage').addEventListener('pointermove', e => {
  const m = selMask(); const svg = $('#ovl'); svg.querySelector('.bc')?.remove();
  if (!m || m.type !== 'brush') return;
  const st = $('#stage').getBoundingClientRect(), r = imgRect();
  svg.append(sv('circle', { class: 'bc', cx: e.clientX - st.left, cy: e.clientY - st.top, r: BR.size * r.w, fill: 'none', stroke: BR.erase ? '#f66' : '#fff', 'stroke-width': 1.2 }));
});

/* ============================================================ DEVELOP: crop */
const ASPECTS = { original: null, '3:2': 1.5, '4:5': 0.8, '1:1': 1, '16:9': 16 / 9, '2:3': 2 / 3, free: 0 };
let cropAspect = 'original';
function imgAspect() { const i = $('#img-after'); return i.naturalWidth / i.naturalHeight; }
function cropPanel() {
  const sel = h('select', { onchange: e => { cropAspect = e.target.value; enforceAspect(); drawOverlay(); commit(); } }, ...Object.keys(ASPECTS).map(k => h('option', { value: k }, k === 'original' ? 'Original ratio' : k === 'free' ? 'Free' : k)));
  sel.value = cropAspect;
  const ensure = () => { if (!P().crop) P().crop = { x: 0, y: 0, w: 1, h: 1, angle: 0 }; return P().crop; };
  return panel('Crop & straighten', true,
    h('div', { class: 'row', style: 'margin-bottom:6px' }, sel,
      h('button', { onclick: async () => {
        const facing = S.dev.summary?.facing;
        const r = await api('/api/auto/crop', { subject_mode: $('#ae-subject').value, path: S.dev.path, animals:P()._animals, facing, aspect: ASPECTS[cropAspect] ? ASPECTS[cropAspect] : null });
        if (r.crop) { P().crop = r.crop; commit(); drawOverlay(); toast(`Composed for a subject facing ${r.facing}`); } else toast('Subject already well framed');
      } }, '✨ Auto'),
      h('button', { class: 'ghost', onclick: () => { P().crop = null; commit(); drawOverlay(); } }, 'Clear')),
    slider(() => ensure(), 'angle', 'Straighten', -15, 15, 0.1),
    h('button', { class: 'primary', style: 'width:100%;margin-top:6px', onclick: () => toggleCrop(false) }, 'Done'));
}
function enforceAspect() {
  const c = P().crop; const a = ASPECTS[cropAspect]; if (!c) return;
  const ratio = cropAspect === 'original' ? 1 : a; if (!ratio) return;
  const ia = imgAspect(); // crop px aspect = c.w*W / (c.h*H) = c.w/c.h*ia
  const want = cropAspect === 'original' ? ia : ratio;
  const cx = c.x + c.w / 2, cy = c.y + c.h / 2;
  let w = c.w, hh = w * ia / want;
  if (hh > 1) { hh = 1; w = hh * want / ia; }
  c.w = w; c.h = hh; c.x = clamp(cx - w / 2, 0, 1 - w); c.y = clamp(cy - hh / 2, 0, 1 - hh);
}
function drawCrop(svg, r, X, Y, handle) {
  if (!P().crop) P().crop = { x: 0, y: 0, w: 1, h: 1, angle: 0 };
  const c = P().crop;
  const x0 = X(c.x), y0 = Y(c.y), x1 = X(c.x + c.w), y1 = Y(c.y + c.h);
  svg.append(sv('path', { d: `M${r.x},${r.y}h${r.w}v${r.h}h${-r.w}z M${x0},${y0}v${y1 - y0}h${x1 - x0}v${y0 - y1}z`, fill: 'rgba(0,0,0,.6)', 'fill-rule': 'evenodd' }));
  svg.append(sv('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: 'none', stroke: '#fff', 'stroke-width': 1.5 }));
  for (const t of [1 / 3, 2 / 3]) {
    svg.append(sv('line', { x1: x0 + (x1 - x0) * t, y1: y0, x2: x0 + (x1 - x0) * t, y2: y1, stroke: '#fff6' }));
    svg.append(sv('line', { x1: x0, y1: y0 + (y1 - y0) * t, x2: x1, y2: y0 + (y1 - y0) * t, stroke: '#fff6' }));
  }
  const mover = sv('rect', { x: x0, y: y0, width: x1 - x0, height: y1 - y0, fill: 'transparent', class: 'h', style: 'cursor:move' });
  mover.onpointerdown = e => {
    e.preventDefault();
    const sx = e.clientX, sy = e.clientY, ox = c.x, oy = c.y;
    dragWin(ev => { c.x = clamp(ox + (ev.clientX - sx) / r.w, 0, 1 - c.w); c.y = clamp(oy + (ev.clientY - sy) / r.h, 0, 1 - c.h); drawOverlay(); }, () => commit());
  };
  svg.append(mover);
  const ia = r.w / r.h;
  const ratio = cropAspect === 'original' ? ia : ASPECTS[cropAspect];
  for (const [cxs, cys] of [[0, 0], [1, 0], [0, 1], [1, 1]]) {
    handle(cxs ? x1 : x0, cys ? y1 : y0, (x, y) => {
      const ax = cxs ? c.x : c.x + c.w, ay = cys ? c.y : c.y + c.h; // anchor = opposite corner
      let w = Math.abs(clamp(x, 0, 1) - ax), hh = Math.abs(clamp(y, 0, 1) - ay);
      if (ratio) { const hFromW = w * ia / ratio; if (hFromW > hh) hh = hFromW; else w = hh * ratio / ia; }
      w = Math.max(0.05, Math.min(w, cxs ? 1 - ax : ax)); hh = Math.max(0.05, Math.min(hh, cys ? 1 - ay : ay));
      if (ratio) { const w2 = hh * ratio / ia; if (w2 < w) w = w2; else hh = w * ia / ratio; }
      c.w = w; c.h = hh; c.x = cxs ? ax : ax - w; c.y = cys ? ay : ay - hh;
    }, 'nwse-resize');
  }
}
function toggleCrop(on = S.dev.tool !== 'crop') {
  if (!S.dev.path) return;
  S.dev.tool = on ? 'crop' : null;
  if (on) { S.dev.selMask = null; renderMaskList(); hideMaskOverlay(); }
  if (!on && P().crop && P().crop.w > 0.995 && P().crop.h > 0.995 && !P().crop.angle) P().crop = null;
  $('#btn-crop').classList.toggle('primary', on);
  rebuildPanels(); scheduleRender(false); drawOverlay(); if (!on) commit();
}
$('#btn-crop').onclick = () => toggleCrop();

/* ============================================================ DEVELOP: AI auto edit */
const LOOK_SHORT = {
  auto: '✨ Auto', signature: 'Signature', natural: 'Natural', moody: 'Moody',
  golden: 'Golden', high_key: 'High Key', low_key: 'Low Key', cinematic: 'Cinematic', bw: 'B&W',
};
function buildLooks() {
  const box = $('#looks'); box.innerHTML = '';
  const looks = { auto: 'Auto (photo-adaptive)', ...S.status.looks };
  for (const [k, v] of Object.entries(looks)) {
    box.append(h('button', {
      class: k === S.dev.look ? 'on' : '',
      title: v,
      onclick: () => { S.dev.look = k; buildLooks(); },
    }, LOOK_SHORT[k] || v));
  }
}
$$('#warmth button').forEach(b => b.onclick = () => { S.dev.warmth = b.dataset.w; $$('#warmth button').forEach(x => x.classList.toggle('on', x === b)); });
function showNotes(s) {
  const n = $('#ae-notes'); n.innerHTML = '';
  if (!s) return;
  const pills = h('div', { class: 'note-pills' });
  if (s.look_name) pills.append(h('span', { class: 'note-pill acc' }, s.look_name));
  if (s.engine && s.engine !== 'off' && s.engine !== 'none') {
    pills.append(h('span', { class: 'note-pill' }, `${PROV_LABEL[s.engine] || s.engine}${s.architect_model ? ` · ${s.architect_model}` : ''}`));
  }
  if (s.warmth && s.warmth !== 'neutral') pills.append(h('span', { class: 'note-pill' }, s.warmth));
  if (s.depth_confidence != null) pills.append(h('span', { class: 'note-pill' }, `3D depth ${Math.round(s.depth_confidence * 100)}%`));
  if (pills.children.length) n.append(pills);
  if (s.depth_confidence != null && s.engine && !['claude', 'codex', 'gemini'].includes(s.engine)) {
    n.append(h('div', { class: 'muted', style: 'color:#e0a070' }, s.engine === 'gemma' ? `ℹ Local AI (${s.architect_model || 'Ollama'}) directed the scene + 3D depth engine.` : 'ℹ Algorithmic 3D depth engine edit.'));
  }
  if (s.subject) n.append(h('div', {}, `🔎 ${s.subject}${s.facing && s.facing !== 'unknown' ? `, facing ${s.facing}` : ''}${s.light_from ? `, light from ${s.light_from}` : ''}${s.keeper ? ` · keeper ${s.keeper}/10` : ''}`));
  else if (s.facing && s.facing !== 'unknown') n.append(h('div', {}, `🔎 Subject facing ${s.facing}`));
  const scene = [s.light_quality && `${s.light_quality.replace('_', ' ')} light`, s.background_type && `${s.background_type.replace('_', ' ')} background`, s.intensity && `${s.intensity} edit`, s.catchlight === true ? 'catchlight ✓' : null].filter(Boolean);
  if (scene.length) n.append(h('div', { class: 'muted' }, '🎬 ' + scene.join(' · ')));
  if (s.inspection?.status) n.append(h('div', {class:'muted'}, 'Native detail · ' + s.inspection.status));
  if (s.ai_notes) n.append(h('div', { class: 'muted' }, `“${s.ai_notes}”`));
  if (s.masks?.length) n.append(h('div', { class: 'muted' }, '🎭 Masks: ' + s.masks.map(x => x.replace(' ✨', '')).join(' · ')));
  for (const t of s.notes || []) n.append(h('div', { class: 'muted' }, '• ' + t));
  if (s.review?.critique && !s.critique) {
    const rLbl = s.review.provider ? `${PROV_LABEL[s.review.provider] || s.review.provider}${s.review.model ? ` (${s.review.model})` : ''}` : 'Reviewer';
    n.append(h('div', {}, `🔁 ${rLbl}: `, h('span', { class: 'muted' }, s.review.critique)));
  }
  if (s.critique) n.append(h('div', {}, '🔁 ', h('span', { class: 'muted' }, s.critique)));
  if (s.issues?.length) n.append(h('div', { class: 'muted' }, '⚠︎ fixed: ' + s.issues.join(', ')));
  if (s.ai_error) n.append(h('div', { class: 'muted', style: 'color:#e0a070' }, `AI fallback (${s.ai_error.slice(0, 140)})`));
}
$('#btn-auto').onclick = async () => {
  if (!S.dev.path) return;
  const b = $('#btn-auto'); b.disabled = true;
  const eng = $('#ae-engine').value;
  const mod = $('#ae-model')?.value || null;
  const revEng = $('#ae-rev-engine')?.value || 'same';
  const revMod = $('#ae-rev-model')?.value || null;
  const doExport = $('#ae-export')?.checked ?? true;
  b.textContent = eng === 'off' ? (doExport ? 'Editing & exporting…' : 'Editing…') : `Architecting (${eng}${mod ? ' · ' + mod : ''})…`;
  try {
    const path = S.dev.path;
    await saveNow();
    const r = await api('/api/autoedit', {
      path, look: S.dev.look, warmth: S.dev.warmth,
      engine: eng, architect_model: mod, reviewer_engine: revEng, reviewer_model: revMod,
      ...wildlifeOptions('ae'), crop: $('#ae-crop').checked,
      auto_export: doExport,
      export_long_edge: +($('#x-size')?.value || 0),
      export_quality: +($('#x-q')?.value || 92),
    });
    if (path !== S.dev.path) { b.disabled = false; b.textContent = '✨ Auto edit'; return; }
    setVersions({params: deep(r.params),summary:deep(r.summary)},r.alternatives);
    S.dev.P = r.params; S.dev.autoBase = deep(r.params); S.dev.summary = r.summary;
    $('#ae-str').value = 100; $('#ae-str-v').textContent = '100%'; $('#ae-str').disabled = false; $('#btn-refine').disabled = false;
    S.dev.selMask = null; S.dev.tool = null; $('#btn-crop').classList.remove('primary');
    showNotes(r.summary); rebuildPanels(); commit(); drawOverlay();
    if (S.dev.cmp === 'off') setCompare('split');
    if (r.exported) toast(`Saved & exported → ${r.exported.split('/').slice(-2).join('/')}`, 6000, { label: 'Show in Finder', fn: () => api('/api/reveal', { path: r.exported }) });
    loadStatus();
  } catch (e) { toast('Auto edit failed: ' + e.message); loadStatus(); }
  b.disabled = false; b.textContent = '✨ Auto edit';
};
$('#ae-str').oninput = e => $('#ae-str-v').textContent = e.target.value + '%';
$('#ae-str').onchange = async e => {
  if (!S.dev.autoBase) return;
  const base = S.dev.autoBase;
  const r = await api('/api/autoedit/scale', { params: base, k: e.target.value / 100 });
  if (base !== S.dev.autoBase) return;
  r.params.crop = S.dev.P.crop;
  S.dev.P = r.params; rebuildPanels(); commit();
};
$('#btn-refine').onclick = async () => {
  let revEng = $('#ae-rev-engine')?.value || 'same';
  let revMod = $('#ae-rev-model')?.value || null;
  if (revEng === 'off') {
    toast('Reviewer is set to Off — choose a Reviewer provider to run AI critique', 4500);
    return;
  }
  if (revEng === 'same') {
    revEng = $('#ae-engine').value;
    revMod = $('#ae-model')?.value || null;
    if (revEng === 'off') {
      toast('Both Architect and Reviewer are Off — choose a provider to run AI critique', 4500);
      return;
    }
  }
  const b = $('#btn-refine'); b.disabled = true; b.textContent = '🔁 AI is critiquing…';
  try {
    const path = S.dev.path;
    const r = await api('/api/autoedit/refine', { path, params: S.dev.P, engine: revEng, model: revMod });
    if (path !== S.dev.path) { b.disabled=false; b.textContent='🔁 Refine with AI critique'; return; }
    S.dev.P = r.params; S.dev.autoBase = deep(r.params);
    S.dev.summary = { ...(S.dev.summary || {}), critique: r.summary.critique, issues: r.summary.issues, ai_error: r.summary.ai_error };
    showNotes(S.dev.summary); rebuildPanels(); commit();
    toast(r.summary.critique ? `AI: ${r.summary.critique}` : (r.summary.ai_error || 'No AI available for critique'), 6000);
  } catch (e) { toast('Refine failed: ' + e.message); }
  b.disabled = false; b.textContent = '🔁 Refine with AI critique';
};

/* ============================================================ keyboard */
let beforeHeld = false;
document.addEventListener('keydown', e => {
  if ($('#setup').open) return;
  if (e.target.matches('input[type=text],input[type=number],select,textarea')) return;
  if (e.key === 'Escape' && !$('#settings').classList.contains('hidden')) { toggleSettings(false); return; }
  if (!$('#loupe').classList.contains('hidden')) {
    if (e.key === 'Escape') closeLoupe();
    else if (e.key === 'ArrowRight') loupeStep(1); else if (e.key === 'ArrowLeft') loupeStep(-1);
    else if (e.key.toLowerCase() === 'p') $('#lp-pick').click(); else if (e.key.toLowerCase() === 'x') $('#lp-rej').click();
    else if (e.key.toLowerCase() === 'f') { $('#lp-focus').checked = !$('#lp-focus').checked; $('#lp-focus').onchange(); }
    return;
  }
  if (e.key === ' ' && !$('#view-import').classList.contains('hidden') && hoverId && S.imp.byId[hoverId]) { e.preventDefault(); openLoupe(hoverId); return; }
  if ($('#view-develop').classList.contains('hidden')) return;
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(e.shiftKey ? 1 : -1); return; }
  if (e.key === '\\' && !beforeHeld) { beforeHeld = S.dev.cmp; setCompare('before'); }
  else if (e.key.toLowerCase() === 'o') { S.dev.overlay = !S.dev.overlay; const m = selMask(); S.dev.overlay && m ? showMaskOverlay(m) : hideMaskOverlay(); }
  else if (e.key.toLowerCase() === 'c') toggleCrop();
  else if (e.key === 'Escape') { if (S.dev.tool) toggleCrop(false); else selectMask(null); }
  else if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
    const i = S.dev.list.indexOf(S.dev.path), n = S.dev.list[i + (e.key === 'ArrowRight' ? 1 : -1)];
    if (n) openDevelop(n);
  }
});
document.addEventListener('keyup', e => { if (e.key === '\\' && beforeHeld) { setCompare(beforeHeld === 'before' ? 'off' : beforeHeld); beforeHeld = false; } });

/* ============================================================ boot */

setInterval(() => { if (S.settings.onboarded && !$('#setup').open && $('#view-import').classList.contains('hidden') === false && !S.imp.root) loadSources(); }, 5000);

const subjectNames = {auto:'Auto · mixed', bird:'Birds', animal:'Animals & pets', portrait:'People · portrait', landscape:'Landscape'};
for (const id of ['setup-mode','imp-subject','ae-subject','b-subject']) {
  for (const [value,name] of Object.entries(subjectNames)) $('#'+id).append(h('option',{value},name));
}
function applySetup() {
  for (const id of ['imp','ae','b']) $('#'+id+'-subject').value = S.settings.subject_mode;
  $('#setup-camera').value = S.settings.camera;
  $('#camera-hint').textContent = $('#setup-camera').selectedOptions[0].textContent + ' · Change in Setup';
}
function showTools() {
  const a = S.status.ai, g = a.gemma, target = $('#setup-tools');
  const found = value => value ? 'Installed' : 'Not found';
  const tools = [
    ['Claude Code',found(a.claude.installed),'https://code.claude.com/docs/en/setup','Install the CLI, run claude and sign in.'],
    ['Codex',found(a.codex.installed),'https://developers.openai.com/codex/cli/','Install the CLI, run codex and sign in.'],
    ['Antigravity',a.agy ? 'Installed' : a.gemini.installed ? 'API key only' : 'Not found','https://antigravity.google/docs/getting-started/?tab=cli','Install the CLI, run agy and sign in with Google.'],
    ['Ollama', g.ok ? 'Model available' : g.running ? 'Model missing' : g.installed ? 'Stopped' : 'Not found','https://ollama.com/download/mac',
      'Open Ollama, then run ollama pull '+S.settings.gemma_model+' in Terminal. Allow several GB for the model.']
  ];
  target.replaceChildren(...tools.map(([label,state,url,help]) => h('div', {class:'setup-tool'},
    h('a',{href:url,target:'_blank',rel:'noopener noreferrer'},label+' ↗'),
    h('span',{class:['Installed','Model available'].includes(state)?'found':''},state),h('div',{},help))));
  const missing = [['subject masks','segmenter'],['depth','depth'],['face detection','faces']].filter(([,k])=>!S.status[k]).map(([name])=>name);
  $('#setup-models').textContent = missing.length ? 'Missing local models for '+missing.join(', ')+'. Install them in the launcher for best results.' : 'Local models installed for subject masks, depth and faces.';
  $('#setup-privacy').textContent = 'Installation checks do not verify sign-in. Choose and test providers in ⚙ Settings. Cloud providers receive previews and may charge for usage. '+(S.settings.onboarded?'Existing AI choices are preserved.':'New installations start with AI providers off.');
}
function openSetup() {
  $('#setup-mode').value = S.settings.subject_mode;
  $('#setup-camera').value = S.settings.camera;
  showTools();
  $('#setup').showModal();
}
$('#btn-setup').onclick = openSetup;
$('#setup').oncancel = e => { if (!S.settings.onboarded) e.preventDefault(); };
$('#check-tools').onclick = async e => {
  const button=e.currentTarget;
  button.disabled=true;
  try { await loadStatus(); showTools(); }
  catch (err) { $('#setup-error').textContent=err.message; }
  finally { button.disabled=false; }
};
$('#setup-save').onclick = async e => {
  const button=e.currentTarget;
  button.disabled=true;
  try {
    const camera=$('#setup-camera').value, changed=camera!==S.settings.camera;
    S.settings=await api('/api/settings',{camera,subject_mode:$('#setup-mode').value,onboarded:true});
    applySetup();
    $('#setup').close();
    if (changed && S.imp.root) toast('Scan again to apply the camera filter. Your current picks are unchanged.');
    await loadSources();
  } catch(err) { $('#setup-error').textContent=err.message; }
  finally { button.disabled=false; }
};
loadStatus().then(() => {
  applySetup();
  if (!S.settings.onboarded) openSetup();
  else return loadSources();
}).catch(e => toast('Startup failed. '+e.message,10000));
