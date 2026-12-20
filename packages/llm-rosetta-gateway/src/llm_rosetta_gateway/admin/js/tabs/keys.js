import { S } from '../core/state.js';
import { filteredEmptyRowHtml } from '../core/empty.js';
import { t } from '../core/i18n.js';
import { api, showToast, closeModal, openModal, esc, fmtTokens, confirmDialog, withBusyButton } from '../core/utils.js';
import { syncAriaSort, sortByKey } from '../core/sort.js';
import { createPager } from '../core/pager.js';
import { jsArg, html, raw, render } from '../core/html.js';
import { keysEmptyMessageKey } from '../core/posture.js';
import { badModelName, keyLimitsMarkHtml, modelTokens, modelsForSave } from '../core/key-limits.js';
import { validateQuotas } from '../core/quota.js';
import { loadingRowHtml } from '../core/loading-state.js';

// ===================== API Keys Tab =====================

async function loadKeys() {
  const loadingBody = document.getElementById('keysTable');
  if (loadingBody && !(loadingBody.children?.length)) {
    loadingBody.innerHTML = raw(loadingRowHtml(10));
  }
  try {
    // Usage is auxiliary — a failure there must not blank the key list.
    const [keysData, usageData] = await Promise.all([
      api.get('/admin/api/keys'),
      api.get('/admin/api/keys/usage').catch(e => {
        console.error('Failed to load key usage:', e);
        return null;
      }),
    ]);
    S.keysData = keysData;
    S.keyUsage = usageData;
    // Keep the selected tier valid if the server's window list changed.
    const windows = usageWindows();
    if (!windows.includes(S.keyUsageWindow)) S.keyUsageWindow = windows[0];
    renderKeys();
    window.updateKeyFilterOptions();
  } catch(e) {
    console.error('Failed to load keys:', e);
  }
}

async function loadLogKeyLabels() {
  try {
    const data = await api.get('/admin/api/requests/key-labels');
    S.logKeyLabels = data.labels || [];
    window.updateKeyFilterOptions();
  } catch(e) {
    console.error('Failed to load log key labels:', e);
  }
}

// Tiers come from the endpoint's window list, so adding a window server-side
// needs no edit here.
function usageWindows() {
  const w = S.keyUsage && S.keyUsage.windows;
  return (w && w.length) ? w : ['5h', '24h', '7d', '30d'];
}

function windowLabel(w) {
  const key = 'keys.range' + w;
  const label = t(key);
  return label === key ? w : label;  // unknown window → show the raw name
}

function renderKeyUsageControl() {
  const ctrl = document.getElementById('keyUsageRange');
  if (!ctrl) return;
  const win = S.keyUsageWindow || usageWindows()[0];
  const windows = usageWindows();
  // Rebuild only when the set of tiers changed.  A plain state sync keeps the
  // focused <input> in the DOM, which is what lets a keyboard user arrow
  // along the group without losing focus on every step.
  const labels = Array.from(ctrl.querySelectorAll(':scope > label'));
  const sameSet = labels.length === windows.length &&
    labels.every((l, i) => l.querySelector('input')?.value === windows[i]);
  if (sameSet) {
    labels.forEach((l, i) => {
      const active = windows[i] === win;
      l.classList.toggle('active', active);
      const input = l.querySelector('input');
      if (input) input.checked = active;
      const span = l.querySelector('span');
      if (span) span.textContent = windowLabel(windows[i]);
    });
    return;
  }
  render(ctrl, html`${windows.map(w => html`<label class="${w === win ? 'active' : ''}"><input type="radio" name="kuRange" value="${w}"${raw(w === win ? ' checked' : '')} onchange="setKeyUsageWindow(${raw(jsArg(w))})"><span>${windowLabel(w)}</span></label>`)}`);
}

// Switch the usage tier without a refetch — the endpoint returns every
// window, so this is a pure client-side re-render.
function setKeyUsageWindow(win) {
  if (!usageWindows().includes(win)) return;
  S.keyUsageWindow = win;
  S.keysOffset = 0;
  renderKeyUsageControl();
  renderKeys();
}

// A read-only row for usage no live key owns.  It has to be visible, or the
// panel's figures would silently exclude traffic the dashboard counts.
function attributedUsageRow(label, win, tip, counts) {
  const w = counts || {};
  const title = tip;
  return html`<tr style="color:var(--text-dim)" role="row">
    <td class="col-check" role="cell"></td>
    <td class="key-label-cell" role="cell" aria-labelledby="keySortLabel" title="${title}">${label}</td>
    <td class="key-limits-cell" role="cell" data-label="${t('col.limits')}">—</td>
    <td class="key-id-cell mono" style="font-size:12px;color:var(--text-dim)">—</td>
    <td class="key-created-cell" role="cell" aria-labelledby="keySortCreated" data-label="${t('col.created')}">—</td>
    <td class="key-lastused-cell" role="cell" aria-labelledby="keySortLastUsed" data-label="${t('col.lastUsed')}">—</td>
    <td class="key-requests-cell col-num" role="cell" aria-labelledby="keySortRequests" data-label="${t('col.requests')}" title="${title}">${(w.request_count || 0).toLocaleString()}</td>
    <td class="key-input-cell col-num" role="cell" aria-labelledby="keySortInput" data-label="${t('tokenUsage.col.input')}" title="${title}">${fmtTokens(w.input_tokens || 0)}</td>
    <td class="key-output-cell col-num" role="cell" aria-labelledby="keySortOutput" data-label="${t('tokenUsage.col.output')}" title="${title}">${fmtTokens(w.output_tokens || 0)}</td>
    <td class="key-total-cell col-num" role="cell" aria-labelledby="keySortTotal" data-label="${t('tokenUsage.col.total')}" title="${title}"><strong>${fmtTokens(w.total_tokens || 0)}</strong></td>
    <td class="key-actions-cell col-actions" role="cell"></td>
  </tr>`;
}

// The rows that account for everything the live keys do not.
function renderUnattributedRows(win) {
  const usage = S.keyUsage || {};
  const rows = [];
  if (usage.internal) {
    rows.push(attributedUsageRow(
      t('keys.internalRow'), win, t('keys.internalHint'),
      usage.internal.windows && usage.internal.windows[win]
    ));
  }
  if (usage.unattributed) {
    const detail = Object.entries(usage.unattributed.by_label || {})
      .map(([label, w]) => `${label}: ${fmtTokens(((w || {})[win] || {}).total_tokens || 0)}`)
      .join('\n');
    rows.push(attributedUsageRow(
      t('keys.unattributedRow'), win,
      t('keys.unattributedHint') + (detail ? '\n\n' + detail : ''),
      usage.unattributed.windows && usage.unattributed.windows[win]
    ));
  }
  return rows;
}

// Column sorting mirrors the Models table: clicking the active column
// flips the direction, clicking another starts ascending.  Until a column is
// chosen the server's order is kept.
function sortKeys(key) {
  if (S._keysSortKey === key) {
    S._keysSortDir = S._keysSortDir === 'asc' ? 'desc' : 'asc';
  } else {
    S._keysSortKey = key;
    S._keysSortDir = 'asc';
    S.keysOffset = 0;
  }
  renderKeys();
}

// The card layout hides the sortable header row, so the toolbar offers the
// same keys as a select plus a direction toggle at phone width.  The empty
// value restores the server's order.
function setKeySortKey(key) {
  S._keysSortKey = key;
  renderKeys();
}

function toggleKeySortDir() {
  S._keysSortDir = S._keysSortDir === 'asc' ? 'desc' : 'asc';
  renderKeys();
}

// A single unparseable timestamp would turn every comparison into NaN and
// freeze the whole column, so a bad value reads as "oldest" instead.
function _parseDate(value) {
  if (!value) return 0;
  const ms = Date.parse(value);
  return Number.isFinite(ms) ? ms : 0;
}

function _keySortValue(k, win) {
  const entry = S.keyUsage && S.keyUsage.keys && S.keyUsage.keys[k.id];
  const w = (entry && entry.windows && entry.windows[win]) || {};
  switch (S._keysSortKey) {
    case 'label': return (k.label || '').toLowerCase();
    case 'created': return _parseDate(k.created);
    case 'last_used': return _parseDate(k.last_used);
    case 'requests': return w.request_count || 0;
    case 'input': return w.input_tokens || 0;
    case 'output': return w.output_tokens || 0;
    case 'total': return w.total_tokens || 0;
    default: return 0;
  }
}

function _syncKeySortHeaders() {
  const headers = [];
  for (const key of ['label', 'created', 'last_used', 'requests', 'input', 'output', 'total']) {
    const el = document.getElementById('keySort' + key.split('_').map(s => s[0].toUpperCase() + s.slice(1)).join(''));
    if (!el) continue;
    el.classList.add('sortable');
    el.classList.toggle('asc', S._keysSortKey === key && S._keysSortDir === 'asc');
    el.classList.toggle('desc', S._keysSortKey === key && S._keysSortDir === 'desc');
    headers.push([el, key]);
  }
  syncAriaSort(headers, S._keysSortKey, S._keysSortDir);
}

/** Show the shared filter Reset only while a key filter is active. */
function _syncKeyFilterReset(query) {
  const btn = document.getElementById('keyResetBtn');
  if (!btn) return;
  const win = S.keyUsageWindow || usageWindows()[0];
  btn.classList.toggle('visible', !!query || win !== usageWindows()[0]);
}

/** Reset every key filter: search and the usage window. */
function resetKeyFilters() {
  S.keysOffset = 0;
  const input = document.getElementById('keySearch');
  if (input) input.value = '';
  S.keyUsageWindow = usageWindows()[0];
  renderKeyUsageControl();
  renderKeys();
}

/** The reset the filtered-empty message offers. */
function clearKeySearch() {
  S.keysOffset = 0;
  const input = document.getElementById('keySearch');
  if (input) input.value = '';
  renderKeys();
}

/**
 * What a key is limited to, beside its label.
 *
 * A restriction is invisible until a request is refused, and the row is where
 * the operator looks first: one tag per limit, named rather than counted so a
 * reader does not have to open the dialog (#1502 §13).
 */
function _keyLimitsMark(k) {
  return keyLimitsMarkHtml(k, t);
}


/** Short table date with zero-padded month and day (e.g. 2026/12/06). */
function _fmtKeyDate(value) {
  if (!value) return '—';
  const d = new Date(value);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleDateString(undefined, { year: 'numeric', month: '2-digit', day: '2-digit' });
}

function renderKeys() {
  // The search is part of the address (#1521).
  if (S.currentTab === 'keys') {
    window.writeRoute?.({ params: { q: (document.getElementById('keySearch')?.value || '').trim() } });
  }
  // Re-rendered here too so a language switch relabels the tier control.
  renderKeyUsageControl();
  const tbody = document.getElementById('keysTable');
  const allKeys = (S.keysData && S.keysData.keys) || [];
  const query = (document.getElementById('keySearch')?.value || '').trim().toLowerCase();
  _syncKeyFilterReset(query);
  const win = S.keyUsageWindow || usageWindows()[0];
  // sortByKey returns a copy, so the server's order survives until a column
  // is chosen and the mobile "Default" option can restore it.
  const keys = sortByKey(
    query ? allKeys.filter(k => (k.label || '').toLowerCase().includes(query)) : allKeys,
    {
      key: S._keysSortKey,
      dir: S._keysSortDir,
      valueOf: k => _keySortValue(k, win),
      labelOf: k => k.label || '',
    },
  );
  _syncKeySortHeaders();
  const sortSel = document.getElementById('keySortKey');
  if (sortSel) sortSel.value = S._keysSortKey;
  const sortDirBtn = document.getElementById('keySortDirBtn');
  if (sortDirBtn) {
    // With the server's order restored there is no direction to flip.
    sortDirBtn.disabled = !S._keysSortKey;
    sortDirBtn.textContent = S._keysSortDir === 'asc' ? '↑' : '↓';
    sortDirBtn.setAttribute('aria-label', t('sort.direction') + ': ' + t(S._keysSortDir === 'asc' ? 'sort.asc' : 'sort.desc'));
  }
  // Unattributed rows carry no label, so they cannot match a search.
  const extraRows = query ? [] : renderUnattributedRows(win);
  const limit = S.keysPageSize || 20;
  S.keysTotal = keys.length + extraRows.length;
  if (S.keysOffset >= S.keysTotal && S.keysTotal > 0) {
    S.keysOffset = Math.max(0, Math.floor((S.keysTotal - 1) / limit) * limit);
  }
  const pageKeys = keys.slice(S.keysOffset, S.keysOffset + limit);
  const pageExtra = S.keysOffset === 0 ? extraRows : [];

  const countEl = document.getElementById('keyCount');
  if (countEl) {
    countEl.textContent = query
      ? t('keys.countFiltered', {shown: keys.length, total: allKeys.length})
      : t('keys.count', {count: allKeys.length});
  }
  if (allKeys.length === 0 && extraRows.length === 0) {
    // Which sentence is true depends on `server.open_on_no_keys`; the payload
    // carries the value the gateway resolved, so the page and the startup
    // warning cannot disagree (#1502 §2.2).
    const openOnNoKeys = !!(S.configData && S.configData.server && S.configData.server.open_on_no_keys);
    render(tbody, html`<tr><td colspan="11" style="color:var(--text-dim)">${t(keysEmptyMessageKey(openOnNoKeys))}</td></tr>`);
    return;
  }
  if (keys.length === 0 && extraRows.length === 0) {
    // The list holds keys; the search does not match them (#1519).
    render(tbody, raw(filteredEmptyRowHtml('clearKeySearch()', 11)));
    return;
  }
  const usageKeys = (S.keyUsage && S.keyUsage.keys) || {};
  const usageTip = t('keys.rotateBucketHint');
  render(tbody, html`${pageKeys.map(k => {
    const created = _fmtKeyDate(k.created);
    const createdFull = k.created ? new Date(k.created).toLocaleString(undefined, {year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',timeZoneName:'shortOffset'}) : '';
    const lastUsed = _fmtKeyDate(k.last_used);
    const lastUsedFull = k.last_used ? new Date(k.last_used).toLocaleString(undefined, {year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit',timeZoneName:'shortOffset'}) : '';
    const entry = usageKeys[k.id];
    const w = (entry && entry.windows && entry.windows[win]) || {};
    const reqs = (w.request_count || 0).toLocaleString();
    // Two keys behind one label cannot be told apart in the log, so this row
    // reads zero while its traffic shows up under Unattributed.
    const sharedMark = (entry && entry.shared_label)
      ? html`<span title="${t('keys.sharedLabelHint')}" style="color:var(--warn);margin-left:4px;cursor:help">⚠</span>`
      : '';
    return html`<tr role="row">
      <td class="col-check" role="cell"><input type="checkbox" class="row-check key-check" data-key="${k.id}" onchange="updateKeyBulk()"${raw((S._selectedKeyIds || new Set()).has(String(k.id)) ? ' checked' : '')}></td>
      <td class="key-label-cell" role="cell" aria-labelledby="keySortLabel"><span class="key-label-text" id="label-${k.id}">${k.label || '—'}</span>
        <button class="icon-btn" style="margin-left:4px" onclick="editKeyLabel(${raw(jsArg(k.id))})" title="${t('btn.edit')}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 3a2.85 2.85 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/></svg></button>${sharedMark}</td>
      <td class="key-limits-cell" role="cell" data-label="${t('col.limits')}">${raw(_keyLimitsMark(k))}</td>
      <td class="key-id-cell mono" style="font-size:12px;color:var(--text-dim)" title="${k.id}"><code style="font-size:12px">rsk-…${k.id.slice(-4)}</code></td>
      <td class="key-created-cell" role="cell" aria-labelledby="keySortCreated" data-label="${t('col.created')}" title="${createdFull}">${created}</td>
      <td class="key-lastused-cell" role="cell" aria-labelledby="keySortLastUsed" data-label="${t('col.lastUsed')}" title="${lastUsedFull}">${lastUsed}</td>
      <td class="key-requests-cell col-num" role="cell" aria-labelledby="keySortRequests" data-label="${t('col.requests')}" title="${usageTip}">${reqs}</td>
      <td class="key-input-cell col-num" role="cell" aria-labelledby="keySortInput" data-label="${t('tokenUsage.col.input')}" title="${usageTip}">${fmtTokens(w.input_tokens || 0)}</td>
      <td class="key-output-cell col-num" role="cell" aria-labelledby="keySortOutput" data-label="${t('tokenUsage.col.output')}" title="${usageTip}">${fmtTokens(w.output_tokens || 0)}</td>
      <td class="key-total-cell col-num" role="cell" aria-labelledby="keySortTotal" data-label="${t('tokenUsage.col.total')}" title="${usageTip}"><strong>${fmtTokens(w.total_tokens || 0)}</strong></td>
      <td class="key-actions-cell col-actions" role="cell"><button class="icon-btn" onclick="rotateKey(${raw(jsArg(k.id))},${raw(jsArg(k.label || k.id))}, this)" title="${t('btn.rotate')}" aria-label="${t('btn.rotate')}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-2.6-6.3"/><path d="M21 3v6h-6"/></svg></button> <button class="icon-btn is-danger" onclick="deleteKey(${raw(jsArg(k.id))},${raw(jsArg(k.label || k.id))}, this)" title="${t('btn.delete')}" aria-label="${t('btn.delete')}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg></button></td>
    </tr>`;
  })}${extraRows}`);
  // Pagination (pager.js shared helper).
  _syncKeysPager();
  // The rows are new; the selection is not. Keep the bar honest about it.
  updateKeyBulk();
}

/** Bulk selection over the key rows.  A key has no batch endpoint, so the
 *  delete runs one call per selected key and reports what actually went. */
// Selection is a set of ids, not a set of checkboxes: the table re-renders
// after every load, and a selection that vanishes on a refresh is useless.
if (!S._selectedKeyIds) S._selectedKeyIds = new Set();

function _keysOnPage() {
  return [...document.querySelectorAll('#keysTable .key-check')];
}

/** The header box means "every key on this page". */
function selectAllKeys(cb) {
  _keysOnPage().forEach(c => {
    c.checked = cb.checked;
    if (cb.checked) S._selectedKeyIds.add(String(c.dataset.key));
    else S._selectedKeyIds.delete(String(c.dataset.key));
  });
  updateKeyBulk();
}

function updateKeyBulk() {
  _keysOnPage().forEach(c => {
    if (c.checked) S._selectedKeyIds.add(String(c.dataset.key));
    else S._selectedKeyIds.delete(String(c.dataset.key));
  });
  const n = S._selectedKeyIds.size;
  const bar = document.getElementById('keyBulkBar');
  document.getElementById('keyBulkCount').textContent = n;
  if (bar) bar.style.display = n > 0 ? 'flex' : 'none';
  const onPage = _keysOnPage();
  const head = document.querySelector('#keysTableEl thead .row-check');
  if (head) head.checked = onPage.length > 0 && onPage.every(c => c.checked);
}

function clearKeySelection() {
  S._selectedKeyIds.clear();
  document.querySelectorAll('#keysTable .key-check').forEach(c => { c.checked = false; });
  const head = document.querySelector('#keysTableEl thead .row-check');
  if (head) head.checked = false;
  updateKeyBulk();
}
window.clearKeySelection = clearKeySelection;
window.onKeysPageSizeChange = onKeysPageSizeChange;

async function bulkDeleteKeys() {
  const ids = [...S._selectedKeyIds];
  if (!ids.length) return;
  if (!await confirmDialog(t('confirm.bulkDelete', {count: ids.length}), { danger: true })) return;
  let ok = 0;
  for (const id of ids) {
    try {
      const res = await api.del(`/admin/api/keys/${encodeURIComponent(id)}`);
      if (res.ok) ok += 1;
    } catch (_) { /* counted by omission */ }
  }
  showToast(t('toast.bulkDone', {action: 'delete', count: ok}));
  clearKeySelection();
  loadKeys();
}

window.selectAllKeys = selectAllKeys;
window.updateKeyBulk = updateKeyBulk;
window.bulkDeleteKeys = bulkDeleteKeys;

const _keyModalPrimary = () => document.querySelector('#keyModal .panel-foot .btn-primary');
const _keyLabelModalPrimary = () => document.querySelector('#keyLabelModal .panel-foot .btn-primary');

function openKeyModal() {
  document.getElementById('keyLabel').value = '';
  document.getElementById('keyManual').value = '';
  document.getElementById('keyModels').value = '';
  document.getElementById('keyRate').value = '';
  _clearKeyField('keyModels');
  _clearKeyField('keyRate');
  openModal('keyModal');
}

// ---- The two limit fields -------------------------------------------------
// Models: a text field that also lists what this deployment routes, so a name
// is picked or typed; anything in between is allowed on purpose — a key may
// outlive the model it was written for.  Rate: the settings fields' quota
// strings.  Both validate on save and refuse it when they fail.

/** The model names this deployment routes, for the picker. */
function _modelChoices() {
  return Object.keys((S.configData && S.configData.models) || {}).sort();
}

function _markKeyField(id, message) {
  const input = document.getElementById(id);
  const group = document.getElementById(id + 'Group');
  const err = document.getElementById(id + 'Error');
  const bad = !!message;
  if (input) input.setAttribute('aria-invalid', bad ? 'true' : 'false');
  if (group) group.classList.toggle('is-invalid', bad);
  if (err) { err.textContent = message || ''; err.hidden = !bad; }
  return !bad;
}

function _clearKeyField(id) { _markKeyField(id, null); }

/** True when the models field may be saved; marks it when it may not. */
function validateKeyModels(id) {
  const bad = badModelName(document.getElementById(id).value);
  return _markKeyField(id, bad ? t('keys.badModel', {name: bad}) : null);
}

/** True when the rate field may be saved; marks it when it may not. */
function _quotaErrorText(v) {
  if (v.code === 'unit') return t('rl.errorUnit', {unit: v.unit || ''});
  if (v.code === 'floor') return t('rl.errorFloor', {part: v.part || ''});
  return t('rl.errorFormat');
}

function validateKeyRate(id) {
  const v = validateQuotas(document.getElementById(id).value);
  return _markKeyField(id, v.ok ? null : t('keys.badRate', {error: _quotaErrorText(v)}));
}

function _renderKeyModelMenu(inputId) {
  const input = document.getElementById(inputId);
  const menu = document.getElementById(inputId + 'Menu');
  if (!input || !menu) return;
  const picked = new Set(modelTokens(input.value));
  const names = _modelChoices();
  render(menu, names.length
    ? html`${names.map(n => html`<label class="combo-option"><input type="checkbox" value="${n}" ${raw(picked.has(n) ? 'checked' : '')} data-menu-for="${inputId}" onchange="pickKeyModel(this)"><span>${n}</span></label>`)}`
    : html`<div class="combo-empty">${t('keys.noModels')}</div>`);
}

/** Open the picker, with the field's current names already ticked. */
function openKeyModelMenu(inputId) {
  const combo = document.getElementById(inputId + 'Combo');
  if (!combo || combo.classList.contains('open')) return;
  _renderKeyModelMenu(inputId);
  combo.classList.add('open');
  const btn = combo.querySelector('.combo-toggle');
  if (btn) btn.setAttribute('aria-expanded', 'true');
}

function closeKeyModelMenu(inputId) {
  const combo = document.getElementById(inputId + 'Combo');
  if (!combo) return;
  combo.classList.remove('open');
  const btn = combo.querySelector('.combo-toggle');
  if (btn) btn.setAttribute('aria-expanded', 'false');
}

function toggleKeyModelMenu(inputId) {
  const combo = document.getElementById(inputId + 'Combo');
  if (combo && combo.classList.contains('open')) closeKeyModelMenu(inputId);
  else openKeyModelMenu(inputId);
}

/** A tick in the picker writes the field: the text stays the source of truth.
 *  The box carries its field's id, so the handler is not built per row. */
function pickKeyModel(box) {
  const inputId = box.dataset.menuFor;
  const input = document.getElementById(inputId);
  if (!input) return;
  const tokens = modelTokens(input.value).filter(m => m !== box.value);
  if (box.checked) tokens.push(box.value);
  input.value = tokens.join(', ');
  validateKeyModels(inputId);
}

// A click anywhere else closes the picker, as a listbox should.
document.addEventListener('click', (e) => {
  document.querySelectorAll('.combo-field.open').forEach(combo => {
    if (!combo.contains(e.target)) closeKeyModelMenu(combo.querySelector('input').id);
  });
});

function generateKey() {
  // Two clicks on *Generate* used to send two POSTs (#1502 §1.2).
  return withBusyButton(_keyModalPrimary(), _generateKey);
}

/** "a, b c" → ["a","b","c"]; blank means every model. */
function _parseModels(raw) {
  return String(raw || '').split(/[,\s]+/).map(x => x.trim()).filter(Boolean);
}

async function _generateKey() {
  if (!validateKeyModels('keyModels') || !validateKeyRate('keyRate')) return;
  const label = document.getElementById('keyLabel').value.trim();
  const manual = document.getElementById('keyManual').value.trim();
  const models = _parseModels(document.getElementById('keyModels').value);
  const body = {label, allowed_models: models.length ? models : ['*'], rate_limit: document.getElementById('keyRate').value.trim()};
  if (manual) body.key = manual;
  const res = await api.post('/admin/api/keys', body);
  if (res.ok) {
    closeModal('keyModal');
    showToast(t('toast.keySaved'));
    // Show the created key for one-time copy
    document.getElementById('createdKeyValue').value = res.key.key;
    openModal('keyCreatedModal');
    loadKeys();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}

async function copyCreatedKey() {
  const input = document.getElementById('createdKeyValue');
  try {
    await navigator.clipboard.writeText(input.value);
    showToast(t('toast.keyCopied'));
  } catch(e) {
    showToast(t('toast.copyFailed'), 'error');
  }
}

async function _doDeleteKey(id, label) {
  const res = await api.del(`/admin/api/keys/${encodeURIComponent(id)}`);
  if (res.ok) { showToast(t('toast.keyDeleted')); loadKeys(); }
  else { showToast(res.error || t('toast.error'), 'error'); }
}

// The row's label span is the source of truth: embedding the label in the
// onclick attribute would need JS-string escaping on top of HTML escaping.
let _editingKeyId = null;
let _editingModels = null;

function editKeyLabel(id) {
  _editingKeyId = id;
  const span = document.getElementById('label-' + id);
  const current = span ? span.textContent.trim() : '';
  const input = document.getElementById('keyLabelInput');
  input.value = current === '—' ? '' : current;
  const key = ((S.keysData && S.keysData.keys) || []).find(k => String(k.id) === String(id)) || {};
  // Kept so an untouched field sends back what it loaded: storing `[]` and
  // `["*"]` both render as an empty field, and only the loaded value knows
  // which one this key holds.
  _editingModels = Array.isArray(key.allowed_models) ? key.allowed_models : ['*'];
  const models = (key.allowed_models || ['*']).filter(m => m !== '*');
  document.getElementById('keyModelsInput').value = models.join(', ');
  document.getElementById('keyRateInput').value = key.rate_limit || '';
  _clearKeyField('keyModelsInput');
  _clearKeyField('keyRateInput');
  openModal('keyLabelModal');
  setTimeout(() => { input.focus(); input.select(); }, 0);
}

function onKeyLabelInputKeydown(e) {
  if (e.key === 'Enter') {
    e.preventDefault();
    saveKeyLabel();
  } else if (e.key === 'Escape') {
    e.preventDefault();
    closeModal('keyLabelModal');
  }
}

function saveKeyLabel() {
  return withBusyButton(_keyLabelModalPrimary(), _saveKeyLabel);
}

async function _saveKeyLabel() {
  if (!_editingKeyId) return;
  if (!validateKeyModels('keyModelsInput') || !validateKeyRate('keyRateInput')) return;
  const label = document.getElementById('keyLabelInput').value.trim();
  const models = modelsForSave(
    document.getElementById('keyModelsInput').value,
    _editingModels,
  );
  const res = await api.put(`/admin/api/keys/${encodeURIComponent(_editingKeyId)}`, {
    label,
    allowed_models: models,
    rate_limit: document.getElementById('keyRateInput').value.trim(),
  });
  if (res.ok) {
    closeModal('keyLabelModal');
    _editingKeyId = null;
    showToast(t('toast.keyLabelUpdated'));
    loadKeys();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}

async function deleteKey(id, label) {
  if (!await confirmDialog(t('confirm.deleteKey', {label}), {
    danger: true, confirmLabel: t('btn.delete'),
  })) return;
  await _doDeleteKey(id, label);
}

async function rotateKey(id, label) {
  if (!await confirmDialog(t('confirm.rotateKey', {label}), {
    confirmLabel: t('btn.rotate'),
  })) return;
  const res = await api.post(`/admin/api/keys/${encodeURIComponent(id)}/rotate`);
  if (res.ok) {
    showToast(t('toast.keyRotated', {label}));
    // Show the new key for one-time copy
    document.getElementById('createdKeyValue').value = res.key;
    openModal('keyCreatedModal');
    loadKeys();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}

async function backfillKeysLastUsed() {
  try {
    const res = await api.post('/admin/api/keys/backfill-last-used');
    if (res && res.error) { showToast(res.error, 'error'); return; }
    // The endpoint queues a job now: the row count does not exist yet, so the
    // button reports the job and reloads the list when it finishes.
    if (res && res.accepted) {
      showToast(t('toast.backfillQueued'));
      window.loadJobs?.();
      _watchKeyBackfill(res.job_id);
    }
  } catch(e) { showToast(t('toast.backfillFailed'), 'error'); }
}

/** Reload the key list when a queued last-used backfill ends. */
async function _watchKeyBackfill(jobId) {
  const finished = new Set(['succeeded', 'failed', 'cancelled']);
  for (let i = 0; jobId && i < 120; i++) {
    await new Promise(r => setTimeout(r, 500));
    let job = null;
    try { job = await api.get('/admin/api/jobs/' + encodeURIComponent(jobId)); } catch (e) { break; }
    if (!job || finished.has(job.status)) {
      if (job && job.status === 'failed') showToast(job.error || t('toast.backfillFailed'), 'error');
      break;
    }
  }
  loadKeys();
  window.loadJobs?.();
}

Object.assign(window, {
  loadKeys, loadLogKeyLabels, renderKeys, openKeyModal,
  generateKey, copyCreatedKey, deleteKey, rotateKey, editKeyLabel,
  onKeyLabelInputKeydown, saveKeyLabel,
  validateKeyModels, validateKeyRate, openKeyModelMenu, closeKeyModelMenu,
  toggleKeyModelMenu, pickKeyModel,
  backfillKeysLastUsed, setKeyUsageWindow, sortKeys, setKeySortKey, toggleKeySortDir, clearKeySearch, resetKeyFilters,
});

let _keysPager = null;

function _ensureKeysPager() {
  if (_keysPager) return _keysPager;
  _keysPager = createPager({
    ids: { prev: 'keysPrevPage', next: 'keysNextPage', info: 'keysPageInfo', jump: 'keysPageJump', go: null, pageSize: 'keysPageSize' },
    getState: () => ({ total: S.keysTotal || 0, limit: S.keysPageSize || 20, offset: S.keysOffset || 0 }),
    setOffset: (offset) => { S.keysOffset = offset; },
    onLoad: () => renderKeys(),
  });
  return _keysPager;
}

function _syncKeysPager() {
  _ensureKeysPager().sync();
}

export function changeKeysPage(dir) {
  const limit = S.keysPageSize || 20;
  S.keysOffset = Math.max(0, (S.keysOffset || 0) + dir * limit);
  renderKeys();
}

export function jumpToKeysPage() {
  const input = document.getElementById('keysPageJump');
  if (!input) return;
  // Delegate to pager helper when available for clamp/page math
  const p = _ensureKeysPager();
  // Use direct logic to avoid double-sync
  const { pageCount, clampPage, offsetForPage } = { pageCount: (t,l)=>Math.ceil(t/l)||1, clampPage: (v,tp)=>{const n=parseInt(v,10); return Number.isFinite(n)&&n>=1&&n<=tp?n:null}, offsetForPage: (p,l)=>(p-1)*l };
  // Lazy import real helpers if available
  try {
    const total = S.keysTotal || 0;
    const limit = S.keysPageSize || 20;
    const totalPages = Math.ceil(total / limit) || 1;
    const page = parseInt(input.value, 10);
    if (!Number.isFinite(page) || page < 1 || page > totalPages) {
      p.sync();
      return;
    }
    S.keysOffset = (page - 1) * limit;
    renderKeys();
  } catch (_) { p.sync(); }
}

export function onKeysPageSizeChange() {
  const sel = document.getElementById('keysPageSize');
  if (!sel) return;
  const v = parseInt(sel.value, 10);
  if (!Number.isFinite(v) || v <= 0) return;
  S.keysPageSize = v;
  S.keysOffset = 0;
  renderKeys();
}

export { loadKeys, loadLogKeyLabels, renderKeys, setKeyUsageWindow };
