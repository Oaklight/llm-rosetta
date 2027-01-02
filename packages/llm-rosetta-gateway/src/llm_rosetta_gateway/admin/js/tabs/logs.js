/**
 * logs.js — Request Log tab: log loading, rendering, filtering,
 * pagination, and log-context model deletion.
 */

import { S, LOG_LIMIT } from '../core/state.js';
import { t } from '../core/i18n.js';
import { pageCount, clampPage, offsetForPage, shouldResync } from '../core/pagination.js';
import { api, esc, formatDuration, confirmDialog, showToast, flashTarget } from '../core/utils.js';
import { closeMenus, openMenu } from '../core/utils.js';
import { providerRowsHtml, providerLogoHtml, openPickerMenu } from '../components/provider-picker.js';
import { jsArg, raw } from '../core/html.js';
import { clientAddress } from '../core/client-address.js';
import { loadingRowHtml } from '../core/loading-state.js';
import { resetSearchableSelect, resetMenuFilter } from '../core/searchable-select.js';

// ===================== Request Log =====================

/** Show the shared filter Reset only while a request-log filter is active. */
function _syncLogFilterReset() {
  const btn = document.getElementById('logResetBtn');
  if (!btn) return;
  const active = ['filterModel', 'filterProvider', 'filterApiKey', 'filterTimeRange',
    'filterStatus', 'logDateFrom', 'logDateTo'].some((id) => {
    const el = document.getElementById(id);
    return !!(el && String(el.value || '').trim());
  });
  btn.classList.toggle('visible', active);
}

async function loadLogs() {
  _syncLogFacetChips();
  _syncLogFilterReset();
  const model = document.getElementById('filterModel').value;
  const provider = document.getElementById('filterProvider').value;
  // The status filter is a searchable select: a typed code is its value.
  const status = document.getElementById('filterStatus').value;
  const apiKey = document.getElementById('filterApiKey').value;
  const limit = S.logPageSize || LOG_LIMIT;
  let url = `/admin/api/requests?limit=${limit}&offset=${S.logOffset}`;
  if (model) url += `&model=${encodeURIComponent(model)}`;
  if (provider) url += `&provider=${encodeURIComponent(provider)}`;
  if (status) url += `&status=${encodeURIComponent(status)}`;
  if (apiKey) url += `&api_key_label=${encodeURIComponent(apiKey)}`;
  const bounds = logTimeBounds();
  if (bounds.since) url += `&since=${encodeURIComponent(bounds.since)}`;
  if (bounds.until) url += `&until=${encodeURIComponent(bounds.until)}`;

  const tbody = document.getElementById('logTable');
  if (tbody && !(tbody.children?.length)) {
    tbody.innerHTML = raw(loadingRowHtml(10));
  }
  const data = await api.get(url);
  renderLogs(data.entries, data.total);
}

// Translate the time-range control into ISO bounds. `until` is exclusive
// and, for a custom end date, means the start of the following day so the
// selected end date is included in full.
function logTimeBounds() {
  const range = document.getElementById('filterTimeRange').value;
  const from = document.getElementById('logDateFrom').value;
  const to = document.getElementById('logDateTo').value;
  if (from || to) {
    const out = {};
    if (from) out.since = new Date(from + 'T00:00:00').toISOString();
    if (to) {
      const end = new Date(to + 'T00:00:00');
      end.setDate(end.getDate() + 1);
      out.until = end.toISOString();
    }
    return out;
  }
  if (!range) return {};
  const hours = { '1h': 1, '24h': 24, '7d': 24 * 7, '30d': 24 * 30 }[range];
  if (!hours) return {};
  return { since: new Date(Date.now() - hours * 3600 * 1000).toISOString() };
}

// Reverse-lookup: provider API type → display name from config
function resolveProviderName(apiType) {
  if (!S.configData) return apiType;
  for (const [name, cfg] of Object.entries(S.configData.providers || {})) {
    if (cfg.type === apiType) return name;
  }
  return apiType;
}

/** How long the call took, as the operator means it.
 *
 *  A stream's row is written when its headers go out, so ``duration_ms`` stops
 *  at the first byte; the body's real span is in the profile.  Showing the
 *  column alone made a half-second stream read as ``5 ms``.
 */
function _durationCell(e) {
  const profile = e.profile || {};
  const openMs = Number(e.duration_ms) || 0;
  const bodyMs = Number(profile.stream_duration_ms) || 0;
  const shown = e.is_stream && bodyMs ? bodyMs : openMs;
  const title = e.is_stream && bodyMs
    ? t('log.durationStream', {open: String(Math.round(openMs)), body: String(Math.round(bodyMs))})
    : '';
  const attr = title ? ` title="${esc(title)}"` : '';
  const cls = e.is_stream && bodyMs ? ' class="is-stream-span"' : '';
  return `<span${cls}${attr}>${shown.toFixed(0)} ms</span>`;
}

/** Tokens per second of generation, shown beside the duration.
 *
 *  A stream's row is written when its headers go out, so its ``duration_ms``
 *  is the time to open the stream, not to finish it: the body's own span is
 *  ``profile.stream_duration_ms``.  The rate is counted from the first token,
 *  which may be newer (``ttft_ms``) or older (``profile.stream_ttfb_ms``) than
 *  the column.  A row with no first-token time falls back to the whole call,
 *  which is the number to compare two providers on the same prompt.  No
 *  tokens, or no duration, means no rate. */
function _tokensPerSecond(e) {
  const out = Number(e.output_tokens);
  if (!out) return '—';
  const profile = e.profile || {};
  const spanMs = e.is_stream
    ? Number(profile.stream_duration_ms) || Number(e.duration_ms)
    : Number(e.duration_ms);
  if (!spanMs || spanMs <= 0) return '—';
  const rawTtft = e.ttft_ms != null ? e.ttft_ms : profile.stream_ttfb_ms;
  const ttft = Number(rawTtft);
  const hasTtft = Number.isFinite(ttft) && ttft > 0 && ttft < spanMs;
  const window = hasTtft ? spanMs - ttft : spanMs;
  const rate = out / (window / 1000);
  const shown = rate >= 100 ? rate.toFixed(0) : rate.toFixed(1);
  const tip = hasTtft
    ? t('log.tokPerSecGen', {ttft: String(Math.round(ttft))})
    : t('log.tokPerSec');
  return `<span class="log-tps" title="${esc(tip)}">${esc(t('unit.tokPerSec', {n: shown}))}</span>`;
}

function renderLogs(entries, total) {
  const tbody = document.getElementById('logTable');
  if (entries.length === 0) {
    tbody.innerHTML = `<tr class="log-empty-row" role="row"><td colspan="10" role="cell" style="color:var(--text-dim)">${esc(t('empty.logs'))}</td></tr>`;
  } else {
    tbody.innerHTML = entries.map((e, idx) => {
      const time = new Date(e.timestamp).toLocaleString(undefined, {month:'2-digit', day:'2-digit', hour:'2-digit', minute:'2-digit', second:'2-digit'});
      const statusCls = e.status_code < 400 ? 'tag-ok' : 'tag-error';
      const modeBadge = e.is_stream ? `<span class="tag is-pill tag-stream">${esc(t('stream.mode'))}</span>` : '';
      const keyLabel = e.api_key_label || '—';
      const hasError = !!e.error_detail;
      // A field the gateway had to supply (the target required it and the
      // request named none) is part of the log detail, not a warning: it is
      // recorded per request and costs no log line (#1328).
      const injected = e.profile && e.profile.injected;
      const injectedText =
        injected && Object.keys(injected).length ? JSON.stringify(injected) : '';
      const hasDetail = hasError || !!injectedText;
      // The log id is stable across refreshes (unlike an index) and cannot
      // contain a quote, which the old timestamp+model key could.
      const rowId = String(e.id);
      const detailId = 'logErr-' + idx;
      const isExpanded = S.expandedLogRows.has(rowId);
      const expandHint = hasDetail ? ` title="${esc(t('log.expandHint'))}"` : '';
      // The resolved client; with no trusted proxy configured that is the
      // proxy, so the first X-Forwarded-For entry stands in, marked unverified.
      const addr = clientAddress(e);
      const clientIp = addr.ip || '—';
      const clientTitle = [
        addr.peer ? t('log.peerIp') + ': ' + addr.peer : '',
        addr.chain ? 'X-Forwarded-For: ' + addr.chain : '',
      ].filter(Boolean).join('\n');
      const clientTitleAttr = clientTitle ? ' title="' + esc(clientTitle) + '"' : '';
      const clientCell = esc(clientIp)
        + (addr.unverified
          ? ' <small class="log-ip-unverified" title="' + esc(t('log.ipUnverifiedHint')) + '">'
            + esc(t('log.ipUnverified')) + '</small>'
          : '');
      // Whole declarations, never an interpolated one: the lint rejects a
      // `${…}` inside `style="…"` that is not a cssValue().
      const hl = S._highlightLogId === e.id;
      const styleAttr = hl && hasDetail
        ? ' style="background:color-mix(in srgb, var(--accent) 20%, transparent);cursor:pointer"'
        : hl
          ? ' style="background:color-mix(in srgb, var(--accent) 20%, transparent)"'
          : hasDetail ? ' style="cursor:pointer"' : '';
      const rowClick = hasDetail ? ' onclick="toggleLogRow(this.dataset.logId,this)"' : '';
      // An expandable error row is a tab stop; aria-expanded reports the
      // same state the detail row's hidden attribute carries.
      const rowKeyboard = hasDetail
        ? ` tabindex="0" aria-expanded="${isExpanded}" aria-controls="${detailId}" onkeydown="rowToggleKey(event,this)"`
        : '';
      const totalTokenText = e.total_tokens != null ? fmtTokens(e.total_tokens) : '—';
      // One compact chip instead of raw cache/reasoning counts: the hit rate
      // is what an operator scans for; the exact counts live in the tooltip.
      // Messages-format usage reports cache tokens beside the input count,
      // every other format counts them inside it.
      const cacheRead = e.cache_read_tokens || 0;
      const cacheWrite = e.cache_creation_tokens || 0;
      const promptTokens = e.target_provider === 'messages'
        ? (e.input_tokens || 0) + cacheRead + cacheWrite
        : (e.input_tokens || 0);
      let hitChip = '';
      if (e.input_tokens != null && promptTokens > 0) {
        const pct = Math.min(100, Math.round(cacheRead * 100 / promptTokens));
        const step = pct >= 90 ? 9 : Math.floor(pct / 10) >= 7 ? Math.floor(pct / 10) : pct >= 50 ? 5 : pct >= 30 ? 3 : pct >= 10 ? 1 : 0;
        const tip = [
          t('token.cacheRead') + ': ' + fmtTokens(cacheRead) + ' / ' + fmtTokens(promptTokens),
          cacheWrite ? t('token.cacheWrite') + ': ' + fmtTokens(cacheWrite) : '',
          e.reasoning_tokens ? t('token.reasoning') + ': ' + fmtTokens(e.reasoning_tokens) : '',
        ].filter(Boolean).join('\n');
        hitChip = ' <span class="log-token-sub log-hit is-h' + esc(step) + '" title="' + esc(tip) + '">' + esc(pct) + '%</span>';
      }
      const tokenCell = esc(totalTokenText) + hitChip;
      let rows = `<tr data-log-id="${esc(e.id)}" role="row"${styleAttr}${rowClick}${rowKeyboard}${expandHint}>
        <td class="log-time" role="cell" aria-labelledby="thLogTime">${time}</td>
        <td class="log-model" role="cell" aria-labelledby="thLogModel"><code>${esc(e.model)}</code></td>
        <td class="log-source" role="cell" aria-labelledby="thLogSourceTarget">${esc(e.source_provider)} &rarr; ${esc(e.target_provider_name || resolveProviderName(e.target_provider))}${e.upstream_model ? ` <small style="color:var(--text-dim)">${esc(e.upstream_model)}</small>` : ''}</td>
        <td class="log-mode col-center" role="cell" aria-labelledby="thLogMode">${modeBadge}</td>
        <td class="log-key" role="cell" aria-labelledby="thLogApiKey">${esc(keyLabel)}</td>
        <td class="log-ip" role="cell" aria-labelledby="thLogClientIp"${raw(clientTitleAttr)}>${raw(clientCell)}</td>
        <td class="log-status col-center" role="cell" aria-labelledby="thLogStatus"><span class="tag is-pill ${statusCls}">${esc(e.status_code)}${hasDetail ? ' ▸' : ''}${e.status_code >= 400 ? `<button type="button" class="log-status-jump" onclick="event.stopPropagation();jumpToErrorDump(${jsArg(e.id)})" title="${esc(t('btn.viewErrorDump'))}" aria-label="${esc(t('btn.viewErrorDump'))}"><svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 13v6a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2h6"/><polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg></button>` : ''}</span></td>
        <td class="log-tokens col-num" role="cell" aria-labelledby="thLogTokens">${raw(tokenCell)}</td>
        <td class="log-duration col-num" role="cell" aria-labelledby="thLogDuration">${_durationCell(e)}</td>
        <td class="log-tps-cell col-num" role="cell" aria-labelledby="thLogTps">${raw(_tokensPerSecond(e))}</td>
      </tr>`;
      if (hasDetail) {
        const parts = [];
        if (hasError) {
          parts.push(`<pre style="margin:0 0 6px;padding:8px;background:var(--bg);border-radius:6px;font-size:11px;max-height:200px;overflow:auto;white-space:pre-wrap;word-break:break-all">${esc(e.error_detail)}</pre>`);
        }
        if (injectedText) {
          parts.push(`<pre style="margin:0;padding:8px;background:var(--bg);border-radius:6px;font-size:11px;max-height:200px;overflow:auto;white-space:pre-wrap;word-break:break-all">${esc(injectedText)}</pre>`);
        }
        rows += `<tr class="log-error-row" id="${detailId}" role="row"${isExpanded ? '' : ' hidden'}><td colspan="10" role="cell">${parts.join('')}</td></tr>`;
      }
      return rows;
    }).join('');
  }

  // Auto-highlight and scroll
  if (S._highlightLogId) {
    const hlRow = document.querySelector('#logTable tr[data-log-id="' + S._highlightLogId + '"]');
    if (hlRow) flashTarget(hlRow);
    if (S._highlightLogIdTimer) clearTimeout(S._highlightLogIdTimer);
    S._highlightLogIdTimer = setTimeout(function() {
      S._highlightLogId = null;
      S._highlightLogIdTimer = null;
    }, 10000);
  }

  // Pagination
  const limit = S.logPageSize || LOG_LIMIT;
  const totalPages = pageCount(total, limit);
  const currentPage = Math.floor(S.logOffset / limit) + 1;
  S.logTotal = total;
  document.getElementById('pageInfo').textContent = t('page.info', {current: currentPage, total: totalPages, count: total});
  document.getElementById('prevPage').disabled = S.logOffset === 0;
  document.getElementById('nextPage').disabled = S.logOffset + limit >= total;
  syncLogPageJump(currentPage, totalPages);
}

// Page the jump box was last synced to, and whether the user has edited it
// since.  See shouldResync() for why both signals are needed.
let _logJumpShown = 1;
let _logJumpDirty = false;

const _logJumpInput = document.getElementById('logPageJump');
_logJumpInput?.addEventListener?.('input', () => { _logJumpDirty = true; });
_logJumpInput?.addEventListener?.('blur', () => { _logJumpDirty = false; });

function syncLogPageJump(currentPage, totalPages) {
  const input = document.getElementById('logPageJump');
  if (!input) return;
  input.max = String(totalPages);
  input.disabled = totalPages <= 1;
  const focused = document.activeElement === input;
  if (!shouldResync(input.value, _logJumpShown, { focused, dirty: _logJumpDirty })) return;
  input.value = String(currentPage);
  _logJumpShown = currentPage;
}

function toggleLogRow(rowId, tr) {
  const detail = tr.nextElementSibling;
  if (!detail) return;
  detail.hidden = !detail.hidden;
  tr.setAttribute('aria-expanded', String(!detail.hidden));
  if (detail.hidden) S.expandedLogRows.delete(rowId);
  else S.expandedLogRows.add(rowId);
}

function changePage(dir) {
  S.logOffset = Math.max(0, S.logOffset + dir * (S.logPageSize || LOG_LIMIT));
  S.expandedLogRows.clear();
  _logJumpDirty = false;
  loadLogs();
}

// Jump straight to a page typed into the box.  Out-of-range numbers clamp to
// the first/last page; an empty or non-numeric box leaves the page alone.
function jumpToLogPage() {
  const input = document.getElementById('logPageJump');
  if (!input) return;
  const limit = S.logPageSize || LOG_LIMIT;
  const totalPages = pageCount(S.logTotal || 0, limit);
  const page = clampPage(input.value, totalPages);
  if (page === null) {
    const current = Math.floor(S.logOffset / limit) + 1;
    input.value = String(current);
    _logJumpShown = current;
    _logJumpDirty = false;
    return;
  }
  input.value = String(page);
  _logJumpShown = page;
  _logJumpDirty = false;
  S.logOffset = offsetForPage(page, limit);
  S.expandedLogRows.clear();
  loadLogs();
}

function onLogPageSizeChange() {
  const value = parseInt(document.getElementById('logPageSize').value, 10);
  S.logPageSize = Number.isFinite(value) && value > 0 ? value : LOG_LIMIT;
  S.logOffset = 0;
  S.expandedLogRows.clear();
  _logJumpDirty = false;
  loadLogs();
}

/** Pick a facet value from a chip: the hidden select stays the source of
 *  truth, so every existing handler keeps working. */
function setLogFacet(selectId, value) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  sel.value = value;
  sel.dispatchEvent(new Event('change'));
  _syncLogFacetChips();
}
window.setLogFacet = setLogFacet;

/** Mark the chip that matches its select. */
function _syncLogFacetChips() {
  for (const [selectId, chipId] of [
    ['filterTimeRange', 'logTimeChips'],
    ['filterStatus', 'logStatusChips'],
  ]) {
    const sel = document.getElementById(selectId);
    const chips = document.getElementById(chipId);
    if (!sel || !chips) continue;
    chips.querySelectorAll(':scope > div').forEach(c => {
      c.classList.toggle('active', c.dataset.value === sel.value);
    });
  }
}
window._syncLogFacetChips = _syncLogFacetChips;

function onLogTimeRangeChange(fromDateInput = false) {
  _syncLogFacetChips();
  // A preset and a calendar range are alternatives: picking one clears the
  // other, or a stale date would keep overriding the chips.
  if (!fromDateInput) {
    document.getElementById('logDateFrom').value = '';
    document.getElementById('logDateTo').value = '';
    window.refreshDateRanges?.();
  }
  S.logOffset = 0;
  S.expandedLogRows.clear();
  loadLogs();
}

async function deleteModel(name) {
  if (!await confirmDialog(t('confirm.deleteModel', {name}), {
    danger: true, confirmLabel: t('btn.delete'),
  })) return;
  await _doDeleteModel(name);
}

async function _doDeleteModel(name) {
  const res = await api.del(`/admin/api/config/models/${encodeURIComponent(name)}`);
  if (res.ok) { showToast(t('toast.modelDeleted', {name})); window.loadConfig(); }
  else { showToast(res.error || t('toast.error'), 'error'); }
}

function onLogStatusFilterChange() {
  _syncLogFacetChips();
  S.logOffset = 0;
  loadLogs();
}

function resetLogFilters() {
  resetSearchableSelect('filterModel');
  resetSearchableSelect('filterApiKey');
  resetSearchableSelect('filterStatus');
  const provider = document.getElementById('filterProvider');
  if (provider) provider.value = '';
  _syncLogProviderBtn('');
  resetMenuFilter(document.getElementById('logProviderMenu'));
  document.getElementById('filterTimeRange').value = '';
  document.getElementById('logDateFrom').value = '';
  document.getElementById('logDateTo').value = '';
  window.refreshDateRanges?.();
  _syncLogFacetChips();
  S.logOffset = 0;
  S.expandedLogRows.clear();
  loadLogs();
}

function updateFilterOptions() {
  if (!S.configData) return;
  const models = Object.keys(S.configData.models || {});
  const providers = Object.keys(S.configData.providers || {});
  const mSel = document.getElementById('filterModel');
  const pSel = document.getElementById('filterProvider');
  // preserve selection
  const mVal = mSel.value, pVal = pSel.value;
  const extraModel = mVal && !models.includes(mVal) ? `<option value="${esc(mVal)}">${esc(mVal)}</option>` : '';
  mSel.innerHTML = `<option value="">${esc(t('filter.allModels'))}</option>` + extraModel + models.map(m => `<option value="${esc(m)}">${esc(m)}</option>`).join('');
  // A native select cannot show the provider logo, so this filter is a menu.
  const menu = document.getElementById('logProviderMenu');
  if (menu) {
    menu.innerHTML = providerRowsHtml(
      providers, n => `selectLogProvider(${jsArg(n)})`,
    );
    const empty = document.createElement('div');
    empty.className = 'menu-item pp-row';
    empty.dataset.provider = '';
    empty.innerHTML = `<span class="pp-name">${esc(t('filter.allProviders'))}</span>`;
    empty.onclick = () => selectLogProvider('');
    menu.prepend(empty);
  }
  mSel.value = mVal; pSel.value = pVal;
  _syncLogProviderBtn(pVal);
  updateKeyFilterOptions();
}

/** Show the chosen provider (and its logo) on the filter's trigger. */
function _syncLogProviderBtn(name) {
  const btn = document.getElementById('logProviderBtn');
  if (!btn) return;
  const val = btn.querySelector('.pp-value');
  if (!val) return;
  val.innerHTML = name
    ? `${providerLogoHtml(name)}<span>${esc(name)}</span>`
    : `<span>${esc(t('filter.allProviders'))}</span>`;
}

function selectLogProvider(name) {
  const input = document.getElementById('filterProvider');
  input.value = name;
  _syncLogProviderBtn(name);
  closeMenus();
  input.dispatchEvent(new Event('change'));
}
window.selectLogProvider = selectLogProvider;

function toggleLogProviderPicker(btn) {
  const menu = document.getElementById('logProviderMenu');
  if (menu.classList.contains('open')) { closeMenus(); return; }
  openPickerMenu(menu, btn, openMenu, closeMenus);
}
window.toggleLogProviderPicker = toggleLogProviderPicker;

function updateKeyFilterOptions() {
  const kSel = document.getElementById('filterApiKey');
  const kVal = kSel.value;
  const keys = (S.keysData && S.keysData.keys) || [];
  const labels = [...new Set([...keys.map(k => k.label), ...S.logKeyLabels].filter(Boolean))].sort();
  const extraKey = kVal && !labels.includes(kVal) ? `<option value="${esc(kVal)}">${esc(kVal)}</option>` : '';
  kSel.innerHTML = `<option value="">${esc(t('filter.allKeys'))}</option>` + extraKey + labels.map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join('');
  kSel.value = kVal;
}

// ===================== Window globals =====================

function jumpToErrorDump(requestLogId) {
  // The dumps live in the observability panel now, as one of its views.
  if (S._logView !== 'dumps') window.switchLogView?.('dumps');
  goToTab('observability', async function() {
    // The list pages on the server, so the linked dump is not in a local
    // array to search.  Ask for it by request-log id and put the same id in
    // the toolbar's search box, so the row is on the first page and the
    // panel still states what it is showing.
    let match = null;
    let loadFailed = false;
    try {
      const data = await api.get(
        `/admin/api/error-dumps?limit=1&offset=0&q=${encodeURIComponent(requestLogId)}`);
      match = (data.entries || [])[0] || null;
    } catch (e) {
      loadFailed = true;
      /* the scroll below still lands on the dumps section */
    }
    const box = document.getElementById('dumpIdSearch');
    if (box) box.value = requestLogId;
    S._dumpPage = 0;
    let dumpId = null;
    if (match) {
      dumpId = match.dump_id || match.id;
      S._highlightDumpId = dumpId;
      if (S._highlightDumpIdTimer) clearTimeout(S._highlightDumpIdTimer);
      S._highlightDumpIdTimer = setTimeout(function() {
        S._highlightDumpId = null;
        S._highlightDumpIdTimer = null;
      }, 10000);
    }
    renderDumps();
    if (!match) {
      showToast(t(loadFailed ? 'toast.errorDumpLoadFailed' : 'toast.errorDumpNotFound'), 'info');
    }
    setTimeout(function() {
      const section = document.getElementById('errorDumpSection');
      if (section) section.scrollIntoView({behavior:'smooth', block:'start'});
      if (dumpId) {
        const btn = document.querySelector('#dumpTable tr [onclick*="' + dumpId + '"]');
        if (btn && btn.closest('tr')) {
          flashTarget(btn.closest('tr'));
        }
      }
    }, 400);
  });
}

Object.assign(window, {
  loadLogs, renderLogs, toggleLogRow, changePage, jumpToLogPage, jumpToErrorDump,
  resetLogFilters, updateFilterOptions, updateKeyFilterOptions,
  onLogStatusFilterChange,
  onLogTimeRangeChange, onLogPageSizeChange,
  deleteModel,
});

export { loadLogs, renderLogs, updateFilterOptions, updateKeyFilterOptions, onLogStatusFilterChange, onLogTimeRangeChange, onLogPageSizeChange };
