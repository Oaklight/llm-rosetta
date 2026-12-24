/**
 * dashboard.js — Dashboard tab: metrics, profiling, capture, error dumps,
 * and canvas charts.
 */

import { S, DUMP_PAGE_SIZE, LOG_LIMIT } from '../core/state.js';
import { t } from '../core/i18n.js';
import { pageCount, clampPage, shouldResync } from '../core/pagination.js';
import { dumpQuery, dumpStatusValue } from '../core/dump-query.js';
import { jsArg, raw } from '../core/html.js';
import { api, _adminHeaders, showToast, esc, formatDuration, openModal, closeModal, confirmDialog, fmtBytesShort, fmtBytesLong, fmtTokens, copyText, openMenu, closeMenus } from '../core/utils.js';
import { capClass } from '../core/status-ink.js';
import { providerLogoHtml } from '../components/provider-picker.js';
import { loadingRowHtml } from '../core/loading-state.js';
import { resetSearchableSelect, resetMenuFilter } from '../core/searchable-select.js';

// ===================== Metrics =====================

const MONITOR_RANGE_KEY = 'llm-rosetta-monitor-range';
const MONITOR_RANGES = {
  '60s': { seconds: 60, refreshMs: 0, axis: ['chart.axis60sStart', 'chart.axis60sMid', 'chart.axisNow'] },
  '5m': { minutes: 5, buckets: 60, refreshMs: 5000, axis: ['chart.axis5mStart', 'chart.axis5mMid', 'chart.axisNow'] },
  '1h': { minutes: 60, buckets: 60, refreshMs: 120000, axis: ['chart.axis1hStart', 'chart.axis1hMid', 'chart.axisNow'] },
  '24h': { minutes: 1440, buckets: 48, refreshMs: 7200000, axis: ['chart.axis24hStart', 'chart.axis24hMid', 'chart.axisNow'] },
};
let _monitorRange = MONITOR_RANGES[localStorage.getItem(MONITOR_RANGE_KEY)]
  ? localStorage.getItem(MONITOR_RANGE_KEY) : '60s';
const _monitorCache = new Map();
const _monitorFetching = new Set();

function _monitorAxisLabels(range) {
  const cfg = MONITOR_RANGES[range] || MONITOR_RANGES['60s'];
  return cfg.axis.map((key) => t(key));
}

function _syncMonitorRangeControls() {
  document.querySelectorAll('[data-monitor-range]').forEach((btn) => {
    const on = btn.dataset.monitorRange === _monitorRange;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  });
}

function setMonitorRange(range) {
  if (!MONITOR_RANGES[range]) return;
  _monitorRange = range;
  localStorage.setItem(MONITOR_RANGE_KEY, range);
  _syncMonitorRangeControls();
  loadMetrics();
}
window.setMonitorRange = setMonitorRange;

function _drawMonitorRange(buckets, bucketSeconds, labels) {
  drawThroughputChart('chartThroughput', buckets, bucketSeconds, labels);
  drawLatencyChart('chartLatency', buckets, -1, true, labels);
}

async function _renderMonitorCharts(liveSeries) {
  const range = _monitorRange;
  _syncMonitorRangeControls();
  const labels = _monitorAxisLabels(range);
  if (range === '60s') {
    drawThroughputChart('chartThroughput', liveSeries, 1, labels);
    drawLatencyChart('chartLatency', liveSeries, -1, false, labels);
    return;
  }
  const cfg = MONITOR_RANGES[range];
  const cached = _monitorCache.get(range);
  if (cached) _drawMonitorRange(cached.buckets, cached.bucketSeconds, labels);
  if (cached && Date.now() - cached.at < cfg.refreshMs) return;
  if (_monitorFetching.has(range)) return;
  _monitorFetching.add(range);
  try {
    const res = await api.get(`/admin/api/metrics/monitor?minutes=${cfg.minutes}&buckets=${cfg.buckets}`);
    const entry = {
      at: Date.now(),
      buckets: res.buckets || [],
      bucketSeconds: res.bucket_seconds || 1,
    };
    _monitorCache.set(range, entry);
    if (_monitorRange === range) {
      _drawMonitorRange(entry.buckets, entry.bucketSeconds, _monitorAxisLabels(range));
    }
  } catch {
    if (cached) {
      _monitorCache.set(range, { ...cached, at: Date.now() });
    } else {
      _monitorCache.set(range, { at: Date.now(), buckets: [], bucketSeconds: 1 });
      if (_monitorRange === range) _drawMonitorRange([], 1, _monitorAxisLabels(range));
    }
  } finally {
    _monitorFetching.delete(range);
  }
}

let _metricsInFlight = false;

async function loadMetrics() {
  // A hidden tab does not need live charts; an overlapping poll would just
  // queue another request behind the one in flight.
  if (document.hidden || _metricsInFlight) return;
  _metricsInFlight = true;
  try {
    const data = await api.get('/admin/api/metrics?seconds=60');
    renderStats(data);
    await _renderMonitorCharts(data.series);
    renderProviderBreakdown(data);
    _syncActivityControls();
    if (_activityView === 'daily') loadActivityHeatmap();
    else loadRequestHistogram();
    renderPersistence(data.persistence, data.lifetime_total_requests ?? data.total_requests);
    loadProfilingStatus();
    loadProfilingResults();
    loadCaptureStatus();
    loadCaptureResults();
  } catch { /* metrics endpoint unavailable — keep stale data */ }
  finally { _metricsInFlight = false; }
}

// ===================== 5h / 24h Request Heat Strips =====================

let _histogramFetchedAt = 0;
let _histogramData = null;
let _histogramDataRange = null;

//: The two short windows the panel offers.  The 24-hour view uses wider
//: buckets so each heat cell stays readable.
const HISTOGRAM_RANGES = {
  '5h': {minutes: 300, buckets: 60},
  '24h': {minutes: 1440, buckets: 48},
};

function _histogramRange() {
  return HISTOGRAM_RANGES[_activityView] ? _activityView : '5h';
}

/** Switch the short request window; kept as the old public name. */
function setHistogramRange(key) {
  if (!HISTOGRAM_RANGES[key]) return;
  setActivityView(key);
}
window.setHistogramRange = setHistogramRange;

/** The value the short-window histogram draws for one bucket. */
function _histogramValue(bucket) {
  if (_activityMetric === 'tokens') {
    const raw = bucket.total_tokens != null ? bucket.total_tokens : bucket.output_tokens;
    return Number(raw) || 0;
  }
  return Number(bucket.count) || 0;
}

/** Paint from the last answer; used when the data is still fresh and when a
 *  language switch has to relabel a chart it already has. */
function _renderHistogram(data) {
  if (_activityView === 'daily') return;
  _syncActivityControls();
  renderRequestHistogram(data);
  _renderHistogramLegend();
  const sub = document.getElementById('activitySub');
  if (sub) {
    const values = (data.buckets || []).map(_histogramValue);
    const total = values.reduce((a, b) => a + b, 0);
    const peak = Math.max(0, ...values);
    sub.textContent = _activityMetric === 'tokens'
      ? t('chart.histogramTokensSub', {total: fmtTokens(total), peak: fmtTokens(peak)})
      : t('chart.histogramSub', {total: String(data.total ?? total), peak: String(peak)});
  }
}

async function loadRequestHistogram(force = false) {
  if (_activityView === 'daily') return;
  const rangeKey = _histogramRange();
  if (!force && _histogramData && _histogramDataRange === rangeKey
      && Date.now() - _histogramFetchedAt < 60000) {
    _renderHistogram(_histogramData);
    return;
  }
  const range = HISTOGRAM_RANGES[rangeKey];
  try {
    const data = await api.get(
      `/admin/api/metrics/histogram?minutes=${range.minutes}&buckets=${range.buckets}`);
    if (_activityView !== rangeKey) return;
    _histogramFetchedAt = Date.now();
    _histogramData = data;
    _histogramDataRange = rangeKey;
    _renderHistogram(data);
  } catch { /* persistence off, or the log is unreadable — leave the strip empty */ }
}

function _tipBodyKey() {
  return _activityMetric === 'tokens' ? 'chart.tipBodyTokens' : 'chart.tipBody';
}

function _requestBucketLabel(data, bucket, lastDay) {
  const from = new Date(bucket.t);
  const to = new Date(from.getTime() + (data.bucket_seconds || 0) * 1000);
  const hm = dd => _markLabel(dd, lastDay || '');
  return `${hm(from)} \u2013 ${hm(to)}`;
}

/** One bar per time bucket; height is the value, tint the heat level. */
function renderRequestHistogram(data) {
  const host = document.getElementById('requestHistogramPlot');
  const axis = document.getElementById('requestHistogramAxis');
  if (!host) return;
  const buckets = data.buckets || [];
  host.replaceChildren();
  if (!buckets.length) {
    const empty = document.createElement('div');
    empty.className = 'heatmap-empty';
    empty.textContent = t('empty.data');
    host.appendChild(empty);
    if (axis) axis.replaceChildren();
    return;
  }
  const values = buckets.map(_histogramValue);
  const max = Math.max(1, ...values);
  const lastDay = _dayKey(new Date(buckets[buckets.length - 1].t));
  buckets.forEach((b, i) => {
    const value = values[i];
    const bar = document.createElement('div');
    bar.className = 'hist-bar';
    bar.dataset.idx = String(i);
    bar.style.setProperty('--activity-tint', _activityTint(value, max) + '%');
    if (b.errors > 0) bar.classList.add('is-error');
    const tip = _requestBucketLabel(data, b, lastDay) + ' \u2014 ' + t(_tipBodyKey(), {
      count: String(b.count),
      errors: String(b.errors || 0),
      tokens: fmtTokens(b.total_tokens != null ? b.total_tokens : (b.output_tokens || 0)),
    });
    bar.setAttribute('aria-label', tip);
    if (value > 0) {
      const stack = document.createElement('div');
      stack.className = 'hist-stack';
      stack.style.height = `${Math.max(2, (value / max) * 100)}%`;
      if (_activityMetric === 'requests' && b.count > 0 && b.errors > 0) {
        const err = document.createElement('div');
        err.className = 'hist-seg-err';
        err.style.height = `${Math.min(100, (b.errors / b.count) * 100)}%`;
        stack.appendChild(err);
      }
      const ok = document.createElement('div');
      ok.className = 'hist-seg-ok';
      ok.style.flex = '1 1 auto';
      stack.appendChild(ok);
      bar.appendChild(stack);
    }
    host.appendChild(bar);
  });
  _wireHistogramHover(host);
  if (axis) {
    axis.replaceChildren();
    const marks = Math.min(5, buckets.length);
    const seen = new Set();
    for (let k = 0; k < marks; k++) {
      const idx = marks === 1 ? 0 : Math.round((k * (buckets.length - 1)) / (marks - 1));
      if (seen.has(idx)) continue;
      seen.add(idx);
      const span = document.createElement('span');
      span.textContent = _markLabel(new Date(buckets[idx].t), lastDay);
      axis.appendChild(span);
    }
  }
}

let _histogramTip = null;

function _histogramTipEl(host) {
  if (_histogramTip && document.contains(_histogramTip)) return _histogramTip;
  const box = (host || document.getElementById('requestHistogramPlot'))?.closest('.chart-box')
    || document.getElementById('activityPanel');
  if (!box) return null;
  _histogramTip = document.createElement('div');
  _histogramTip.className = 'chart-tip';
  box.appendChild(_histogramTip);
  return _histogramTip;
}

/** The colour key for the requests / errors strip. */
function _renderHistogramLegend() {
  const box = document.getElementById('chartHistogramLegend');
  if (!box) return;
  box.replaceChildren();
  for (const [cls, key] of [['ok', _activityMetric === 'tokens' ? 'chart.tokens' : 'chart.legendOk'], ['err', 'chart.legendErr']]) {
    const item = document.createElement('span');
    item.className = 'chart-legend-item';
    const swatch = document.createElement('span');
    swatch.className = `chart-swatch ${cls}`;
    const label = document.createElement('span');
    label.textContent = t(key);
    item.append(swatch, label);
    box.appendChild(item);
  }
}

function _dayKey(dd) {
  return `${dd.getFullYear()}-${dd.getMonth() + 1}-${dd.getDate()}`;
}

/** ``12:35`` on the reference day, ``10-29 23:50`` on any other. */
function _markLabel(dd, refDay) {
  const clock = `${String(dd.getHours()).padStart(2, '0')}:${String(dd.getMinutes()).padStart(2, '0')}`;
  return _dayKey(dd) === refDay ? clock : `${dd.getMonth() + 1}-${dd.getDate()} ${clock}`;
}

function _hideHistogramTip() {
  if (_histogramTip) _histogramTip.classList.remove('show');
}

function _showRequestBucketTip(host, cell) {
  if (!_histogramData) return;
  const buckets = _histogramData.buckets || [];
  const b = buckets[Number(cell.dataset.idx)];
  if (!b) return;
  const tip = _histogramTipEl(host);
  if (!tip) return;
  const lastDay = _dayKey(new Date(buckets[buckets.length - 1].t));
  tip.replaceChildren();
  const head = document.createElement('div');
  head.className = 'chart-tip-head';
  head.textContent = _requestBucketLabel(_histogramData, b, lastDay);
  const body = document.createElement('div');
  body.textContent = t(_tipBodyKey(), {
    count: String(b.count),
    errors: String(b.errors || 0),
    tokens: fmtTokens(b.total_tokens != null ? b.total_tokens : (b.output_tokens || 0)),
  });
  tip.append(head, body);
  tip.classList.add('show');
  const box = host.closest('.chart-box') || document.getElementById('activityPanel');
  if (!box) return;
  const boxRect = box.getBoundingClientRect();
  const cellRect = cell.getBoundingClientRect();
  const left = Math.min(
    Math.max(8, cellRect.left - boxRect.left),
    boxRect.width - tip.offsetWidth - 8,
  );
  const above = cellRect.top - boxRect.top - tip.offsetHeight - 6;
  tip.style.left = `${Math.max(8, left)}px`;
  tip.style.top = `${Math.max(6, above)}px`;
}

function _wireHistogramHover(host) {
  if (!host || host._rqHoverWired) return;
  host._rqHoverWired = true;
  host.addEventListener('mousemove', (e) => {
    const cell = e.target.closest ? e.target.closest('.hist-bar') : null;
    if (cell && host.contains(cell)) _showRequestBucketTip(host, cell);
    else _hideHistogramTip();
  });
  host.addEventListener('mouseleave', _hideHistogramTip);
}

// ===================== Profiling =====================

async function loadProfilingStatus() {
  try {
    const s = await api.get('/admin/api/profiling/status');
    S._profilingEnabled = s.enabled;
    const badge = document.getElementById('profilingBadge');
    if (badge) {
      // The badge is a tag: the theme's `--tag-pos` ink and its 8 % fill
      // paint it.  An inline solid fill with a literal white ink read 3.77:1
      // on emerald's green and could not follow a scheme at all.
      // No "off" chip: the badge exists only to show how many profiled
      // requests are still armed.  While profiling is off it stays hidden.
      badge.textContent = s.enabled
        ? t('profiling.remaining').replace('{n}', s.remaining)
        : '';
      badge.classList.toggle('tag-ok', !!s.enabled);
      badge.style.visibility = s.enabled ? 'visible' : 'hidden';
    }
    if (s.enabled) setProfilingMode(s.tracing ? 'tracing' : 'cprofile');
  } catch (e) { /* ignore */ }
}

async function loadProfilingResults() {
  const tbody = document.getElementById('profilingResults');
  const empty = document.getElementById('profilingEmpty');
  if (tbody && !(tbody.children?.length)) {
    if (empty) empty.style.display = 'none';
    tbody.innerHTML = raw(loadingRowHtml(8));
  }
  try {
    const data = await api.get('/admin/api/profiling/results');
    if (!tbody) return;
    const results = data.results || [];
    const dlAll = document.getElementById('profilingDownloadAll');
    if (results.length === 0) {
      tbody.innerHTML = '';
      if (empty) empty.style.display = '';
      if (dlAll) dlAll.style.display = 'none';
      return;
    }
    if (empty) empty.style.display = 'none';
    if (dlAll) dlAll.style.display = '';
    tbody.innerHTML = results.map((r, i) => {
      const ts = r.timestamp ? new Date(r.timestamp).toLocaleTimeString() : '-';
      const mode = r.is_stream ? 'stream' : 'sync';
      const dur = typeof r.duration_ms === 'number' ? r.duration_ms.toFixed(0) + ' ms' : '-';
      return `<tr>
        <td class="col-check"><input type="checkbox" class="row-check" data-index="${i}" onchange="updateProfilingBulk()"></td>
        <td>${esc(ts)}</td>
        <td>${esc(r.model || '-')}</td>
        <td>${esc(r.source || '-')} → ${esc(r.target || '-')}</td>
        <td class="col-center">${mode}</td>
        <td class="col-num">${dur}</td>
        <td class="col-center">${raw(r.tracing ? '<span class="trace-tag">trace</span>' : 'cProfile')}</td>
        <td class="col-actions"><button class="btn btn-sm" onclick="viewFlamegraph(${i})" title="${esc(t('btn.view'))}"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" style="vertical-align:middle"><path d="M8 14c-2.5 0-5-1.5-5-5 0-2 1-3.5 2.5-5.5C7 1.5 8 1 8 1s1 .5 2.5 2.5C12 5.5 13 7 13 9c0 3.5-2.5 5-5 5z"/><path d="M8 14c-1.5 0-2.5-1-2.5-3 0-1 .5-2 1.5-3 .5-.5 1-1 1-1s.5.5 1 1c1 1 1.5 2 1.5 3 0 2-1 3-2.5 3z"/></svg></button> <button class="btn btn-sm" onclick="downloadFlamegraph(${i}, ${jsArg(r.model||'profile')})" title="${esc(t('btn.downloadFile'))}"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" style="vertical-align:middle"><path d="M8 2v8m0 0l-3-3m3 3l3-3M3 12h10"/></svg></button></td>
      </tr>`;
    }).join('');
  } catch (e) { /* ignore */ }
}

/**
 * Arm profiling for the next N requests.
 *
 * The pane is always on the page, so entering the observability tab arms
 * collection once.  A refusal is still reported — the badge would otherwise
 * claim ON.
 */
async function ensureProfiling() {
  if (S._profilingEnabled) return;
  const n = parseInt(document.getElementById('profilingCount')?.value || '5', 10);
  const tracing = profilingMode() === 'tracing';
  const res = await api.post('/admin/api/profiling/enable', {
    requests: Math.max(1, Math.min(100, Number.isFinite(n) ? n : 5)), tracing,
  });
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadProfilingStatus();
}

async function applyProfilingCount() {
  const n = parseInt(document.getElementById('profilingCount')?.value || '5', 10);
  const tracing = profilingMode() === 'tracing';
  const res = await api.post('/admin/api/profiling/enable', { requests: Math.max(1, Math.min(100, Number.isFinite(n) ? n : 5)), tracing });
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadProfilingStatus();
}

async function clearProfilingResults() {
  const res = await api.del('/admin/api/profiling/results');
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadProfilingResults();
}

async function _fetchFlamegraphHtml(index) {
  const url = '/admin/api/profiling/results/' + index + '?format=html';
  const r = await fetch(url, {headers: _adminHeaders(), cache: 'no-store', credentials: 'include'});
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.text();
}

async function viewFlamegraph(index) {
  try {
    const html = await _fetchFlamegraphHtml(index);
    const w = window.open('', '_blank');
    if (w) { w.document.write(html); w.document.close(); }
  } catch (e) { showToast(t('toast.loadFailed'), 'error'); }
}

async function downloadFlamegraph(index, model) {
  try {
    const html = await _fetchFlamegraphHtml(index);
    const blob = new Blob([html], {type: 'text/html'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `profile-${model}-${index}.html`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

async function downloadAllFlamegraphs() {
  try {
    const url = '/admin/api/profiling/results/download';
    const r = await fetch(url, {headers: _adminHeaders(), cache: 'no-store', credentials: 'include'});
    if (!r.ok) { showToast(t('toast.downloadFailed'), 'error'); return; }
    const blob = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'profiling-results.zip';
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

// ===================== Content Capture =====================

async function loadCaptureStatus() {
  try {
    const s = await api.get('/admin/api/capture/status');
    S._captureEnabled = s.enabled;
    const badge = document.getElementById('captureBadge');
    if (badge) {
      // Same rule as the profiling badge: the tag recipe paints it.
      // Same rule as the profiling badge: hidden while capture is off.
      badge.textContent = s.enabled
        ? t('capture.remaining').replace('{n}', s.remaining)
        : '';
      badge.classList.toggle('tag-ok', !!s.enabled);
      badge.style.visibility = s.enabled ? 'visible' : 'hidden';
    }
  } catch (e) { /* ignore */ }
}

async function loadCaptureResults() {
  const tbody = document.getElementById('captureResults');
  const empty = document.getElementById('captureEmpty');
  if (tbody && !(tbody.children?.length)) {
    if (empty) empty.style.display = 'none';
    tbody.innerHTML = raw(loadingRowHtml(7));
  }
  try {
    const data = await api.get('/admin/api/capture/results');
    if (!tbody) return;
    const results = data.results || [];
    const dlBtn = document.getElementById('captureDownloadAll');
    if (results.length === 0) {
      tbody.innerHTML = '';
      if (empty) empty.style.display = '';
      if (dlBtn) dlBtn.style.display = 'none';
      return;
    }
    if (empty) empty.style.display = 'none';
    if (dlBtn) dlBtn.style.display = '';
    tbody.innerHTML = results.map((r, i) => {
      const ts = r.timestamp ? new Date(r.timestamp).toLocaleTimeString() : '-';
      const mode = r.is_stream ? 'stream' : 'sync';
      const st = r.status_code != null ? r.status_code : '-';
      return `<tr>
        <td class="col-check"><input type="checkbox" class="row-check" data-index="${i}" onchange="updateCaptureBulk()"></td>
        <td>${esc(ts)}</td>
        <td>${esc(r.model || '-')}</td>
        <td>${esc(r.source_provider || '-')} → ${esc(r.target_provider || '-')}</td>
        <td class="col-center">${mode}</td>
        <td class="col-center">${st}</td>
        <td class="col-actions"><button class="btn btn-sm" onclick="viewCapture(${i})" title="${esc(t('btn.view'))}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></button> <button class="btn btn-sm" onclick="downloadCapture(${i})" title="${esc(t('btn.downloadFile'))}"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" style="vertical-align:middle"><path d="M8 2v8m0 0l-3-3m3 3l3-3M3 12h10"/></svg></button></td>
      </tr>`;
    }).join('');
  } catch (e) { /* ignore */ }
}

/** Arm content capture for the next N requests; see {@link ensureProfiling}. */
async function ensureCapture() {
  if (S._captureEnabled) return;
  const n = parseInt(document.getElementById('captureCount')?.value || '5', 10);
  const res = await api.post('/admin/api/capture/enable', {
    requests: Math.max(1, Math.min(100, Number.isFinite(n) ? n : 5)),
  });
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadCaptureStatus();
}

async function applyCaptureCount() {
  const n = parseInt(document.getElementById('captureCount')?.value || '5', 10);
  const res = await api.post('/admin/api/capture/enable', { requests: Math.max(1, Math.min(100, Number.isFinite(n) ? n : 5)) });
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadCaptureStatus();
}

async function clearCaptureResults() {
  const res = await api.del('/admin/api/capture/results');
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  await loadCaptureResults();
}

async function viewCapture(index) {
  try {
    const data = await api.get('/admin/api/capture/results/' + index);
    const w = window.open('', '_blank');
    if (!w) return;
    const sections = [
      { title: 'Original Request', body: data.original_request },
      { title: 'Converted Body', body: data.converted_body },
      { title: 'Upstream Response', body: data.upstream_response },
    ];
    const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>Capture #${index}</title>
<style>body{font-family:system-ui,sans-serif;margin:20px;background:#1a1a2e;color:#e0e0e0}
h1{font-size:18px;color:#a0c4ff}h2{font-size:15px;margin-top:24px;color:#bbb;cursor:pointer;user-select:none}
.meta{font-size:13px;color:#888;margin-bottom:16px}
pre{background:#0d1117;padding:12px;border-radius:6px;overflow-x:auto;font-size:13px;line-height:1.5;border:1px solid #333;white-space:pre-wrap;word-break:break-word}
.collapsed pre{display:none}
</style></head><body>
<h1>${t('capture.detailTitle')}</h1>
<div class="meta">${t('col.model')}: ${esc(data.model||'-')} | ${esc(data.source_provider||'-')} → ${esc(data.target_provider||'-')} | ${data.is_stream?t('phase.stream'):t('sync.label')} | ${t('col.status')}: ${data.status_code??'-'} | ${esc(data.timestamp||'-')}</div>
${sections.map(s => `<div><h2 onclick="this.parentElement.classList.toggle('collapsed')">${s.title} ▼</h2><pre>${esc(JSON.stringify(s.body, null, 2))}</pre></div>`).join('')}
</body></html>`;
    w.document.write(html);
    w.document.close();
  } catch (e) { showToast(t('toast.loadFailed'), 'error'); }
}

async function downloadCapture(index) {
  try {
    const data = await api.get('/admin/api/capture/results/' + index);
    const model = data.model || 'capture';
    const json = JSON.stringify(data, null, 2);
    const blob = new Blob([json], {type: 'application/json'});
    const ts = data.timestamp ? new Date(data.timestamp).toISOString().replace(/[:.]/g, '-').slice(0, 19) : index;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `capture-${model}-${ts}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

async function downloadAllCaptures() {
  try {
    const data = await api.get('/admin/api/capture/results');
    const results = data.results || [];
    if (results.length === 0) { showToast(t('toast.nothingToDownload'), 'error'); return; }
    const json = JSON.stringify(results, null, 2);
    const blob = new Blob([json], {type: 'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `captures-${new Date().toISOString().slice(0, 19).replace(/[:.]/g, '-')}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

// ===================== Error Dumps =====================

function invalidateDumpCache() {
  S._dumpFacets = null;
}

async function loadDumps() {
  invalidateDumpCache();
  renderDumps();
}

// Page the dump jump box was last synced to, and whether the user has edited
// it since.  See shouldResync() for why both signals are needed.
let _dumpJumpShown = 1;
let _dumpJumpDirty = false;

const _dumpJumpInput = document.getElementById('dumpPageJump');
_dumpJumpInput?.addEventListener?.('input', () => { _dumpJumpDirty = true; });
_dumpJumpInput?.addEventListener?.('blur', () => { _dumpJumpDirty = false; });

//: The newest render owns the table.  A filter typed while the previous page
//: was in flight can otherwise land first and paint rows the toolbar no
//: longer describes.
let _dumpRenderSeq = 0;

//: The filter values behind the table on screen.  A change means page 1.
let _dumpFilterSig = '';

/** Read the toolbar into the shape `dumpQuery` takes. */
function _dumpFilterValues() {
  // Both selects accept a typed value.  A model typed here is a substring
  // search, while a value chosen from the facet list stays an exact match.
  const status = document.getElementById('dumpStatusFilter').value;
  const modelValue = document.getElementById('dumpModelFilter').value;
  const facets = S._dumpFacets || {};
  const exactModel = (facets.models || []).includes(modelValue);
  return {
    phase: document.getElementById('dumpPhaseFilter').value,
    status: dumpStatusValue(status, ''),
    provider: document.getElementById('dumpProviderFilter').value,
    apiKey: document.getElementById('dumpApiKeyFilter').value,
    model: exactModel ? modelValue : '',
    modelSearch: exactModel ? '' : modelValue,
    idQuery: (document.getElementById('dumpIdSearch')?.value || '').trim(),
    timeRange: document.getElementById('dumpTimeRange').value,
    dateFrom: document.getElementById('dumpDateFrom').value,
    dateTo: document.getElementById('dumpDateTo').value,
  };
}

/** The list request for one page under the current toolbar. */
function _dumpListPath(filters, offset) {
  return `/admin/api/error-dumps?${dumpQuery(filters, {limit: DUMP_PAGE_SIZE, offset})}`;
}

/**
 * The provider and model values the store holds.
 *
 * The dropdowns list what has ever been recorded, not what the current
 * filter kept — otherwise choosing a value would empty the list it came from.
 */
async function _dumpFacets() {
  if (!S._dumpFacets) {
    S._dumpFacets = await api.get('/admin/api/error-dumps/facets');
  }
  return S._dumpFacets;
}

/** Refill the provider and model selects, keeping a choice that still exists. */
function _populateDumpFilters(facets) {
  const provSelect = document.getElementById('dumpProviderFilter');
  const prevProv = provSelect.value;
  provSelect.innerHTML = `<option value="">${t('filter.allProviders')}</option>` +
    (facets.providers || []).map(p => `<option value="${esc(p)}"${p===prevProv?' selected':''}>${esc(p)}</option>`).join('');

  const modelSelect = document.getElementById('dumpModelFilter');
  const prevModel = modelSelect.value;
  const extraModel = prevModel && !(facets.models || []).includes(prevModel)
    ? `<option value="${esc(prevModel)}" selected>${esc(prevModel)}</option>` : '';
  modelSelect.innerHTML = `<option value="">${t('filter.allModels')}</option>` + extraModel +
    (facets.models || []).map(m => `<option value="${esc(m)}"${m===prevModel?' selected':''}>${esc(m)}</option>`).join('');

  const keySelect = document.getElementById('dumpApiKeyFilter');
  if (keySelect) {
    const prevKey = keySelect.value;
    const known = new Set([
      ...(facets.api_keys || []),
      ...(((S.keysData && S.keysData.keys) || []).map(k => k.label)),
      ...(S.logKeyLabels || []),
    ]);
    const keys = [...known].filter(Boolean).sort();
    keySelect.innerHTML = `<option value="">${esc(t('filter.allKeys'))}</option>` +
      keys.map(k =>
        `<option value="${esc(k)}"${esc(k === prevKey ? ' selected' : '')}>${esc(k)}</option>`).join('');
  }
  window._syncDumpFacetChips?.();
}

/** Every dump id the current toolbar keeps, across all pages. */
async function _dumpMatchingIds() {
  const data = await api.get(
    `/admin/api/error-dumps/ids?${dumpQuery(_dumpFilterValues())}`);
  return data.ids || [];
}

async function renderDumps() {
  const filters = _dumpFilterValues();
  // A filter change starts at page 1.  Without this a narrowed result would
  // be requested at the old offset, come back empty, and paint "no rows"
  // under a header that says the store holds some.
  const sig = JSON.stringify(filters);
  if (sig !== _dumpFilterSig) {
    _dumpFilterSig = sig;
    S._dumpPage = 0;
  }
  const seq = ++_dumpRenderSeq;
  const loadingBody = document.getElementById('dumpTable');
  if (loadingBody && !(loadingBody.children?.length)) {
    loadingBody.innerHTML = raw(loadingRowHtml(8));
  }
  try {
    const facets = await _dumpFacets();
    if (seq !== _dumpRenderSeq) return;
    _populateDumpFilters(facets);

    // One page, filtered and counted by the server: a filter means the whole
    // store, not the rows this browser happened to load.
    let data = await api.get(
      _dumpListPath(filters, S._dumpPage * DUMP_PAGE_SIZE));
    if (seq !== _dumpRenderSeq) return;
    let entries = data.entries || [];
    let total = data.total ?? 0;
    if (!entries.length && total > 0 && S._dumpPage > 0) {
      // The set shrank under the current page (a delete, a prune).  Land on
      // the last page that still exists instead of an empty one.
      S._dumpPage = Math.max(0, pageCount(total, DUMP_PAGE_SIZE) - 1);
      data = await api.get(_dumpListPath(filters, S._dumpPage * DUMP_PAGE_SIZE));
      if (seq !== _dumpRenderSeq) return;
      entries = data.entries || [];
      total = data.total ?? 0;
    }

    const tbody = document.getElementById('dumpTable');
    const countEl = document.getElementById('dumpCount');
    const emptyEl = document.getElementById('dumpEmpty');
    const dlBtn = document.getElementById('dumpDownloadAllBtn');

    if (countEl) countEl.textContent = total > 0 ? t('dump.count', {n: total}) : '';
    emptyEl.style.display = total === 0 ? '' : 'none';
    if (dlBtn) dlBtn.style.display = total > 0 ? '' : 'none';

    // Show/hide reset
    const hasFilters = filters.phase || filters.status || filters.provider
      || filters.model || filters.modelSearch || filters.idQuery
      || filters.timeRange;
    const resetBtn = document.getElementById('dumpResetBtn');
    if (resetBtn) resetBtn.classList.toggle('visible', !!hasFilters);

    // Pagination is over the server's total.
    const totalPages = pageCount(total, DUMP_PAGE_SIZE);
    if (S._dumpPage >= totalPages) S._dumpPage = Math.max(0, totalPages - 1);
    const pageEntries = entries.filter(e => !S._pendingDumpDeleteIds.has(e.dump_id || e.id || ''));
    S._dumpTotalPages = totalPages;
    document.getElementById('dumpPageInfo').textContent = t('page.info', {current: S._dumpPage + 1, total: totalPages, count: total});
    document.getElementById('dumpPrevPage').disabled = S._dumpPage === 0;
    document.getElementById('dumpNextPage').disabled = (S._dumpPage + 1) * DUMP_PAGE_SIZE >= total;
    const jump = document.getElementById('dumpPageJump');
    if (jump) {
      jump.max = String(totalPages);
      jump.disabled = totalPages <= 1;
      const focused = document.activeElement === jump;
      if (shouldResync(jump.value, _dumpJumpShown, { focused, dirty: _dumpJumpDirty })) {
        jump.value = String(S._dumpPage + 1);
        _dumpJumpShown = S._dumpPage + 1;
      }
    }

    // The header box covers one page; the two scope buttons cover the whole
    // filtered set, which is what an operator filtering to a provider means.
    _syncDumpScopeButtons(total);

    if (total === 0) { tbody.innerHTML = ''; _syncDumpHeader(); return; }

    tbody.innerHTML = pageEntries.map(e => {
      const time = new Date(e.timestamp).toLocaleString(undefined, {year:'numeric',month:'2-digit',day:'2-digit',hour:'2-digit',minute:'2-digit',second:'2-digit'});
      let errPreview = '—';
      if (e.response_text) {
        try { errPreview = JSON.parse(e.response_text).error?.message || JSON.parse(e.response_text).detail || e.response_text; } catch { errPreview = e.response_text; }
        if (errPreview.length > 60) errPreview = errPreview.slice(0, 60) + '…';
      }
      const rawDid = e.dump_id||e.id||'';
      // `did` is escaped once and goes only to data-id.  When this row moves
      // into html``, put the RAW id (`rawDid`) in the markup and drop `did`:
      // html`` escapes it again, so `did` would reach the page as `&amp;amp;`
      // and stop matching the raw `_selectedDumpIds` key (the Keys tab does
      // the same with `k.id`).
      const did = esc(rawDid);
      const chk = S._selectedDumpIds && S._selectedDumpIds.has(rawDid) ? ' checked' : '';
      const dumpHlStyle = S._highlightDumpId === rawDid ? ' style="background:color-mix(in srgb, var(--accent) 20%, transparent)"' : '';
      return `<tr role="row"${dumpHlStyle}>
        <td class="dump-check col-check" role="cell" aria-labelledby="dumpThSelect"><input type="checkbox" class="row-check" data-id="${did}" onchange="updateDumpBulk()"${chk}></td>
        <td class="dump-time" role="cell" aria-labelledby="dumpThTime">${time}</td>
        <td class="dump-model" role="cell" aria-labelledby="dumpThModel"><code>${esc(e.model||'-')}</code></td>
        <td class="dump-route" role="cell" aria-labelledby="dumpThSourceTarget">${esc(e.source_provider||'-')} → ${esc(e.target_provider||'-')}</td>
        <td class="dump-phase col-center" role="cell" aria-labelledby="dumpThPhase"><span class="tag is-pill tag-stream">${esc(e.error_phase||'-')}</span></td>
        <td class="dump-status col-center" role="cell" aria-labelledby="dumpThStatus"><span class="tag is-pill tag-error">${esc(e.status_code||'-')}</span></td>
        <td class="dump-error" role="cell" aria-labelledby="dumpThError"><span class="dump-error-text" title="${esc(e.response_text||'')}">${esc(errPreview)}</span></td>
        <td class="dump-actions col-actions" role="cell" aria-labelledby="dumpThActions">
          <button class="btn btn-sm" onclick="viewDump(${jsArg(e.dump_id||e.id)})" title="${esc(t('btn.view'))}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg></button>
          <button class="btn btn-sm" onclick="downloadDump(${jsArg(e.dump_id||e.id)})" title="${esc(t('btn.downloadFile'))}"><svg viewBox="0 0 16 16" width="14" height="14" fill="none" stroke="currentColor" stroke-width="1.5" style="vertical-align:middle"><path d="M8 2v8m0 0l-3-3m3 3l3-3M3 12h10"/></svg></button>
        </td>
      </tr>`;
    }).join('');
    _syncDumpHeader();
  } catch (err) { /* ignore load errors */ }
}

/** Open the dump detail in its own tab, at a URL that names the dump. */
function viewDump(dumpId) {
  window.open(`${location.pathname}#dump/${encodeURIComponent(dumpId)}`, '_blank');
}

// ===================== Error Dump Page =====================
//
// #dump/<id> is a real, shareable URL.  The page lives inside the admin app,
// so it answers to the same session check as every other screen: no cookie,
// no dump.

let _dumpPageEntry = null;

//: A body larger than this is not painted on open; it is a download.
const _DP_INLINE_LIMIT = 64 * 1024;

/** Save one body on its own, without the rest of the dump around it. */
function _dpDownload(text, filename, mime) {
  const blob = new Blob([text], {type: mime || 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

/** A small action in a section header.  It must not toggle the section. */
function _dpToolBtn(label, onClick) {
  const b = document.createElement('button');
  b.type = 'button';
  b.className = 'dp-tool';
  b.textContent = label;
  b.addEventListener('click', e => {
    e.preventDefault();
    e.stopPropagation();
    onClick();
  });
  return b;
}

/**
 * One body of the dump: a title, its size, copy and download.
 *
 * @param {string} title Section name.
 * @param {string} text  The body, already formatted for reading or saving.
 * @param {object} opts  ``cls`` (``is-error``), ``filename`` for the download,
 *   ``mime`` when it is not JSON.
 */
function _dumpPageSection(title, text, opts = {}) {
  const wrap = document.createElement('details');
  wrap.className = 'dp-section';
  wrap.open = true;

  const sum = document.createElement('summary');
  const label = document.createElement('span');
  label.className = 'dp-title';
  label.textContent = title;
  const size = document.createElement('span');
  size.className = 'dp-size';
  size.textContent = fmtBytesLong(new Blob([text]).size);
  const tools = document.createElement('span');
  tools.className = 'dp-tools';
  tools.append(_dpToolBtn(t('btn.copy'), () => copyText(text)));
  if (opts.filename) {
    tools.append(_dpToolBtn(t('btn.download'), () =>
      _dpDownload(text, opts.filename, opts.mime)));
  }
  sum.append(label, size, tools);
  wrap.append(sum);

  const pre = document.createElement('pre');
  if (opts.cls) pre.className = opts.cls;
  pre.textContent = text;

  if (text.length > _DP_INLINE_LIMIT) {
    // Painting a multi-megabyte body freezes the tab, and nobody reads it
    // in place: the download is the way out, with an opt-in to show it.
    const note = document.createElement('div');
    note.className = 'dp-big';
    const msg = document.createElement('span');
    msg.textContent = t('dump.tooLarge', {size: fmtBytesLong(new Blob([text]).size)});
    note.append(msg, _dpToolBtn(t('dump.showAnyway'), () => { note.replaceWith(pre); }));
    wrap.append(note);
  } else {
    wrap.append(pre);
  }
  return wrap;
}

function _dumpPageMetaRow(label, value, cls) {
  const cell = document.createElement('div');
  const l = document.createElement('div');
  l.className = 'dp-label';
  l.textContent = label;
  const v = document.createElement('div');
  v.className = 'dp-value' + (cls ? ' ' + cls : '');
  v.textContent = value == null || value === '' ? '-' : String(value);
  cell.append(l, v);
  return cell;
}

// Two callers can open the page for the same hash (the route apply and the
// dump list itself); only the newest answer may paint.
let _dumpPageSeq = 0;

async function openDumpPage(dumpId) {
  const page = document.getElementById('dumpPage');
  if (!page) return;
  const seq = ++_dumpPageSeq;
  page.hidden = false;
  const title = document.getElementById('dumpPageTitle');
  const meta = document.getElementById('dumpPageMeta');
  const body = document.getElementById('dumpPageBody');
  title.textContent = dumpId;
  meta.replaceChildren();
  body.replaceChildren();
  // A failed fetch must not leave the previous dump's actions live: they act
  // on `_dumpPageEntry`, which would still be the dump opened before.
  _dumpPageEntry = null;
  _setDumpActions(false);
  document.title = t('dump.pageTitle', {id: dumpId});
  try {
    const e = await api.get(`/admin/api/error-dumps/${encodeURIComponent(dumpId)}`);
    if (seq !== _dumpPageSeq) return;
    _dumpPageEntry = e;
    meta.replaceChildren(
      _dumpPageMetaRow(t('dump.metaModel'), e.model),
      _dumpPageMetaRow(t('dump.metaRouting'), `${e.source_provider || '-'} \u2192 ${e.target_provider || '-'}`),
      _dumpPageMetaRow(t('dump.metaProvider'), e.provider_name),
      _dumpPageMetaRow(t('dump.metaPhase'), e.error_phase),
      _dumpPageMetaRow(t('dump.metaStatus'), e.status_code, 'is-error'),
      _dumpPageMetaRow(t('dump.metaTime'), e.timestamp),
      _dumpPageMetaRow(t('dump.metaUpstream'), e.upstream_url),
      _dumpPageMetaRow(t('dump.metaCollisions'), e.tool_name_collisions),
      _dumpPageMetaRow(t('dump.metaDumpId'), e.dump_id || e.id),
      _dumpPageMetaRow(t('dump.metaRequestLog'),
        e.request_log_id || t('dump.logPruned')),
    );
    const stem = `error-dump-${e.model || 'error'}-${e.dump_id || e.id}`;
    const asText = (raw) => {
      // Keep the body readable: pretty JSON when it is JSON, the text as-is
      // when it is not.
      if (typeof raw !== 'string') return {text: JSON.stringify(raw, null, 2), json: true};
      try { return {text: JSON.stringify(JSON.parse(raw), null, 2), json: true}; }
      catch { return {text: raw, json: false}; }
    };
    if (e.response_text) {
      const {text, json} = asText(e.response_text);
      body.appendChild(_dumpPageSection(t('dump.sectionError'), text, {
        cls: 'is-error', filename: `${stem}-response.${json ? 'json' : 'txt'}`,
        mime: json ? 'application/json' : 'text/plain',
      }));
    }
    for (const [key, label, suffix] of [
      ['request_body', t('dump.sectionRequest'), 'request'],
      ['converted_body', t('dump.sectionConverted'), 'converted-request'],
      ['upstream_request_body', t('dump.sectionUpstreamRequest'), 'upstream-request'],
      ['upstream_response_text', t('dump.sectionUpstreamResponse'), 'upstream-response'],
    ]) {
      const raw = e[key];
      if (raw == null || raw === '') continue;
      const {text, json} = asText(raw);
      body.appendChild(_dumpPageSection(label, text, {
        filename: `${stem}-${suffix}.${json ? 'json' : 'txt'}`,
        mime: json ? 'application/json' : 'text/plain',
      }));
    }
    _setDumpActions(true);
    const logBtn = document.getElementById('dumpPageLogBtn');
    if (logBtn) {
      logBtn.disabled = !e.request_log_id;
      logBtn.hidden = !e.request_log_id;
    }
  } catch (err) {
    if (seq !== _dumpPageSeq) return;
    // An id that does not exist is an empty result, not a dump with an error
    // in it: the body is the panel's empty state and the actions stay off
    // (§13 of #1502).
    body.appendChild(_dumpPageMissing(String(err && err.message || err)));
  }
}

/**
 * Turn the dump page's actions on or off.
 *
 * @param {boolean} on Whether there is a dump for them to act on.
 */
function _setDumpActions(on) {
  for (const id of ['dumpPageCopyBtn', 'dumpPageDownloadBtn', 'dumpPageLogBtn']) {
    const btn = document.getElementById(id);
    if (btn) btn.disabled = !on;
  }
}

/**
 * The body of a dump page whose id resolved to nothing.
 *
 * @param {string} detail The server's message, shown as the hint line.
 * @returns {HTMLElement}
 */
function _dumpPageMissing(detail) {
  const box = document.createElement('div');
  box.className = 'empty';
  const text = document.createElement('p');
  text.className = 'empty-text';
  text.textContent = t('dump.notFound');
  const hint = document.createElement('p');
  hint.className = 'hint';
  hint.textContent = detail;
  const back = document.createElement('button');
  back.type = 'button';
  back.className = 'btn btn-sm';
  back.textContent = t('btn.back');
  back.addEventListener('click', exitDumpPage);
  box.append(text, hint, back);
  return box;
}

/** Hide the dump page.  Navigation is the caller's business: the tab strip
 *  closes it as a side effect of leaving, and the Back button also rewrites
 *  the URL. */
function closeDumpPage() {
  const page = document.getElementById('dumpPage');
  if (page) page.hidden = true;
  // Back to the tab's own title, not the product's: the dump page had the
  // title to itself, and every tab has one now (#1521).
  window.syncTopbarTitle?.();
  _dumpPageEntry = null;
}

/** The Back button: leave the dump and land on the dump list. */
function exitDumpPage() {
  closeDumpPage();
  if (location.hash.startsWith('#dump/')) {
    history.pushState({tab: 'observability'}, '', '#observability');
    window.switchLogView?.('dumps');
    window.goToTab?.('observability');
  }
}

/** The dump as one JSON document, to paste somewhere else. */
function copyDumpPageJson() {
  if (!_dumpPageEntry) return;
  copyText(JSON.stringify(_dumpPageEntry, null, 2));
}

function downloadDumpPage() {
  if (!_dumpPageEntry) return;
  const id = _dumpPageEntry.dump_id || _dumpPageEntry.id;
  const blob = new Blob([JSON.stringify(_dumpPageEntry, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `error-dump-${_dumpPageEntry.model || 'error'}-${id}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
}

function openDumpPageLog() {
  const id = _dumpPageEntry?.request_log_id;
  if (!id) return;
  // Keep the dump open until the log row is found: a pruned row must leave
  // the operator where they were instead of closing the detail first.
  window.jumpToRequestLog?.(id);
}

async function downloadDump(dumpId) {
  try {
    const data = await api.get(`/admin/api/error-dumps/${encodeURIComponent(dumpId)}`);
    const model = data.model || 'error';
    const json = JSON.stringify(data, null, 2);
    const blob = new Blob([json], {type:'application/json'});
    const ts = data.timestamp ? new Date(data.timestamp).toISOString().replace(/[:.]/g,'-').slice(0,19) : dumpId;
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `error-dump-${model}-${ts}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

//: The list route caps a page at 500; both downloads walk pages this size.
const DUMP_DOWNLOAD_PAGE = 500;

async function downloadAllDumps() {
  try {
    const filters = _dumpFilterValues();
    const rows = [];
    // The walk pages by keyset, not by offset: a dump inserted (or pruned)
    // while it runs shifts every offset past it, which showed up as a
    // duplicate row in the file and a skipped one somewhere else.  The last
    // row's `(timestamp, id)` is a position that stays put.
    let before = null;
    for (;;) {
      const page = {limit: DUMP_DOWNLOAD_PAGE};
      if (before) page.before = before;
      const data = await api.get(`/admin/api/error-dumps?${dumpQuery(filters, page)}`);
      const batch = data.entries || [];
      if (!batch.length) break;
      rows.push(...batch);
      if (batch.length < DUMP_DOWNLOAD_PAGE) break;
      const last = batch[batch.length - 1];
      const cursor = {timestamp: last.timestamp, id: last.id};
      // A cursor that does not advance would make this loop run forever;
      // stop rather than spin if the server ever answers out of order.
      if (!cursor.timestamp || !cursor.id) break;
      if (before && cursor.timestamp === before.timestamp && cursor.id === before.id) break;
      before = cursor;
    }
    if (rows.length === 0) { showToast(t('toast.nothingToDownload'), 'error'); return; }
    const json = JSON.stringify(rows, null, 2);
    const blob = new Blob([json], {type:'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `error-dumps-${new Date().toISOString().slice(0,19).replace(/[:.]/g,'-')}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}

function changeDumpPage(dir) {
  S._dumpPage = Math.max(0, S._dumpPage + dir);
  _dumpJumpDirty = false;
  renderDumps();
}

// The dump list paginates in the browser, so a jump is just a re-render at the
// clamped page.  Out-of-range numbers clamp; an empty box is ignored.
function jumpToDumpPage() {
  const input = document.getElementById('dumpPageJump');
  if (!input) return;
  const page = clampPage(input.value, S._dumpTotalPages || 1);
  if (page === null) {
    input.value = String(S._dumpPage + 1);
    _dumpJumpShown = S._dumpPage + 1;
    _dumpJumpDirty = false;
    return;
  }
  input.value = String(page);
  _dumpJumpShown = page;
  _dumpJumpDirty = false;
  S._dumpPage = page - 1;
  renderDumps();
}

function toggleDumpMoreMenu(btn) {
  const menu = document.getElementById('dumpMoreMenu');
  if (menu.classList.contains('open')) { closeMenus(); return; }
  openMenu(menu, btn);
}

function openClearDumpsConfirm() {
  document.getElementById('clearDumpsInput').value = '';
  const btn = document.getElementById('clearDumpsBtn');
  btn.disabled = true; btn.style.opacity = '0.4'; btn.style.cursor = 'not-allowed';
  openModal('clearDumpsModal');
  document.getElementById('clearDumpsInput').focus();
}

function onClearDumpsInput() {
  const matched = document.getElementById('clearDumpsInput').value === 'CLEAR';
  const btn = document.getElementById('clearDumpsBtn');
  btn.disabled = !matched;
  btn.style.opacity = matched ? '1' : '0.4';
  btn.style.cursor = matched ? 'pointer' : 'not-allowed';
}

async function confirmClearDumps() {
  closeModal('clearDumpsModal');
  const res = await api.del('/admin/api/error-dumps');
  // "Cleared" over a refused delete is the worst kind of false positive: the
  // operator stops looking at the dumps and they are still there.
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  showToast(t('toast.dumpsCleared'));
  S._dumpPage = 0;
  invalidateDumpCache();
  renderDumps();
  loadMetrics();
}

function onDumpTimeRangeChange() {
  document.getElementById('dumpDateFrom').value = '';
  document.getElementById('dumpDateTo').value = '';
  window.refreshDateRanges?.();
  renderDumps();
}

/** The profiler mode the segmented control shows. */
function profilingMode() {
  const active = document.querySelector('#profilingModeSeg .active');
  return active?.dataset.mode === 'tracing' ? 'tracing' : 'cprofile';
}

/** Move the profiler mode switch to *mode* ('cprofile' or 'tracing'). */
function setProfilingMode(mode) {
  const seg = document.getElementById('profilingModeSeg');
  if (!seg) return;
  seg.querySelectorAll('label').forEach(label => {
    const active = label.dataset.mode === mode;
    label.classList.toggle('active', active);
    label.setAttribute('aria-checked', String(active));
    label.tabIndex = active ? 0 : -1;
  });
}

function closeDumpTimeCustom(silent) {
  document.getElementById('dumpDateFrom').value = '';
  document.getElementById('dumpDateTo').value = '';
  window.refreshDateRanges?.();
  if (!silent) renderDumps();
}

/** A new id query starts from the first page, or the match stays off-screen. */
function onDumpIdSearchInput() {
  _dumpFilterSoon(true);
}

//: Text filters now ask the server, so a keystroke must not issue a request.
let _dumpFilterTimer = null;

/** Re-render soon, coalescing the keystrokes still arriving. */
function _dumpFilterSoon(resetPage) {
  if (resetPage) S._dumpPage = 0;
  if (_dumpFilterTimer) clearTimeout(_dumpFilterTimer);
  _dumpFilterTimer = setTimeout(() => {
    _dumpFilterTimer = null;
    renderDumps();
  }, 250);
}

function setDumpFacet(selectId, value) {
  const sel = document.getElementById(selectId);
  if (!sel) return;
  sel.value = value;
  sel.dispatchEvent(new Event('change', { bubbles: true }));
  window._syncDumpFacetChips?.();
}

/** Mark the dump chip that matches its hidden select. */
function _syncDumpFacetChips() {
  for (const [selectId, chipId] of [
    ['dumpTimeRange', 'dumpTimeChips'],
    ['dumpStatusFilter', 'dumpStatusChips'],
  ]) {
    const sel = document.getElementById(selectId);
    const chips = document.getElementById(chipId);
    if (!sel || !chips) continue;
    chips.querySelectorAll(':scope > div').forEach(c => {
      c.classList.toggle('active', c.dataset.value === sel.value);
    });
  }
}

function resetDumpFilters() {
  const ids = document.getElementById('dumpIdSearch');
  if (ids) ids.value = '';
  resetSearchableSelect('dumpPhaseFilter');
  resetSearchableSelect('dumpProviderFilter');
  resetSearchableSelect('dumpStatusFilter');
  resetSearchableSelect('dumpModelFilter');
  resetSearchableSelect('dumpApiKeyFilter');
  document.getElementById('dumpTimeRange').value = '';
  closeDumpTimeCustom(true);
  window._syncDumpFacetChips?.();
  renderDumps();
}

// ===================== Charts / Canvas =====================

function renderPersistence(p, totalReq) {
  S._lastPersistence = p;
  S._lastTotalReq = totalReq;
  const el = document.getElementById('dbFooter');
  if (!el) return;
  if (!p) { el.classList.add('hidden'); return; }
  el.classList.remove('hidden');

  const successCap = p.log_max_success || 0;
  const successN = p.log_success_entries || 0;
  const errorN = p.log_error_entries || 0;
  const dumpN = p.dump_entries || 0;
  const dumpCap = p.dump_max || 0;
  const successPct = successCap > 0 ? Math.round((successN / successCap) * 100) : 0;
  const dumpPct = dumpCap > 0 ? Math.round((dumpN / dumpCap) * 100) : 0;
  const fmtN = (n) => Number.isFinite(n) ? n.toLocaleString() : '–';

  el.innerHTML = `
    <span class="seg seg-req" title="${t('footer.tip.req')}"><span class="k">${t('footer.req')}</span><span class="v">${fmtN(totalReq)}</span></span>
    <span class="seg seg-ok" title="${t('footer.tip.ok')}"><span class="k">${t('footer.ok')}</span><span class="v ${capClass(successN, successCap)}">${successN}/${successCap} (${successPct}%)</span></span>
    <span class="seg seg-err" title="${t('footer.tip.err')}"><span class="k">${t('footer.err')}</span><span class="v">${fmtN(errorN)}</span></span>
    <span class="seg seg-dumps" title="${t('footer.tip.dumps')}"><span class="k">${t('footer.dumps')}</span><span class="v ${capClass(dumpN, dumpCap)}">${dumpN}/${dumpCap} (${dumpPct}%)</span></span>
    <span class="seg seg-db" title="${t('footer.tip.db')}"><span class="k">${t('footer.db')}</span><span class="v">${fmtBytesShort(p.db_bytes)}</span></span>
    <span class="seg seg-wal" title="${t('footer.tip.wal')}"><span class="k">WAL</span><span class="v">${fmtBytesShort(p.wal_bytes)}</span></span>
  `;
}

function renderStats(d) {
  const uptime = formatDuration(d.uptime_seconds);
  // Lifetime, not the retained-row count: clearing records must not look like
  // erasing history.  `total_requests` is still in the payload as the number
  // of rows the log currently holds, and the footer shows it.
  const lifetime = d.lifetime_total_requests ?? d.total_requests ?? 0;
  const lifetimeErrors = d.lifetime_total_errors ?? d.total_errors ?? 0;
  const errRate = (lifetime ? (lifetimeErrors / lifetime) * 100 : 0).toFixed(1) + '%';
  // The headline is the canonical total — the same number the API Keys panel
  // and the usage modal show, so the three can be reconciled.  The breakdown
  // below it is exactly that: reasoning rides inside the output, and cache
  // tokens are additive for some providers and a subset of the input for
  // others, so neither is added to the headline.
  const has24h = d.total_tokens_24h != null;
  const tokTotal = has24h ? (d.total_tokens_24h||0) : (d.total_tokens||0);
  const tokIn = has24h ? (d.input_tokens_24h||0) : (d.total_input_tokens||0);
  const tokOut = has24h ? (d.output_tokens_24h||0) : (d.total_output_tokens||0);
  const tokCacheR = has24h ? (d.cache_read_tokens_24h||0) : (d.total_cache_read_tokens||0);
  const tokCacheW = has24h ? (d.cache_creation_tokens_24h||0) : (d.total_cache_creation_tokens||0);
  const tokReason = has24h ? (d.reasoning_tokens_24h||0) : (d.total_reasoning_tokens||0);
  const tokLabel = has24h ? t('stat.tokens24h') : t('stat.totalTokens');
  document.getElementById('statsGrid').innerHTML = `
    <div class="stat-card"><div class="label">${t('stat.totalRequests')}</div><div class="value">${lifetime.toLocaleString()}</div></div>
    <div class="stat-card"><div class="label">${t('stat.errorRate')}</div><div class="value ${d.error_rate > 0.05 ? 'red' : 'green'}">${errRate}</div></div>
    <div class="stat-card"><div class="label">${t('stat.activeStreams')}</div><div class="value blue">${(d.active_streams || 0).toLocaleString()}</div></div>
    <div class="stat-card"><div class="label">${t('stat.uptime')}</div><div class="value">${uptime}</div></div>
    <div class="stat-card"><div class="label">${tokLabel}</div><div class="value">${fmtTokens(tokTotal)}</div><div class="sub">↑${fmtTokens(tokIn)} ↓${fmtTokens(tokOut)}${tokCacheR>0?` · ${t('stat.cacheRead')} ${fmtTokens(tokCacheR)}`:''}${tokCacheW>0?` · ${t('stat.cacheWrite')} ${fmtTokens(tokCacheW)}`:''}${tokReason>0?` · ${t('stat.reasoning')} ${fmtTokens(tokReason)}`:''}</div><div class="sub" style="margin-top:4px"><a href="#" onclick="event.preventDefault();openTokenUsageModal()" style="color:var(--accent);font-size:11px;text-decoration:none">${t('tokenUsage.details')}</a></div></div>
  `;
}

// ===================== Daily Activity Heatmap =====================

// A full year of daily requests/tokens from the persisted daily rollup, so
// purging the request log never erases history.  The read is small and cached
// for a minute while the rest of the dashboard keeps its shorter cadence.
const ACTIVITY_WEEKS = 52;
const ACTIVITY_DAYS = ACTIVITY_WEEKS * 7;
const ACTIVITY_REFRESH_MS = 60000;
const ACTIVITY_VIEW_KEY = 'llm-rosetta-activity-view';
const ACTIVITY_VIEWS = ['daily', '5h', '24h'];
let _activityData = null;
let _activityFetchedAt = 0;
let _activityMetric = 'requests';
let _activityFromRollup = false;
let _activityView = ACTIVITY_VIEWS.includes(localStorage.getItem(ACTIVITY_VIEW_KEY))
  ? localStorage.getItem(ACTIVITY_VIEW_KEY) : 'daily';

function _utcDayKey(date) {
  return date.toISOString().slice(0, 10);
}

function _activityWeekStart(date) {
  const d = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const offset = (d.getUTCDay() + 6) % 7; // Monday = 0
  d.setUTCDate(d.getUTCDate() - offset);
  return d;
}

// Normalize to the peak of the visible series. Keep nonzero buckets visible
// without quantizing them into four colors (or compressing the upper range).
function _activityTint(value, max) {
  if (!Number.isFinite(value) || !Number.isFinite(max) || value <= 0 || max <= 0) return 0;
  return 18 + 62 * Math.min(1, value / max);
}

function _heatmapLegendHtml() {
  const cells = [0, 0.25, 0.5, 0.75, 1]
    .map((ratio) => '<span class="heatmap-cell"' + (ratio > 0
      ? ' data-active style="--activity-tint:' + _activityTint(ratio, 1) + '%"' : '') + '></span>')
    .join('');
  return '<span class="heatmap-legend"><span>' + esc(t('chart.less')) + '</span>'
    + cells + '<span>' + esc(t('chart.more')) + '</span></span>';
}

function _syncActivityControls() {
  document.querySelectorAll('[data-activity-metric]').forEach((btn) => {
    const on = btn.dataset.activityMetric === _activityMetric;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  });
  document.querySelectorAll('[data-activity-view]').forEach((btn) => {
    const on = btn.dataset.activityView === _activityView;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  });
  const daily = _activityView === 'daily';
  const heatmap = document.getElementById('activityHeatmap');
  const histogram = document.getElementById('activityHistogram');
  if (heatmap) heatmap.hidden = !daily;
  if (histogram) histogram.hidden = daily;
  const heatLegend = document.getElementById('activityLegend');
  if (heatLegend) heatLegend.hidden = !daily;
  const histLegend = document.getElementById('chartHistogramLegend');
  if (histLegend) histLegend.hidden = daily;
  const sub = document.getElementById('activitySub');
  if (sub && daily) sub.textContent = t('chart.activitySub', {weeks: String(ACTIVITY_WEEKS)});
  else if (sub && !daily && !_histogramData) sub.textContent = '';
}

function renderActivityHeatmap() {
  const host = document.getElementById('activityHeatmap');
  if (!host) return;
  const legend = document.getElementById('activityLegend');
  if (legend) legend.innerHTML = _heatmapLegendHtml();
  host.setAttribute('aria-label', t('chart.activity'));
  _syncActivityControls();
  const days = _activityData && Array.isArray(_activityData.days) ? _activityData.days : [];
  if (!days.length) {
    host.innerHTML = '<div class="heatmap-empty">' + esc(t('tokenUsage.noData')) + '</div>';
    return;
  }
  const byDay = new Map();
  for (const row of days) {
    if (row && typeof row.day === 'string') byDay.set(row.day, row);
  }
  const todayKey = _utcDayKey(new Date());
  const start = _activityWeekStart(new Date());
  start.setUTCDate(start.getUTCDate() - (ACTIVITY_WEEKS - 1) * 7);
  const valueOf = (row) => {
    if (!row) return 0;
    const rawValue = _activityMetric === 'tokens' ? row.total_tokens : row.request_count;
    return Number(rawValue) || 0;
  };
  const cells = [];
  let max = 0;
  for (let i = 0; i < ACTIVITY_DAYS; i++) {
    const d = new Date(start);
    d.setUTCDate(start.getUTCDate() + i);
    const key = _utcDayKey(d);
    const row = byDay.get(key) || null;
    const value = valueOf(row);
    if (key <= todayKey && value > max) max = value;
    cells.push({ key, row, value, future: key > todayKey });
  }
  const dows = [];
  for (let i = 0; i < 7; i++) {
    const day = new Date(Date.UTC(2024, 0, 1 + i)); // 2024-01-01 is a Monday
    const label = i % 2 === 0
      ? day.toLocaleDateString(undefined, { weekday: 'short', timeZone: 'UTC' })
      : '';
    dows.push('<span class="heatmap-dow">' + esc(label) + '</span>');
  }
  const cellHtml = cells.map((item) => {
    if (item.future) {
      return '<span class="heatmap-cell is-future" aria-hidden="true"></span>';
    }
    const tint = _activityTint(item.value, max);
    const requests = Number(item.row && item.row.request_count) || 0;
    const tokens = Number(item.row && item.row.total_tokens) || 0;
    const dateLabel = new Date(item.key + 'T00:00:00Z').toLocaleDateString(undefined, {
      month: 'short', day: 'numeric', year: 'numeric', timeZone: 'UTC',
    });
    const tip = t(_activityMetric === 'tokens' ? 'chart.activityTipTokens' : 'chart.activityTip', {
      date: dateLabel,
      requests: requests.toLocaleString(),
      tokens: fmtTokens(tokens),
    });
    return '<span class="heatmap-cell"' + (tint > 0
      ? ' data-active style="--activity-tint:' + tint + '%"' : '') + ' title="' + esc(tip)
      + '" aria-label="' + esc(tip) + '"></span>';
  }).join('');
  host.style.setProperty('--heatmap-weeks', String(ACTIVITY_WEEKS));
  host.innerHTML = '<div class="heatmap-body">'
    + '<div class="heatmap-dows" aria-hidden="true">' + dows.join('') + '</div>'
    + '<div class="heatmap-main">'
    + '<div class="heatmap-months" aria-hidden="true"></div>'
    + '<div class="heatmap-grid" role="grid">' + cellHtml + '</div>'
    + '</div></div>';
  const monthsEl = host.querySelector('.heatmap-months');
  if (monthsEl) {
    let lastMonth = -1;
    for (let w = 0; w < ACTIVITY_WEEKS; w++) {
      const d = new Date(start);
      d.setUTCDate(start.getUTCDate() + w * 7);
      const month = d.getUTCMonth();
      if (month === lastMonth) continue;
      lastMonth = month;
      const span = document.createElement('span');
      span.className = 'heatmap-month';
      span.textContent = d.toLocaleDateString(undefined, {month: 'short', timeZone: 'UTC'});
      span.style.gridColumn = String(w + 1);
      span.style.gridRow = '1';
      monthsEl.appendChild(span);
    }
  }
}

async function loadActivityHeatmap(force = false) {
  if (!force && _activityData && Date.now() - _activityFetchedAt < ACTIVITY_REFRESH_MS) {
    if (_activityFromRollup) renderProviderBreakdown(_activityData);
    renderActivityHeatmap();
    return;
  }
  _activityFromRollup = false;
  try {
    const data = await api.get('/admin/api/metrics/activity?days=' + ACTIVITY_DAYS);
    if (data && !data.error) {
      _activityData = data;
      _activityFetchedAt = Date.now();
      _activityFromRollup = true;
      renderProviderBreakdown(data);
    }
  } catch {
    // Rolling upgrade: an older gateway has no rollup endpoint, so read the
    // log-backed view until the new backend is live.
    try {
      const legacy = await api.get('/admin/api/token-usage?days=' + ACTIVITY_DAYS);
      if (legacy && !legacy.error) {
        _activityData = legacy;
        _activityFetchedAt = Date.now();
      }
    } catch { /* keep the previous read; an empty panel is still drawn */ }
  }
  renderActivityHeatmap();
}

function setActivityMetric(metric) {
  _activityMetric = metric === 'tokens' ? 'tokens' : 'requests';
  _syncActivityControls();
  if (_activityView === 'daily') renderActivityHeatmap();
  else if (_histogramData) _renderHistogram(_histogramData);
}

/** Switch the activity unit between the daily calendar and the two short windows. */
function setActivityView(view) {
  if (!ACTIVITY_VIEWS.includes(view)) return;
  _activityView = view;
  localStorage.setItem(ACTIVITY_VIEW_KEY, view);
  _syncActivityControls();
  if (view === 'daily') {
    if (_activityData) renderActivityHeatmap();
    else loadActivityHeatmap();
  } else {
    loadRequestHistogram();
  }
}

// ===================== Usage Breakdown =====================

let _breakdownData = null;
let _breakdownDim = 'provider';
let _breakdownMetric = 'requests';
let _breakdownShowHistorical = localStorage.getItem('llm-rosetta-breakdown-history') !== '0';

/** Names still present in the loaded config for the active breakdown tab. */
function _breakdownCurrentNames() {
  const cfg = S.configData;
  if (!cfg) return null;
  if (_breakdownDim === 'model') return new Set(Object.keys(cfg.models || {}));
  const names = new Set(Object.keys(cfg.providers || {}));
  for (const [groupId, group] of Object.entries(cfg.provider_groups || {})) {
    for (const channel of Object.keys(group.channels || {})) {
      names.add(`${groupId}/${channel}`);
    }
  }
  return names;
}

function _tokenTotals(map) {
  const out = {};
  for (const [key, row] of Object.entries(map || {})) {
    out[key] = row && typeof row === 'object'
      ? Number(row.total_tokens) || 0
      : Number(row) || 0;
  }
  return out;
}

function _breakdownSource(data) {
  // The persisted activity report carries by_provider/by_model entries with
  // request_count and token counters; the metrics snapshot keeps flat counts
  // plus separate token maps.  Accept both so a rolling upgrade still draws.
  if (data && data.by_provider && !data.by_target_provider) {
    const map = _breakdownDim === 'model' ? data.by_model : data.by_provider;
    const out = {};
    for (const [key, row] of Object.entries(map || {})) {
      out[key] = row && typeof row === 'object'
        ? Number(_breakdownMetric === 'tokens' ? row.total_tokens : row.request_count) || 0
        : Number(row) || 0;
    }
    return out;
  }
  if (_breakdownDim === 'model') {
    return _breakdownMetric === 'tokens'
      ? _tokenTotals(data.by_model_tokens)
      : (data.by_model || {});
  }
  return _breakdownMetric === 'tokens'
    ? _tokenTotals(data.by_provider_tokens)
    : (data.by_target_provider || {});
}

function _syncBreakdownControls() {
  document.querySelectorAll('[data-breakdown-metric]').forEach((btn) => {
    const on = btn.dataset.breakdownMetric === _breakdownMetric;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  });
  document.querySelectorAll('[data-breakdown-dim]').forEach((btn) => {
    const on = btn.dataset.breakdownDim === _breakdownDim;
    btn.classList.toggle('is-active', on);
    btn.setAttribute('aria-pressed', String(on));
  });
  const history = document.getElementById('breakdownShowHistory');
  if (history) history.checked = _breakdownShowHistorical;
}

function setBreakdownShowHistorical(on) {
  _breakdownShowHistorical = !!on;
  localStorage.setItem('llm-rosetta-breakdown-history', _breakdownShowHistorical ? '1' : '0');
  _syncBreakdownControls();
  if (_breakdownData) renderProviderBreakdown(_breakdownData);
}

function setBreakdownMetric(metric) {
  _breakdownMetric = metric === 'tokens' ? 'tokens' : 'requests';
  _syncBreakdownControls();
  if (_breakdownData) renderProviderBreakdown(_breakdownData);
}

function setBreakdownDimension(dim) {
  _breakdownDim = dim === 'model' ? 'model' : 'provider';
  _syncBreakdownControls();
  if (_breakdownData) renderProviderBreakdown(_breakdownData);
}

/** Land on the config entry behind a current breakdown row. */
function jumpToBreakdownEntry(name) {
  if (!name || name === 'unknown' || !S.configData) return;
  const currentNames = _breakdownCurrentNames();
  if (!currentNames || !currentNames.has(name)) return;
  if (_breakdownDim === 'model') window.goToModelEntry?.(name);
  else window.goToProviderFromModel?.(name);
}
window.jumpToBreakdownEntry = jumpToBreakdownEntry;

function renderProviderBreakdown(d) {
  _breakdownData = d || {};
  _syncBreakdownControls();
  const grid = document.getElementById('providerBreakdownGrid');
  if (!grid) return;
  const sub = document.getElementById('breakdownSub');
  if (sub) {
    sub.textContent = _breakdownData.by_provider && !_breakdownData.by_target_provider
      ? t('chart.breakdownSub', {weeks: String(ACTIVITY_DAYS / 7)})
      : '';
  }
  // Counters persisted before the unknown bucket was named carry an empty
  // key; merge it with ``unknown`` and give the bucket a readable label so
  // the breakdown never draws a row whose name is blank.
  const totals = {};
  for (const [key, count] of Object.entries(_breakdownSource(_breakdownData))) {
    const bucket = key || 'unknown';
    totals[bucket] = (totals[bucket] || 0) + (Number(count) || 0);
  }
  const currentNames = _breakdownCurrentNames();
  const entries = Object.entries(totals)
    .map(([name, count]) => {
      const unknown = name === 'unknown';
      const historical = !unknown && currentNames !== null && !currentNames.has(name);
      return { name, count, unknown, historical };
    })
    .filter((item) => _breakdownShowHistorical || !item.historical)
    .sort((a, b) => {
      const order = (item) => (item.unknown ? 2 : (item.historical ? 1 : 0));
      const diff = order(a) - order(b);
      return diff !== 0 ? diff : b.count - a.count;
    });
  if (entries.length === 0) {
    grid.innerHTML = '<div class="pb-empty">' + esc(t('empty.data')) + '</div>';
    return;
  }
  const fmt = _breakdownMetric === 'tokens' ? fmtTokens : (v) => v.toLocaleString();
  grid.innerHTML = entries.map((item, i) => {
    const p = item.name;
    const unknownProvider = _breakdownDim === 'provider' && item.unknown;
    const unknownRow = item.unknown ? ' is-unknown' : '';
    const rank = item.unknown ? '\u2013' : String(i + 1);
    const name = unknownProvider
      ? esc(t('stat.unknownProvider')) +
        '<span class="hint-icon">i<span class="menu hint-popup" style="width:300px;text-align:left"'
        + ' data-i18n="hint.stat.unknownProvider">'
        + esc(t('hint.stat.unknownProvider')) + '</span></span>'
      : esc(p);
    const canJump = !item.unknown && !item.historical && currentNames !== null && currentNames.has(p);
    const nameNode = canJump
      ? `<button type="button" class="pb-name pb-jump" title="${esc(t('chart.openEntry'))}" onclick="jumpToBreakdownEntry(${jsArg(p)})">${esc(p)}</button>`
      : `<span class="pb-name">${raw(name)}</span>`;
    const histTag = item.historical
      ? '<span class="pb-historical" title="' + esc(t('hint.breakdownHistorical')) + '">'
        + esc(t('chart.historicalTag')) + '</span>'
      : '';
    const logo = _breakdownDim === 'provider' ? providerLogoHtml(p, 'pb-logo') : '';
    return `<div class="pb-item${esc(unknownRow)}"><span class="pb-rank">${esc(rank)}</span>${raw(logo)}${raw(nameNode)}${raw(histTag)}<span class="pb-count">${esc(fmt(item.count))}</span></div>`;
  }).join('');
}

async function rebuildMetrics() {
  try {
    const res = await api.post('/admin/api/metrics/rebuild');
    if (res && res.error) { showToast(res.error, 'error'); return; }
    const n = res.rebuilt_from || 0;
    const before = res.before || {};
    const after = res.counters || {};
    const diffs = [];
    const check = (label, b, a) => { if (b !== a) diffs.push(`${label}: ${b} → ${a}`); };
    const fields = ['total_requests', 'total_errors', 'total_streams',
      'total_input_tokens', 'total_output_tokens', 'total_cache_read_tokens',
      'total_cache_creation_tokens', 'total_reasoning_tokens'];
    for (const f of fields) check(f, before[f] || 0, after[f] || 0);
    if (diffs.length === 0) {
      showToast(t('toast.metricsRebuilt').replace('{n}', n) + ' — counters consistent ✓');
    } else {
      showToast(t('toast.metricsRebuilt').replace('{n}', n) + ' — fixed: ' + diffs.join(', '));
    }
    loadMetrics();
  } catch (e) { showToast(t('toast.metricsRebuildFailed'), 'error'); }
}

function _chartSetup(canvasId) {
  const canvas = document.getElementById(canvasId);
  const ctx = canvas.getContext('2d');
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.scale(dpr, dpr);
  const w = rect.width, h = rect.height;
  ctx.clearRect(0, 0, w, h);
  const cs = getComputedStyle(document.documentElement);
  return { canvas, ctx, w, h, cs };
}

function _drawAxes(ctx, w, h, cs, maxVal, padL, padR, padT, padB, opts = {}) {
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;
  const gridColor = cs.getPropertyValue('--hairline').trim();
  const dimColor = cs.getPropertyValue('--text-dim').trim();

  ctx.strokeStyle = gridColor;
  ctx.lineWidth = 0.5;
  for (let i = 0; i <= 4; i++) {
    const y = padT + (chartH / 4) * i;
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
  }

  ctx.fillStyle = dimColor;
  ctx.font = '10px sans-serif';
  ctx.textAlign = 'right';
  for (let i = 0; i <= 4; i++) {
    const y = padT + (chartH / 4) * i;
    const val = maxVal * (1 - i / 4);
    const decimals = maxVal >= 10 ? 0 : maxVal >= 1 ? 1 : maxVal >= 0.1 ? 2 : 3;
    ctx.fillText(val.toFixed(decimals), padL - 6, y + 3);
  }

  // A chart with its own time span draws its own marks.
  if (opts.labels === false) return;
  const labels = Array.isArray(opts.labels)
    ? opts.labels
    : [t('chart.axis60sStart'), t('chart.axis60sMid'), t('chart.axisNow')];
  ctx.textAlign = 'center';
  ctx.fillText(labels[0], padL, h - 4);
  ctx.fillText(labels[1], padL + chartW / 2, h - 4);
  ctx.fillText(labels[2], padL + chartW, h - 4);
}

function _setMonitorSub(id, text) {
  const el = document.getElementById(id);
  if (el) el.textContent = text || '';
}

function _fmtRate(value) {
  if (!Number.isFinite(value)) return '0';
  if (Number.isInteger(value)) return String(value);
  if (value >= 10) return value.toFixed(1);
  if (value >= 1) return value.toFixed(2);
  return value.toFixed(3);
}

function drawThroughputChart(canvasId, series, bucketSeconds = 1, timeLabels = null) {
  const { ctx, w, h, cs } = _chartSetup(canvasId);
  const padL = 36, padR = 8, padT = 8, padB = 22;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;

  const seconds = Math.max(1, Number(bucketSeconds) || 1);
  const values = (series || []).map(s => (Number(s.count) || 0) / seconds);
  const rawMax = values.reduce((m, v) => Math.max(m, v), 0);
  const maxVal = rawMax > 0 ? rawMax : 1;
  _drawAxes(ctx, w, h, cs, maxVal, padL, padR, padT, padB, { labels: timeLabels || undefined });

  if (values.length === 0 || rawMax === 0) {
    _setMonitorSub('throughputSub', '');
    ctx.fillStyle = cs.getPropertyValue('--text-dim').trim();
    ctx.font = '13px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(t('empty.data'), padL + chartW / 2, padT + chartH / 2);
    return;
  }
  _setMonitorSub('throughputSub', t('chart.throughputSub', {
    now: _fmtRate(values[values.length - 1]),
    peak: _fmtRate(rawMax),
  }));

  const accentColor = cs.getPropertyValue('--accent').trim();
  const negColor = cs.getPropertyValue('--neg').trim();
  const fillColor = cs.getPropertyValue('--accent-subtle').trim() || 'rgba(0,0,0,0.08)';
  const n = values.length;
  const stepW = chartW / n;

  // Step-after area fill
  ctx.beginPath();
  ctx.moveTo(padL, padT + chartH);
  for (let i = 0; i < n; i++) {
    const x = padL + i * stepW;
    const y = padT + chartH - (values[i] / maxVal) * chartH;
    ctx.lineTo(x, y);
    ctx.lineTo(x + stepW, y);
  }
  ctx.lineTo(padL + chartW, padT + chartH);
  ctx.closePath();
  ctx.fillStyle = fillColor;
  ctx.fill();

  // Step-after stroke
  ctx.beginPath();
  for (let i = 0; i < n; i++) {
    const x = padL + i * stepW;
    const y = padT + chartH - (values[i] / maxVal) * chartH;
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    ctx.lineTo(x + stepW, y);
  }
  ctx.strokeStyle = accentColor;
  ctx.lineWidth = 1.6;
  ctx.lineJoin = 'round';
  ctx.stroke();

  // Error seconds get a small red dot on the line.
  ctx.fillStyle = negColor;
  for (let i = 0; i < n; i++) {
    if (!series[i] || !series[i].errors) continue;
    const x = padL + (i + 0.5) * stepW;
    const y = padT + chartH - (values[i] / maxVal) * chartH;
    ctx.beginPath();
    ctx.arc(x, y, 2.4, 0, Math.PI * 2);
    ctx.fill();
  }

  // Current reading marker.
  const lastX = padL + (n - 0.5) * stepW;
  const lastY = padT + chartH - (values[n - 1] / maxVal) * chartH;
  ctx.beginPath();
  ctx.arc(lastX, lastY, 3, 0, Math.PI * 2);
  ctx.fillStyle = accentColor;
  ctx.fill();
}

let _latencySeries = null;
let _latencyPoints = [];
let _latencyHoverIdx = -1;
let _latencyTip = null;
let _latencyAggregated = false;
let _latencyTimeLabels = null;

function _fmtLatencyBound(ms) {
  if (!(ms > 0)) return '0ms';
  if (ms >= 1000) {
    const s = ms / 1000;
    return `${s >= 10 ? s.toFixed(0) : s.toFixed(1)}s`;
  }
  return `${Math.round(ms)}ms`;
}

/** Quantile bands over the plotted latency values. */
function _latencyBands(values) {
  const sorted = (values || []).filter((v) => Number.isFinite(v) && v > 0).sort((a, b) => a - b);
  let fastMax = 1000;
  let midMax = 3000;
  let allFast = false;
  if (sorted.length >= 20) {
    const at = (q) => sorted[Math.min(sorted.length - 1, Math.floor(q * (sorted.length - 1)))];
    const p50 = at(0.5);
    const p95 = at(0.95);
    if (p95 < 500) {
      allFast = true;
    } else {
      fastMax = p50;
      midMax = Math.max(p95, p50);
    }
  }
  return {
    fastMax,
    midMax,
    allFast,
    levelOf(ms) {
      if (allFast || ms <= fastMax) return 0;
      return ms <= midMax ? 1 : 2;
    },
  };
}

function _renderLatencyLegend(bands) {
  const wrappers = document.querySelectorAll('.latency-legend-item');
  if (bands && bands.allFast) {
    wrappers.forEach((el, i) => { el.hidden = i !== 0; });
    const fast = document.getElementById('latencyLegendFast');
    if (fast) fast.textContent = t('chart.latencyP95Floor');
    return;
  }
  wrappers.forEach((el) => { el.hidden = false; });
  const fastMax = bands ? bands.fastMax : 1000;
  const midMax = bands ? bands.midMax : 3000;
  const fast = document.getElementById('latencyLegendFast');
  const mid = document.getElementById('latencyLegendMid');
  const slow = document.getElementById('latencyLegendSlow');
  if (fast) fast.textContent = t('chart.latencyFastBand', { v: _fmtLatencyBound(fastMax) });
  if (mid) mid.textContent = t('chart.latencyMidBand', { v: _fmtLatencyBound(midMax) });
  if (slow) slow.textContent = t('chart.latencySlowBand', { v: _fmtLatencyBound(midMax) });
}

function _latencyBucketLabel(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '';
  const opts = { hour: '2-digit', minute: '2-digit' };
  if (_monitorRange === '24h') { opts.month = 'short'; opts.day = 'numeric'; }
  return d.toLocaleString(undefined, opts);
}

function _latencyTipEl(canvas) {
  const box = canvas?.closest('.chart-box');
  if (!box) return null;
  if (_latencyTip && document.contains(_latencyTip)) return _latencyTip;
  const tip = document.createElement('div');
  tip.className = 'chart-tip';
  box.appendChild(tip);
  _latencyTip = tip;
  return tip;
}

function drawLatencyChart(canvasId, series, hoverIdx = -1, aggregated = undefined, timeLabels = null) {
  if (aggregated !== undefined) _latencyAggregated = aggregated;
  if (timeLabels) _latencyTimeLabels = timeLabels;
  const agg = _latencyAggregated;
  _latencySeries = series || [];
  _latencyHoverIdx = hoverIdx;
  const { ctx, w, h, cs } = _chartSetup(canvasId);
  const padL = 36, padR = 8, padT = 8, padB = 22;
  const chartW = w - padL - padR;
  const chartH = h - padT - padB;

  const n = _latencySeries.length;
  const stepW = n ? chartW / n : chartW;
  const buckets = [];
  const points = [];
  if (agg) {
    _latencySeries.forEach((entry, si) => {
      const count = Number(entry.count) || 0;
      if (!count) return;
      const avg = Number(entry.avg_ms) || 0;
      const p95 = Number(entry.p95_ms) || 0;
      const max = Number(entry.max_ms) || 0;
      const x = padL + (si + 0.5) * stepW;
      buckets.push({ t: entry.t, avg, p95, count, x, errors: Number(entry.errors) || 0 });
      points.push({
        x, y: 0, ms: p95, avg, max, count, agg: true,
        t: entry.t, label: _latencyBucketLabel(entry.t), idx: points.length,
      });
    });
  } else {
    _latencySeries.forEach((entry, si) => {
      const samples = entry.latencies || [];
      if (!samples.length && !(Number(entry.count) > 0)) return;
      const count = Number(entry.count) || samples.length;
      const avg = Number(entry.avg_ms) || (samples.length
        ? samples.reduce((a, b) => a + b, 0) / samples.length
        : 0);
      const xStart = padL + si * stepW;
      const spread = Math.max(0, stepW - 2);
      buckets.push({ t: entry.t, avg, count, x: xStart + stepW / 2, errors: Number(entry.errors) || 0 });
      samples.forEach((ms, j) => {
        const x = xStart + 1 + ((j + 0.5) / samples.length) * spread;
        points.push({ x, y: 0, ms: Number(ms) || 0, t: entry.t, idx: points.length });
      });
    });
  }
  const maxMs = points.reduce((m, p) => Math.max(m, p.agg ? Math.max(p.ms, p.avg) : p.ms), 1);
  _drawAxes(ctx, w, h, cs, maxMs, padL, padR, padT, padB, {
    labels: _latencyTimeLabels || undefined,
  });

  if (!points.length) {
    _setMonitorSub('latencySub', '');
    _renderLatencyLegend(_latencyBands([]));
    _latencyPoints = [];
    ctx.fillStyle = cs.getPropertyValue('--text-dim').trim();
    ctx.font = '13px sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText(t('empty.data'), padL + chartW / 2, padT + chartH / 2);
    return;
  }

  const totalCount = buckets.reduce((a, b) => a + (b.count || 0), 0) || points.length;
  const weightedAvg = buckets.length
    ? buckets.reduce((a, b) => a + b.avg * (b.count || 1), 0) / buckets.reduce((a, b) => a + (b.count || 1), 0)
    : 0;
  const peakMs = agg ? points.reduce((m, p) => Math.max(m, p.max), 0) : maxMs;
  _setMonitorSub('latencySub', t('chart.latencySub', {
    avg: String(Math.round(weightedAvg || (points.reduce((a, p) => a + p.ms, 0) / points.length))),
    max: String(Math.round(peakMs)),
  }));

  const infoColor = cs.getPropertyValue('--info').trim();
  const warnColor = cs.getPropertyValue('--warn').trim();
  const negColor = cs.getPropertyValue('--neg').trim();
  const levelColor = [infoColor, warnColor, negColor];
  const bands = _latencyBands(points.map((p) => p.ms));
  _renderLatencyLegend(bands);
  for (const p of points) p.level = bands.levelOf(p.ms);

  const yFor = (ms) => padT + chartH - (ms / maxMs) * chartH;
  for (const p of points) p.y = yFor(p.ms);
  _latencyPoints = points;

  // Average line and its light fill behind the plotted points.
  if (buckets.length > 1) {
    ctx.beginPath();
    buckets.forEach((b, i) => {
      const y = yFor(b.avg);
      if (i === 0) ctx.moveTo(b.x, y); else ctx.lineTo(b.x, y);
    });
    ctx.lineTo(buckets[buckets.length - 1].x, padT + chartH);
    ctx.lineTo(buckets[0].x, padT + chartH);
    ctx.closePath();
    ctx.fillStyle = infoColor;
    ctx.globalAlpha = 0.07;
    ctx.fill();
    ctx.globalAlpha = 1;

    ctx.beginPath();
    buckets.forEach((b, i) => {
      const y = yFor(b.avg);
      if (i === 0) ctx.moveTo(b.x, y); else ctx.lineTo(b.x, y);
    });
    ctx.strokeStyle = infoColor;
    ctx.lineWidth = 1.3;
    ctx.globalAlpha = 0.8;
    ctx.lineJoin = 'round';
    ctx.stroke();
    ctx.globalAlpha = 1;
  }

  if (agg) {
    // Bucketed window: one p95 point per non-empty bucket, connected and
    // coloured by the same quantile bands as the live per-request view.
    ctx.lineWidth = 1.4;
    ctx.globalAlpha = 0.75;
    ctx.lineJoin = 'round';
    for (let level = 0; level < 3; level++) {
      ctx.beginPath();
      for (let i = 1; i < points.length; i++) {
        if (points[i].level !== level) continue;
        const a = points[i - 1];
        const b = points[i];
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.strokeStyle = levelColor[level];
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const radius = 2.4;
    for (const p of points) {
      const hot = p.idx === _latencyHoverIdx;
      ctx.fillStyle = levelColor[p.level];
      ctx.globalAlpha = hot ? 1 : 0.8;
      ctx.beginPath();
      ctx.arc(p.x, p.y, hot ? radius + 1.8 : radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  } else {
    // Per-request line and dots.  At high concurrency dots overlap into a
    // solid band, so subsample the dots while keeping the connecting line and
    // the average line above as the trend signal.  Line segments take the
    // colour of their later point.
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.3;
    ctx.lineJoin = 'round';
    for (let level = 0; level < 3; level++) {
      ctx.beginPath();
      for (let i = 1; i < points.length; i++) {
        if (points[i].level !== level) continue;
        const a = points[i - 1];
        const b = points[i];
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
      }
      ctx.strokeStyle = levelColor[level];
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    const dotStride = Math.max(1, Math.ceil(points.length / 180));
    const radius = points.length > 80 ? 1.5 : (points.length > 30 ? 1.9 : 2.4);
    for (const p of points) {
      const hot = p.idx === _latencyHoverIdx;
      if (!hot && p.idx % dotStride !== 0) continue;
      ctx.fillStyle = levelColor[p.level];
      ctx.globalAlpha = hot ? 1 : 0.65;
      ctx.beginPath();
      ctx.arc(p.x, p.y, hot ? radius + 1.8 : radius, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  // A short red tick along the baseline marks seconds that had errors.
  ctx.fillStyle = negColor;
  for (let si = 0; si < n; si++) {
    if (!(_latencySeries[si] && _latencySeries[si].errors)) continue;
    const x = padL + (si + 0.5) * stepW;
    ctx.fillRect(x - 1.5, padT + chartH - 4, 3, 4);
  }
  _wireLatencyHover(document.getElementById(canvasId));
}
/** Wire hover once; the canvas element itself survives every repaint. */
function _wireLatencyHover(canvas) {
  if (!canvas || canvas._latHoverWired) return;
  canvas._latHoverWired = true;
  canvas.addEventListener('mousemove', (e) => {
    const points = _latencyPoints;
    if (!points.length) return;
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const y = e.clientY - rect.top;
    let best = -1;
    let bestDist = 80;
    for (const p of points) {
      const dx = p.x - x;
      const dy = p.y - y;
      const d = dx * dx + dy * dy;
      if (d < bestDist) { bestDist = d; best = p.idx; }
    }
    if (best === -1) {
      if (_latencyHoverIdx !== -1) {
        _latencyHoverIdx = -1;
        drawLatencyChart(canvas.id, _latencySeries, -1);
      }
      if (_latencyTip) _latencyTip.classList.remove('show');
      return;
    }
    if (best !== _latencyHoverIdx) {
      drawLatencyChart(canvas.id, _latencySeries, best);
    }
    const p = points[best];
    const tip = _latencyTipEl(canvas);
    if (!tip) return;
    if (p.agg) {
      tip.textContent = t('chart.latencyAggTip', {
        when: p.label || '',
        p95: String(Math.round(p.ms)),
        avg: String(Math.round(p.avg)),
        max: String(Math.round(p.max)),
        count: String(p.count),
      });
    } else {
      const when = p.t === 0
        ? t('chart.axisNow')
        : t('chart.secondsAgo', { n: String(Math.abs(Number(p.t) || 0)) });
      tip.textContent = t('chart.latencyTip', { when, ms: String(Math.round(p.ms)) });
    }
    tip.classList.add('show');
    const box = canvas.closest('.chart-box');
    const boxRect = box.getBoundingClientRect();
    const left = Math.min(Math.max(8, x + 12), boxRect.width - tip.offsetWidth - 8);
    const top = Math.max(6, y - tip.offsetHeight - 8);
    tip.style.left = `${left}px`;
    tip.style.top = `${top}px`;
  });
  canvas.addEventListener('mouseleave', () => {
    if (_latencyTip) _latencyTip.classList.remove('show');
    if (_latencyHoverIdx !== -1) {
      _latencyHoverIdx = -1;
      drawLatencyChart(canvas.id, _latencySeries, -1);
    }
  });
}


// ===================== Token Usage Modal =====================

let _tokenUsageDays = 1;

function openTokenUsageModal() {
  _tokenUsageDays = 1;
  const rangeCtrl = document.getElementById('tokenUsageRange');
  if (rangeCtrl) {
    rangeCtrl.querySelectorAll('label').forEach((l, i) => {
      l.classList.toggle('active', i === 0);
    });
  }
  const kSel = document.getElementById('tokenUsageKeyFilter');
  if (kSel) {
    const labels = (S.keysData && S.keysData.keys) || [];
    const allLabels = [...new Set([...labels.map(k => k.label), ...S.logKeyLabels].filter(Boolean))].sort();
    kSel.innerHTML = `<option value="">${t('filter.allKeys')}</option>` + allLabels.map(l => `<option value="${esc(l)}">${esc(l)}</option>`).join('');
    resetSearchableSelect('tokenUsageKeyFilter');
  }
  openModal('tokenUsageModal');
  loadTokenUsage();
}

function setTokenUsageRange(days) {
  _tokenUsageDays = days;
  const rangeCtrl = document.getElementById('tokenUsageRange');
  if (rangeCtrl) {
    const vals = [1, 7, 30];
    rangeCtrl.querySelectorAll('label').forEach((l, i) => {
      l.classList.toggle('active', vals[i] === days);
    });
  }
  loadTokenUsage();
}

async function loadTokenUsage() {
  const keyFilter = document.getElementById('tokenUsageKeyFilter')?.value || '';
  let url = `/admin/api/token-usage?days=${_tokenUsageDays}`;
  if (keyFilter) url += `&api_key_label=${encodeURIComponent(keyFilter)}`;
  try {
    const data = await api.get(url);
    renderTokenUsageTable(data);
  } catch { /* ignore */ }
}

function renderTokenUsageChart(days) {
  const host = document.getElementById('tokenUsageChart');
  if (!host) return;
  host.replaceChildren();
  if (!days.length) {
    const empty = document.createElement('div');
    empty.className = 'heatmap-empty';
    empty.textContent = t('tokenUsage.noData');
    host.appendChild(empty);
    return;
  }
  // Newest first from the API; the chart reads left to right in time order.
  const ordered = days.slice().reverse();
  const values = ordered.map((d) => Number(d.total_tokens) || 0);
  const max = Math.max(1, ...values);
  const wrap = document.createElement('div');
  wrap.className = 'rq-wrap';
  const plot = document.createElement('div');
  plot.className = 'hist-plot';
  ordered.forEach((d, i) => {
    const value = values[i];
    const bar = document.createElement('div');
    bar.className = 'hist-bar';
    bar.style.setProperty('--activity-tint', _activityTint(value, max) + '%');
    const tip = t('chart.activityTipTokens', {
      date: d.day,
      requests: (Number(d.request_count) || 0).toLocaleString(),
      tokens: fmtTokens(Number(d.total_tokens) || 0),
    });
    bar.title = tip;
    bar.setAttribute('aria-label', tip);
    if (value > 0) {
      const stack = document.createElement('div');
      stack.className = 'hist-stack';
      stack.style.height = `${Math.max(2, (value / max) * 100)}%`;
      const ok = document.createElement('div');
      ok.className = 'hist-seg-ok';
      ok.style.flex = '1 1 auto';
      stack.appendChild(ok);
      bar.appendChild(stack);
    }
    plot.appendChild(bar);
  });
  const axis = document.createElement('div');
  axis.className = 'rq-axis';
  const marks = Math.min(5, ordered.length);
  const seen = new Set();
  for (let k = 0; k < marks; k++) {
    const idx = marks === 1 ? 0 : Math.round((k * (ordered.length - 1)) / (marks - 1));
    if (seen.has(idx)) continue;
    seen.add(idx);
    const span = document.createElement('span');
    span.textContent = String(ordered[idx].day || '').slice(5);
    axis.appendChild(span);
  }
  wrap.appendChild(plot);
  wrap.appendChild(axis);
  host.appendChild(wrap);
}

function renderTokenUsageTable(data) {
  const tbody = document.getElementById('tokenUsageTable');
  const summaryEl = document.getElementById('tokenUsageSummary');
  const days = data.days || [];
  const totals = data.totals || {};

  renderTokenUsageChart(days);

  if (days.length === 0) {
    tbody.innerHTML = `<tr><td colspan="8" style="color:var(--text-dim)">${t('tokenUsage.noData')}</td></tr>`;
    summaryEl.innerHTML = '';
    return;
  }

  summaryEl.innerHTML = `<div style="display:flex;gap:16px;flex-wrap:wrap;padding:10px 12px;background:var(--bg);border:1px solid var(--hairline);border-radius:var(--radius);font-size:12px">
    <span><strong>${t('tokenUsage.summary')}</strong></span>
    <span>${t('tokenUsage.col.requests')}: <strong>${(totals.request_count||0).toLocaleString()}</strong></span>
    <span>↑ <strong>${fmtTokens(totals.input_tokens||0)}</strong></span>
    <span>↓ <strong>${fmtTokens(totals.output_tokens||0)}</strong></span>
    <span>${t('stat.cacheRead')} <strong>${fmtTokens(totals.cache_read_tokens||0)}</strong></span>
    <span>${t('stat.cacheWrite')} <strong>${fmtTokens(totals.cache_creation_tokens||0)}</strong></span>
    <span>${t('stat.reasoning')} <strong>${fmtTokens(totals.reasoning_tokens||0)}</strong></span>
    <span>${t('tokenUsage.col.total')}: <strong>${fmtTokens(totals.total_tokens||0)}</strong></span>
  </div>`;

  tbody.innerHTML = days.map(d => `<tr>
    <td>${esc(d.day)}</td>
    <td class="col-num">${d.request_count.toLocaleString()}</td>
    <td class="col-num">${fmtTokens(d.input_tokens)}</td>
    <td class="col-num">${fmtTokens(d.output_tokens)}</td>
    <td class="col-num">${fmtTokens(d.cache_read_tokens)}</td>
    <td class="col-num">${fmtTokens(d.cache_creation_tokens)}</td>
    <td class="col-num">${fmtTokens(d.reasoning_tokens)}</td>
    <td class="col-num"><strong>${fmtTokens(d.total_tokens)}</strong></td>
  </tr>`).join('');
}

// ===================== Cross-linking =====================

async function backfillDumpLogIds() {
  try {
    const res = await api.post('/admin/api/error-dumps/backfill-log-ids');
    if (res && res.error) { showToast(res.error, 'error'); return; }
    // Queued on the job envelope: the match count arrives on the board, so
    // the button reports the job and refreshes the table when it ends.
    if (res && res.accepted) {
      showToast(t('toast.backfillQueued'));
      window.loadJobs?.();
      _watchDumpBackfill(res.job_id);
    }
  } catch(e) { showToast(t('toast.backfillFailed'), 'error'); }
}

/** Refresh the dump table when a queued log-id backfill ends. */
async function _watchDumpBackfill(jobId) {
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
  invalidateDumpCache();
  renderDumps();
  window.loadJobs?.();
}



function jumpToRequestLog(requestLogId) {
  api.get('/admin/api/requests/' + requestLogId).then(function(entry) {
    if (!entry || entry.error) { showToast(t('toast.logEntryNotFound'), 'error'); return; }
    S._highlightLogId = requestLogId;
    if (S._highlightLogIdTimer) clearTimeout(S._highlightLogIdTimer);
    S._highlightLogIdTimer = setTimeout(function() {
      S._highlightLogId = null;
      S._highlightLogIdTimer = null;
    }, 10000);
    const offset = entry._offset || 0;
    const pageSize = LOG_LIMIT;
    S.logOffset = Math.floor(offset / pageSize) * pageSize;
    S._keepLogOffset = true;
    // The log panel may be showing dumps or ops; the jump is to the request
    // list, so put that view up first.  Close an open dump overlay only after
    // the row was found.
    if (document.getElementById('dumpPage')?.hidden === false) closeDumpPage();
    if (S._logView !== 'requests') window.switchLogView?.('requests');
    goToTab('observability', function() {
      resetSearchableSelect('filterModel');
      resetSearchableSelect('filterStatus');
      resetSearchableSelect('filterApiKey');
      const provider = document.getElementById('filterProvider');
      if (provider) provider.value = '';
      _syncLogProviderBtn('');
      resetMenuFilter(document.getElementById('logProviderMenu'));
      setTimeout(function() { loadLogs(); }, 300);
    });
  }, function() { showToast(t('toast.logEntryLoadFailed'), 'error'); });
}

// ===================== Bulk Select =====================

if (!S._selectedDumpIds) S._selectedDumpIds = new Set();
//: Rows the operator deleted whose job is still running.  The list is served
//: by the server, so nothing hides them until the worker commits; the panel
//: drops them from its own view and forgets them when the job ends.
if (!S._pendingDumpDeleteIds) S._pendingDumpDeleteIds = new Set();

function _updateBulk(tbodyId, barId, countId) {
  const checked = document.querySelectorAll('#' + tbodyId + ' .row-check:checked');
  document.getElementById(countId).textContent = checked.length;
  document.getElementById(barId).style.display = checked.length > 0 ? 'flex' : 'none';
  if (checked.length === 0) {
    const headerCb = document.getElementById(tbodyId)?.closest('table')?.querySelector('thead .row-check');
    if (headerCb) headerCb.checked = false;
  }
}
function _selectAll(headerCb, tbodyId, barId, countId) {
  document.querySelectorAll('#' + tbodyId + ' .row-check').forEach(cb => cb.checked = headerCb.checked);
  _updateBulk(tbodyId, barId, countId);
}

function selectAllProfiling(cb) { _selectAll(cb, 'profilingResults', 'profilingBulkBar', 'profilingBulkCount'); }
function updateProfilingBulk() { _updateBulk('profilingResults', 'profilingBulkBar', 'profilingBulkCount'); }
async function bulkDownloadProfiling() {
  const indices = [...document.querySelectorAll('#profilingResults .row-check:checked')].map(cb => parseInt(cb.dataset.index));
  if (!indices.length) return;
  for (const i of indices) { await downloadFlamegraph(i, 'profile'); }
  showToast(t('toast.downloaded', {count: String(indices.length)}));
}

function selectAllCapture(cb) { _selectAll(cb, 'captureResults', 'captureBulkBar', 'captureBulkCount'); }
function updateCaptureBulk() { _updateBulk('captureResults', 'captureBulkBar', 'captureBulkCount'); }
async function bulkDownloadCapture() {
  const indices = [...document.querySelectorAll('#captureResults .row-check:checked')].map(cb => parseInt(cb.dataset.index));
  if (!indices.length) return;
  const results = [];
  for (const i of indices) {
    try { results.push(await api.get('/admin/api/capture/results/' + i)); } catch {}
  }
  if (!results.length) return;
  const blob = new Blob([JSON.stringify(results, null, 2)], {type:'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `captures-selected-${new Date().toISOString().slice(0,19).replace(/[:.]/g,'-')}.json`;
  a.click(); URL.revokeObjectURL(a.href);
  showToast(t('toast.downloaded', {count: String(results.length)}));
}

function selectAllDumps(cb) {
  document.querySelectorAll('#dumpTable .row-check').forEach(c => {
    c.checked = cb.checked;
    if (cb.checked) S._selectedDumpIds.add(c.dataset.id);
    else S._selectedDumpIds.delete(c.dataset.id);
  });
  _updateDumpBulkBar();
}
function updateDumpBulk() {
  document.querySelectorAll('#dumpTable .row-check').forEach(c => {
    if (c.checked) S._selectedDumpIds.add(c.dataset.id);
    else S._selectedDumpIds.delete(c.dataset.id);
  });
  _updateDumpBulkBar();
}
/** Label the whole-set buttons with what they would act on. */
function _syncDumpScopeButtons(total) {
  const btn = document.getElementById('dumpSelectFilteredBtn');
  if (btn) {
    btn.textContent = t('btn.selectFiltered', {count: String(total)});
    btn.disabled = total === 0;
  }
  const inv = document.getElementById('dumpInvertBtn');
  if (inv) inv.disabled = total === 0;
}

/** Add every row the filters keep, on every page, to the selection. */
async function selectAllFilteredDumps() {
  let ids;
  try { ids = await _dumpMatchingIds(); }
  catch (e) { showToast(t('toast.loadFailed'), 'error'); return; }
  ids.forEach(id => S._selectedDumpIds.add(id));
  renderDumps();
  _updateDumpBulkBar();
}

/** Flip every filtered row: selected becomes not, and the other way round. */
async function invertDumpSelection() {
  let ids;
  try { ids = await _dumpMatchingIds(); }
  catch (e) { showToast(t('toast.loadFailed'), 'error'); return; }
  ids.forEach(id => {
    if (S._selectedDumpIds.has(id)) S._selectedDumpIds.delete(id);
    else S._selectedDumpIds.add(id);
  });
  renderDumps();
  _updateDumpBulkBar();
}

/** Make the header box describe the page that is on screen.
 *
 *  The box sits in static markup while the rows are re-rendered on every load
 *  and page change, so it used to keep the state of the page that just went
 *  away: still checked while the new rows were not.  The next click then
 *  "cleared" rows that were already clear and did nothing visible, and only
 *  the click after that selected anything.  Deriving it from the rows fixes
 *  the two-click report and adds the partial state for free.
 */
function _syncDumpHeader() {
  const head = document.querySelector('#dumpTable')?.closest('table')?.querySelector('thead .row-check');
  if (!head) return;
  const rows = [...document.querySelectorAll('#dumpTable .row-check')];
  const checked = rows.filter(c => c.checked).length;
  head.checked = rows.length > 0 && checked === rows.length;
  head.indeterminate = checked > 0 && checked < rows.length;
}

function _updateDumpBulkBar() {
  document.getElementById('dumpBulkCount').textContent = S._selectedDumpIds.size;
  document.getElementById('dumpBulkBar').style.display = S._selectedDumpIds.size > 0 ? 'flex' : 'none';
  _syncDumpHeader();
}
/** Drop every selected dump, on this page or another. */
function clearDumpSelection() {
  S._selectedDumpIds.clear();
  document.querySelectorAll('#dumpTable .row-check').forEach(c => { c.checked = false; });
  _updateDumpBulkBar();
}

async function bulkDownloadDumps() {
  const ids = [...S._selectedDumpIds];
  if (!ids.length) return;
  try {
    // One row set per request: the route binds each id as a separate SQL
    // variable, so the selection is chunked to the size it accepts.
    const rows = [];
    for (let i = 0; i < ids.length; i += DUMP_DOWNLOAD_PAGE) {
      const chunk = ids.slice(i, i + DUMP_DOWNLOAD_PAGE)
        .map(encodeURIComponent).join(',');
      const data = await api.get(
        `/admin/api/error-dumps?limit=${DUMP_DOWNLOAD_PAGE}&offset=0&ids=${chunk}`);
      rows.push(...(data.entries || []));
    }
    const blob = new Blob([JSON.stringify(rows, null, 2)], {type:'application/json'});
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `error-dumps-selected-${new Date().toISOString().slice(0,19).replace(/[:.]/g,'-')}.json`;
    a.click(); URL.revokeObjectURL(a.href);
    showToast(t('toast.downloaded', {count: String(rows.length)}));
  } catch (e) { showToast(t('toast.downloadFailed'), 'error'); }
}
async function bulkDeleteDumps() {
  if (!S._selectedDumpIds.size) return;
  const ids = [...S._selectedDumpIds];
  if (!await confirmDialog(t('confirm.deleteDumps', {count: String(ids.length)}), { danger: true })) return;
  // One job, one request: a selection is arbitrary rows, and deleting them
  // inline was one round-trip (and one body sweep) per dump.
  const res = await api.post('/admin/api/error-dumps/delete', { ids });
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  for (const id of ids) S._pendingDumpDeleteIds.add(id);
  S._selectedDumpIds.clear();
  _updateDumpBulkBar();
  showToast(t('toast.dumpsQueued', {count: String(ids.length)}));
  window.loadJobs?.();
  invalidateDumpCache();
  renderDumps();
  _watchDumpDeleteJob(res.job_id);
}

/** Refresh the list when the delete job ends, then forget the local hide. */
async function _watchDumpDeleteJob(jobId) {
  const finished = new Set(['succeeded', 'failed', 'cancelled']);
  for (let i = 0; jobId && i < 120; i++) {
    await new Promise(r => setTimeout(r, 500));
    let job = null;
    try { job = await api.get('/admin/api/jobs/' + encodeURIComponent(jobId)); } catch (e) { break; }
    if (!job || finished.has(job.status)) break;
  }
  S._pendingDumpDeleteIds.clear();
  invalidateDumpCache();
  renderDumps();
  loadMetrics();
  window.loadJobs?.();
}

if (typeof document !== 'undefined') {
  document.addEventListener('visibilitychange', () => {
    if (!document.hidden && S.currentTab === 'dashboard') loadMetrics();
  });
}

// ===================== Window globals =====================

// Profiling and Content Capture are opt-in debugging tools, so their panels
// stay closed until asked for; the choice survives a reload.  The badge in the
// summary still reports OFF / remaining while collapsed.
(function initDashboardSections() {
  for (const id of ['profilingSection', 'captureSection']) {
    const el = document.getElementById(id);
    if (!el) continue;
    const key = 'llm-rosetta-' + id + '-open';
    el.open = localStorage.getItem(key) === '1';
    el.addEventListener('toggle', () => localStorage.setItem(key, el.open ? '1' : '0'));
  }
})();

Object.assign(window, {
  loadMetrics, loadProfilingStatus, loadProfilingResults,
  ensureProfiling, clearProfilingResults, viewFlamegraph,
  downloadFlamegraph, downloadAllFlamegraphs,
  loadCaptureStatus, loadCaptureResults, ensureCapture,
  applyCaptureCount, clearCaptureResults, viewCapture, downloadCapture, downloadAllCaptures,
  loadDumps, renderDumps, invalidateDumpCache, viewDump, downloadDump, downloadAllDumps,
  selectAllFilteredDumps, invertDumpSelection,
  openDumpPage, closeDumpPage, exitDumpPage, copyDumpPageJson, downloadDumpPage, openDumpPageLog, onDumpIdSearchInput,
  changeDumpPage, jumpToDumpPage, toggleDumpMoreMenu, openClearDumpsConfirm,
  onClearDumpsInput, confirmClearDumps,
  setProfilingMode, profilingMode,
  onDumpTimeRangeChange, closeDumpTimeCustom, resetDumpFilters, setDumpFacet, _syncDumpFacetChips,
  renderPersistence, renderStats, renderProviderBreakdown,
  renderActivityHeatmap, loadActivityHeatmap, setActivityMetric, setActivityView,
  setBreakdownMetric, setBreakdownDimension, setBreakdownShowHistorical,
  jumpToRequestLog, backfillDumpLogIds,
  selectAllProfiling, updateProfilingBulk, bulkDownloadProfiling,
  selectAllCapture, updateCaptureBulk, bulkDownloadCapture,
  selectAllDumps, updateDumpBulk, clearDumpSelection, bulkDownloadDumps, bulkDeleteDumps,
  rebuildMetrics, drawThroughputChart, drawLatencyChart, setMonitorRange,
  loadRequestHistogram, renderRequestHistogram, setHistogramRange,
  openTokenUsageModal, setTokenUsageRange, loadTokenUsage,
});

export { loadMetrics, loadDumps, invalidateDumpCache, renderPersistence, renderStats, renderProviderBreakdown,
  renderActivityHeatmap, loadActivityHeatmap, setActivityMetric, setActivityView, setBreakdownMetric, setBreakdownDimension,
  setBreakdownShowHistorical,
  jumpToRequestLog, backfillDumpLogIds,
  selectAllProfiling, updateProfilingBulk, bulkDownloadProfiling,
  selectAllCapture, updateCaptureBulk, bulkDownloadCapture,
  selectAllDumps, updateDumpBulk, clearDumpSelection, bulkDownloadDumps, bulkDeleteDumps, rebuildMetrics };
