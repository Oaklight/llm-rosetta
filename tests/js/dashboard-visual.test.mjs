/**
 * Dashboard metrics use one panel shell, a reusable daily activity heatmap,
 * and a tabbed provider/model breakdown.  Text-level guards mirror the other
 * admin UI tests.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');

const HTML = read('admin.html');
const CSS = read('css/components.css');
const JS = read('js/tabs/dashboard.js');
const I18N = read('js/core/i18n.js');
const THEME = read('css/themes/minimal.css');

test('dashboard cards share one panel shell and one header control style', () => {
  const panels = HTML.slice(HTML.indexOf('id="tab-dashboard"'), HTML.indexOf('id="extManageModal"'));
  assert.match(panels, /class="chart-box metrics-panel" id="activityPanel"/);
  assert.match(panels, /class="chart-box metrics-panel" id="breakdownSection"/);
  assert.match(panels, /class="chart-head-actions"/);
  assert.doesNotMatch(panels, /id="breakdownSection"[^>]*>\s*<div style=/, 'no inline section header style');
  assert.match(CSS, /\.chart-box\.metrics-panel \{/);
  assert.match(CSS, /\.chart-head-actions \{/);
  assert.match(CSS, /\.chart-range \{[^}]*border-radius:\s*var\(--radius-control\)/);
});

test('the activity heatmap renders daily cells with metric and legend controls', () => {
  assert.match(HTML, /id="activityHeatmap"/);
  assert.match(HTML, /data-activity-metric="requests"/);
  assert.match(HTML, /data-activity-metric="tokens"/);
  assert.match(JS, /ACTIVITY_WEEKS = 52/);
  assert.match(JS, /ACTIVITY_DAYS = ACTIVITY_WEEKS \* 7/);
  assert.match(HTML, /data-activity-view="daily"/);
  assert.match(HTML, /data-activity-view="5h"/);
  assert.match(HTML, /data-activity-view="24h"/);
  assert.match(HTML, /id="requestHistogramPlot"/);
  assert.match(JS, /function setActivityView\(/);
  assert.match(JS, /function renderRequestHistogram\(data\)/);
  assert.match(JS, /bar\.className = 'hist-bar'/);
  assert.match(JS, /_activityMetric === 'tokens'/);
  assert.match(CSS, /\.hist-seg-err \{/);
  assert.match(CSS, /\.activity-heatmap, \.activity-histogram \{ height: var\(--activity-chart-h/);
  assert.match(CSS, /\.heatmap-months \{/);
  assert.match(CSS, /grid-template-columns:repeat\(var\(--heatmap-weeks, 52\)/);
  assert.match(JS, /api\.get\('\/admin\/api\/metrics\/activity\?days=' \+ ACTIVITY_DAYS\)/);
  assert.match(JS, /api\.get\('\/admin\/api\/token-usage\?days=' \+ ACTIVITY_DAYS\)/);
  assert.match(JS, /function _activityTint\(value, max\)/);
  assert.equal((JS.match(/bar\.style\.setProperty\('--activity-tint'/g) || []).length, 2);
  assert.match(JS, /data-active style="--activity-tint:/);
  assert.match(JS, /class="heatmap-dows"/);
  assert.match(JS, /chart\.activityTip/);
  assert.match(JS, /chart\.activityTipTokens/);
  assert.match(JS, /function _tipBodyKey\(\)/);
  assert.match(CSS, /\.heatmap-cell\[data-active\].*var\(--activity-tint\)/);
  assert.match(CSS, /\.heatmap-cell\.is-future/);
  assert.match(JS, /querySelectorAll\('\[data-activity-view\]'\)/);
});

test('the breakdown switches provider/model and requests/tokens', () => {
  assert.match(HTML, /data-breakdown-metric="requests"/);
  assert.match(HTML, /data-breakdown-metric="tokens"/);
  assert.match(HTML, /data-breakdown-dim="provider"/);
  assert.match(HTML, /data-breakdown-dim="model"/);
  assert.match(JS, /function setBreakdownMetric\(/);
  assert.match(JS, /function setBreakdownDimension\(/);
  assert.match(JS, /_breakdownSource\(data\)/);
  assert.match(JS, /data\.by_model_tokens/);
  assert.match(JS, /data\.by_provider_tokens/);
  assert.match(JS, /data\.by_target_provider/);
  assert.match(JS, /data\.by_model \|\| \{\}/);
  assert.match(JS, /data\.by_provider && !data\.by_target_provider/);
  assert.match(JS, /const order = \(item\) => \(item\.unknown \? 2 : \(item\.historical \? 1 : 0\)\);/);
  assert.match(JS, /pb-item\$\{esc\(unknownRow\)\}/);
  assert.match(JS, /_breakdownCurrentNames\(\)/);
  assert.match(JS, /function setBreakdownShowHistorical\(/);
  assert.match(HTML, /id="breakdownShowHistory"/);
  assert.match(CSS, /\.pb-historical \{/);
  assert.match(CSS, /\.pb-grid \{ display:grid; grid-template-columns:repeat\(2, minmax\(0, 1fr\)\)/);
  assert.doesNotMatch(CSS, /\.pb-grid \{ column-count/);
});

test('throughput and latency keep the lightweight monitor card shell', () => {
  assert.match(HTML, /class="chart-box monitor-card" id="throughputCard"/);
  assert.match(HTML, /class="chart-box monitor-card" id="latencyCard"/);
  assert.match(HTML, /id="throughputSub"/);
  assert.match(HTML, /id="latencySub"/);
  assert.match(JS, /function _setMonitorSub\(id, text\)/);
  assert.match(JS, /chart\.throughputSub/);
  assert.match(JS, /chart\.latencySub/);
  assert.match(CSS, /\.monitor-card canvas \{ height: 132px/);
});

test('the dashboard visual strings exist in both languages', () => {
  for (const key of [
    'chart.activity', 'chart.activitySub', 'chart.requests', 'chart.tokens',
    'chart.less', 'chart.more', 'chart.activityTip', 'chart.breakdownSub',
    'chart.viewDaily', 'chart.view5h', 'chart.view24h', 'chart.histogramTokensSub',
    'chart.activityTipTokens', 'chart.tipBodyTokens',
    'chart.showHistory', 'chart.historicalTag', 'hint.breakdownHistorical',
    'chart.throughputSub', 'chart.latencySub', 'aria.activityMetric',
    'aria.activityRange', 'aria.breakdownMetric', 'aria.breakdownDimension',
  ]) {
    assert.equal((I18N.match(new RegExp(`'${key}':`, 'g')) || []).length, 2, `${key} in both dictionaries`);
  }
});

test('the minimal dark theme uses layered charcoal surfaces', () => {
  assert.match(THEME, /\[data-scheme="minimal"\]\[data-mode="dark"\][\s\S]*--bg:\s*#121417;/);
  assert.match(THEME, /--surface:\s*#1a1d22;/);
  assert.match(THEME, /--surface-2:\s*#23272e;/);
  assert.match(HTML, /html\[data-mode="dark"\] \{ --bg: #121417; --text: #d6d9dd; --accent: #c9ced6;/);
});


test('monitor charts offer shared longer ranges and show legend bounds', () => {
  assert.match(HTML, /data-monitor-range="60s"/);
  assert.match(HTML, /data-monitor-range="5m"/);
  assert.match(HTML, /data-monitor-range="1h"/);
  assert.match(HTML, /data-monitor-range="24h"/);
  assert.match(HTML, /id="latencyLegendFast"/);
  assert.match(JS, /setMonitorRange/);
  assert.match(JS, /\/admin\/api\/metrics\/monitor\?minutes=/);
  assert.match(JS, /chart\.latencyFastBand/);
  assert.match(JS, /chart\.latencyP95Floor/);
  assert.match(I18N, /'chart\.latencyFastBand'/);
  assert.match(I18N, /'chart\.latencyAggTip'/);
  assert.match(I18N, /'aria\.monitorRange'/);
});

test('monitor ranges, axis ticks and legends are localized', () => {
  for (const key of [
    'chart.range60s', 'chart.range5m', 'chart.range1h', 'chart.range24h',
    'chart.axisNow', 'chart.secondsAgo',
    'chart.axis60sStart', 'chart.axis60sMid',
    'chart.axis5mStart', 'chart.axis5mMid',
    'chart.axis1hStart', 'chart.axis1hMid',
    'chart.axis24hStart', 'chart.axis24hMid',
    'chart.latencyFast', 'chart.latencyMid', 'chart.latencySlow',
    'chart.latencyFastBand', 'chart.latencyMidBand', 'chart.latencySlowBand',
    'chart.latencyP95Floor',
  ]) {
    assert.equal((I18N.match(new RegExp(`'${key}':`, 'g')) || []).length, 2, `${key} in both dictionaries`);
  }
  assert.match(JS, /function _monitorAxisLabels\(/);
  assert.match(JS, /cfg\.axis\.map\(/);
  assert.match(JS, /t\('chart\.secondsAgo'/);
  assert.doesNotMatch(JS, /labels:\s*\['-60s'/);
  assert.doesNotMatch(JS, /\? 'now' :/);
  // The Chinese range labels carry units instead of copying the bare English abbreviations.
  assert.match(I18N, /'chart\.range60s':'60 \\u79d2'/);
  assert.match(I18N, /'chart\.latencyP95Floor':'p95 \\u4f4e\\u4e8e 500 ms'/);
});

test('monitor ranges keep their own refresh cadence and cache the last series', () => {
  assert.match(JS, /'5m': \{ minutes: 5, buckets: 60, refreshMs: 5000/);
  assert.match(JS, /'1h': \{ minutes: 60, buckets: 60, refreshMs: 120000/);
  assert.match(JS, /'24h': \{ minutes: 1440, buckets: 48, refreshMs: 7200000/);
  assert.match(JS, /const _monitorCache = new Map\(\)/);
  assert.match(JS, /const _monitorFetching = new Set\(\)/);
  assert.match(JS, /Date\.now\(\) - cached\.at < cfg\.refreshMs/);
  assert.match(JS, /if \(_monitorFetching\.has\(range\)\) return;/);
  assert.match(JS, /if \(cached\) _drawMonitorRange\(cached\.buckets/);
  assert.doesNotMatch(JS, /_monitorToken/);
});

test('activity tint is continuous, peak-relative, and distinguishes 3.3B from 6.8B', () => {
  const source = JS.slice(JS.indexOf('function _activityTint('), JS.indexOf('function _heatmapLegendHtml('));
  const tint = runInNewContext(source + '; _activityTint');
  assert.equal(tint(0, 0), 0);
  assert.equal(tint(0, 6.8e9), 0);
  assert.equal(tint(NaN, 6.8e9), 0);
  assert.equal(tint(6.8e9, 6.8e9), 80);
  assert.ok(Math.abs(tint(3.3e9, 6.8e9) - (18 + 62 * (3.3 / 6.8))) < 1e-9);
  assert.ok(tint(3.3e9, 6.8e9) < 50);
  assert.ok(tint(3.4e9, 6.8e9) > tint(3.3e9, 6.8e9));
  assert.equal(tint(33, 68), tint(3.3e9, 6.8e9));
  assert.equal(tint(100, 68), 80);
});
