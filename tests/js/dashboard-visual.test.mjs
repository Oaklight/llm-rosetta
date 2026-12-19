/**
 * Dashboard metrics use one panel shell, a reusable daily activity heatmap,
 * and a tabbed provider/model breakdown.  Text-level guards mirror the other
 * admin UI tests.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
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
  assert.match(JS, /function _activityLevel\(value, max\)/);
  assert.match(JS, /Math\.ceil\(4 \* Math\.sqrt\(value \/ max\)\)/);
  assert.match(JS, /class="heatmap-cell" data-level=/);
  assert.match(JS, /class="heatmap-dows"/);
  assert.match(JS, /chart\.activityTip/);
  assert.match(JS, /chart\.activityTipTokens/);
  assert.match(JS, /function _tipBodyKey\(\)/);
  assert.match(CSS, /\.heatmap-cell\[data-level="4"\]/);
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
  assert.match(THEME, /\[data-scheme="minimal"\]\[data-mode="dark"\][\s\S]*--bg:\s*#0e1013;/);
  assert.match(THEME, /--surface:\s*#16191d;/);
  assert.match(THEME, /--surface-2:\s*#1e2228;/);
  assert.match(HTML, /html\[data-mode="dark"\] \{ --bg: #0e1013; --text: #eceef1; --accent: #eceef1;/);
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
