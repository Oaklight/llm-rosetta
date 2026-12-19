/**
 * Usage-breakdown jumps, the shared Rosetta Stone logo fallback, loading
 * placeholders for database-backed panels, and compact provider-card type
 * badges.  Text-level guards mirror the other admin UI tests.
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

const CSS = read('css/components.css');
const DASHBOARD = read('js/tabs/dashboard.js');
const PROVIDERS = read('js/tabs/providers.js');
const MODELS = read('js/tabs/models.js');
const PICKER = read('js/components/provider-picker.js');
const LOGO = read('js/components/provider-logo.js');
const EXTENSIONS = read('js/tabs/extensions-page.js');
const SHIMS = read('js/tabs/shims-page.js');
const LOGS = read('js/tabs/logs.js');
const OPS = read('js/tabs/ops-log.js');
const JOBS = read('js/tabs/jobs.js');
const LOGS_JS = read('js/tabs/logs.js');

test('breakdown rows jump to current provider/model entries', () => {
  assert.match(DASHBOARD, /function jumpToBreakdownEntry\(name\)/);
  assert.match(DASHBOARD, /window\.goToModelEntry\?\.\(name\)/);
  assert.match(DASHBOARD, /window\.goToProviderFromModel\?\.\(name\)/);
  assert.match(DASHBOARD, /const canJump = !item\.unknown && !item\.historical/);
  assert.match(DASHBOARD, /class="pb-name pb-jump"/);
  assert.match(DASHBOARD, /providerLogoHtml\(p, 'pb-logo'\)/);
  assert.match(CSS, /\.pb-jump:hover/);
  assert.match(CSS, /\.pb-logo \{/);
});

test('missing or failed provider logos fall back to the stone svg', () => {
  assert.match(LOGO, /provider-logo-fallback/);
  assert.match(LOGO, /<polygon points="/);
  assert.match(LOGO, /showProviderLogoFallback/);
  assert.match(LOGO, /logoMarkup/);
  assert.match(PICKER, /logoMarkup\(_providerLogoPair\(name\), cls\)/);
  assert.match(PROVIDERS, /logoMarkup\(\{logo: logoLight, logo_dark: logoDark\}, 'pc-logo'\)/);
  assert.match(PROVIDERS, /logoMarkup\(\{logo: group\.logo \|\| '', logo_dark: group\.logo_dark \|\| ''\}, 'pc-logo'\)/);
  assert.match(MODELS, /logoMarkup\(_providerLogoPair\(name\), 'pm-logo'\)/);
  assert.match(CSS, /\.provider-logo-fallback \{/);
  assert.match(LOGO, /_failedLogos = new Map\(\)/);
  assert.match(LOGO, /if \(_isLogoFailed\(active\)\) return fallbackLogoHtml\(cls\)/);
  assert.match(LOGO, /_rememberFailedLogo\(img\.getAttribute && img\.getAttribute\('src'\)\)/);
  assert.match(LOGO, /_FAILURE_TTL_MS = 5 \* 60 \* 1000/);
});

test('database-backed panels render a loading placeholder', () => {
  assert.match(EXTENSIONS, /loadingStateHtml/);
  assert.match(EXTENSIONS, /if \(_loading && !_loaded\)/);
  assert.match(SHIMS, /loadingStateHtml/);
  assert.match(SHIMS, /if \(_loading && !_loaded\)/);
  assert.match(LOGS, /loadingRowHtml\(10\)/);
  assert.match(OPS, /loadingRowHtml\(5\)/);
  assert.match(JOBS, /loadingRowHtml\(7\)/);
  assert.match(JOBS, /_jobsLoaded = false/);
  assert.match(DASHBOARD, /loadingRowHtml\(8\)/);
  assert.match(DASHBOARD, /loadingRowHtml\(7\)/);
  assert.match(CSS, /\.page-loading \{/);
  assert.match(CSS, /@keyframes shimmer/);
  assert.match(CSS, /prefers-reduced-motion: reduce\) \{ \.skeleton-line \{ animation:none; \}/);
});

test('provider card type badges compact to icons above three types', () => {
  assert.match(PROVIDERS, /compact: _getProviderCaps\(cfg, name\)\.length > 3/);
  assert.match(PROVIDERS, /aria-label="\$\{esc\(label\)\}"/);
  assert.match(CSS, /\.provider-card \.pc-badges \{ margin-bottom: 8px; flex-wrap: nowrap; \}/);
});


test('request log token cells stay on one line', () => {
  assert.doesNotMatch(LOGS_JS, /log-tokens[\s\S]{0,500}<br>/);
  assert.match(LOGS_JS, /class="log-tps-cell[^"]*"/);
  assert.match(LOGS_JS, /class="log-token-sub is-cache"/);
  assert.match(LOGS_JS, /class="log-token-sub is-reasoning"/);
  assert.match(CSS, /#requestLogTable \.log-tokens \{ font-size:12px; white-space:nowrap; \}/);
});


test('dashboard polling pauses when hidden and polls do not overlap', () => {
  assert.match(DASHBOARD, /if \(document\.hidden \|\| _metricsInFlight\) return;/);
  assert.match(DASHBOARD, /finally \{ _metricsInFlight = false; \}/);
  assert.match(DASHBOARD, /document\.addEventListener\('visibilitychange'/);
  assert.match(DASHBOARD, /Number\(entry\.avg_ms\)/);
});


test('error dump list drops the fragile request-log jump', () => {
  assert.doesNotMatch(DASHBOARD, /request_log_id \? ` <button class="btn btn-sm" onclick="jumpToRequestLog/);
  assert.match(DASHBOARD, /dump\.logPruned/);
  assert.match(DASHBOARD, /logBtn\.hidden = !e\.request_log_id/);
});
