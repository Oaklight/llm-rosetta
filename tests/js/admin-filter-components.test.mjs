/**
 * The admin filters share one control per role.
 *
 * These are text-level guards: the filter components are browser modules, and
 * the tests in this suite do not load a DOM.  A page that grows its own
 * searchable dropdown, or a filter that goes back to a separate "Custom..."
 * box, changes one of the strings below and fails here.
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
const SELECT = read('js/core/searchable-select.js');
const DATES = read('js/core/date-range.js');
const ROUTING = read('js/tabs/routing.js');
const I18N = read('js/core/i18n.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} still exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('search boxes match substrings anywhere, not only from the first letter', () => {
  const logoSelect = read('js/components/logo-select.js');
  const fetchModels = read('js/components/fetch-models.js');
  const logoPicker = read('js/components/logo-picker.js');
  const models = read('js/tabs/models.js');
  const providers = read('js/tabs/providers.js');
  const keys = read('js/tabs/keys.js');
  const shims = read('js/tabs/shims-page.js');
  const routing = read('js/tabs/routing.js');

  assert.match(logoSelect, /\.includes\(query\)/);
  assert.doesNotMatch(logoSelect, /startsWith\(query\)/,
    'type-ahead must find a label from any letter, not just the first');
  assert.match(fetchModels, /m\.toLowerCase\(\)\.includes\(query\)/);
  assert.match(SELECT, /row\.textContent\.toLowerCase\(\)\.includes\(q\)/);
  assert.match(SELECT, /option\.textContent\.toLowerCase\(\)\.includes\(q\)/);
  assert.match(logoPicker, /n\.includes\(query\)/);
  assert.match(models, /e\.name\.toLowerCase\(\)\.includes\(query\)/);
  assert.match(providers, /name\.toLowerCase\(\)\.includes\(query\)/);
  assert.match(keys, /\.toLowerCase\(\)\.includes\(query\)/);
  assert.match(shims, /\.toLowerCase\(\)\.includes\(filter\.q\)/);
  assert.match(routing, /name\.toLowerCase\(\)\.includes\(needle\)/);
});

test('the model, provider, key and code filters use the shared control', () => {
  for (const id of [
    'filterModel', 'filterApiKey', 'filterStatus', 'dumpStatusFilter',
    'dumpModelFilter', 'dumpProviderFilter', 'tokenUsageKeyFilter',
    'filterOpsEventType', 'filterOpsSeverity', 'filterOpsSource',
    'shimOriginFilter', 'shimTypeFilter', 'shimTierFilter',
  ]) {
    assert.match(SELECT, new RegExp(`'${id}'`), `${id} is attached`);
  }
  assert.match(SELECT, /addMenuFilter\(/, 'logo and provider menus reuse the same search box');
  assert.match(read('js/components/provider-picker.js'), /addMenuFilter\(menu\)/);
  assert.match(read('js/components/logo-select.js'), /addMenuFilter\(inst\.panel/);
});

test('no filter needs a separate Custom... box any more', () => {
  assert.doesNotMatch(HTML, /value="custom"/, 'no select carries a custom sentinel');
  assert.doesNotMatch(HTML, /logStatusSearch|dumpStatusSearch|dumpModelSearch/, 'the custom inputs are gone');
  assert.doesNotMatch(read('js/tabs/logs.js'), /closeLogStatusSearch|onLogStatusSearchInput/);
  assert.doesNotMatch(read('js/tabs/dashboard.js'), /closeDumpStatusSearch|onDumpModelSearchInput/);
  // The status control belongs to the row whose label says Status.
  const statusRow = HTML.slice(HTML.indexOf('id="logStatusChips"'), HTML.indexOf('id="logView-dumps"'));
  assert.match(statusRow, /id="filterStatus"/);
  assert.match(statusRow, /<select id="filterStatus"/);
});

test('the two date pairs become one calendar button each', () => {
  assert.equal((HTML.match(/data-date-range /g) || []).length, 2);
  assert.match(DATES, /classList\.add\('date-range'\)/);
  assert.match(DATES, /getElementById\(host\.dataset\.from\)/);
  assert.match(DATES, /getElementById\(host\.dataset\.to\)/);
  assert.match(read('js/core/init.js'), /initDateRanges\(\)/);
});

test('a preset click is local; Save is the only write', () => {
  const apply = bodyOf(ROUTING, 'export function applyRoutingPreset(');
  assert.match(apply, /_draftBlock = /);
  assert.doesNotMatch(apply, /_save\(/, 'a click does not PUT');
  const save = bodyOf(ROUTING, 'export async function saveRouting(');
  assert.match(save, /withBusyButton\(/, 'the save shows its busy state');
});

test('auth tokens stay 令牌; model tokens are 词元', () => {
  assert.doesNotMatch(I18N, /令牌数/, 'no token count says 令牌数');
  assert.doesNotMatch(I18N, /\\u4ee4\\u724c\\u6570/, 'not even escaped');
  for (const key of ['col.tokens', 'stat.totalTokens', 'tokenUsage.title', 'test.tokensLabel']) {
    const zh = I18N.lastIndexOf(`'${key}':`);
    assert.notEqual(zh, -1, `${key} has a Chinese value`);
    const lineEnd = I18N.indexOf('\n', zh);
    assert.match(I18N.slice(zh, lineEnd), /词元/, `${key} uses 词元`);
  }
  for (const key of ['label.adminToken', 'label.credentialExpires']) {
    const zh = I18N.lastIndexOf(`'${key}':`);
    const lineEnd = I18N.indexOf('\n', zh);
    assert.match(I18N.slice(zh, lineEnd), /令牌/, `${key} stays an auth token`);
  }
});

test('opening a provider picker focuses its filter input', () => {
  const picker = read('js/components/provider-picker.js');
  const start = picker.indexOf('export function openPickerMenu(');
  assert.ok(start >= 0);
  const body = picker.slice(start, picker.indexOf('\n}\n', start));
  assert.match(body, /querySelector\(':scope > \.menu-filter-input'\)/);
  assert.match(body, /filter\.focus\(\{ preventScroll: true \}\)/);
});

test('reset clears searchable-select labels, custom values and menu search text', () => {
  assert.match(SELECT, /export function resetMenuFilter\(menu\)/);
  assert.match(SELECT, /input\.value = '';\s*input\.dispatchEvent\(new Event\('input'\)\)/);
  assert.match(SELECT, /_custom\.delete\(select\)/);
  assert.match(SELECT, /dataset\.searchCustom/);
  assert.match(SELECT, /export function resetSearchableSelect\(target, value = ''\)/);
  assert.match(SELECT, /controller\.reset\(value\)/);

  const logs = read('js/tabs/logs.js');
  for (const id of ['filterModel', 'filterApiKey', 'filterStatus']) {
    assert.match(logs, new RegExp(`resetSearchableSelect\\('${id}'\\)`));
  }
  assert.match(logs, /_syncLogProviderBtn\(''\)/);
  assert.match(logs, /resetMenuFilter\(document\.getElementById\('logProviderMenu'\)\)/);

  const ops = read('js/tabs/ops-log.js');
  for (const id of ['filterOpsEventType', 'filterOpsSeverity', 'filterOpsSource']) {
    assert.match(ops, new RegExp(`resetSearchableSelect\\('${id}'\\)`));
  }

  const dashboard = read('js/tabs/dashboard.js');
  for (const id of ['dumpPhaseFilter', 'dumpProviderFilter', 'dumpStatusFilter', 'dumpModelFilter', 'dumpApiKeyFilter']) {
    assert.match(dashboard, new RegExp(`resetSearchableSelect\\('${id}'\\)`));
  }

  const shims = read('js/tabs/shims-page.js');
  assert.match(shims, /resetSearchableSelect\(id\)/);
  assert.match(read('js/tabs/models.js'), /syncLogoSelect\('modelProviderFilter'\)/);
  assert.match(read('js/components/provider-picker.js'), /addMenuFilter\(menu\);\s*resetMenuFilter\(menu\)/);
});
