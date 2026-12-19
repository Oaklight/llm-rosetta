/**
 * The wiring around the provider list's pinned order.
 *
 * `orderedProviders()` is tested on its own; this file holds the lines that
 * connect it to the page, which no DOM-free test would notice.  A review of
 * the fix mutated each of them and the suite stayed green: dropping the pin in
 * `toggleProvider`, pinning nothing (the pre-fix behaviour), keeping the pin
 * through a new search, and dropping the clear on tab entry.
 *
 * Text-level on purpose, like `rail-wiring`: the call order is the contract,
 * and reading the source is enough to hold it without a DOM.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN_JS = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js',
);
const PROVIDERS = readFileSync(join(ADMIN_JS, 'tabs/providers.js'), 'utf8');
const INIT = readFileSync(join(ADMIN_JS, 'core/init.js'), 'utf8');

/** A top-level function's body, from its signature to the first `}` at column 0. */
function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} still exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

/** `activateTab`, up to the settings-group section that follows it. */
function activateTabBody(text) {
  const start = text.indexOf('function activateTab(');
  assert.notEqual(start, -1, 'activateTab is still a function');
  const end = text.indexOf('// ---- Settings groups ----', start);
  assert.notEqual(end, -1, 'activateTab still ends before the settings groups');
  return text.slice(start, end);
}

test('a toggle pins the order it was clicked on, before the request', () => {
  const body = bodyOf(PROVIDERS, 'function toggleProvider(');
  const capture = body.indexOf('_pinnedOrder = _currentProviderOrder()');
  const queued = body.indexOf('optimisticToggle(');
  assert.notEqual(capture, -1, 'toggleProvider reads the on-screen order');
  assert.notEqual(queued, -1, 'toggleProvider queues the toggle write');
  assert.ok(
    capture < queued,
    'the order is read at click time, not when the response lands',
  );

  const refresh = body.indexOf('_refreshProvidersSoon()');
  assert.notEqual(refresh, -1, 'a settled toggle reloads the config');
  assert.ok(capture < refresh, 'the pin is set before the list re-renders');
});

test('the render hands the pinned order to the sort', () => {
  const body = bodyOf(PROVIDERS, 'function renderProviders(');
  assert.match(
    body,
    /orderedProviders\(\s*entries,[\s\S]*?_pinnedOrder/,
    'renderProviders sorts through the pin',
  );
});

test('a new query, a filter or a status change clears the pin', () => {
  for (const signature of [
    'function onProviderSearch(',
    'function switchProviderFilter(',
    'function setProviderStatus(',
    'function goToProviderFromModel(',
  ]) {
    const body = bodyOf(PROVIDERS, signature);
    assert.match(body, /_pinnedOrder = null/, `${signature} clears the pin`);
  }
});

test('entering the providers tab clears the pin before the reload', () => {
  const body = activateTabBody(INIT);
  const reset = body.indexOf('applyProviderRoute(parseHash(location.hash))');
  const reload = body.indexOf('loadConfig()');
  assert.notEqual(reset, -1, 'activateTab drops the provider-list pin');
  assert.notEqual(reload, -1, 'activateTab reloads the config');
  assert.ok(reset < reload, 'the tab entry sorts afresh, not the previous pin');
});

test('a view switch keeps the pin', () => {
  // The two views show the same rows in another layout; re-sorting while
  // switching would move the row under the pointer in the other direction.
  const body = bodyOf(PROVIDERS, 'function setProviderView(');
  assert.match(body, /renderProviders\(\)/);
  assert.doesNotMatch(body, /_pinnedOrder/);
});

test('successful login reactivates the filtered Providers link without a new history entry', async () => {
  const auth = readFileSync(join(ADMIN_JS, 'core/auth.js'), 'utf8');
  const { buildHash, parseHash } = await import(join(ADMIN_JS, 'core/route.js'));
  const hash = '#providers?q=atl&type=embeddings&status=off';
  const tab = { dataset: { tab: 'providers' } };
  const field = { value: 'test', style: {}, removeAttribute() {} };
  const document = {
    querySelector: () => tab, getElementById: () => field,
    body: { classList: { remove() {} } },
  };
  let activation;
  const activateTab = (el, opts) => { activation = { el, opts }; };
  const run = Function('document', 'activateTab', 'location', 'parseHash', 'buildHash',
    'fetch', 'localStorage', 'S', '_startInactivityTracking', `
    ${bodyOf(INIT, 'function reactivateCurrentTab(')}\n}
    const window = { initApp() {}, reactivateCurrentTab };
    ${bodyOf(auth, 'async function doLogin(')}\n}
    return doLogin();`);
  for (const [input, expected] of [
    [hash, hash],
    [hash + '&next=elsewhere', hash], // Only the router's own params survive.
    ['#unknown?q=atl', undefined], // A fallback tab must not inherit another tab's route.
  ]) {
    activation = null;
    await run(document, activateTab, { hash: input }, parseHash, buildHash,
      async () => ({ ok: true, json: async () => ({}) }), { setItem() {} }, {}, () => {});
    assert.deepEqual(activation, { el: tab, opts: { push: false, hash: expected } });
  }
});

// Exercise the page handlers with the search control and history writer stubbed.
test('Providers restores, changes and clears the filters in a shared route', () => {
  const S = { currentTab: 'providers', configData: {} };
  const input = { value: '' };
  const params = { status: 'problem', q: 'a', type: 'embeddings' };
  let writes = 0;
  const handlers = ['setProviderStatus', 'switchProviderFilter', 'clearProviderSearch', 'applyProviderRoute']
    .map(name => bodyOf(PROVIDERS, `function ${name}(`) + '\n}').join('\n');
  const api = Function('S', 'document', 'window', 'renderProviders', '_buildProviderSegControls', '_activateSegChild', `let _pinnedOrder; ${handlers}
    return { setProviderStatus, switchProviderFilter, clearProviderSearch, applyProviderRoute };`)(
    S, { getElementById: () => input }, { writeRoute: patch => { writes++; Object.assign(params, patch.params); } }, () => {}, () => {}, () => {},
  );
  api.applyProviderRoute({ params });
  assert.equal(input.value, 'a');
  assert.equal(S._providerStatus, 'problem');
  assert.equal(S._providerFilter, 'embeddings');
  assert.equal(writes, 0);
  api.switchProviderFilter({}, 'llm');
  api.setProviderStatus('off');
  assert.deepEqual(params, { status: 'off', q: 'a', type: 'llm' });
  api.clearProviderSearch();
  assert.deepEqual(params, { status: '', q: '', type: '', shim: '' });
  api.applyProviderRoute({ params: { status: 'unknown' } });
  assert.equal(S._providerStatus, 'all');
});
