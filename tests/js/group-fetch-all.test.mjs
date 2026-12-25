/** Drive the real account fetch-all component with a stubbed admin page. */
import assert from 'node:assert/strict';
import { test } from 'node:test';

class ClassList {
  constructor() { this.values = new Set(); }
  add(...names) { names.forEach((name) => this.values.add(name)); }
  remove(...names) { names.forEach((name) => this.values.delete(name)); }
  contains(name) { return this.values.has(name); }
  toggle(name, force) {
    if (force === undefined ? !this.values.has(name) : force) this.values.add(name);
    else this.values.delete(name);
  }
}

class Element {
  constructor(id = '') {
    this.id = id;
    this.classList = new ClassList();
    this.style = {};
    this.dataset = {};
    this.textContent = '';
    this.innerHTML = '';
    this.disabled = false;
    this.value = '';
  }
  querySelector(selector) {
    if (selector === ':scope > .modal') return this.panel || null;
    return null;
  }
  querySelectorAll() { return []; }
  addEventListener() {}
  removeEventListener() {}
  setAttribute() {}
  getAttribute() { return null; }
  focus() {}
  contains() { return false; }
  append() {}
}

const elements = new Map();
const ids = [
  'groupFetchAllModal', 'groupFetchTitle', 'groupFetchProgress',
  'groupFetchChannels', 'groupFetchModels', 'groupFetchSelectionError',
  'groupFetchApply', 'confirmDialogModal', 'confirmDialogTitle',
  'confirmDialogMessage', 'confirmDialogOk', 'confirmDialogCancel', 'toast',
];
for (const id of ids) elements.set(id, new Element(id));
const overlay = elements.get('groupFetchAllModal');
overlay.panel = new Element('groupFetchPanel');
const confirmOverlay = elements.get('confirmDialogModal');
confirmOverlay.panel = new Element('confirmPanel');

globalThis.window = globalThis;
globalThis.localStorage = {
  getItem: () => null, setItem() {}, removeItem() {}, clear() {},
};
globalThis.sessionStorage = globalThis.localStorage;
globalThis.document = {
  documentElement: new Element('html'),
  body: new Element('body'),
  scrollingElement: new Element('scrolling'),
  activeElement: null,
  getElementById: (id) => elements.get(id) || null,
  querySelector: () => null,
  querySelectorAll: (selector) => selector === '.modal-overlay.open'
    ? [...elements.values()].filter((el) => el.classList.contains('open')) : [],
  createElement: () => new Element(),
  createTextNode: (text) => ({text}),
  addEventListener() {},
  removeEventListener() {},
};
globalThis.getComputedStyle = () => ({zIndex: '100'});
globalThis.requestAnimationFrame = (fn) => fn();

const ADMIN = '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js';
const { S } = await import(`${ADMIN}/core/state.js`);
await import(`${ADMIN}/components/group-fetch-all.js`);

function response(body, status = 200) {
  return {
    ok: status >= 200 && status < 300,
    status,
    headers: {get: () => 'application/json'},
    json: async () => body,
    text: async () => JSON.stringify(body),
  };
}

function deferred() {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return {promise, resolve, reject};
}

async function flush() {
  await new Promise((resolve) => setTimeout(resolve, 0));
}

test('fetch-all renders each result and applies only the reviewed successful subset', async () => {
  S.configData = {
    provider_groups: {
      argo: {
        label: 'Argo',
        channels: {
          chat: {enabled: true},
          resp: {enabled: true},
          off: {enabled: false},
        },
      },
    },
  };
  const chat = deferred();
  const resp = deferred();
  const requests = [];
  globalThis.fetch = (url, options = {}) => {
    requests.push({url, options});
    if (url.includes('/channels/chat/models')) return chat.promise;
    if (url.includes('/channels/resp/models')) return resp.promise;
    if (url.endsWith('/models/apply')) {
      return Promise.resolve(response({ok: true, added: [{model: 'friendly'}], skipped: []}));
    }
    throw new Error(`unexpected request: ${url}`);
  };
  let configReloads = 0;
  window.loadConfig = async () => { configReloads += 1; };

  const opening = window.openGroupFetchAll('argo');
  assert.equal(requests.length, 2, 'the disabled channel is not fetched');
  assert.match(elements.get('groupFetchChannels').innerHTML, /chat/);
  assert.match(elements.get('groupFetchChannels').innerHTML, /resp/);
  assert.match(elements.get('groupFetchChannels').innerHTML, /Skipped/);
  assert.equal(elements.get('groupFetchApply').disabled, true);

  chat.resolve(response({
    models: ['shared', 'solo'], upstream_map: {shared: 'u-chat', solo: 'u-solo'},
  }));
  await flush();
  assert.match(elements.get('groupFetchProgress').textContent, /2 \/ 3/);
  assert.match(elements.get('groupFetchModels').innerHTML, /u-chat/);
  assert.equal(elements.get('groupFetchApply').disabled, true, 'pending channel blocks Apply');

  window.onGroupFetchAliasInput({value: 'friendly'}, 1);
  window.onGroupFetchModelToggle({checked: false}, 0);
  resp.resolve(response({error: 'credential rejected'}));
  await opening;
  assert.match(elements.get('groupFetchChannels').innerHTML, /credential rejected/);
  assert.match(elements.get('groupFetchModels').innerHTML, /1 channel\(s\) failed/);
  assert.match(elements.get('groupFetchModels').innerHTML, /value="friendly"/);
  assert.equal(elements.get('groupFetchApply').disabled, false);

  const cancelled = window.applyGroupFetchAll();
  const duplicate = window.applyGroupFetchAll();
  await flush();
  assertRequestCount(requests, '/models/apply', 0, 'confirmation precedes the write');
  elements.get('confirmDialogCancel').onclick();
  await Promise.all([cancelled, duplicate]);
  assert.equal(elements.get('groupFetchApply').disabled, false, 'Cancel re-enables Apply');

  const applying = window.applyGroupFetchAll();
  await flush();
  elements.get('confirmDialogOk').onclick();
  await applying;
  const writes = requests.filter((request) => request.url.endsWith('/models/apply'));
  assert.equal(writes.length, 1);
  assert.deepEqual(JSON.parse(writes[0].options.body), {
    models: [{
      name: 'friendly',
      lanes: [{channel: 'chat', upstream_model: 'u-solo'}],
      capabilities: ['text', 'tools'],
    }],
  });
  assert.equal(configReloads, 1);
});


test('a late Apply response cannot close a newer group dialog', async () => {
  S.configData = {
    provider_groups: {
      argo: {label: 'Argo', channels: {chat: {enabled: true}}},
      other: {label: 'Other', channels: {chat: {enabled: true}}},
    },
  };
  const apply = deferred();
  const otherFetch = deferred();
  globalThis.fetch = (url) => {
    if (url.includes('/provider-groups/other/')) return otherFetch.promise;
    if (url.includes('/channels/chat/models')) {
      return Promise.resolve(response({models: ['one'], upstream_map: {one: 'u1'}}));
    }
    if (url.endsWith('/models/apply')) return apply.promise;
    throw new Error(`unexpected request: ${url}`);
  };
  let configReloads = 0;
  window.loadConfig = async () => { configReloads += 1; };

  await window.openGroupFetchAll('argo');
  const applying = window.applyGroupFetchAll();
  await flush();
  assert.equal(elements.get('groupFetchApply').disabled, true);

  // The operator closes Argo and opens Other before Argo's write answers.
  window.closeModal('groupFetchAllModal');
  const otherOpening = window.openGroupFetchAll('other');
  assert.match(elements.get('groupFetchTitle').textContent, /Other/);
  apply.resolve(response({ok: true, added: [{model: 'one'}], skipped: []}));
  await applying;
  assert.equal(elements.get('groupFetchAllModal').classList.contains('open'), true);
  assert.match(elements.get('groupFetchTitle').textContent, /Other/);
  assert.equal(configReloads, 1, 'the completed write still refreshes config');

  otherFetch.resolve(response({models: []}));
  await otherOpening;
});

function assertRequestCount(requests, suffix, expected, message) {
  assert.equal(requests.filter((request) => request.url.endsWith(suffix)).length, expected, message);
}
