/**
 * The model drawer's capability probe is linked to a saved entry.
 *
 * The button sits beside each capability chip, never inside the chip's label
 * (a nested button is activated by the label's own click), and the request
 * names only the entry, capability and lane — no base URL, format, shim or
 * credential crosses the browser boundary.
 *
 * Run with `make test-js` (or `node --test tests/js/*.test.mjs`).
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const HTML = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
const CSS = readFileSync(join(ADMIN, 'css/components.css'), 'utf8');
const I18N = readFileSync(join(ADMIN, 'js/core/i18n.js'), 'utf8');
const MODELS = readFileSync(join(ADMIN, 'js/tabs/models.js'), 'utf8');

const CAPS = ['text', 'vision', 'tools', 'reasoning'];

test('each LLM capability chip has its own probe button', () => {
  const start = HTML.indexOf('id="modelCapsGroup"');
  const end = HTML.indexOf('<!-- Tab: Routing -->', start);
  assert.ok(start > 0 && end > start, 'the capabilities group is missing');
  const group = HTML.slice(start, end);

  assert.equal((group.match(/class="icon-btn cap-probe"/g) || []).length, 4);
  for (const cap of CAPS) {
    assert.match(group, new RegExp(`probeCapability\\('${cap}',this\\)`));
  }
});

test('a probe button is a sibling of the chip label, not a child', () => {
  const start = HTML.indexOf('id="modelCapsGroup"');
  const end = HTML.indexOf('<!-- Tab: Routing -->', start);
  const group = HTML.slice(start, end);
  assert.doesNotMatch(group, /<label[^>]*>(?:(?!<\/label>).)*<button/s);
});

test('the form label rule does not flatten a capability chip', () => {
  assert.match(CSS, /\.form-group label:not\(\.chip\)/);
  assert.match(CSS, /\.chip \{[^}]*display:inline-flex/);
});

test('the probe buttons are labelled for both languages', () => {
  const keys = [
    ...CAPS.map((cap) => `probe.title.${cap}`),
    'probe.saveFirst',
    'probe.running',
    'probe.supported',
    'probe.unsupported',
    'probe.unknown',
    'probe.unknownReason',
    'probe.timeout',
  ];
  for (const key of keys) {
    const uses = I18N.match(new RegExp(`'${key.replaceAll('.', '\\.')}'`, 'g')) || [];
    assert.equal(uses.length, 2, `${key} must exist in EN and ZH`);
  }
});

test('the request names the entry and lane only', () => {
  assert.match(MODELS, /probeCapability\(capability, btn\)/);
  assert.match(MODELS, /config\/models\/\$\{encodeURIComponent\(name\)\}\/probe-capability/);
  assert.match(MODELS, /admin\/api\/test\/\$\{encodeURIComponent\(start\.task_id\)\}\/poll/);
  assert.match(MODELS, /capability/);
  assert.match(MODELS, /upstream_model/);
  // The lane is resolved server-side; none of these may cross the boundary.
  assert.doesNotMatch(MODELS, /body\.(base_url|api_key|shim|format)\s*=/);
});

const FETCH = readFileSync(
  join(ADMIN, 'js/components/fetch-models.js'),
  'utf8',
);

test('each fetched model row has a probe button beside its capability chip', () => {
  const start = FETCH.indexOf('function _fetchCapHtml(');
  assert.ok(start > 0, '_fetchCapHtml exists');
  const end = FETCH.indexOf('\n}\n', start);
  const html = FETCH.slice(start, end);

  assert.match(html, /class="icon-btn cap-probe fetch-cap-probe"/);
  assert.match(html, /class="cap-item fetch-cap-item"/);
  assert.match(html, /<\/label>' \+[\s\S]*<button/,
    'the probe button is a sibling of the chip label, not a child');
  assert.match(html, /onclick="probeFetchCapability\(this\)"/);
  assert.match(html, /data-i18n-title="probe\.title\./);
  assert.match(CSS, /\.fetch-cap-item\s*\{/);
  assert.match(CSS, /\.fetch-cap-probe\s*\{/);
});

test('a fetch-row probe names the provider and unsaved model, then ticks the chip', () => {
  const start = FETCH.indexOf('async function probeFetchCapability(');
  assert.ok(start > 0, 'probeFetchCapability exists');
  const end = FETCH.indexOf('\n}\n', start);
  const fn = FETCH.slice(start, end);

  assert.match(
    fn,
    /config\/providers\/\$\{encodeURIComponent\(provider\)\}\/probe-capability/,
  );
  assert.match(fn, /\{\s*model,\s*upstream_model:\s*upstream,\s*capability\s*\}/);
  assert.match(fn, /admin\/api\/test\/\$\{encodeURIComponent\(start\.task_id\)\}\/poll/);
  assert.match(fn, /probe\.result === 'supported'/);
  assert.match(fn, /cb\.checked = true/);
  assert.match(fn, /capsEdited: true/);
  assert.match(fn, /_autoCheckFetchRow\(liveRow\)/);
  assert.match(fn, /updateFetchCount\(\)/);
  assert.match(FETCH, /window\.probeFetchCapability = probeFetchCapability/);
  assert.match(
    FETCH.slice(FETCH.indexOf('Object.assign(window, {')),
    /\bprobeFetchCapability\b/,
    'probeFetchCapability is bound to window',
  );
});
