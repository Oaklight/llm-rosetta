import test from 'node:test';
import assert from 'node:assert/strict';

import {
  MODES,
  registrationMode,
  vendorOptions,
  selectedPreset,
  registrationPayload,
  registrationSummary,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/vendor-registration.js';

test('two peer modes, group first', () => {
  assert.deepEqual(MODES, ['group', 'single']);
  assert.equal(registrationMode(undefined), 'group');
  assert.equal(registrationMode('single'), 'single');
  assert.equal(registrationMode('nonsense'), 'group');
});

test('an unavailable preset stays listed and says which shims are missing', () => {
  const rows = vendorOptions([
    {
      vendor: 'zeta',
      label: 'Zeta',
      channels: [{ shim: 'zeta--chat', available: true }],
    },
    {
      vendor: 'acme',
      label: 'Acme',
      available: false,
      channels: [{ shim: 'acme--chat', available: false }],
    },
  ]);
  assert.deepEqual(rows.map((r) => r.vendor), ['acme', 'zeta']);
  assert.equal(rows[0].disabled, true);
  assert.deepEqual(rows[0].missing, ['acme--chat']);
  assert.equal(rows[1].disabled, false);
  assert.equal(selectedPreset([{ vendor: 'zeta' }], 'zeta').vendor, 'zeta');
  assert.equal(selectedPreset([], 'nope'), null);
});

test('a group body collects auth once and names no channel', () => {
  const body = registrationPayload({
    mode: 'group',
    label: 'Acme',
    apiKey: 'secret',
    authFields: { email: 'op@example.gov', workspace: '' },
  });
  assert.deepEqual(body, {
    mode: 'group',
    label: 'Acme',
    api_key: 'secret',
    auth_fields: { email: 'op@example.gov' },
  });
});

test('a single body names its channel and provider', () => {
  const body = registrationPayload({
    mode: 'single',
    channel: 'messages',
    name: 'acme-messages',
    apiKey: 'k',
    discover: false,
  });
  assert.deepEqual(body, {
    mode: 'single',
    channel: 'messages',
    name: 'acme-messages',
    api_key: 'k',
    discover: false,
  });
});

test('no empty credential is sent', () => {
  assert.deepEqual(registrationPayload({ mode: 'group' }), { mode: 'group' });
});

test('the summary reports what was bound and what failed', () => {
  const lines = registrationSummary({
    mode: 'group',
    group: 'acme',
    channels: ['chat', 'messages'],
    created_models: ['m1'],
    unbound: ['m2'],
    discovery_errors: { resp: 'upstream unavailable' },
  });
  assert.equal(lines[0], 'Group acme registered with chat, messages.');
  assert.match(lines[1], /Bound 1 model/);
  assert.match(lines[2], /Left unbound/);
  assert.match(lines[3], /Discovery failed for resp/);
});
