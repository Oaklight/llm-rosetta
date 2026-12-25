/**
 * A provider group is one account with several channels, and the panel must
 * say so without flattening it.
 *
 * These cases pin the identity rules (`group/channel`), the aggregate status,
 * the lanes a removal or rename touches, and the explicit "create one alias"
 * input.  A source-text section pins the call sites that must use them, which
 * is the kind of wiring a unit test otherwise cannot see.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

import {
  splitChannelId,
  groupForProvider,
  providerGroupLabel,
  groupStatus,
  groupCaps,
  channelModelImpact,
  sharedModelLanes,
  runtimeProviderNames,
  providerIsDisabled,
  providerGroupsForType,
  mergeGroupCatalogues,
  mergeGroupFetchModels,
  groupFetchProgress,
  groupFetchSelectionError,
  groupFetchApplyPayload,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/provider-groups.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN_JS = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js',
);
const read = (rel) => readFileSync(join(ADMIN_JS, rel), 'utf8');

const GROUPS = {
  argo: {
    label: 'Argo',
    status: 'ok',
    typed_faces: ['embeddings'],
    channels: {
      claude: {id: 'argo/claude', status: 'ok', enabled: true},
      gpt: {id: 'argo/gpt', status: 'failed', enabled: true},
      gemini: {id: 'argo/gemini', status: 'off', enabled: false},
    },
  },
};

// ── identity ──

test('a compiled id splits into group and channel', () => {
  assert.deepEqual(splitChannelId('argo/claude'), {group: 'argo', channel: 'claude'});
  assert.equal(splitChannelId('openai'), null);
  assert.equal(splitChannelId('/channel'), null, 'an empty group is not a group');
  assert.equal(splitChannelId('group/'), null, 'an empty channel is not a channel');
});

test('a flat provider is not silently attributed to a group', () => {
  assert.equal(groupForProvider('openai', GROUPS), null);
  assert.equal(groupForProvider('other/claude', GROUPS), null);
  assert.equal(groupForProvider('argo/claude', GROUPS).meta.label, 'Argo');
});

test('a channel is labelled group / channel, a flat provider keeps its name', () => {
  assert.equal(providerGroupLabel('argo/claude', GROUPS), 'Argo / claude');
  assert.equal(providerGroupLabel('openai', GROUPS), 'openai');
  assert.equal(providerGroupLabel('argo/claude', null), 'argo/claude');
});

// ── aggregate state ──

test('a failed channel is the group headline', () => {
  assert.equal(groupStatus(GROUPS.argo), 'ok', 'the payload status wins when present');
  assert.equal(
    groupStatus({channels: {a: {status: 'ok'}, b: {status: 'failed'}}}),
    'failed',
  );
  assert.equal(
    groupStatus({channels: {a: {status: 'off'}, b: {status: 'off'}}}),
    'off',
  );
  assert.equal(groupStatus({channels: {a: {status: 'ok'}}}), 'ok');
});

test('a group shows chat when it has a channel, then its typed faces', () => {
  assert.deepEqual(groupCaps(GROUPS.argo), ['llm', 'embeddings']);
  assert.deepEqual(groupCaps({typed_faces: ['rerank']}), ['rerank']);
  assert.deepEqual(groupCaps({channels: {}}), ['llm']);
});

// ── lanes a mutation touches ──

const MODELS = {
  shared: {
    providers: [
      {name: 'argo/claude', upstream_model: 'claude-sonnet'},
      {name: 'argo/gpt', upstream_model: 'claude-sonnet'},
    ],
  },
  solo: {provider: 'argo/claude', upstream_model: 'solo'},
  other: 'deepseek/chat',
};

test('the impact names every lane that names the channel', () => {
  const impact = channelModelImpact(MODELS, 'argo/claude');
  assert.deepEqual(impact.lanes, [
    {model: 'shared', upstream_model: 'claude-sonnet'},
    {model: 'solo', upstream_model: 'solo'},
  ]);
  assert.deepEqual(impact.deleted, ['solo'], 'a model with no other lane is deleted');
  assert.deepEqual(impact.trimmed, ['shared'], 'a model with another lane is trimmed');
});

test('an unused channel touches nothing', () => {
  const impact = channelModelImpact(MODELS, 'argo/unused');
  assert.deepEqual(impact.lanes, []);
  assert.deepEqual(impact.deleted, []);
  assert.deepEqual(impact.trimmed, []);
});

test('the singular provider key wins in an invalid entry', () => {
  // The config layer reads `provider` first; an entry carrying both keys is
  // still the single-provider entry, so the impact must agree with it.
  const malformed = {m: {provider: 'p', providers: ['q']}};
  assert.deepEqual(channelModelImpact(malformed, 'p').deleted, ['m']);
  assert.deepEqual(channelModelImpact(malformed, 'q').deleted, []);
});

// ── the model picker's runtime roster ──

test('the roster adds each group channel after the flat providers', () => {
  const names = runtimeProviderNames(
    {flat: {}},
    {argo: {channels: {claude: {}, gpt: {}}}},
  );
  assert.deepEqual(names, ['flat', 'argo/claude', 'argo/gpt']);
});

test('a disabled channel is dimmed by its own entry, not the group', () => {
  const groups = {argo: {channels: {off: {enabled: false}, on: {enabled: true}}}};
  assert.equal(providerIsDisabled('argo/off', {}, groups), true);
  assert.equal(providerIsDisabled('argo/on', {}, groups), false);
  assert.equal(providerIsDisabled('flat', {flat: {enabled: false}}, groups), true);
});

test('the model provider picker lists every runtime provider', () => {
  const models = read('tabs/models.js');
  assert.match(models, /runtimeProviderNames\(/);
});

// ── explicit alias candidates ──

test('only a model on two or more channels is offered as one alias', () => {
  const candidates = sharedModelLanes({
    claude: {models: ['same', 'only-claude'], upstream_map: {same: 'u1'}},
    gpt: {models: ['same', 'only-gpt']},
    broken: {error: 'unreachable'},
  });
  assert.deepEqual(candidates, [
    {
      model: 'same',
      lanes: [
        {channel: 'claude', upstream_model: 'u1'},
        {channel: 'gpt', upstream_model: ''},
      ],
    },
  ]);
});

test('a failed channel adds no candidate', () => {
  assert.deepEqual(sharedModelLanes({claude: {error: 'down'}}), []);
  assert.deepEqual(sharedModelLanes({}), []);
});

// ── account-level fetch-all ──

test('fetch-all merges every successful model and keeps each channel upstream', () => {
  const rows = mergeGroupCatalogues([
    {channel: 'chat', status: 'ok', models: ['shared', 'solo'], upstream_map: {shared: 'u-chat'}},
    {channel: 'resp', status: 'ok', models: ['shared'], upstream_map: {shared: 'u-resp'}},
    {channel: 'broken', status: 'error', models: ['hidden'], error: 'down'},
    {channel: 'off', status: 'skipped', models: ['hidden-too']},
  ]);
  assert.deepEqual(rows, [
    {
      model: 'shared',
      lanes: [
        {channel: 'chat', upstream_model: 'u-chat'},
        {channel: 'resp', upstream_model: 'u-resp'},
      ],
    },
    {model: 'solo', lanes: [{channel: 'chat', upstream_model: 'solo'}]},
  ]);
});

test('late fetch results preserve aliases and selections already edited', () => {
  const previous = [{model: 'shared', name: 'friendly', selected: false}];
  const rows = mergeGroupFetchModels([
    {channel: 'chat', status: 'ok', models: ['shared']},
    {channel: 'resp', status: 'ok', models: ['shared', 'new']},
  ], previous);
  assert.deepEqual(rows.map((row) => [row.model, row.name, row.selected]), [
    ['new', 'new', true],
    ['shared', 'friendly', false],
  ]);
  assert.equal(rows[1].lanes.length, 2);
});

test('fetch progress counts pending, failed, skipped and successful channels', () => {
  assert.deepEqual(groupFetchProgress([
    {status: 'pending'}, {status: 'ok'}, {status: 'error'}, {status: 'skipped'},
  ]), {total: 4, pending: 1, failed: 1, skipped: 1, succeeded: 1});
});

test('the apply payload contains only valid selected rows and explicit upstreams', () => {
  const rows = [
    {
      model: 'one', name: ' alias ', selected: true, capabilities: ['text'],
      lanes: [{channel: 'chat', upstream_model: 'u1'}],
    },
    {model: 'two', name: 'two', selected: false, lanes: [{channel: 'resp'}]},
  ];
  assert.equal(groupFetchSelectionError(rows), null);
  assert.deepEqual(groupFetchApplyPayload(rows), [{
    name: 'alias',
    lanes: [{channel: 'chat', upstream_model: 'u1'}],
    capabilities: ['text'],
  }]);
  assert.equal(groupFetchSelectionError([{name: '', selected: true}]), 'aliasRequired');
  assert.equal(groupFetchSelectionError([
    {name: 'same', selected: true}, {name: ' same ', selected: true},
  ]), 'aliasExists');
  assert.equal(groupFetchSelectionError([{name: 'one', selected: false}]), 'empty');
});

// ── the development gate ──

test('typed pickers never see group channels', () => {
  const groups = {argo: {channels: {chat: {}}}};
  assert.equal(providerGroupsForType(groups, 'llm'), groups);
  assert.equal(providerGroupsForType(groups, 'embeddings'), null);
  assert.equal(providerGroupsForType(groups, 'rerank'), null);
  assert.equal(providerGroupsForType(groups, 'decisions'), null);
  assert.equal(providerGroupsForType({}, 'llm'), null);
});

test('provider groups are a released feature, not a gated one', () => {
  const payload = readFileSync(join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/'
      + 'admin/routes/config/payload.py',
  ), 'utf8');
  assert.doesNotMatch(payload, /LLM_ROSETTA_DEV_PROVIDER_GROUPS/);
  assert.doesNotMatch(payload, /def provider_groups_enabled/);
  assert.match(payload, /"provider_groups": _provider_groups_payload\(config\)/);
  const routes = readFileSync(join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/'
      + 'admin/routes/config/__init__.py',
  ), 'utf8');
  assert.doesNotMatch(routes, /if provider_groups_enabled\(\)/);
  const fetchModels = read('components/fetch-models.js');
  assert.match(fetchModels, /function _fetchProviderNames\(modelType/);
  assert.match(fetchModels, /_renderFetchProviderMenu\(modelType\)/);
});

// ── the call sites ──

test('the model picker and the fetch picker pass the group metadata', () => {
  const models = read('tabs/models.js');
  // The roster is every runtime provider, group channels included, and the
  // menu groups those channels under their account.
  assert.match(models, /runtimeProviderNames\(/);
  assert.match(models, /const groups = currentGroups\(modelType\)/);
  assert.match(models, /providerRowsHtml\([\s\S]*?\n    groups,/);
  assert.match(models, /_providerLabel[\s\S]*?providerGroupLabel/);
  const fetchModels = read('components/fetch-models.js');
  assert.match(fetchModels, /currentGroups\(modelType\)/);
  assert.match(fetchModels, /provider-groups\/[\s\S]*?\/channels\//);
  assert.match(fetchModels, /_fetchProviderNames\(modelType/);
});

test('the routing board labels a lane with its group and channel', () => {
  const routing = read('tabs/routing.js');
  assert.match(routing, /providerGroupLabel\(provider\.name/);
  assert.match(routing, /providerGroupLabel\(decision\.provider/);
});

test('the group card exposes channel CRUD and the explicit alias action', () => {
  const providers = read('tabs/providers.js');
  for (const name of [
    'openGroupChannelModal',
    'saveGroupChannel',
    'removeGroupChannel',
    'toggleGroupChannel',
    'testGroupChannel',
    'fetchGroupChannelModels',
    'openGroupFetchAll',
    'openGroupAliasModal',
    'createGroupAlias',
  ]) {
    assert.match(providers, new RegExp(`\\b${name}\\b`), `${name} is wired`);
  }
  assert.match(providers, /channelModelImpact\(/);
  assert.match(providers, /sharedModelLanes\(/);
  assert.match(providers, /\.pg-channel\[data-channel\]/,
    'live health lands on the channel row, not the account');
});
