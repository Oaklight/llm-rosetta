/**
 * provider-groups.js — how one account's channels are named and compared.
 *
 * A `provider_groups` entry is one credential scope with several LLM channels.
 * The runtime id of a channel is `<group>/<channel>`; the admin shows the
 * group's label and the channel separately, and never treats the compiled id
 * as a provider the operator created.  Everything here is DOM-free so
 * `node --test tests/js/provider-groups.test.mjs` can pin the rules and the
 * call sites import the same ones.
 */

/** Split a compiled id into its group and channel, or `null` for a flat id. */
export function splitChannelId(name) {
  const text = String(name || '');
  const at = text.indexOf('/');
  if (at <= 0 || at === text.length - 1) return null;
  return { group: text.slice(0, at), channel: text.slice(at + 1) };
}

/** Group metadata visible for one model type, or `null`.
 *
 * Provider groups are an LLM-only feature still in development: typed model
 * pickers (embeddings/rerank/decisions) never list group channels, and the
 * server's config payload gates the whole metadata block until the feature is
 * public.
 */
export function providerGroupsForType(groups, modelType = 'llm') {
  if (modelType && modelType !== 'llm') return null;
  return groups && Object.keys(groups).length ? groups : null;
}

/** The group metadata a runtime id belongs to, or `null`. */
export function groupForProvider(name, groups) {
  const split = splitChannelId(name);
  if (!split || !groups) return null;
  const meta = groups[split.group];
  if (!meta) return null;
  return { group: split.group, channel: split.channel, meta };
}

/** The label a picker or a lane row shows: `Group / channel` for a channel. */
export function providerGroupLabel(name, groups, sep = ' / ') {
  const found = groupForProvider(name, groups);
  if (!found) return String(name || '');
  const label = found.meta.label || found.group;
  return `${label}${sep}${found.channel}`;
}

/** A group's aggregate state: a failed channel is the headline. */
export function groupStatus(group) {
  if (!group || typeof group !== 'object') return 'ok';
  if (typeof group.status === 'string') return group.status;
  const statuses = Object.values(group.channels || {}).map((row) =>
    row && typeof row === 'object' ? row.status : null,
  );
  if (statuses.includes('failed')) return 'failed';
  if (statuses.length && statuses.every((state) => state === 'off')) return 'off';
  return 'ok';
}

/** The capabilities a group card shows: chat when it has a channel, then faces. */
export function groupCaps(group) {
  const caps = [];
  if (group && group.channels && Object.keys(group.channels).length) caps.push('llm');
  for (const face of (group && group.typed_faces) || []) {
    if (!caps.includes(face)) caps.push(face);
  }
  return caps.length ? caps : ['llm'];
}

/**
 * Every runtime provider name: the flat providers, then each group channel.
 *
 * A model may name any of them.  The picker's roster otherwise shows only the
 * flat `providers` keys, so a grouped channel can never be chosen, even though
 * the runtime pool has it and the route accepts it.
 */
export function runtimeProviderNames(providers, groups) {
  const names = Object.keys(providers || {});
  for (const [groupId, meta] of Object.entries(groups || {})) {
    for (const channelId of Object.keys((meta && meta.channels) || {})) {
      const id = `${groupId}/${channelId}`;
      if (!names.includes(id)) names.push(id);
    }
  }
  return names;
}

/** Whether one runtime provider is turned off in the config. */
export function providerIsDisabled(name, providers, groups) {
  const split = splitChannelId(name);
  if (split && groups && groups[split.group]) {
    const channel = (groups[split.group].channels || {})[split.channel];
    return !!(channel && channel.enabled === false);
  }
  const cfg = (providers || {})[name];
  return !!(cfg && cfg.enabled === false);
}

/** Every lane a model entry declares, as `[provider, upstream]` pairs. */
function entryLanes(entry) {
  if (typeof entry === 'string') return [[entry, '']];
  if (!entry || typeof entry !== 'object') return [];
  // The singular key wins when an invalid entry carries both, matching
  // `model_provider_names` / `entry_lanes` in the config layer.
  if (entry.provider) return [[entry.provider, entry.upstream_model || '']];
  if (Array.isArray(entry.providers)) {
    return entry.providers.map((item) => (
      typeof item === 'string'
        ? [item, '']
        : [item.name || '', item.upstream_model || '']
    ));
  }
  return [];
}

/**
 * What removing one channel would do to the models that name it.
 *
 * `deleted` names a model whose every lane names the channel; `trimmed` keeps
 * the lanes another provider serves.  The same result reports a rename, which
 * rewrites those lanes instead of dropping them.
 */
export function channelModelImpact(models, channelId) {
  const lanes = [];
  const deleted = [];
  const trimmed = [];
  for (const [model, entry] of Object.entries(models || {})) {
    const all = entryLanes(entry);
    const named = all.filter(([provider]) => provider === channelId);
    if (!named.length) continue;
    for (const [, upstream] of named) {
      lanes.push({ model, upstream_model: upstream || '' });
    }
    if (named.length === all.length) deleted.push(model);
    else trimmed.push(model);
  }
  return {
    channel: channelId,
    lanes,
    deleted: deleted.sort(),
    trimmed: trimmed.sort(),
  };
}

/**
 * The models that appear on two or more channels, with each channel's lane.
 *
 * This is the input of the explicit "create one alias from these channels"
 * action.  It reports candidates only: nothing is merged and nothing is
 * written until the operator picks a model and confirms.
 *
 * @param {Object<string, {models?: string[], upstream_map?: Object}>} channelModels
 *   One fetched catalogue per channel id.  A channel whose fetch failed has
 *   no `models` and contributes nothing.
 */
export function sharedModelLanes(channelModels) {
  const byModel = new Map();
  for (const [channel, payload] of Object.entries(channelModels || {})) {
    if (!payload || !Array.isArray(payload.models)) continue;
    const upstreamMap = payload.upstream_map || {};
    for (const model of payload.models) {
      if (!byModel.has(model)) byModel.set(model, []);
      byModel.get(model).push({
        channel,
        upstream_model: upstreamMap[model] || '',
      });
    }
  }
  return [...byModel.entries()]
    .filter(([, lanes]) => lanes.length >= 2)
    .map(([model, lanes]) => ({ model, lanes }))
    .sort((a, b) => a.model.localeCompare(b.model));
}

/**
 * Merge successful channel catalogues into reviewable model rows.
 *
 * Failed and disabled channels contribute no lanes, but their result objects
 * stay in the input so the dialog can render them beside the merged models.
 * The same model id on several channels becomes one row with explicit lanes;
 * no config is written here.
 */
export function mergeGroupCatalogues(results) {
  const byModel = new Map();
  for (const result of results || []) {
    if (!result || result.status !== 'ok' || !Array.isArray(result.models)) continue;
    const upstreamMap = result.upstream_map || {};
    for (const model of result.models) {
      if (typeof model !== 'string' || !model) continue;
      if (!byModel.has(model)) byModel.set(model, []);
      byModel.get(model).push({
        channel: result.channel,
        upstream_model: upstreamMap[model] || model,
      });
    }
  }
  return [...byModel.entries()]
    .map(([model, lanes]) => ({model, lanes}))
    .sort((a, b) => a.model.localeCompare(b.model));
}

/** Rebuild merged rows without discarding edits made while fetches finish. */
export function mergeGroupFetchModels(results, previous = []) {
  const edits = new Map((previous || []).map((row) => [row.model, row]));
  return mergeGroupCatalogues(results).map((row) => ({
    ...row,
    name: edits.get(row.model)?.name ?? row.model,
    selected: edits.get(row.model)?.selected ?? true,
    capabilities: edits.get(row.model)?.capabilities || ['text', 'tools'],
  }));
}

/** Counts for the account fetch progress line; failures remain visible. */
export function groupFetchProgress(results) {
  const rows = results || [];
  return {
    total: rows.length,
    pending: rows.filter((row) => row.status === 'pending').length,
    failed: rows.filter((row) => row.status === 'error').length,
    skipped: rows.filter((row) => row.status === 'skipped').length,
    succeeded: rows.filter((row) => row.status === 'ok').length,
  };
}

/** Why the current fetch-all selection cannot be applied, or `null`. */
export function groupFetchSelectionError(rows) {
  const selected = (rows || []).filter((row) => row.selected);
  if (!selected.length) return 'empty';
  const names = new Set();
  for (const row of selected) {
    const name = String(row.name || '').trim();
    if (!name) return 'aliasRequired';
    if (names.has(name)) return 'aliasExists';
    names.add(name);
  }
  return null;
}

/** The server payload for the selected rows; unselected rows contribute nothing. */
export function groupFetchApplyPayload(rows) {
  return (rows || []).filter((row) => row.selected).map((row) => ({
    name: String(row.name || '').trim(),
    lanes: row.lanes.map((lane) => ({
      channel: lane.channel,
      upstream_model: lane.upstream_model || null,
    })),
    capabilities: row.capabilities || ['text', 'tools'],
  }));
}
