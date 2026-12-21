/**
 * provider-endpoints.js — the endpoints a provider failed to parse.
 *
 * A provider can serve several model types.  When one endpoint's shim is
 * unknown, or serves another model type, the config keeps the endpoints it did
 * parse and records the failure on the provider entry as
 * `_auto_disabled_endpoints: {<model type>: {reason, category}}` (#1106,
 * #1150).  The admin payload carries the same shape — reason and category
 * only, never credentials — and the provider card renders it.
 *
 * DOM-free, so `node --test tests/js/provider-endpoints.test.mjs` can pin the
 * extraction; the caller owns the markup.
 */

import { readFace } from './face-host.js';

/** Categories the gateway classifies a failure into.
 *
 *  The first four come from the typed endpoint parser
 *  (`config/typed.py`); the last three from whole-provider validation
 *  (`ops/provider_validation.py`), which is what `_auto_disabled` carries.
 */
const CATEGORIES = new Set([
  'unknown_shim',
  'wrong_model_type',
  'missing_base_url',
  'invalid_endpoint_config',
  'missing_external_shim',
  'invalid_provider_info',
  'invalid_provider_config',
]);

/** i18n key naming a category, or '' when it is not one we know. */
export function categoryKey(category) {
  return CATEGORIES.has(category) ? `provider.endpointCategory.${category}` : '';
}

/** Normalise one raw marker into `{type, reason, category}`, or null. */
function entry(type, marker) {
  if (!marker || typeof marker !== 'object' || Array.isArray(marker)) return null;
  const reason = typeof marker.reason === 'string' ? marker.reason : '';
  const raw = typeof marker.category === 'string' ? marker.category : '';
  // A marker with neither a reason nor a known category says nothing the card
  // can show; dropping it keeps an empty chip off the card.
  if (!reason && !categoryKey(raw)) return null;
  return { type: String(type), reason, category: raw };
}

/**
 * Degraded endpoints of a provider, sorted by model type so the card does not
 * reshuffle between renders.
 */
export function degradedEndpoints(cfg) {
  const raw = cfg && typeof cfg === 'object' ? cfg._auto_disabled_endpoints : null;
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return [];
  return Object.entries(raw)
    .map(([type, marker]) => entry(type, marker))
    .filter(Boolean)
    .sort((a, b) => a.type.localeCompare(b.type));
}

/**
 * The marker behind a degraded capability, or null.
 *
 * Two shapes reach the panel: a per-endpoint marker
 * (`_auto_disabled_endpoints[<type>]`) when one endpoint failed to parse, and
 * a whole-provider marker (`_auto_disabled`) when the provider's own shim did
 * — which disables every capability the card shows.
 */
export function degradedMarker(cfg, type) {
  if (!cfg || typeof cfg !== 'object' || !type) return null;
  const whole = cfg._auto_disabled;
  if (whole && typeof whole === 'object' && !Array.isArray(whole)) {
    return {
      type,
      reason: typeof whole.reason === 'string' ? whole.reason : '',
      category: typeof whole.category === 'string' ? whole.category : '',
    };
  }
  return degradedEndpoints(cfg).find((e) => e.type === type) || null;
}

/** The reason a degraded endpoint carries, or '' for any other state. */
export function degradedReason(cfg, type) {
  const marker = degradedMarker(cfg, type);
  return marker ? marker.reason || '' : '';
}

/**
 * How one capability of a provider stands.
 *
 * - `degraded` — the endpoint failed to parse and was dropped automatically
 *   (or the provider's own shim failed, which drops all of them); the reason
 *   is in the marker.
 * - `disabled` — the operator turned this endpoint off with
 *   `<type>_enabled: false`, keeping its configuration.
 * - `ok` — declared and routable.
 *
 * A degraded endpoint wins over a disabled one: the failure is the thing a
 * reader needs explained, and the two never coexist in practice — a disabled
 * endpoint is never parsed, so it cannot fail.
 */
export function endpointState(cfg, type) {
  if (!cfg || typeof cfg !== 'object' || !type) return 'ok';
  if (degradedMarker(cfg, type)) return 'degraded';
  if (cfg[`${type}_enabled`] === false) return 'disabled';
  return 'ok';
}

/**
 * How a whole provider stands, for the providers page's status facet.
 *
 * - `problem` — something needs attention: an endpoint was dropped by the
 *   parser, or the provider itself failed to load (`_auto_disabled`).
 * - `off` — nothing it serves routes: the operator switched the provider off
 *   (`enabled: false`), or turned off every capability it declares.
 * - `ok` — serving.
 *
 * A provider that failed to load is `problem`, not `off`: it is disabled, but
 * the reason is an error the operator has to fix, and it belongs at the top of
 * the list rather than at the bottom with the ones deliberately switched off.
 *
 * `caps` is the capability list the card shows; without it only the
 * provider-level switch is known, and a provider whose endpoints are all
 * turned off still reads `ok` to a caller that did not supply them.
 */
export function providerStatus(cfg, caps = null) {
  if (!cfg || typeof cfg !== 'object') return 'ok';
  const failed = cfg._auto_disabled && typeof cfg._auto_disabled === 'object';
  if (failed || degradedEndpoints(cfg).length > 0) return 'problem';
  if (cfg.enabled === false) return 'off';
  if (
    Array.isArray(caps) &&
    caps.length > 0 &&
    caps.every((cap) => endpointState(cfg, cap) === 'disabled')
  ) {
    return 'off';
  }
  return 'ok';
}

/** Sort key: problems first, healthy providers next, switched-off last. */
export function providerOrder(cfg, caps = null) {
  const status = providerStatus(cfg, caps);
  if (status === 'problem') return 0;
  return status === 'off' ? 2 : 1;
}

/**
 * Order provider entries for display.
 *
 * Without a pin this is the sort: problems first, healthy providers next,
 * switched-off last, and the configured order kept inside each group.
 *
 * `pinned` is the order already on screen.  Names it lists keep that order
 * and names it does not list follow in sorted order.  That is what keeps a
 * row under the pointer when the switch that changes its group is the row
 * itself: re-sorting on every render made a disabled provider jump to the
 * tail and vanish from view.
 *
 * Args:
 *   entries: `[name, cfg]` pairs, in configured order.
 *   capsOf: `(cfg, name) => string[]` for the capabilities the row shows, or
 *     `null` when only the provider switch matters.
 *   pinned: names in the order currently displayed, or `null`.
 *
 * Returns:
 *   A new array in display order.
 */
export function orderedProviders(entries, capsOf = null, pinned = null) {
  const position = new Map();
  for (const [index, name] of (pinned || []).entries()) position.set(name, index);
  return entries
    .map((entry, index) => ({ entry, index }))
    .sort((a, b) => {
      const pa = position.get(a.entry[0]);
      const pb = position.get(b.entry[0]);
      if (pa !== undefined || pb !== undefined) {
        if (pa === undefined) return 1;
        if (pb === undefined) return -1;
        return pa - pb;
      }
      const capsA = capsOf ? capsOf(a.entry[1], a.entry[0]) : null;
      const capsB = capsOf ? capsOf(b.entry[1], b.entry[0]) : null;
      return (
        providerOrder(a.entry[1], capsA) - providerOrder(b.entry[1], capsB) ||
        a.index - b.index
      );
    })
    .map(({ entry }) => entry);
}

/**
 * The non-LLM type a bare provider `type` implies, if any.
 *
 * A format can belong to more than one model type: `google_generate` is a chat
 * format and an embedding dialect.  A bare `type` names the chat side in that
 * case — an embeddings provider must say so with its `<type>_format` key or an
 * embeddings shim — so a format that also serves LLM is not evidence of a
 * non-LLM provider.  Without this, `type: google_generate` showed an
 * Embeddings badge and hid the provider from the LLM facet.
 *
 * Args:
 *   modelTypes: the registry descriptors from the admin payload.
 *   formatName: the provider's type/shim name, or its name when neither is set.
 *
 * Returns:
 *   The matching non-LLM type name, or `null`.
 */
export function nonLlmFormatType(modelTypes, formatName) {
  if (!formatName) return null;
  const descriptors = modelTypes || [];
  const llm = descriptors.find((d) => d.is_llm);
  if (llm && (llm.formats || []).includes(formatName)) return null;
  const match = descriptors.find(
    (d) => !d.is_llm && (d.formats || []).includes(formatName));
  return match ? match.name : null;
}

/**
 * The model types one provider entry can serve.
 *
 * A provider is one account with several faces: its chat lane is named by
 * `shim` / `type`, and each typed face by its `shim` / `format` block or flat
 * key.  The fetch dialog uses this list to show only providers that have the
 * selected type and to choose a typed-only provider's own type by default.
 * The rules mirror the loader (`config/resolve.py`, `config/typed.py`): known
 * shims map to their declared model type, base formats are chat, and a typed
 * face needs its own shim or a format that type serves.
 *
 * Args:
 *   name: the provider key (a synthetic `type` equals it).
 *   cfg: the provider entry as the admin payload carries it.
 *   shims: `S.configData.registered_shims`.
 *   modelTypes: `S.configData.model_types`.
 *   baseFormats: `S.configData.base_formats`.
 *
 * Returns:
 *   Model type names in registry order.
 */
export function providerModelTypes({
  name,
  cfg,
  shims = [],
  modelTypes = [],
  baseFormats = [],
} = {}) {
  const out = new Set();
  if (!cfg || typeof cfg !== 'object' || cfg.enabled === false) return [];
  const descriptors = modelTypes || [];
  const llm = descriptors.find((d) => d.is_llm) || { name: 'llm', formats: [] };
  const shimByName = new Map(
    (shims || []).filter((s) => s && s.name).map((s) => [s.name, s]),
  );
  const baseNames = new Set(
    (baseFormats || [])
      .map((b) => (typeof b === 'string' ? b : b && b.name))
      .filter(Boolean),
  );
  const shimType = (source) => {
    const shim = shimByName.get(source);
    return shim ? (shim.model_type || 'llm') : '';
  };
  const addSource = (source) => {
    if (!source) return;
    if (shimByName.has(source)) {
      out.add(shimType(source));
      return;
    }
    if (baseNames.has(source) || (llm.formats || []).includes(source)) {
      out.add(llm.name);
      return;
    }
    const typed = descriptors.find(
      (d) => !d.is_llm && (d.formats || []).includes(source),
    );
    // An unknown bare type is still the provider's chat identity, matching
    // the loader's fallback.
    out.add(typed ? typed.name : llm.name);
  };

  const rawShim = typeof cfg.shim === 'string' ? cfg.shim : '';
  const rawType = typeof cfg.type === 'string' ? cfg.type : '';
  let identity = '';
  if (rawShim) identity = rawShim;
  else if (rawType && rawType !== name) identity = rawType;
  else if (rawType && (shimByName.has(rawType) || baseNames.has(rawType))) {
    identity = rawType;
  }
  if (!identity) {
    for (const desc of descriptors) {
      if (desc.is_llm) continue;
      const shim = readFace(
        cfg, desc.name, 'shim', desc.config_shim_key || `${desc.name}_shim`,
      );
      if (shim) { identity = shim; break; }
    }
  }
  addSource(identity);

  for (const desc of descriptors) {
    if (desc.is_llm) continue;
    if (cfg[`${desc.name}_enabled`] === false) continue;
    if (readFace(cfg, desc.name, 'enabled', `${desc.name}_enabled`) === false) continue;
    if (endpointState(cfg, desc.name) !== 'ok') continue;
    const shim = readFace(
      cfg, desc.name, 'shim', desc.config_shim_key || `${desc.name}_shim`,
    );
    const format = readFace(
      cfg, desc.name, 'format', desc.config_format_key || `${desc.name}_format`,
    );
    if (shim) {
      if (shimType(shim) === desc.name) out.add(desc.name);
    } else if (format && (desc.formats || []).includes(format)) {
      out.add(desc.name);
    }
  }

  const order = descriptors.length ? descriptors.map((d) => d.name) : [...out];
  return order.filter((typeName) => out.has(typeName));
}
