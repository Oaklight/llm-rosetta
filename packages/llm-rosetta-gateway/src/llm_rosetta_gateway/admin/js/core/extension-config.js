/**
 * extension-config.js — one adapter over the extension config API.
 *
 * Canonical schema (being added by the backend):
 *   GET/PUT /admin/api/config/extensions     sources + install selection
 *   GET      /admin/api/extensions/source-catalog
 *
 * Compatibility fallback, on a 404 from either canonical endpoint:
 *   GET/PUT /admin/api/config/shims
 *   GET      /admin/api/config/shims/source-catalog
 *
 * This adapter is deliberately visible: `mode()` is painted as a badge on the
 * Extensions page, so an operator can tell which pair of endpoints served the
 * page during a rolling backend upgrade.  Writes reuse the mode the last read
 * settled on; a new deployment therefore needs a reload to switch the badge.
 */

import { S } from './state.js';
import { api } from './utils.js';

export const ROUTES = Object.freeze({
  config: '/admin/api/config/extensions',
  configLegacy: '/admin/api/config/shims',
  catalog: '/admin/api/extensions/source-catalog',
  catalogLegacy: '/admin/api/config/shims/source-catalog',
  reload: '/admin/api/config/shims/reload',
});

let _configMode = 'new';
let _catalogMode = 'new';
let _section = { sources: [], install: [], disabled: [] };
let _catalogCache = null;

/** The endpoint pair that answered the last read. */
export function modes() {
  return { config: _configMode, catalog: _catalogMode };
}

/** `legacy` when either canonical endpoint was missing. */
export function mode() {
  return _configMode === 'legacy' || _catalogMode === 'legacy' ? 'legacy' : 'new';
}

/** The normalized sources/install/disabled section the pages edit. */
export function extensionSection() {
  return _section;
}

/** The source catalogue from the last successful read, shared by every view. */
export function cachedSourceCatalog() {
  return _catalogCache;
}

/** Forget the shared catalogue so the next reader fetches it again. */
export function clearSourceCatalog() {
  _catalogCache = null;
}

async function _get(url) {
  const response = await fetch(url, {
    headers: {}, cache: 'no-store', credentials: 'include',
  });
  if (response.status === 401) window.showLoginOverlay?.();
  const body = await response.json().catch(() => null);
  return { status: response.status, ok: response.ok, body };
}

function _message(result, label) {
  return (result.body && result.body.error)
    || `HTTP ${result.status || 0} (${label})`;
}

function _normalize(body, catalog, configMode) {
  if (configMode === 'new') {
    const section = (body && (body.extensions || body)) || {};
    return {
      sources: Array.isArray(section.sources) ? section.sources : [],
      install: Array.isArray(section.install) ? section.install : [],
      disabled: Array.isArray(section.disabled) ? section.disabled : [],
    };
  }
  // Legacy config keeps the section under `shims`. `loadConfig()` must have
  // filled S.configData; the legacy config endpoint answers an inventory.
  const declared = (S.configData && S.configData.shims) || {};
  return {
    sources: Array.isArray(declared.sources) ? declared.sources : [],
    install: Array.isArray(catalog && catalog.install) ? catalog.install
      : (Array.isArray(declared.install) ? declared.install : []),
    disabled: Array.isArray(declared.disabled) ? declared.disabled : [],
  };
}

/** Read config and catalogue together, remembering the endpoint pair used. */
export async function readExtensionState() {
  const [configResult, catalogResult] = await Promise.all([
    readExtensionConfig(), readSourceCatalog(),
  ]);
  _section = _normalize(configResult.body, catalogResult, configResult.mode);
  return {
    config: configResult.body,
    catalog: catalogResult,
    section: _section,
    modes: modes(),
  };
}

/** Read the sources + install config, falling back only on a 404. */
export async function readExtensionConfig() {
  const primary = await _get(ROUTES.config);
  if (primary.ok && primary.body) {
    _configMode = 'new';
    return { body: primary.body, mode: 'new' };
  }
  if (primary.status !== 404) throw new Error(_message(primary, 'extension config'));
  const legacy = await _get(ROUTES.configLegacy);
  if (!legacy.ok || !legacy.body) throw new Error(_message(legacy, 'legacy shim config'));
  _configMode = 'legacy';
  return { body: legacy.body, mode: 'legacy' };
}

/** Read the source catalogue, falling back only on a 404. */
export async function readSourceCatalog(refresh = false) {
  const suffix = refresh ? '?refresh=1' : '';
  const primary = await _get(ROUTES.catalog + suffix);
  if (primary.ok && primary.body) {
    _catalogMode = 'new';
    _catalogCache = primary.body;
    return primary.body;
  }
  if (primary.status !== 404) throw new Error(_message(primary, 'source catalogue'));
  const legacy = await _get(ROUTES.catalogLegacy + suffix);
  if (!legacy.ok || !legacy.body) throw new Error(_message(legacy, 'legacy source catalogue'));
  _catalogMode = 'legacy';
  _catalogCache = legacy.body;
  return legacy.body;
}

/**
 * Write the sources/install section.  `api.put` resolves for refusals, so a
 * 404 is read off `status` rather than caught.
 */
export async function writeExtensionConfig(body) {
  if (_configMode === 'legacy') {
    const legacy = await api.put(ROUTES.configLegacy, body);
    return { ...legacy, adapter: 'legacy' };
  }
  const primary = await api.put(ROUTES.config, body);
  if (primary && primary.ok === false && primary.status === 404) {
    _configMode = 'legacy';
    const legacy = await api.put(ROUTES.configLegacy, body);
    return { ...legacy, adapter: 'legacy' };
  }
  return { ...primary, adapter: 'new' };
}

Object.assign(window, {
  extensionConfigModes: modes,
  extensionConfigMode: mode,
});
