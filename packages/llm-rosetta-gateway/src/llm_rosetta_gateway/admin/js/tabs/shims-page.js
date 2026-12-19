/**
 * shims-page.js — the Shims rail page: what the gateway actually loaded.
 *
 * This page owns the loaded shim inventory only: built-in/external marks, one
 * switch and one add-provider action per shim, and a check-all button.  The
 * extension lifecycle (install, remove, update, source selection and source
 * editing) lives on the Extensions page.  An external shim names its owning
 * extension and links there; a loaded shim with no installation record stays
 * here with the two ways out — reinstall on Extensions, or switch it off
 * through `shims.disabled`.
 */

import { S, _CAP_ICONS } from '../core/state.js';
import { t, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, esc, showToast } from '../core/utils.js';
import { cssValue, jsArg, logoUrl } from '../core/html.js';
import { toggleCard } from '../core/disclosure.js';
import { extensionForVendor } from '../core/extension-manage.js';
import { readSourceCatalog } from '../core/extension-config.js';
import { normalizeUsedBy, usedByHtml, usedByText, layoutUsedBy } from '../core/used-by.js';
import { optimisticToggle } from '../core/optimistic-toggle.js';
import { loadingStateHtml } from '../core/loading-state.js';
import { resetSearchableSelect } from '../core/searchable-select.js';

let _shims = [];
let _shimMeta = {};
let _extensions = [];
let _catalog = null;
let _loaded = false;
let _loading = false;
let _focusExt = null;
const _openVendors = new Set();

const cap = (value) => (value ? value.charAt(0).toUpperCase() + value.slice(1) : '');
const vendorOf = (name) => (name || '').split('--')[0];
const VENDOR_NAMES = { openai: 'OpenAI', typesafe: 'TypeSafe', minimax: 'MiniMax' };
const labelOf = (shim) => shim.display_name
  || (shim.name.includes('--') ? shim.name.split('--')[1] : shim.name);
const plural = (n, many, one) => t(n === 1 ? one : many, { n });

function _catalogueOf(vendor) {
  for (const src of (_catalog && _catalog.sources) || []) {
    const hit = (src.vendors || []).find((v) => v.vendor === vendor);
    if (hit) return hit;
  }
  return {};
}

const vendorName = (vendor) => _shimMeta[vendor].group_label
  || _catalogueOf(vendor).label || VENDOR_NAMES[vendor] || cap(vendor);

function typeBadgeClass(kind) {
  const desc = (S.configData && S.configData.model_types || []).find((d) => d.name === kind);
  return (desc && desc.badge_class) || `cap-badge-${kind}`;
}

/** Row order inside one vendor card: llm first, then type and label. */
export function shimRowOrder(a, b) {
  const ta = a.model_type || 'llm';
  const tb = b.model_type || 'llm';
  if (ta !== tb) {
    if (ta === 'llm') return -1;
    if (tb === 'llm') return 1;
    return ta < tb ? -1 : 1;
  }
  return labelOf(a).localeCompare(labelOf(b));
}

async function _mustWrite(request) {
  const result = await request();
  if (result && result.ok === false) throw new Error(result.error || t('toast.error'));
  return result;
}

export async function loadShimsPage() {
  if (!_loaded) {
    _loading = true;
    renderShimsPage();
  }
  try {
    const cfg = await api.get('/admin/api/config');
    S.configData = cfg;
    const inventory = await api.get('/admin/api/config/shims');
    _shims = Array.isArray(inventory.shims) ? inventory.shims : [];
    _shimMeta = {};
    for (const shim of cfg.registered_shims || []) {
      _shimMeta[shim.group || vendorOf(shim.name)] = shim;
    }
    for (const shim of _shims) {
      const key = shim.group || vendorOf(shim.name);
      const known = _shimMeta[key] || {};
      _shimMeta[key] = {
        ...shim, ...known,
        logo: known.logo || shim.logo || null,
        logo_dark: known.logo_dark || shim.logo_dark || null,
        group_label: known.group_label || shim.group_label || null,
      };
    }
    try {
      const catalog = await readSourceCatalog();
      _catalog = catalog && Array.isArray(catalog.sources) ? catalog : null;
    } catch { _catalog = null; }
    for (const src of (_catalog && _catalog.sources) || []) {
      for (const vendor of src.vendors || []) {
        const known = _shimMeta[vendor.vendor] || {};
        if (vendor.logo && !known.logo) _shimMeta[vendor.vendor] = { ...known, logo: vendor.logo };
      }
    }
    try {
      const listing = await api.get('/admin/api/extensions');
      _extensions = listing && Array.isArray(listing.extensions) ? listing.extensions : [];
      S.extensions = _extensions;
    } catch { _extensions = []; }
    _loaded = true;
  } catch (error) {
    _loaded = true;
    showToast(String(error.message || error), 'error');
  }
  _loading = false;
  renderShimsPage();
  if (_focusExt) _focusShimsOf(_focusExt);
  return _loaded;
}

export function setShimsView() {
  renderShimsPage();
}

/** The installed extension that owns a vendor, if one is recorded. */
function _vendorExtension(vendor) {
  return extensionForVendor(_extensions, vendor) || null;
}

function _filters() {
  return {
    q: (document.getElementById('shimPageSearch')?.value || '').trim().toLowerCase(),
    origin: document.getElementById('shimOriginFilter')?.value || '',
    type: document.getElementById('shimTypeFilter')?.value || '',
    tier: document.getElementById('shimTierFilter')?.value || '',
    builtin: document.getElementById('shimPageShowBuiltin')?.checked !== false,
  };
}

const _tierOf = (shim) => shim.tier || (shim.free_source ? 'free' : 'paid');

function _matches(shim, filter) {
  if (filter.origin === 'remote') {
    if (shim.origin !== 'remote' && shim.origin !== 'plugin' && shim.origin !== 'orphan') return false;
  } else if (filter.origin && shim.origin !== filter.origin) return false;
  if (filter.type && (shim.model_type || 'llm') !== filter.type) return false;
  if (filter.tier && _tierOf(shim) !== filter.tier) return false;
  if (!filter.builtin && shim.origin === 'builtin') return false;
  if (!filter.q) return true;
  const hay = `${shim.name} ${shim.display_name || ''} ${shim.format || ''} ${shim.model_type || ''}`;
  return hay.toLowerCase().includes(filter.q);
}

function _loadedVendor(vendor) {
  return _shims.some((shim) => (shim.group || vendorOf(shim.name)) === vendor);
}

function _sourceOnlyHits(filter) {
  if (!filter.q || (filter.origin && filter.origin !== 'remote') || filter.type || filter.tier) return [];
  const hits = [];
  for (const src of (_catalog && _catalog.sources) || []) {
    for (const vendor of src.vendors || []) {
      if (vendor.state === 'installed' || vendor.installed) continue;
      if (_loadedVendor(vendor.vendor) || _vendorExtension(vendor.vendor)) continue;
      const names = vendor.shims || [];
      const hay = `${vendor.vendor} ${vendor.label || ''} ${names.join(' ')}`.toLowerCase();
      if (!hay.includes(filter.q)) continue;
      const matched = names.find((name) => name.toLowerCase().includes(filter.q)) || vendor.vendor;
      hits.push({
        vendor: vendor.vendor,
        label: vendor.label || vendor.vendor,
        source: src.label || src.id,
        matched,
        names,
      });
    }
  }
  return hits;
}

function _sourceOnlyHtml(hits) {
  const rows = hits.map((hit) => `<div class="shim-source-hit" data-source-vendor="${esc(hit.vendor)}">`
    + `<span class="shim-source-hit-name">${esc(hit.label)}</span>`
    + `<span class="shim-source-hit-meta">${esc(t('shimPage.sourceOnlyHint', { name: hit.matched, source: hit.source }))}</span>`
    + `<span class="shim-source-hit-shims">${esc(hit.names.slice(0, 3).join(', '))}</span>`
    + `<button type="button" class="btn btn-sm" onclick="jumpToAvailableVendor(${jsArg(hit.vendor)})">${esc(t('shimPage.sourceOnlyAction'))}</button></div>`).join('');
  return `<div class="shim-section-head"><span>${esc(t('shimPage.sourceOnlyTitle'))}</span></div>`
    + `<div class="shim-source-hits">${rows}</div>`;
}

/** Built-in no badge; local, remote and orphan keep the previous tag styles. */
function _originBadge(origin) {
  if (origin === 'builtin') return '';
  const label = origin === 'path' ? t('shimPage.originLocal') : t('shimPage.originExt');
  return `<span class="tag is-square is-${esc(origin)}">${esc(label)}</span>`;
}

function _markStyle(text) {
  let hash = 0;
  for (const ch of text) hash = (hash * 31 + ch.charCodeAt(0)) % 360;
  return ` style="background:${cssValue(`hsl(${hash} 45% 90%)`)};color:${cssValue(`hsl(${hash} 55% 32%)`)}"`;
}

function logoHtml(url, vendor, alt = null, dark = null) {
  const initials = esc(cap(vendor).slice(0, 2));
  const fallback = `<span class="shim-logo-fallback"${_markStyle(vendor)}>${initials}</span>`;
  const first = url || alt;
  if (!first) return fallback;
  const second = alt && alt !== first ? ` data-alt="${esc(logoUrl(alt))}"` : '';
  const darkAttr = dark ? ` data-logo-dark="${esc(logoUrl(dark))}"` : '';
  const active = dark && document.documentElement?.getAttribute('data-mode') === 'dark' ? dark : first;
  return `<img class="shim-logo" src="${esc(logoUrl(active))}" data-logo-light="${esc(logoUrl(first))}"${darkAttr}${second} alt="" loading="lazy"`
    + ` onload="window.classifyProviderLogo&&window.classifyProviderLogo(this)"`
    + ` onerror="if(this.dataset.alt){this.src=this.dataset.alt;this.dataset.alt='';}`
    + `else{this.style.display='none';this.nextElementSibling.style.display='flex'}">`
    + `<span class="shim-logo-fallback" style="display:none"${_markStyle(vendor)}>${initials}</span>`;
}

/** One row: its type, add-provider action and the `shims.disabled` switch. */
function _formatRow(shim) {
  const kind = shim.model_type || 'llm';
  const icon = _CAP_ICONS[kind] || '';
  const cls = esc(typeBadgeClass(kind));
  const type = icon
    ? `<span class="tag is-square ${cls}" title="${esc(typeLabelAlt(kind))}" aria-label="${esc(typeLabel(kind))}">${icon}</span>`
    : `<span class="tag is-square ${cls}" title="${esc(typeLabelAlt(kind))}">${esc(typeLabel(kind))}</span>`;
  const free = shim.free_source
    ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>` : '';
  const used = normalizeUsedBy(shim.used_by);
  const blocked = shim.enabled !== false && used.list.length > 0;
  const usedNote = usedByHtml(shim.used_by);
  const title = blocked ? t('usedBy.blockedHint', { detail: usedByText(shim.used_by) }) : t('shimPage.switchHint');
  return `<div class="shim-row${shim.enabled === false ? ' is-off' : ''}">`
    + `<span class="shim-row-name">${esc(labelOf(shim))}</span>${type}${free}`
    + `<button type="button" class="shim-row-add"`
    + ` title="${esc(t(shim.enabled === false ? 'shimPage.addBlocked' : 'shimPage.addProvider'))}"`
    + ` aria-label="${esc(t('shimPage.addProvider'))}"${shim.enabled === false ? ' disabled' : ''}`
    + ` onclick="startProviderFromShim(${jsArg(shim.name)})">+</button>`
    + `<label class="toggle is-sm" title="${esc(title)}">`
    + `<input type="checkbox" role="switch" aria-label="${esc(title)}"`
    + `${shim.enabled === false ? '' : ' checked'}${blocked ? ' disabled' : ''}`
    + ` onchange="shimToggleEnabled(this, ${jsArg(shim.name)})"><span class="slider"></span></label>`
    + usedNote + `</div>`;
}

/** The two exits for an orphan shim; no extension record owns it. */
function _orphanActions(vendor, rows) {
  const enabled = rows.some((row) => row.enabled !== false);
  const users = new Set(normalizeUsedBy(rows.flatMap((row) => row.used_by || [])).list
    .map((row) => row.name));
  const blocked = enabled && users.size > 0;
  const title = blocked ? t('usedBy.blockedHint', { detail: usedByText(rows.flatMap((row) => row.used_by || [])) }) : '';
  return `<div class="shim-orphan-actions">`
    + `<span class="ext-row-line is-warn">${esc(rows[0].reason || t('shimSrc.orphanProvides'))}</span>`
    + `<button type="button" class="btn btn-sm" onclick="jumpToAvailableVendor(${jsArg(vendor)})">${esc(t('shimPage.orphanReinstall'))}</button>`
    + `<label class="toggle is-sm" title="${esc(title || t('shimPage.orphanDisable'))}">`
    + `<input type="checkbox" role="switch" aria-label="${esc(t('shimPage.orphanDisable'))}"`
    + `${enabled ? ' checked' : ''}${blocked ? ' disabled' : ''}`
    + ` onchange="toggleOrphanShims(this, ${jsArg(vendor)})"><span class="slider"></span></label>`
    + `</div>`;
}

function _vendorCard(vendor, rows) {
  const meta = _shimMeta[vendor] || {};
  const usedBy = normalizeUsedBy(rows.flatMap((shim) => shim.used_by || []));
  const external = rows.some((shim) => shim.origin && shim.origin !== 'builtin');
  const origin = rows.some((shim) => shim.origin !== 'builtin') ? rows[0].origin : 'builtin';
  const ext = external ? _vendorExtension(vendor) : null;
  const orphan = rows.filter((shim) => shim.orphan);
  const open = _openVendors.has(vendor);
  const rowsId = esc(`shimRows-${vendor}`);
  const name = vendorName(vendor);
  const info = plural(rows.length, 'shimPage.formats', 'shimPage.formatOne')
    + (usedBy.list.length ? ' · ' + plural(usedBy.list.length, 'shimPage.usedBy', 'shimPage.usedByOne') : '');
  const badges = [
    rows.some((shim) => shim.free_source)
      ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>` : '',
    _originBadge(origin),
  ].filter(Boolean).join('');
  return `<article class="shim-vendor-card${open ? ' is-open' : ''}" data-vendor="${esc(vendor)}">`
    + `<button type="button" class="shim-vendor-head" aria-expanded="${open}" aria-controls="${rowsId}" onclick="toggleShimVendor(${jsArg(vendor)})">`
    + `<span class="shim-vendor-logo">${logoHtml(meta.logo, vendor, _catalogueOf(vendor).logo, meta.logo_dark)}</span>`
    + `<span class="shim-vendor-title"><span class="shim-vendor-name" title="${esc(name)}">${esc(name)}</span>${badges}</span>`
    + `<span class="shim-vendor-meta" title="${esc(info)}">${esc(info)}</span>`
    + `<svg class="shim-vendor-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`
    + `</button><div class="shim-rows" id="${rowsId}"${open ? '' : ' hidden'}>`
    + rows.map(_formatRow).join('')
    + (ext ? `<div class="shim-extension-link"><button type="button" class="btn btn-sm" onclick="jumpToExtension(${jsArg(ext.id)})">${esc(t('shimPage.manageExtension'))}</button><span class="shim-vendor-meta">${esc(ext.id)} ${esc(ext.version || '')}</span></div>` : '')
    + (orphan.length ? _orphanActions(vendor, orphan) : '')
    + `</div></article>`;
}

function _syncShimFilterReset(filter) {
  const btn = document.getElementById('shimResetBtn');
  if (!btn) return;
  const active = !!(filter.q || filter.origin || filter.type || filter.tier)
    || filter.builtin === false;
  btn.classList.toggle('visible', active);
}

/** Reset every shim filter: search, source, type, tier and the built-in switch. */
export function resetShimFilters() {
  const search = document.getElementById('shimPageSearch');
  if (search) search.value = '';
  for (const id of ['shimOriginFilter', 'shimTypeFilter', 'shimTierFilter']) {
    resetSearchableSelect(id);
  }
  const builtin = document.getElementById('shimPageShowBuiltin');
  if (builtin) builtin.checked = true;
  renderShimsPage();
}

export function renderShimsPage() {
  const grid = document.getElementById('shimGrid');
  if (!grid) return;
  const panel = document.getElementById('tab-shims');
  if (panel) panel.setAttribute('aria-busy', String(_loading));
  if (_loading && !_loaded) {
    _syncShimFilterReset(_filters());
    grid.innerHTML = loadingStateHtml();
    const count = document.getElementById('shimsCount');
    if (count) count.textContent = '';
    setTimeout(() => layoutUsedBy(grid), 0);
    return;
  }
  const filter = _filters();
  _syncShimFilterReset(filter);
  const rows = _shims.filter((shim) => _matches(shim, filter));
  const groups = new Map();
  for (const shim of rows) {
    const vendor = shim.group || vendorOf(shim.name);
    if (!groups.has(vendor)) groups.set(vendor, []);
    groups.get(vendor).push(shim);
  }
  for (const group of groups.values()) group.sort(shimRowOrder);
  const sorted = [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  const sourceHits = _sourceOnlyHits(filter);
  const cards = sorted.map(([vendor, group]) => _vendorCard(vendor, group));
  if (!cards.length && !sourceHits.length) {
    cards.push(`<div class="shim-empty">${esc(t('shim.inventory.empty'))}</div>`);
  }
  if (sourceHits.length) cards.push(_sourceOnlyHtml(sourceHits));
  grid.innerHTML = cards.join('');
  setTimeout(() => layoutUsedBy(grid), 0);
  const count = document.getElementById('shimsCount');
  if (count) {
    count.textContent = !_loaded ? ''
      : t('shimPage.count', {
        shown: rows.length, total: _shims.length,
        vendors: plural(sorted.length, 'shimPage.vendors', 'shimPage.vendorOne'),
      });
  }
  if (_focusExt) _focusShimsOf(_focusExt);
}

export function toggleShimVendor(vendor) {
  toggleCard({
    root: '#shimGrid', card: '.shim-vendor-card', attr: 'vendor', key: vendor,
    open: _openVendors, head: '.shim-vendor-head', body: '.shim-rows',
  });
}

/** Paint one format row from the state the operator just chose. */
function _paintShimRow(input, enabled) {
  const row = input.closest('.shim-row');
  input.checked = enabled;
  if (!row) return;
  row.classList.toggle('is-off', !enabled);
  const add = row.querySelector('.shim-row-add');
  if (add) {
    add.disabled = !enabled;
    add.title = t(enabled ? 'shimPage.addProvider' : 'shimPage.addBlocked');
  }
}

let _configRefresh = null;

/** Pick up the reloaded shim registry without holding the switch. */
function _refreshConfigSoon() {
  if (_configRefresh) clearTimeout(_configRefresh);
  _configRefresh = setTimeout(() => {
    _configRefresh = null;
    api.get('/admin/api/config').then((cfg) => { S.configData = cfg; }).catch(() => {});
  }, 400);
}

export function shimToggleEnabled(input, name) {
  if (_configRefresh) { clearTimeout(_configRefresh); _configRefresh = null; }
  const enabled = input.checked;
  const record = _shims.find((shim) => shim.name === name);
  optimisticToggle(`shim:${name}`, enabled, {
    confirmed: record ? record.enabled !== false : !enabled,
    write: async (desired) => {
      const result = await api.post(
        `/admin/api/config/shims/${encodeURIComponent(name)}/enabled`,
        { enabled: desired },
      );
      if (result && result.ok === false) {
        throw new Error(result.error || t('toast.error'));
      }
      return desired;
    },
    apply: (value) => {
      if (record) record.enabled = value;
      _paintShimRow(input, value);
    },
    fail: (error) => showToast(String(error.message || error), 'error'),
    done: (value) => {
      showToast(t(value ? 'shimPage.enabledDone' : 'shimPage.disabledDone', { name }));
      _refreshConfigSoon();
    },
  });
}

/** Switch every orphan shim of one vendor through `shims.disabled`. */
export async function toggleOrphanShims(input, vendor) {
  const enabled = input.checked;
  input.disabled = true;
  try {
    for (const shim of _shims.filter((row) => row.orphan && vendorOf(row.name) === vendor)) {
      await _mustWrite(() => api.post(
        `/admin/api/config/shims/${encodeURIComponent(shim.name)}/enabled`, { enabled },
      ));
    }
    for (const shim of _shims) {
      if (shim.orphan && vendorOf(shim.name) === vendor) shim.enabled = enabled;
    }
    showToast(t(enabled ? 'extMgr.enabledDone' : 'extMgr.disabledDone', { id: vendor }));
    await loadShimsPage();
  } catch (error) {
    input.checked = !enabled;
    showToast(String(error.message || error), 'error');
  } finally {
    input.disabled = false;
  }
}

/** Check-all stays here as a read-only update check; installs live on Extensions. */
export async function checkAllShims(btn) {
  if (window.checkExtensionUpdates) await window.checkExtensionUpdates(btn, null);
}

/** From a shim card: highlight the extension card that owns it. */
export function jumpToExtension(extId) {
  window.jumpToExtension?.(extId);
}

/** From an orphan row: open the matching vendor card on Extensions. */
export async function jumpToAvailableVendor(vendor) {
  window.goToTab('extensions');
  window.setExtensionsView?.('available');
  await window.loadExtensionsPage?.();
  const card = [...document.querySelectorAll('#extPageAvailable .shim-card[data-srcvendor]')]
    .find((el) => el.dataset.srcvendor.endsWith(':' + vendor));
  if (!card) return;
  if (!card.classList.contains('is-open')) window.toggleExtSourceVendor?.(card.dataset.srcvendor);
  card.scrollIntoView({ block: 'center' });
  card.classList.add('is-flash');
  window.setTimeout(() => card.classList.remove('is-flash'), 1400);
}

function _focusShimsOf(extId) {
  const ext = _extensions.find((row) => row.id === extId);
  const targets = new Map();
  for (const full of ext ? (ext.shims || ext.provides_shims || []) : []) {
    const parts = full.split('--');
    const vendor = parts.length > 1 ? parts[0] : extId;
    const label = parts.length > 1 ? parts.slice(1).join('--') : full;
    if (!targets.has(vendor)) targets.set(vendor, new Set());
    targets.get(vendor).add(label);
  }
  if (!targets.size) return;
  document.querySelectorAll('.is-flash').forEach((el) => el.classList.remove('is-flash'));
  const cards = [...document.querySelectorAll('.shim-vendor-card')]
    .filter((card) => [...targets].some(([vendor, labels]) => card.dataset.vendor === vendor
      && [...card.querySelectorAll('.shim-row-name')]
        .some((el) => labels.has(el.textContent.trim()))));
  for (const card of cards) {
    if (!card.classList.contains('is-open')) toggleShimVendor(card.dataset.vendor);
    card.scrollIntoView({ block: 'center' });
    card.classList.add('is-flash');
    window.setTimeout(() => card.classList.remove('is-flash'), 1400);
  }
}

/** From an extension card, or from `#shims/<extension id>`. */
export async function focusShimsForExtension(extId) {
  _focusExt = extId || null;
  if (!_loaded) await loadShimsPage();
  else renderShimsPage();
  _focusShimsOf(_focusExt);
}

export function applyShimsRoute(extId) {
  return focusShimsForExtension(extId);
}

export { logoHtml };

Object.assign(window, {
  loadShimsPage, renderShimsPage, setShimsView, toggleShimVendor, shimToggleEnabled, resetShimFilters,
  toggleOrphanShims, checkAllShims, jumpToExtension, jumpToAvailableVendor,
  focusShimsForExtension, applyShimsRoute,
  shimRowOrder,
});
