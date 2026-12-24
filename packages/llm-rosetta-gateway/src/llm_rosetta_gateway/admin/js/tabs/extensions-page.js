/**
 * extensions-page.js — the Extensions rail page.
 *
 * Three sections with three owners.  Installed lists real installed extension
 * packages, their version, provenance, provided kinds and one extension-level
 * switch.  Available lists what a configured source offers and the actions
 * that install, cancel or pin it.  Sources edits the source entries and the
 * fetch policy.  Loaded shims, their switches and the provider drawer stay on
 * the Shims page; a card here only jumps there.
 *
 * All reads and writes of the sources/install section go through
 * `extension-config.js`, which falls back to the retired shim config endpoints
 * on a 404 and labels itself in the page.
 */

import { S, _CAP_ICONS } from '../core/state.js';
import { t, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, closeModal, copyText, esc, openModal, showToast, withBusyButton } from '../core/utils.js';
import { cssValue, jsArg, logoUrl, safeUrl } from '../core/html.js';
import { toggleCard } from '../core/disclosure.js';
import { installOutcome, installRequest, programRow, programVersions } from '../core/extension-cards.js';
import {
  checkUpdatesRequest, enableRequest, extensionForVendor, neededPrograms,
  planRequest, removalSummary, removeRequest, rowActions, skippedDeclaration,
  updateLine, updateRequest, writeOutcome,
} from '../core/extension-manage.js';
import {
  declareSource, deselectVendor, followLatest, pinVendor, selectVendor,
  vendorFacts, vendorMatches, vendorStateKey, vendorTier,
} from '../core/shim-sources.js';
import {
  cachedSourceCatalog, extensionSection, mode as adapterMode, readExtensionState,
  readSourceCatalog, writeExtensionConfig,
} from '../core/extension-config.js';
import { normalizeUsedBy, usedByHtml, usedByText, layoutUsedBy } from '../core/used-by.js';
import { optimisticToggle } from '../core/optimistic-toggle.js';
import { loadingStateHtml } from '../core/loading-state.js';

let _view = 'installed';
let _extensions = [];
let _shims = [];
let _shimMeta = {};
let _updates = {};
let _loaded = false;
let _loading = false;
let _focusExt = null;
const _openSrcVendors = new Set();
const _openCards = new Set();

const cap = (value) => (value ? value.charAt(0).toUpperCase() + value.slice(1) : '');
const vendorOf = (name) => (name || '').split('--')[0];
const VENDOR_NAMES = { openai: 'OpenAI', typesafe: 'TypeSafe', minimax: 'MiniMax' };
const labelOf = (shim) => shim.display_name
  || (shim.name.includes('--') ? shim.name.split('--')[1] : shim.name);
const plural = (n, many, one) => t(n === 1 ? one : many, { n });

function _vendorMeta(vendor) {
  return _shimMeta[vendor] || {};
}

function _catalog() {
  return cachedSourceCatalog();
}

function _catalogueOf(vendor) {
  for (const src of (_catalog() && _catalog().sources) || []) {
    const hit = (src.vendors || []).find((v) => v.vendor === vendor);
    if (hit) return hit;
  }
  return {};
}

const vendorName = (vendor) => _vendorMeta(vendor).group_label
  || _catalogueOf(vendor).label || VENDOR_NAMES[vendor] || cap(vendor);

function typeBadgeClass(kind) {
  const desc = (S.configData && S.configData.model_types || []).find((d) => d.name === kind);
  return (desc && desc.badge_class) || `cap-badge-${kind}`;
}

function _mustWrite(request) {
  return request().then((result) => {
    if (result && result.ok === false) {
      throw new Error(result.error || t('toast.error'));
    }
    return result;
  });
}

async function _readInventory() {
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
      group_label: known.group_label || shim.group_label || null,
    };
  }
}

/** Read every fact the page paints; the adapter names the endpoints in use. */
export async function loadExtensionsPage() {
  if (!_loaded) {
    _loading = true;
    renderExtensionsPage();
  }
  try {
    await _readInventory();
    await readExtensionState();
    for (const src of (_catalog() && _catalog().sources) || []) {
      for (const vendor of src.vendors || []) {
        const known = _shimMeta[vendor.vendor] || {};
        if (vendor.logo && !known.logo) _shimMeta[vendor.vendor] = { ...known, logo: vendor.logo };
      }
    }
    const listing = await api.get('/admin/api/extensions');
    _extensions = listing && Array.isArray(listing.extensions) ? listing.extensions : [];
    S.extensions = _extensions;
    _loaded = true;
  } catch (error) {
    _loaded = true;
    showToast(String(error.message || error), 'error');
  }
  _loading = false;
  renderExtensionsPage();
  if (_focusExt) _focusCard(_focusExt);
  return _loaded;
}

function setExtensionsView(view) {
  _view = view;
  renderExtensionsPage();
}

function _focusCard(id) {
  const card = [...document.querySelectorAll('.ext-card')]
    .find((el) => el.dataset.extension === id);
  document.querySelectorAll('.is-flash').forEach((el) => el.classList.remove('is-flash'));
  if (!card) return;
  if (!_openCards.has(id)) {
    _openCards.add(id);
    card.classList.add('is-open');
    card.querySelector('.ext-card-toggle')?.setAttribute('aria-expanded', 'true');
    const body = card.querySelector('.shim-card-body');
    if (body) body.hidden = false;
  }
  card.scrollIntoView({ block: 'center' });
  card.classList.add('is-flash');
  window.setTimeout(() => card.classList.remove('is-flash'), 1400);
}

export function toggleExtCard(id) {
  toggleCard({
    root: '#extCardGrid', card: '.ext-card', attr: 'extension', key: id,
    open: _openCards, head: '.ext-card-toggle', body: '.shim-card-body',
  });
}

/** A hash deep link names one extension card. */
export function applyExtensionRoute(id) {
  _focusExt = id || null;
  if (_focusExt && _view !== 'installed') setExtensionsView('installed');
  if (_focusExt) _focusCard(_focusExt);
}

/** From a shim card: land on the extension card that owns it. */
export function jumpToExtension(extId) {
  if (!extId) return;
  _focusExt = extId;
  window.goToTab('extensions');
  try { history.replaceState({ tab: 'extensions' }, '', '#extensions/' + encodeURIComponent(extId)); } catch { /* file:// */ }
  if (!_loaded) loadExtensionsPage().then(() => _focusCard(extId));
  else _focusCard(extId);
}

/** From an extension card: land on the shim cards it provides. */
export function jumpToShims(extId) {
  if (!extId) return;
  window.goToTab('shims');
  try { history.replaceState({ tab: 'shims' }, '', '#shims/' + encodeURIComponent(extId)); } catch { /* file:// */ }
  window.focusShimsForExtension?.(extId);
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

// ── Installed extensions ───────────────────────────────────────────────────

/** The kinds an extension provides, as plain counts for the head's meta line. */
function _kindParts(ext) {
  const shims = ext.provides_shims || ext.shims || [];
  const transports = ext.transports || [];
  const commands = ext.commands || (ext.provides && ext.provides.commands) || [];
  const part = (count, key, one) => (count ? plural(count, key, one) : '');
  return [
    part(shims.length, 'extPage.kind.shims', 'extPage.kind.shimsOne'),
    part(transports.length, 'extPage.kind.transports', 'extPage.kind.transportsOne'),
    part(commands.length, 'extPage.kind.commands', 'extPage.kind.commandsOne'),
  ].filter(Boolean);
}

/** The configured providers that use one of this extension's shims. */
function _usedValuesOf(ext) {
  const values = [];
  const shims = new Set(ext.shims || []);
  for (const shim of _shims) {
    if (shims.has(shim.name)) values.push(...(shim.used_by || []));
  }
  return values;
}

function _programHtml(extId, raw) {
  const program = programRow(raw);
  const used = Array.isArray(raw.used_by) ? raw.used_by : [];
  if (!used.length) return '';
  const label = program.action === 'upgrade' ? t('ext.upgradeBtn') : t('ext.installBtn');
  const install = program.command && program.pinned
    ? `<button type="button" class="btn btn-sm" onclick="installExtensionProgram(this, ${jsArg(extId)}, ${jsArg(program.name)}, ${jsArg(program.pinned)})">${esc(label)}</button>`
    : '';
  const versions = programVersions(raw).map((v) => t(v.key, v.params)).join(' \u00b7 ');
  return `<div class="ext-requires" data-status="${esc(program.status)}">`
    + `<span class="tag is-square ext-status ext-status-${esc(program.status)}">${esc(t('ext.status.' + program.status))}</span>`
    + `<span class="ext-requires-text">${esc(t('extMgr.requires', { name: program.name }))}</span>`
    + (versions ? `<span class="ext-program-versions">${esc(versions)}</span>` : '')
    + `<span class="shim-vendor-meta">(${esc(used.join(', '))})</span>${install}</div>`;
}

function _extensionCard(ext) {
  const update = _updates[ext.id] || null;
  const actions = rowActions(ext, update, null);
  const usedValues = _usedValuesOf(ext);
  const users = normalizeUsedBy(usedValues).list;
  const blocked = actions.canToggle && !actions.disabled && users.length > 0;
  const usedNote = usedByHtml(usedValues);
  const blockedTitle = blocked ? t('usedBy.blockedHint', { detail: usedByText(usedValues) }) : '';
  const line = updateLine(ext, update);
  const skipped = skippedDeclaration(_catalog(), ext.id);
  const shims = ext.shims || ext.provides_shims || [];
  const programs = (ext.external || []).map((p) => _programHtml(ext.id, p)).join('');
  const notes = [
    line ? `<div class="ext-row-line ${esc(line.cls || '')}">${esc(t(line.key, line.params))}</div>` : '',
    // Only a source row that actually selected this extension gets this note.
    skipped ? `<div class="ext-row-line is-warn">${esc(t('extMgr.declaredSkipped', { source: skipped.source, reason: skipped.reason }))}</div>` : '',
    actions.removeHint ? `<div class="ext-row-line is-warn">${esc(actions.removeHint)}</div>` : '',
    blocked ? `<div class="ext-row-line is-warn">${usedNote}</div>` : '',
  ].join('');
  const buttons = [
    actions.canUpdate ? `<button type="button" class="btn btn-sm btn-primary" onclick="updateExtensionTo(this, ${jsArg(ext.id)}, ${jsArg(actions.updateTo)})">${esc(t('extMgr.update', { v: actions.updateTo }))}</button>` : '',
    actions.canCheck ? `<button type="button" class="btn btn-sm" onclick="checkExtensionUpdates(this, ${jsArg(ext.id)})">${esc(t('extMgr.check'))}</button>` : '',
    actions.canRemove ? `<button type="button" class="btn btn-sm" onclick="askRemoveExtension(${jsArg(ext.id)}, false)">${esc(t('extMgr.remove'))}</button>` : '',
  ].join('');
  const versions = actions.versions.length
    ? `<select class="ext-ver" id="${esc('extVer-' + ext.id)}" aria-label="${esc(t('extMgr.pickVersion'))}">`
      + actions.versions.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('')
      + `</select><button type="button" class="btn btn-sm" onclick="installExtensionVersion(this, ${jsArg(ext.id)})">${esc(t('extMgr.installVersion'))}</button>`
    : '';
  const open = _openCards.has(ext.id);
  const title = ext.name || ext.id;
  const bodyId = esc(`extBody-${ext.id}`);
  // The head keeps what tells extensions apart: the name, and one line of
  // version and what it provides.  Provenance is in the body.
  const meta = [ext.version ? `v${ext.version}` : '', ..._kindParts(ext)].join(' · ');
  return `<article class="shim-card ext-card${actions.disabled ? ' is-disabled' : ''}${open ? ' is-open' : ''}" data-extension="${esc(ext.id)}" data-origin="${esc(actions.provenance)}">`
    + `<div class="ext-card-head">`
    + `<button type="button" class="shim-card-head ext-card-toggle" aria-expanded="${open}" aria-controls="${bodyId}" onclick="toggleExtCard(${jsArg(ext.id)})">`
    + `<span class="shim-vendor-logo">${logoHtml(ext.logo, vendorOf(ext.id), _catalogueOf(vendorOf(ext.id)).logo, ext.logo_dark)}</span>`
    + `<span class="shim-vendor-title"><span class="shim-vendor-name" title="${esc(title)}">${esc(title)}</span></span>`
    + `<span class="shim-vendor-meta" title="${esc(meta)}">${esc(meta)}</span>`
    + `<svg class="shim-vendor-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`
    + `</button>`
    + `<label class="toggle is-sm" title="${esc(blockedTitle || t('extPage.switchHint'))}">`
    + `<input type="checkbox" role="switch" aria-label="${esc(t('extPage.switchLabel', { id: title }))}"`
    + `${actions.disabled ? '' : ' checked'}${blocked ? ' disabled' : ''}`
    + ` onchange="toggleExtension(this, ${jsArg(ext.id)}, this.checked)"><span class="slider"></span></label>`
    + `</div>`
    + `<div class="shim-card-body" id="${bodyId}"${open ? '' : ' hidden'}>`
    + `<div class="ext-card-shims">${shims.slice(0, 12).map((name) => `<span class="ext-chip">${esc(name)}</span>`).join('')}`
    + (shims.length > 12 ? `<span class="ext-chip">+${shims.length - 12}</span>` : '')
    + `<button type="button" class="btn btn-sm" onclick="jumpToShims(${jsArg(ext.id)})">${esc(t('extPage.viewShims'))}</button></div>`
    + `<div class="ext-card-source">${esc(t('extMgr.provenance.' + actions.provenance))}`
    + ` · ${esc(t('extPage.originLabel', { v: ext.source || actions.provenance }))}`
    + (ext.id !== title ? ` · <code>${esc(ext.id)}</code>` : '') + `</div>`
    + notes + programs
    + `<div class="ext-card-actions">${versions}<span class="sp"></span>${buttons}</div></div></article>`;
}

// ── Updates and extension lifecycle ────────────────────────────────────────

export async function checkExtensionUpdates(btn, id) {
  const { url, body } = checkUpdatesRequest(id ? [id] : null);
  await withBusyButton(btn, async () => {
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok) { showToast(outcome.error, 'error'); return; }
    for (const row of outcome.result.updates || []) _updates[row.id] = row;
    try { await readSourceCatalog(); } catch { /* the rows still say what the check found */ }
    renderExtensionsPage();
  });
}

let _extRefresh = null;

/** Repaint one installed card from the chosen state, without a reload. */
function _paintExtensionCard(input, id, enabled) {
  if (input && 'checked' in input) input.checked = enabled;
  const card = input?.closest('.ext-card');
  if (card) card.classList.toggle('is-disabled', !enabled);
  const record = _extensions.find((ext) => ext.id === id);
  if (record) record.disabled = !enabled;
}

/** Refresh the page after the write settles, never before the click returns. */
function _refreshExtensionsSoon() {
  if (_extRefresh) clearTimeout(_extRefresh);
  _extRefresh = setTimeout(() => {
    _extRefresh = null;
    loadExtensionsPage();
  }, 400);
}

export function toggleExtension(input, id, enabled) {
  if (_extRefresh) { clearTimeout(_extRefresh); _extRefresh = null; }
  const record = _extensions.find((ext) => ext.id === id);
  optimisticToggle(`extension:${id}`, enabled, {
    confirmed: record ? record.disabled !== true : !enabled,
    write: async (desired) => {
      const { url, body } = enableRequest(id, desired);
      const outcome = writeOutcome(await api.post(url, body));
      if (!outcome.ok) throw new Error(outcome.error);
      if (outcome.result?.reload_error) {
        throw new Error(t('extMgr.reloadFailed', { reason: outcome.result.reload_error }));
      }
      return desired;
    },
    apply: (value) => _paintExtensionCard(input, id, value),
    fail: (error) => showToast(String(error.message || error), 'error'),
    done: (value) => {
      showToast(t(value ? 'extMgr.enabledDone' : 'extMgr.disabledDone', { id }));
      _refreshExtensionsSoon();
    },
  });
}

async function _afterWrite() {
  _updates = {};
  await loadExtensionsPage();
}

/** Install one external program at the version pinned by its extension. */
export async function installExtensionProgram(btn, extId, programName, version) {
  const { url, body } = installRequest(extId, programName);
  await withBusyButton(btn, async () => {
    showToast(t('ext.installing', { name: programName, v: version }));
    const outcome = installOutcome(await api.post(url, body));
    if (outcome.ok) showToast(t('ext.installDone', { name: programName, v: version }));
    else showToast(outcome.error, 'error');
    await loadExtensionsPage();
  });
}

export async function copyExtensionCommand(command) {
  await copyText(command, t('ext.copied'));
}

async function _installRelease(btn, id, version) {
  const { url, body } = updateRequest(id, version);
  await withBusyButton(btn, async () => {
    showToast(t('extMgr.updating', { id }));
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok) { showToast(outcome.error, 'error'); return; }
    const result = outcome.result;
    showToast(result.reload_error ? t('extMgr.reloadFailed', { reason: result.reload_error })
      : t('extMgr.updated', { id, before: result.before || '?', after: result.after || '?' }),
    result.reload_error ? 'error' : undefined);
    await _afterWrite();
  });
}

export async function updateExtensionTo(btn, id, version) {
  await _installRelease(btn, id, version);
}

export async function installExtensionVersion(btn, id) {
  const select = btn.parentElement && btn.parentElement.querySelector('.ext-ver');
  if (!select || !select.value) return;
  await _installRelease(btn, id, select.value);
}

// ── Removal ─────────────────────────────────────────────────────────────────

let _pendingRemoval = null;

/** The install selection a plain removal must drop so reload cannot reinstall. */
function _removalSelection(ext) {
  if (!ext) return null;
  const vendor = vendorOf((ext.shims || ext.provides_shims || [])[0] || ext.id);
  const sourceId = _sourceForVendor(vendor);
  if (!sourceId) return null;
  const vendorRow = _sourceVendor(sourceId, vendor).v;
  if (!vendorRow) return null;
  const before = extensionSection().install || [];
  const plan = deselectVendor(before, sourceId, vendor, vendorRow.tags || []);
  if (plan.refuse || plan.install.join('\n') === before.join('\n')) return null;
  return {
    before: [...before], install: plan.install,
    selector: `${sourceId}:${vendor}`, droppedPin: plan.droppedPin,
  };
}

function _removalBodyHtml(plan, replace, selection) {
  const sum = removalSummary(plan);
  const list = (rows, fmt) => `<ul class="ext-paths">${rows.map(fmt).join('')}</ul>`;
  const keep = sum.keep.length
    ? `<p><b>${esc(t('extMgr.willKeep'))}</b></p>${list(sum.keep, (row) => `<li><code>${esc(row.path)}</code> — ${esc(row.note)}</li>`)}` : '';
  const drops = selection
    ? `<p class="ext-row-line is-warn">${esc(t('extMgr.removeDropsSelection', { selector: selection.selector }))}</p>` : '';
  const stillNeeded = sum.stillNeeded.length
    ? `<p class="ext-dlg-warn"><b>${esc(t('extMgr.stillNeededTitle'))}</b><br>${esc(t('extMgr.stillNeededBody'))}</p>`
      + list(sum.stillNeeded, (row) => `<li><code>${esc(row)}</code></li>`)
    : '';
  return `<p class="ext-dlg-note">${esc(t(replace ? 'extMgr.replaceNote' : 'extMgr.removeNote', { id: plan.id }))}</p>`
    + drops + stillNeeded
    + `<p><b>${esc(t('extMgr.willDelete'))}</b></p>`
    + list(sum.del, (row) => `<li><code>${esc(row.path)}</code> <span class="shim-vendor-meta">${esc(row.size)}</span></li>`)
    + keep;
}

export async function askRemoveExtension(id, replace) {
  const plan = await api.get(planRequest(id).url);
  if (!plan || plan.error || plan.ok === false) {
    showToast((plan && plan.error) || t('toast.error'), 'error');
    return;
  }
  if (!plan.removable) {
    showToast(plan.hint || t('extMgr.notRemovable'), 'error');
    return;
  }
  const ext = _extensions.find((row) => row.id === id);
  // A replacement keeps the install selection: the declared source must be
  // free to install its release after the removal.
  const selection = replace ? null : _removalSelection(ext);
  _pendingRemoval = { id, replace: Boolean(replace), selection };
  document.getElementById('extManageTitle').textContent = t(
    replace ? 'extMgr.replaceTitle' : 'extMgr.removeTitle', { id, v: plan.version || '' },
  );
  document.getElementById('extManageBody').innerHTML = _removalBodyHtml(plan, replace, selection);
  const go = document.getElementById('extManageGo');
  go.textContent = t('extMgr.deleteGo', { n: (plan.delete || []).length });
  go.disabled = false;
  openModal('extManageModal');
}

export async function confirmRemoveExtension() {
  const pending = _pendingRemoval;
  if (!pending) return;
  const go = document.getElementById('extManageGo');
  await withBusyButton(go, async () => {
    let selectionWritten = false;
    if (pending.selection) {
      try {
        await _mustWrite(() => writeExtensionConfig({ install: pending.selection.install }));
        selectionWritten = true;
      } catch (error) {
        showToast(String(error.message || error), 'error');
        return;
      }
    }
    const { url, body } = removeRequest(pending.id, pending.replace);
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok && selectionWritten) {
      // The folder is still there; put the selection back before reporting the
      // failed removal so the next reload does not lose the extension.
      try {
        await _mustWrite(() => writeExtensionConfig({ install: pending.selection.before }));
      } catch (error) {
        showToast(String(error.message || error), 'error');
        return;
      }
    }
    closeModal('extManageModal');
    _pendingRemoval = null;
    if (!outcome.ok) { showToast(outcome.error, 'error'); return; }
    const result = outcome.result;
    const failed = (result.failed || []).length;
    showToast(result.reload_error ? t('extMgr.reloadFailed', { reason: result.reload_error })
      : failed ? t('extMgr.removedPartly', { id: pending.id, n: failed })
        : t('extMgr.removed', { id: pending.id }),
    result.reload_error || failed ? 'error' : undefined);
    await _afterWrite();
  });
}

// ── Available: one card per vendor a configured source offers ─────────────

const _srcVendorKey = (src, vendor) => `${src.id}:${vendor.vendor}`;
const isUrl = (value) => /^https?:\/\//i.test(value || '');
const shortRepo = (url) => (url || '').replace(/^https?:\/\/github\.com\//i, '').replace(/\.git$/i, '');

function _sourceLink(source, cls) {
  if (!source) return '';
  if (!isUrl(source)) return `<span class="${cls}">${esc(source)}</span>`;
  return `<a class="${cls}" href="${esc(safeUrl(source))}" target="_blank" rel="noopener noreferrer">${esc(shortRepo(source))}<span aria-hidden="true"> ↗</span></a>`;
}

function _factsLine(facts) {
  if (!facts.length) return '';
  const parts = facts.map((fact) => `<span${fact.cls ? ` class="${esc(fact.cls)}"` : ''}`
    + `${fact.title ? ` title="${esc(fact.title)}"` : ''}>${esc(t(fact.key, fact.params || {}))}</span>`);
  return `<p class="shim-card-hash">${parts.join(' · ')}</p>`;
}

export const selectedForProvider = (vendor) => (vendor.selected_origin || '').startsWith('moved:');

function _providersUsing(vendor) {
  const values = [];
  for (const name of vendor.installed_shims || []) {
    const row = _shims.find((shim) => shim.name === name);
    if (row) values.push(...(row.used_by || []));
  }
  return normalizeUsedBy(values).list.map((row) => row.name);
}

function _selectedLine(vendor) {
  if (vendor.excluded_by) {
    return `<p class="field-hint">${esc(t('shimSrc.excludedBy', { selector: vendor.excluded_by }))}</p>`;
  }
  if (!vendor.selected_by) return `<p class="field-hint">${esc(t('shimSrc.notSelected'))}</p>`;
  const users = _providersUsing(vendor);
  const line = selectedForProvider(vendor)
    ? (users.length ? t('shimSrc.viaProviders', { providers: users.join(', ') }) : t('shimSrc.viaProvider'))
    : t('shimSrc.selectedBy', { selector: vendor.selected_by });
  return `<p class="field-hint">${esc(line)}</p>`;
}

function _vendorShimRow(vendor, name) {
  const loaded = new Set(vendor.installed_shims || []);
  const off = vendor.installed && !loaded.has(name);
  const mark = vendor.installed ? t(loaded.has(name) ? 'shimPage.loadedMark' : 'shimPage.notLoadedMark') : '';
  return `<div class="shim-preset-shim${off ? ' off' : ''}" role="listitem">`
    + `<span class="shim-preset-name">${esc(name)}</span>`
    + `<span class="shim-preset-state">${esc(mark)}</span></div>`;
}

function _vendorActions(src, vendor) {
  const actions = [];
  const id = jsArg(src.id);
  const name = jsArg(vendor.vendor);
  if (vendor.excluded_by || !vendor.selected_by) {
    const label = vendor.state === 'skipped' ? t('shimSrc.reselect')
      : t('shimSrc.select');
    actions.push(`<button type="button" class="btn btn-sm btn-primary"${vendor.installable ? '' : ' disabled'}`
      + ` onclick="selectShimSourceVendor(this, ${id}, ${name})">${esc(label)}</button>`);
    return actions.join('');
  }
  if (!selectedForProvider(vendor)) {
    actions.push(`<button type="button" class="btn btn-sm" title="${esc(t('shimSrc.cancelSelectHint'))}"`
      + ` onclick="deselectShimSourceVendor(this, ${id}, ${name})">${esc(t('shimSrc.cancelSelect'))}</button>`);
  }
  if (vendor.pinned) {
    if (vendor.installable && vendor.installable !== vendor.pinned && vendor.update_available) {
      actions.push(`<button type="button" class="btn btn-sm btn-primary" onclick="pinShimSourceVendor(this, ${id}, ${name}, ${jsArg(vendor.installable)})">${esc(t('shimSrc.updatePin', { version: vendor.installable }))}</button>`);
    }
    actions.push(`<button type="button" class="btn btn-sm" onclick="followShimSourceVendor(this, ${id}, ${name})">${esc(t('shimSrc.followLatest'))}</button>`);
  }
  return actions.join('');
}

function _sourceVendorCard(src, vendor) {
  const key = _srcVendorKey(src, vendor);
  const open = _openSrcVendors.has(key);
  const bodyId = esc(`extSrcBody-${key}`);
  const name = vendor.label || vendorName(vendor.vendor);
  const tier = vendorTier(vendor) === 'free'
    ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>` : '';
  const state = `<span class="tag is-square is-state is-${esc(vendor.state)}">${esc(t(vendorStateKey(vendor)))}</span>`;
  const version = vendor.installed || vendor.installable || vendor.newest || '';
  const meta = [version ? `v${version}` : '', plural((vendor.shims || []).length, 'shimPage.shims', 'shimPage.shimOne')]
    .filter(Boolean).join(' · ');
  const facts = vendorFacts(vendor, src);
  const actions = _vendorActions(src, vendor);
  return `<article class="shim-card shim-src-card${open ? ' is-open' : ''}" data-srcvendor="${esc(key)}">`
    + `<button type="button" class="shim-card-head" aria-expanded="${open}" aria-controls="${bodyId}" onclick="toggleExtSourceVendor(${jsArg(key)})">`
    + `<span class="shim-vendor-logo">${logoHtml(vendor.logo || _vendorMeta(vendor.vendor).logo, vendor.vendor, _vendorMeta(vendor.vendor).logo, vendor.logo_dark || _vendorMeta(vendor.vendor).logo_dark)}</span>`
    + `<span class="shim-vendor-title"><span class="shim-vendor-name" title="${esc(name)}">${esc(name)}</span>${tier}${state}</span>`
    + `<span class="shim-vendor-meta" title="${esc(meta)}">${esc(meta)}</span>`
    + `<svg class="shim-vendor-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>`
    + `</button><div class="shim-card-body" id="${bodyId}"${open ? '' : ' hidden'}>`
    + _factsLine(facts)
    + `<div class="shim-card-shims" role="list" aria-label="${esc(t('shimSrc.shimList'))}">`
    + (vendor.shims || []).map((name) => _vendorShimRow(vendor, name)).join('') + `</div>`
    + _selectedLine(vendor)
    + (vendor.installed ? '' : `<p class="shim-trust" role="note">${esc(t('shimPage.trustWarning'))}</p>`)
    + `<div class="shim-card-actions"><span class="shim-card-buttons">${actions}</span></div></div></article>`;
}

function _sourceHead(src, shown) {
  const states = [];
  if (!src.configured) states.push(`<span class="tag is-square is-plain">${esc(t('shimSrc.sourceImplied'))}</span>`);
  if (!src.ok) states.push(`<span class="tag is-square is-warn">${esc(t('shimSrc.sourceUnreachable'))}</span>`);
  else if (src.stale) states.push(`<span class="tag is-square is-warn">${esc(t('shimSrc.sourceStale'))}</span>`);
  const link = _sourceLink(src.repo || src.url, 'shim-repo');
  return `<div class="shim-section-head shim-source-head"><span>${esc(src.label || src.id)}</span>${states.join('')}`
    + `<span class="shim-vendor-meta">${esc(plural(shown, 'shimPage.vendors', 'shimPage.vendorOne'))}</span>`
    + `${link ? `<span class="shim-source-link">${link}</span>` : ''}</div>`;
}

function _sourceSections() {
  let vendors = 0;
  const html = ((_catalog() && _catalog().sources) || []).map((src) => {
    const shown = (src.vendors || []).filter((vendor) => vendor.state !== 'installed'
      && !vendor.installed && !extensionForVendor(_extensions, vendor.vendor));
    vendors += shown.length;
    if (!shown.length && src.ok) return '';
    const body = !src.ok
      ? `<p class="shim-source-error" title="${esc(src.error || '')}">${esc(t('shimSrc.sourceError', { error: src.error || '' }))}</p>`
      : `<div class="shim-grid shim-grid-inline">${shown.map((vendor) => _sourceVendorCard(src, vendor)).join('')}</div>`;
    return _sourceHead(src, shown.length) + body;
  }).join('');
  return { html, vendors };
}

export function toggleExtSourceVendor(key) {
  toggleCard({
    root: '#extPageAvailable .shim-grid:not([hidden])', card: '.shim-card',
    attr: 'srcvendor', key, open: _openSrcVendors,
    head: '.shim-card-head', body: '.shim-card-body',
  });
}

function _sourceForVendor(vendor) {
  for (const src of (_catalog() && _catalog().sources) || []) {
    if ((src.vendors || []).some((v) => v.vendor === vendor)) return src.id;
  }
  return null;
}

function _sourceVendor(sourceId, vendor) {
  const src = ((_catalog() && _catalog().sources) || []).find((s) => s.id === sourceId);
  const row = src && (src.vendors || []).find((v) => v.vendor === vendor);
  return { src, v: row };
}

/** Re-read every manifest and refresh both extension views. */
export async function reloadExtensionCatalog(btn) {
  await withBusyButton(btn, async () => {
    try {
      await readSourceCatalog(true);
      await loadExtensionsPage();
    } catch (error) {
      showToast(String(error.message || error), 'error');
    }
  });
}

async function _writeSources(body) {
  await _mustWrite(() => writeExtensionConfig(body));
  const result = await _mustWrite(() => api.post(ROUTES_RELOAD, {}));
  S.configData = await api.get('/admin/api/config');
  window.resetShimManifestEditor?.();
  await loadExtensionsPage();
  return result;
}
const ROUTES_RELOAD = '/admin/api/config/shims/reload';

export async function selectShimSourceVendor(btn, sourceId, vendor) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v) return;
  const install = selectVendor(extensionSection().install || [], sourceId, vendor, v.tags || []);
  const body = { install };
  const declared = declareSource(extensionSection(), src.entry ?? (src.key || src.url));
  if (declared.changed) body.sources = declared.sources;
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      const result = await _writeSources(body);
      const failures = (result && result.status && result.status.failure_count) || 0;
      showToast(failures ? t('shimPage.installFailed', { key: vendor, count: failures })
        : t('shimSrc.selectDone', { vendor }), failures ? 'error' : undefined);
    } catch (error) {
      showToast(String(error.message || error), 'error');
    }
  });
}

export async function deselectShimSourceVendor(btn, sourceId, vendor) {
  const { v } = _sourceVendor(sourceId, vendor);
  if (!v || selectedForProvider(v)) return;
  const plan = deselectVendor(extensionSection().install || [], sourceId, vendor, v.tags || []);
  if (plan.refuse) {
    showToast(t(plan.refuse.key, plan.refuse.params), 'error');
    return;
  }
  await withBusyButton(btn, async () => {
    try {
      const result = await _writeSources({ install: plan.install });
      const warnings = (result && result.provider_warnings) || [];
      const done = t('shimSrc.cancelSelectDone', { vendor })
        + (plan.droppedPin ? ' ' + t('shimSrc.pinDropped', { version: plan.droppedPin }) : '');
      const warned = warnings.length
        ? ' ' + t('toast.providersAutoDisabled', { providers: warnings.map((x) => x.provider).join(', ') }) : '';
      showToast(done + warned, warnings.length ? 'error' : undefined);
    } catch (error) {
      showToast(String(error.message || error), 'error');
    }
  });
}

export async function pinShimSourceVendor(btn, sourceId, vendor, version) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v || !version) return;
  const install = pinVendor(extensionSection().install || [], sourceId, vendor, version);
  const body = { install };
  const declared = declareSource(extensionSection(), src.entry ?? (src.key || src.url));
  if (declared.changed) body.sources = declared.sources;
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      const result = await _writeSources(body);
      const failures = (result && result.status && result.status.failure_count) || 0;
      showToast(failures ? t('shimPage.installFailed', { key: vendor, count: failures })
        : t('shimSrc.pinDone', { vendor, version }), failures ? 'error' : undefined);
    } catch (error) {
      showToast(String(error.message || error), 'error');
    }
  });
}

export async function followShimSourceVendor(btn, sourceId, vendor) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v) return;
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      await _writeSources({ install: followLatest(extensionSection().install || [], sourceId, vendor) });
      showToast(t('shimSrc.followDone', { vendor }));
    } catch (error) {
      showToast(String(error.message || error), 'error');
    }
  });
}

// ── Paint ───────────────────────────────────────────────────────────────────

function _paintCompat() {
  const badge = document.getElementById('extCompatBadge');
  if (!badge) return;
  const legacy = adapterMode() === 'legacy';
  badge.hidden = !legacy;
  badge.textContent = legacy ? t('extPage.compat') : '';
}

export function renderExtensionsPage() {
  const seg = document.getElementById('extPageSeg');
  if (seg) {
    seg.querySelectorAll('[data-view]').forEach((button) => {
      const active = button.dataset.view === _view;
      button.classList.toggle('active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
    });
  }
  const installed = document.getElementById('extInstalled');
  const available = document.getElementById('extPageAvailable');
  const sources = document.getElementById('extPageSources');
  if (!installed || !available || !sources) return;
  installed.hidden = _view !== 'installed';
  available.hidden = _view !== 'available';
  sources.hidden = _view !== 'sources';
  _paintCompat();
  const count = document.getElementById('extensionsCount');
  if (count) {
    count.textContent = !_loaded ? ''
      : t('extPage.count', {
        n: _extensions.length,
        m: ((_catalog() && _catalog().sources) || []).length,
      });
  }
  const panel = document.getElementById('tab-extensions');
  if (panel) panel.setAttribute('aria-busy', String(_loading));
  if (_loading && !_loaded) {
    if (_view === 'installed') {
      const grid = document.getElementById('extCardGrid');
      if (grid) grid.innerHTML = loadingStateHtml();
    } else if (_view === 'available') {
      const grid = document.getElementById('extAvailableGrid');
      if (grid) grid.innerHTML = loadingStateHtml();
    } else if (_view === 'sources') {
      const editor = document.getElementById('shimManifestEditor');
      if (editor) editor.innerHTML = loadingStateHtml();
    }
    if (panel) setTimeout(() => layoutUsedBy(panel), 0);
    return;
  }
  if (_view === 'installed') {
    const grid = document.getElementById('extCardGrid');
    if (grid) {
      grid.innerHTML = _extensions.length
        ? _extensions.map(_extensionCard).join('')
        : `<div class="shim-empty">${esc(t('extPage.empty'))}</div>`;
    }
  } else if (_view === 'available') {
    const grid = document.getElementById('extAvailableGrid');
    const sections = _sourceSections();
    if (grid) {
      grid.innerHTML = sections.html
        ? sections.html : `<div class="shim-empty">${esc(t('shimSrc.noSources'))}</div>`;
    }
  } else if (_view === 'sources') {
    window.renderShimManifestEditor?.();
  }
  if (panel) setTimeout(() => layoutUsedBy(panel), 0);
}

Object.assign(window, {
  loadExtensionsPage, renderExtensionsPage, setExtensionsView,
  applyExtensionRoute, jumpToExtension, jumpToShims,
  checkExtensionUpdates, toggleExtension, updateExtensionTo, installExtensionVersion,
  installExtensionProgram, copyExtensionCommand,
  askRemoveExtension, confirmRemoveExtension,
  selectShimSourceVendor, deselectShimSourceVendor,
  pinShimSourceVendor, followShimSourceVendor, toggleExtSourceVendor, toggleExtCard,
  reloadExtensionCatalog,
  repaintExtensionCatalog: () => { if (_view === 'available') renderExtensionsPage(); },
});

export { setExtensionsView, _removalSelection };
