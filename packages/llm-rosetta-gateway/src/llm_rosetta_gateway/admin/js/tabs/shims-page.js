/**
 * shims-page.js — the Shims rail page: installed, available, and sources.
 *
 * Three sections, three facts, no overlap.  Installed shows what this gateway
 * has: the loaded shims grouped by vendor, the installed extension packages,
 * and a separate group for loaded shims no installation record owns.  Available
 * lists only what a configured manifest source offers and this host has not
 * installed (#1660), with the install and reinstall actions.  Sources edits the
 * source entries themselves and the fetch policy; it holds no vendor catalogue.
 *
 * The page is the catalogue; adding a provider from a row goes through
 * `startProviderFromShim()` in `tabs/providers.js`, which owns the id rule
 * and the capability tick.
 */

import { S, _CAP_ICONS } from '../core/state.js';
import { t, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, closeModal, copyText, esc, openModal, showToast, withBusyButton } from '../core/utils.js';
import { cssValue, jsArg, logoUrl, safeUrl } from '../core/html.js';
import { toggleCard } from '../core/disclosure.js';
import { installOutcome, installRequest, programRow } from '../core/extension-cards.js';
import {
  checkUpdatesRequest, enableRequest, extensionForVendor, neededPrograms,
  planRequest, removalSummary, removeRequest, rowActions, skippedDeclaration,
  updateLine, updateRequest, writeOutcome,
} from '../core/extension-manage.js';
import {
  declareSource, deselectVendor, followLatest, pinVendor, selectVendor,
  vendorFacts, vendorMatches, vendorStateKey, vendorTier,
} from '../core/shim-sources.js';

let _view = 'installed';
/** The extension listing (`GET /admin/api/extensions`), or `null` before it arrived. */
let _extensions = null;
/** The last update check, by extension id. */
let _updates = {};
let _shims = [];
let _shimMeta = {};
let _loaded = false;
/** `/admin/api/config/shims/source-catalog`: every manifest source and every
 *  vendor it publishes (#1660 S9), or `null` when it could not be read. */
let _sourceCat = null;
/** Vendors whose rows are open.  Empty means every card starts collapsed; a
 *  filter re-render keeps whatever the operator opened. */
const _openVendors = new Set();

const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '');
const vendorOf = (name) => (name || '').split('--')[0];
/** Core vendors whose name is not a capitalised word; a shim's own label
 *  wins.  A source vendor's name comes from the catalogue (`_catalogueOf`). */
const VENDOR_NAMES = { openai: 'OpenAI', typesafe: 'TypeSafe', minimax: 'MiniMax' };
const vendorName = (vendor) => _vendorMeta(vendor).group_label
  || _catalogueOf(vendor).label || VENDOR_NAMES[vendor] || cap(vendor);

/** The first manifest-source record of *vendor*: its catalogue mark and name. */
function _catalogueOf(vendor) {
  for (const src of (_sourceCat && _sourceCat.sources) || []) {
    const v = (src.vendors || []).find((x) => x.vendor === vendor);
    if (v) return v;
  }
  return {};
}

// A manifest-backed vendor names its leaves (`alcf_metis`, display "metis")
// and every one of them serves the same format, so the name suffix alone would
// render three identical rows.
const labelOf = (s) => s.display_name || (s.name.includes('--') ? s.name.split('--')[1] : s.name);

/**
 * The capability badge class for a model type.
 *
 * `model_types[].badge_class` is where the colour lives — the plural model
 * type (`embeddings`, `decisions`) and the badge suffix (`embedding`,
 * `decision`) differ, and `cap-badge-embeddings` has no colour rule at all.
 */
function typeBadgeClass(kind) {
  const desc = (S.configData?.model_types || []).find((d) => d.name === kind);
  return (desc && desc.badge_class) || `cap-badge-${kind}`;
}

/**
 * Row order inside one vendor card: `llm` first, the remaining model types
 * alphabetically after it, and the label alphabetically within a type.  A
 * vendor that ships a chat shim and an embedding shim, or two decision
 * shims, then reads the same way everywhere instead of in inventory order.
 */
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

/** A count with its singular form, so a one-item card does not read "1 formats". */
const plural = (n, key, oneKey) => t(n === 1 ? oneKey : key, {n});

function _vendorMeta(vendor) {
  return _shimMeta[vendor] || {};
}

async function loadShimsPage() {
  try {
    const cfg = S.configData || (await api.get('/admin/api/config'));
    S.configData = cfg;
    _shimMeta = {};
    for (const s of cfg.registered_shims || []) {
      // A vendor manifest names the group (`alcf`), which is the vendor its
      // `alcf_metis--…` leaves belong to; the name prefix would split them.
      _shimMeta[s.group || vendorOf(s.name)] = s;
    }
    const inv = await api.get('/admin/api/config/shims');
    _shims = inv.shims || [];
    // A shim the operator declined is not registered, so it never appears in
    // `registered_shims`; its card would then paint initials beside a loaded
    // sibling that shows the vendor's mark. The inventory row of that same
    // source carries the mark, so fill the gap from there and let a
    // registered shim win whenever it has an opinion.
    for (const row of _shims) {
      const key = row.group || vendorOf(row.name);
      const known = _shimMeta[key] || {};
      _shimMeta[key] = {
        ...row,
        ...known,
        logo: known.logo || row.logo || null,
        group_label: known.group_label || row.group_label || null,
      };
    }
    try {
      const sc = await api.get('/admin/api/config/shims/source-catalog');
      _sourceCat = sc && Array.isArray(sc.sources) ? sc : null;
    } catch {
      _sourceCat = null;
    }
    // A loaded vendor whose release declares no `logo:` still has no mark in
    // the inventory.  The source catalogue names one, so fill the gap from
    // there and let a loaded shim's own declaration win.
    for (const src of (_sourceCat && _sourceCat.sources) || []) {
      for (const v of src.vendors || []) {
        const known = _shimMeta[v.vendor] || {};
        if (v.logo && !known.logo) _shimMeta[v.vendor] = { ...known, logo: v.logo };
      }
    }
    _loaded = true;
  } catch (e) {
    showToast(String(e.message || e), 'error');
  }
  renderShimsPage();
  loadExtensions();
}

function setShimsView(view) {
  _view = view;
  renderShimsPage();
}

/** Read the extension listing; it runs each program's version check, so it is
 *  fetched after the shims, not with them. */
async function loadExtensions() {
  try {
    const body = await api.get('/admin/api/extensions');
    _extensions = Array.isArray(body && body.extensions) ? body.extensions : [];
    S.extensions = _extensions;
  } catch (e) {
    _extensions = [];
    showToast(String(e.message || e), 'error');
  }
  renderShimsPage();
  window.refreshShimHint?.();
}

// ── External programs and installed extensions (#1829) ──

/** One required program of a vendor: its state, who needs it, and Install. */
function _requirementHtml(extId, raw) {
  const program = programRow(raw);
  const by = Array.isArray(raw.used_by) ? raw.used_by : [];
  const minimum = program.minimum ? t('extMgr.atLeast', {v: program.minimum}) : '';
  const found = program.found && program.status === 'ready' ? ` · ${t('ext.found', {v: program.found})}` : '';
  const install = program.command && program.pinned
    ? `<button type="button" class="btn btn-sm btn-primary" onclick="installExtensionProgram(this, ${jsArg(extId)}, ${jsArg(program.name)}, ${jsArg(program.pinned)})">${esc(t('ext.installBtn'))}</button>`
    : (program.status !== 'ready' && program.hint
      ? `<span class="ext-cmd-line">${esc(program.hint)}</span>` : '');
  return `<div class="ext-requires" data-status="${esc(program.status)}">`
    + `<span class="tag is-square ext-status ext-status-${esc(program.status)}">${esc(t('ext.status.' + program.status))}</span>`
    + `<span class="ext-requires-text">${esc(t('extMgr.requires', {name: program.name}))}${esc(minimum)}${esc(found)}`
    + ` <span class="shim-vendor-meta">(${esc(by.join(', '))})</span></span>`
    + `<span class="ext-requires-act">${install}</span></div>`;
}

/** What a vendor's installed extension needs on this host, one line per program. */
function _requiresHtml(vendor) {
  const ext = extensionForVendor(_extensions, vendor);
  const lines = neededPrograms(ext).map((p) => _requirementHtml(ext.id, p));
  return lines.length ? `<div class="ext-requires-list">${lines.join('')}</div>` : '';
}

function _tag(text) { return `<span class="ext-chip">${esc(text)}</span>`; }

/** One installed extension, whatever put it on the host. */
function _extensionRowHtml(ext) {
  const update = _updates[ext.id] || null;
  // `declared` only shaped the "replace from source" action, which now lives
  // on the Available card; the installed row keeps its own lifecycle.
  const a = rowActions(ext, update, null);
  const orphan = a.provenance === 'orphan';
  const line = updateLine(ext, update);
  // A declared source selected this extension but skipped installing it; the
  // reason stays on the row even though the install action lives on Available.
  const skipped = skippedDeclaration(_sourceCat, ext.id);
  const id = jsArg(ext.id);
  const toggleFn = a.toggleVia === 'shims' ? 'toggleOrphanShims' : 'toggleExtension';
  const programs = (ext.external || []).filter((p) => (p.used_by || []).length)
    .map((p) => `${p.name}: ${t('ext.status.' + programRow(p).status)}`).join(' · ');
  const origin = t('extMgr.provenance.' + a.provenance);
  // The one source-related entry an installed row keeps: a jump to the
  // Available card, where the source owns installing or reinstalling it.
  const vendor = vendorOf((ext.shims || [])[0] || ext.id);
  const source = _sourceForVendor(vendor);
  const jump = source && !_sourceHasInstall(vendor)
    ? `<button type="button" class="btn btn-sm" onclick="jumpToAvailableVendor(${jsArg(source)}, ${jsArg(vendor)})">${esc(t('extMgr.viewSource'))}</button>`
    : '';
  const buttons = [
    a.canUpdate ? `<button type="button" class="btn btn-sm btn-primary" onclick="updateExtensionTo(this, ${id}, ${jsArg(a.updateTo)})">${esc(t('extMgr.update', {v: a.updateTo}))}</button>` : '',
    a.canCheck ? `<button type="button" class="btn btn-sm" onclick="checkExtensionUpdates(this, ${id})">${esc(t('extMgr.check'))}</button>` : '',
    jump,
    // An orphan has no record the panel can act on; a restart makes the
    // gateway load the folder as it stands.
    orphan
      ? `<button type="button" class="btn btn-sm" onclick="restartGateway()">${esc(t('restart.button'))}</button>`
      : '',
    a.canRemove ? `<button type="button" class="btn btn-sm" onclick="askRemoveExtension(${id}, false)">${esc(t('extMgr.remove'))}</button>` : '',
    // The row a removal cannot clear is not a dead end: switch it off here.
    a.canToggle
      ? `<button type="button" class="btn btn-sm" onclick="${toggleFn}(this, ${id}, ${a.disabled})">${esc(t(a.disabled ? 'extMgr.enable' : 'extMgr.disable'))}</button>`
      : '',
  ].join('');
  const versions = a.versions.length
    ? `<select class="ext-ver" id="${esc('extVer-' + ext.id)}" aria-label="${esc(t('extMgr.pickVersion'))}">`
      + a.versions.map((v) => `<option value="${esc(v)}">${esc(v)}</option>`).join('')
      + `</select><button type="button" class="btn btn-sm" onclick="installExtensionVersion(this, ${id})">${esc(t('extMgr.installVersion'))}</button>`
    : '';
  const manualHint = a.provenance === 'manual' && !a.canRemove
    ? `<div class="ext-row-line is-warn">${esc(t('extMgr.manualHint'))}</div>` : '';
  return `<div class="ext-row${a.disabled ? ' is-disabled' : ''}" id="ext-row-${esc(ext.id)}" data-extension="${esc(ext.id)}" data-origin="${esc(a.provenance)}">`
    + `<div class="ext-row-head"><b>${esc(ext.id)}</b>`
    + `<span class="shim-vendor-meta">${esc(ext.version || '')}</span>${_tag(origin)}`
    + (a.disabled ? `<span class="tag is-square is-warn">${esc(t('extMgr.disabled'))}</span>` : '')
    + (ext.shims || []).slice(0, 3).map(_tag).join('')
    + ((ext.shims || []).length > 3 ? _tag(`+${ext.shims.length - 3}`) : '')
    + `<span class="ext-row-programs">${esc(programs || t('extMgr.noPrograms'))}</span></div>`
    + (line ? `<div class="ext-row-line ${esc(line.cls || '')}">${esc(t(line.key, line.params))}</div>` : '')
    + (skipped ? `<div class="ext-row-line is-warn">${esc(t('extMgr.declaredSkipped', {source: skipped.source, reason: skipped.reason}))}</div>` : '')
    + (a.removeHint ? `<div class="ext-row-line is-warn">${esc(a.removeHint)}</div>` : '')
    + (orphan && ext.reason ? `<div class="ext-row-line is-warn">${esc(ext.reason)}</div>` : '')
    + manualHint
    + `<div class="ext-row-act">${versions}<span class="sp"></span>${buttons}</div></div>`;
}

/** The loaded shims no installation record owns, grouped by vendor (#1923).
 *
 * An external `ext remove` or a folder deleted by hand does not rebuild a
 * running gateway's registry.  The leftover shims stay loadable, and their
 * record is gone; the panel shows them as one row per vendor so they can be
 * reinstalled from a source or switched off (`shims.disabled`), and says that
 * a restart drops what the registry still holds.
 */
function _orphanExtensionRows() {
  const groups = new Map();
  for (const shim of _shims) {
    if (!shim.orphan) continue;
    const vendor = vendorOf(shim.name);
    if (!groups.has(vendor)) groups.set(vendor, []);
    groups.get(vendor).push(shim);
  }
  return [...groups.entries()].map(([vendor, rows]) => ({
    id: vendor,
    version: null,
    origin: 'image',
    provenance: 'orphan',
    removable: false,
    disabled: rows.every((row) => row.enabled === false),
    state: 'orphan',
    reason: rows[0].reason || null,
    shims: rows.map((row) => row.name),
    transports: [],
    external: [],
    missing_dependencies: [],
  }));
}

function _paintExtensionRows() {
  const box = document.getElementById('shimExtensionRows');
  if (!box) return;
  const rows = _extensions;
  box.innerHTML = rows === null ? ''
    : rows.length
      ? rows.map(_extensionRowHtml).join('')
      : `<div class="shim-empty">${esc(t('ext.empty'))}</div>`;
}

/** The loaded shims no installation record owns, in their own group (#1923). */
function _paintOrphanRows() {
  const box = document.getElementById('shimOrphanRows');
  const group = document.getElementById('shimOrphanGroup');
  if (!box || !group) return;
  const rows = _extensions === null ? [] : _orphanExtensionRows();
  group.hidden = rows.length === 0;
  box.innerHTML = rows.map(_extensionRowHtml).join('');
}

/** Re-read the sources and compare; `id` limits it to one extension. */
async function checkExtensionUpdates(btn, id) {
  const { url, body } = checkUpdatesRequest(id ? [id] : null);
  await withBusyButton(btn, async () => {
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok) {
      showToast(outcome.error, 'error');
      return;
    }
    for (const row of outcome.result.updates || []) _updates[row.id] = row;
    // A new check also re-reads the sources the panel shows.
    try {
      const sc = await api.get('/admin/api/config/shims/source-catalog');
      _sourceCat = sc && Array.isArray(sc.sources) ? sc : _sourceCat;
    } catch { /* the rows still say what the check found */ }
    renderShimsPage();
  });
}

async function _afterExtensionWrite() {
  _updates = {};
  await loadShimsPage();
}

/** Switch one extension off or on by id; the gateway reloads its policy. */
async function toggleExtension(btn, id, enabled) {
  const { url, body } = enableRequest(id, enabled);
  await withBusyButton(btn, async () => {
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok) {
      showToast(outcome.error, 'error');
      return;
    }
    const r = outcome.result;
    showToast(r.reload_error
      ? t('extMgr.reloadFailed', {reason: r.reload_error})
      : t(enabled ? 'extMgr.enabledDone' : 'extMgr.disabledDone', {id}),
    r.reload_error ? 'error' : undefined);
    await _afterExtensionWrite();
  });
}

/** Take over a copy outside the extensions directory from its declared source. */
function followDeclaredSource(btn, id, sourceId) {
  return selectShimSourceVendor(btn, sourceId, id);
}

/** The first manifest source that publishes *vendor*, or `null`. */
function _sourceForVendor(vendor) {
  for (const src of (_sourceCat && _sourceCat.sources) || []) {
    if ((src.vendors || []).some((v) => v.vendor === vendor)) return src.id;
  }
  return null;
}

/** Whether a configured source records *vendor* as installed, not just offered. */
function _sourceHasInstall(vendor) {
  for (const src of (_sourceCat && _sourceCat.sources) || []) {
    for (const v of src.vendors || []) {
      if (v.vendor === vendor && (v.state === 'installed' || v.installed)) return true;
    }
  }
  return false;
}

/** Switch an orphan vendor's shims off or on: it has no record to name. */
async function toggleOrphanShims(btn, vendor, enabled) {
  const names = _shims
    .filter((shim) => shim.orphan && vendorOf(shim.name) === vendor)
    .map((shim) => shim.name);
  await withBusyButton(btn, async () => {
    try {
      for (const name of names) {
        await _mustWrite(() => api.post(
          `/admin/api/config/shims/${encodeURIComponent(name)}/enabled`, { enabled },
        ));
      }
    } catch (e) {
      showToast(String(e.message || e), 'error');
      return;
    }
    showToast(t(enabled ? 'extMgr.enabledDone' : 'extMgr.disabledDone', {id: vendor}));
    await _afterExtensionWrite();
  });
}

/** Jump from a source vendor row to the installed extension's own row. */
function scrollToExtension(id) {
  if (_view !== 'installed') setShimsView('installed');
  const row = document.getElementById('ext-row-' + id);
  if (!row) return;
  row.scrollIntoView({ block: 'center' });
  row.classList.add('is-flash');
  window.setTimeout(() => row.classList.remove('is-flash'), 1200);
}

/** Jump from an installed row to the Available card that can reinstall it. */
function jumpToAvailableVendor(sourceId, vendor) {
  if (!sourceId) return;
  const key = `${sourceId}:${vendor}`;
  _openSrcVendors.add(key);
  setShimsView('available');
  const card = [...document.querySelectorAll('.shim-card[data-srcvendor]')]
    .find((el) => el.dataset.srcvendor === key);
  if (!card) return;
  card.scrollIntoView({ block: 'center' });
  card.classList.add('is-flash');
  window.setTimeout(() => card.classList.remove('is-flash'), 1200);
}

async function _installRelease(btn, id, version) {
  const { url, body } = updateRequest(id, version);
  await withBusyButton(btn, async () => {
    showToast(t('extMgr.updating', {id}));
    const outcome = writeOutcome(await api.post(url, body));
    if (!outcome.ok) {
      showToast(outcome.error, 'error');
      return;
    }
    const r = outcome.result;
    showToast(r.reload_error ? t('extMgr.reloadFailed', {reason: r.reload_error})
      : t('extMgr.updated', {id, before: r.before || '?', after: r.after || '?'}),
    r.reload_error ? 'error' : undefined);
    await _afterExtensionWrite();
  });
}

const updateExtensionTo = (btn, id, version) => _installRelease(btn, id, version);
function installExtensionVersion(btn, id) {
  const pick = document.getElementById('extVer-' + id);
  return _installRelease(btn, id, pick ? pick.value : null);
}

let _pendingRemoval = null;

function _removalBodyHtml(plan, replace) {
  const sum = removalSummary(plan);
  const list = (rows, fmt) => `<ul class="ext-paths">${rows.map(fmt).join('')}</ul>`;
  const keep = sum.keep.length
    ? `<p><b>${esc(t('extMgr.willKeep'))}</b></p>${list(sum.keep, (k) => `<li><code>${esc(k.path)}</code> — ${esc(k.note)}</li>`)}` : '';
  // Removing the extension no longer reinstalls it on the next reload, so
  // this is a warning the operator decides on, not a refusal: name every
  // config path that still references the vendor and what happens to them.
  const stillNeeded = sum.stillNeeded.length
    ? `<p class="ext-dlg-warn"><b>${esc(t('extMgr.stillNeededTitle'))}</b><br>`
      + `${esc(t('extMgr.stillNeededBody'))}</p>`
      + list(sum.stillNeeded, (w) => `<li><code>${esc(w)}</code></li>`)
    : '';
  return `<p class="ext-dlg-note">${esc(t(replace ? 'extMgr.replaceNote' : 'extMgr.removeNote', {id: plan.id}))}</p>`
    + stillNeeded
    + `<p><b>${esc(t('extMgr.willDelete'))}</b></p>`
    + list(sum.del, (d) => `<li><code>${esc(d.path)}</code> <span class="shim-vendor-meta">${esc(d.size)}</span></li>`)
    + keep;
}

/** Show what removing the extension deletes and keeps; nothing happens until confirmed. */
async function askRemoveExtension(id, replace) {
  const res = await api.get(planRequest(id).url);
  if (!res || res.error || res.ok === false) {
    showToast((res && res.error) || t('toast.error'), 'error');
    return;
  }
  if (!res.removable) {
    showToast(res.hint || t('extMgr.notRemovable'), 'error');
    return;
  }
  _pendingRemoval = { id, replace: Boolean(replace) };
  document.getElementById('extManageTitle').textContent = t(replace ? 'extMgr.replaceTitle' : 'extMgr.removeTitle', {id, v: res.version || ''});
  document.getElementById('extManageBody').innerHTML = _removalBodyHtml(res, replace);
  const go = document.getElementById('extManageGo');
  go.textContent = t('extMgr.deleteGo', {n: res.delete.length});
  go.disabled = false;
  openModal('extManageModal');
}

async function confirmRemoveExtension() {
  const pending = _pendingRemoval;
  if (!pending) return;
  const go = document.getElementById('extManageGo');
  await withBusyButton(go, async () => {
    const { url, body } = removeRequest(pending.id, pending.replace);
    const outcome = writeOutcome(await api.post(url, body));
    closeModal('extManageModal');
    _pendingRemoval = null;
    if (!outcome.ok) {
      showToast(outcome.error, 'error');
      return;
    }
    const r = outcome.result;
    const failed = (r.failed || []).length;
    showToast(r.reload_error ? t('extMgr.reloadFailed', {reason: r.reload_error})
      : failed ? t('extMgr.removedPartly', {id: pending.id, n: failed})
        : t('extMgr.removed', {id: pending.id}),
    r.reload_error || failed ? 'error' : undefined);
    await _afterExtensionWrite();
  });
}


async function copyExtensionCommand(command) {
  await copyText(command, t('ext.copied'));
}

/** Install one program at the version its extension pins, then re-read the cards. */
async function installExtensionProgram(btn, extId, programName, version) {
  const { url, body } = installRequest(extId, programName);
  await withBusyButton(btn, async () => {
    showToast(t('ext.installing', {name: programName, v: version}));
    const outcome = installOutcome(await api.post(url, body));
    if (outcome.ok) showToast(t('ext.installDone', {name: programName, v: version}));
    else showToast(outcome.error, 'error');
    await loadExtensions();
  });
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

/**
 * The resource tier of one loaded shim.
 *
 * A shim says so itself (`free_source` on a keyless pool); a plan a user pays
 * for elsewhere is a package-level fact today, so a shim inside one inherits
 * nothing here and reads as paid until the per-shim field exists.
 */
const _shimTier = (s) => s.tier || (s.free_source ? 'free' : 'paid');

function _matches(s, f) {
  // An installed package's shim is external too, so the one filter covers
  // both spellings rather than making the operator guess which list to pick.
  if (f.origin === 'remote') {
    if (s.origin !== 'remote' && s.origin !== 'plugin') return false;
  } else if (f.origin && s.origin !== f.origin) return false;
  if (f.type && (s.model_type || 'llm') !== f.type) return false;
  if (f.tier && _shimTier(s) !== f.tier) return false;
  if (!f.builtin && s.origin === 'builtin') return false;
  if (!f.q) return true;
  const hay = `${s.name} ${s.display_name || ''} ${s.format || ''} ${s.model_type || ''}`.toLowerCase();
  return hay.includes(f.q);
}

function _originBadge(origin) {
  if (origin === 'builtin') return '';
  const label = origin === 'path' ? t('shimPage.originLocal') : t('shimPage.originExt');
  return `<span class="tag is-square is-${esc(origin)}">${esc(label)}</span>`;
}

function _markStyle(text) {
  let h = 0;
  for (const ch of text) h = (h * 31 + ch.charCodeAt(0)) % 360;
  return ` style="background:${cssValue(`hsl(${h} 45% 90%)`)};color:${cssValue(`hsl(${h} 55% 32%)`)}"`;
}

/**
 * A mark for *url*, or a tinted initials tile when there is none.
 *
 * *alt* is a second candidate tried when *url* fails to load: a loaded
 * release can still name a file in a repository that has since been archived
 * or renamed, and the catalogue's copy of the mark is the better answer than
 * the vendor's initials.
 */
export function logoHtml(url, vendor, alt = null) {
  const initials = esc(cap(vendor).slice(0, 2));
  const fallback = `<span class="shim-logo-fallback"${_markStyle(vendor)}>${initials}</span>`;
  const first = url || alt;
  if (!first) return fallback;
  const second = alt && alt !== first ? ` data-alt="${esc(logoUrl(alt))}"` : '';
  return `<img class="shim-logo" src="${esc(logoUrl(first))}"${second} alt="" loading="lazy" onerror="if(this.dataset.alt){this.src=this.dataset.alt;this.dataset.alt='';}else{this.style.display='none';this.nextElementSibling.style.display='flex'}"><span class="shim-logo-fallback" style="display:none"${_markStyle(vendor)}>${initials}</span>`;
}

/** The vendor's logo, or a tinted initials tile when it has none. */
function _vendorLogo(vendor) {
  return logoHtml(_vendorMeta(vendor).logo, vendor, _catalogueOf(vendor).logo);
}

/** One row: the format this shim serves, with the two actions it allows. */
function _formatRow(s) {
  // The type wears the same capability badge as a provider card: the icon the
  // panel already teaches, its name in the tooltip.  A bare word read as a
  // second format next to the row's own name.
  // Every row names its type, LLM included: a vendor card can mix a chat row
  // with an embedding or decision row, and an unlabelled row read as "the
  // default one" rather than as the type it is.
  const kind = s.model_type || 'llm';
  const icon = kind ? (_CAP_ICONS[kind] || '') : '';
  const cls = esc(typeBadgeClass(kind));
  const type = kind
    ? (icon
      ? `<span class="tag is-square ${cls}" title="${esc(typeLabelAlt(kind))}" aria-label="${esc(typeLabel(kind))}">${icon}</span>`
      : `<span class="tag is-square ${cls}" title="${esc(typeLabelAlt(kind))}">${esc(typeLabel(kind))}</span>`)
    : '';
  const free = s.free_source
    ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>`
    : '';
  return `
    <div class="shim-row${s.enabled === false ? ' is-off' : ''}">
      <span class="shim-row-name">${esc(labelOf(s))}</span>
      ${type}
      ${free}
      <button type="button" class="shim-row-add"
              title="${esc(t(s.enabled === false ? 'shimPage.addBlocked' : 'shimPage.addProvider'))}"
              aria-label="${esc(t('shimPage.addProvider'))}"${s.enabled === false ? ' disabled' : ''}
              onclick="startProviderFromShim(${jsArg(s.name)})">+</button>
      <label class="toggle is-sm" title="${esc(t('shimPage.switchHint'))}">
        <input type="checkbox" role="switch" aria-label="${esc(t('shimPage.switchHint'))}"
               ${s.enabled === false ? '' : 'checked'} onchange="shimToggleEnabled(this, ${jsArg(s.name)})">
        <span class="slider"></span>
      </label>
    </div>`;
}

const isUrl = (s) => /^https?:\/\//i.test(s || '');
const shortRepo = (url) =>
  (url || '').replace(/^https?:\/\/github\.com\//i, '').replace(/\.git$/i, '');

/** A source URL as a link that opens in a new tab; a bare string otherwise. */
function _sourceLink(source, cls) {
  if (!source) return '';
  if (!isUrl(source)) return `<span class="${cls}">${esc(source)}</span>`;
  return `<a class="${cls}" href="${esc(safeUrl(source))}" target="_blank" rel="noopener noreferrer">${esc(shortRepo(source))}<span aria-hidden="true"> ↗</span></a>`;
}

/** A vendor is one card: its logo, its formats, one row each.  Collapsed by
 *  default — 18 vendors × 2 rows is a long scroll to read a list of names, and
 *  a row only does anything once you are working on that vendor. */
function _vendorCard(vendor, rows) {
  const meta = _vendorMeta(vendor);
  const usedBy = new Set();
  for (const s of rows) (s.used_by || []).forEach((p) => usedBy.add(p));
  const origin = rows.some((s) => s.origin !== 'builtin') ? rows[0].origin : 'builtin';
  const external = rows.some((s) => s.origin && s.origin !== 'builtin');
  const source = (rows.find((s) => s.source) || {}).source || '';
  const open = _openVendors.has(vendor);
  const rowsId = esc(`shimRows-${vendor}`);
  // The head is two fixed rows rather than one flex line: the title row keeps
  // the mark, the name and the badges, the second row carries the counts.  A
  // single line made the layout depend on how long the vendor's name is — the
  // name wrapped, the counts wrapped under it, and the card grew taller than
  // its neighbours while the badge slid to wherever the name ended.
  const badges = [
    rows.some((s) => s.free_source)
      ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>`
      : '',
    _originBadge(origin),
  ].filter(Boolean).join('');
  const name = vendorName(vendor);
  const metaText = `${plural(rows.length, 'shimPage.formats', 'shimPage.formatOne')}`
    + (usedBy.size ? ' · ' + plural(usedBy.size, 'shimPage.usedBy', 'shimPage.usedByOne') : '');
  return `
    <article class="shim-vendor-card${open ? ' is-open' : ''}" data-vendor="${esc(vendor)}">
      <button type="button" class="shim-vendor-head" aria-expanded="${open}" aria-controls="${rowsId}"
              onclick="toggleShimVendor(${jsArg(vendor)})">
        <span class="shim-vendor-logo">${_vendorLogo(vendor)}</span>
        <span class="shim-vendor-title">
          <span class="shim-vendor-name" title="${esc(name)}">${esc(name)}</span>
          ${badges}
        </span>
        <span class="shim-vendor-meta" title="${esc(metaText)}">${esc(metaText)}</span>
        <svg class="shim-vendor-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
      </button>
      <div class="shim-rows" id="${rowsId}"${open ? '' : ' hidden'}>
        ${external ? `<div class="shim-vendor-src">
          <span class="shim-vendor-src-label">${esc(t('shimPage.source'))}</span>
          ${_sourceLink(source, 'shim-repo') || `<span class="shim-vendor-src-path">${esc(t('shimPage.sourceUnknown'))}</span>`}
        </div>` : ''}
        ${_installedManifestLine(vendor)}
        ${_requiresHtml(vendor)}
        ${rows.map(_formatRow).join('')}
      </div>
    </article>`;
}

/** The manifest record a loaded vendor was installed from, with its source. */
function _installedSourceVendor(vendor) {
  for (const src of (_sourceCat && _sourceCat.sources) || []) {
    const v = (src.vendors || []).find((x) => x.vendor === vendor && x.installed);
    if (v) return { src, v };
  }
  return null;
}

/** One line of facts, each a span, joined the way the pin line joins them. */
function _factsLine(facts) {
  if (!facts.length) return '';
  const parts = facts.map((f) => `<span${f.cls ? ` class="${esc(f.cls)}"` : ''}`
    + `${f.title ? ` title="${esc(f.title)}"` : ''}>${esc(t(f.key, f.params || {}))}</span>`);
  return `<p class="shim-card-hash">${parts.join(' · ')}</p>`;
}

/** A loaded manifest vendor says which source and release it runs. */
function _installedManifestLine(vendor) {
  const hit = _installedSourceVendor(vendor);
  return hit ? _factsLine(vendorFacts(hit.v, hit.src)) : '';
}

/** Open or close one vendor card in place, so the scroll position holds. */
export function toggleShimVendor(vendor) {
  toggleCard({
    root: '#shimGrid', card: '.shim-vendor-card', attr: 'vendor', key: vendor,
    open: _openVendors, head: '.shim-vendor-head', body: '.shim-rows',
  });
}

/**
 * A write result is an object, not an exception: `api.put`/`api.post` hand
 * back `{ok, status, error}` and a refused write (a 409 on a shim a provider
 * still names, a bad ref on reload) must fail the call here, or the panel
 * would report success for state the gateway never took.
 */
async function _mustWrite(request) {
  const res = await request();
  if (res && res.ok === false) throw new Error(res.error || t('toast.error'));
  return res;
}

// ── Manifest sources: one card per vendor, grouped by source (#1660 S9) ──
//
// Every vendor a manifest source publishes gets a card: where it comes from,
// what runs, what the source offers, whether the installed release's
// `requires` matches this core, and the entry that selects it.

/** Vendor cards stay closed until they are the one being worked on. */
const _openSrcVendors = new Set();

const _srcVendorKey = (src, v) => `${src.id}:${v.vendor}`;

export function toggleShimSourceVendor(key) {
  toggleCard({
    // Both lists paint this card: the Available view, and the "not installed"
    // section a search adds under the Installed rows.  The hidden list keeps
    // its last paint, so only the showing one is searched.
    root: '.shim-grid:not([hidden])', card: '.shim-card', attr: 'srcvendor', key,
    open: _openSrcVendors, head: '.shim-card-head', body: '.shim-card-body',
  });
}

/** The maturity line: what the source says about the vendor. */
function _maturityLine(v) {
  return v.maturity ? `<p class="shim-card-hash">${esc(v.maturity)}</p>` : '';
}

/**
 * Whether the gateway selected the vendor itself, because a provider names
 * one of its shims (`moved:<vendor>`, #1660).  No config entry carries it, so
 * there is nothing for the card's Remove to take out.
 */
export const selectedForProvider = (v) => (v.selected_origin || '').startsWith('moved:');

/** The configured providers that use one of the vendor's loaded shims. */
function _providersUsing(v) {
  const names = new Set();
  for (const name of v.installed_shims || []) {
    const row = _shims.find((x) => x.name === name);
    for (const provider of (row && row.used_by) || []) names.add(provider);
  }
  return [...names];
}

/** Which install entry picks the vendor, which one keeps it out, or that none does. */
function _selectedLine(v) {
  if (v.excluded_by) {
    return `<p class="field-hint">${esc(t('shimSrc.excludedBy', {selector: v.excluded_by}))}</p>`;
  }
  if (!v.selected_by) return `<p class="field-hint">${esc(t('shimSrc.notSelected'))}</p>`;
  const users = _providersUsing(v);
  const line = selectedForProvider(v)
    ? (users.length ? t('shimSrc.viaProviders', {providers: users.join(', ')}) : t('shimSrc.viaProvider'))
    : t('shimSrc.selectedBy', {selector: v.selected_by});
  return `<p class="field-hint">${esc(line)}</p>`;
}

/**
 * One shim of a vendor card: its name, whether it is loaded, and — for a
 * loaded one — the switch.  The vendor is the install unit; the shim is the
 * enable unit (`shims.disabled`), the same switch the Installed rows carry.
 */
function _vendorShimRow(v, name) {
  const loaded = new Set(v.installed_shims || []);
  const off = v.installed && !loaded.has(name);
  const mark = v.installed ? t(loaded.has(name) ? 'shimPage.loadedMark' : 'shimPage.notLoadedMark') : '';
  const row = loaded.has(name) ? _shims.find((x) => x.name === name) : null;
  const on = row && row.enabled !== false;
  const toggle = row
    ? `<label class="toggle is-sm" title="${esc(t('shimPage.switchHint'))}">`
      + `<input type="checkbox" role="switch" aria-label="${esc(t('shimSrc.shimSwitch', {name}))}"`
      + `${on ? ' checked' : ''} onchange="shimToggleEnabled(this, ${jsArg(name)})">`
      + `<span class="slider"></span></label>`
    : '';
  return `<div class="shim-preset-shim${off || (row && !on) ? ' off' : ''}" role="listitem">`
    + `<span class="shim-preset-name">${esc(name)}</span>`
    + `<span class="shim-preset-state">${esc(mark)}</span>${toggle}</div>`;
}

/**
 * The card's install actions: Install or Remove, and the version pin.
 *
 * A vendor the gateway installed for a provider has no Remove (the provider
 * needs it); everything else does, whatever selects it.  A pinned vendor
 * offers "Update to" the newest installable release and "Follow latest".
 */
function _vendorActions(src, v, loaded) {
  const id = jsArg(src.id);
  const vendor = jsArg(v.vendor);
  const out = [];
  if (v.excluded_by || !v.selected_by) {
    // With a loaded copy this action is a reinstall, not a first install.
    const label = loaded ? t('extMgr.reinstall') : t('shimSrc.select');
    out.push(`<button type="button" class="btn btn-sm btn-primary"${v.installable ? '' : ' disabled'} onclick="selectShimSourceVendor(this, ${id}, ${vendor})">${esc(label)}</button>`);
    return out.join('');
  }
  if (!selectedForProvider(v)) {
    out.push(`<button type="button" class="btn btn-sm" onclick="deselectShimSourceVendor(this, ${id}, ${vendor})">${esc(t('shimSrc.deselect'))}</button>`);
  }
  if (v.pinned) {
    if (v.installable && v.installable !== v.pinned && v.update_available) {
      out.push(`<button type="button" class="btn btn-sm btn-primary" onclick="pinShimSourceVendor(this, ${id}, ${vendor}, ${jsArg(v.installable)})">${esc(t('shimSrc.updatePin', {version: v.installable}))}</button>`);
    }
    out.push(`<button type="button" class="btn btn-sm" onclick="followShimSourceVendor(this, ${id}, ${vendor})">${esc(t('shimSrc.followLatest'))}</button>`);
  }
  return out.join('');
}

function _sourceVendorCard(src, v) {
  const key = _srcVendorKey(src, v);
  const open = _openSrcVendors.has(key);
  const bodyId = esc(`shimSrcBody-${key}`);
  const name = v.label || vendorName(v.vendor);
  // Free only, as on the Installed view: it is what tells `kilo_free` from
  // `kilo`, and a "Subscription" badge cost the longer names their ending.
  const tierTag = vendorTier(v) === 'free'
    ? `<span class="tag is-square is-free">${esc(t('shimPage.free'))}</span>` : '';
  const maturity = v.maturity
    ? `<span class="tag is-square is-maturity is-${esc(v.maturity)}">${esc(v.maturity)}</span>` : '';
  const state = `<span class="tag is-square is-state is-${esc(v.state)}">${esc(t(vendorStateKey(v)))}</span>`;
  const version = v.installed || v.installable || v.newest || '';
  const meta = [version ? `v${version}` : '', plural((v.shims || []).length, 'shimPage.shims', 'shimPage.shimOne')]
    .filter(Boolean).join(' · ');
  const tags = (v.tags || []).map((tag) => `<span class="tag is-plain">${esc(tag)}</span>`).join('');
  const shims = (v.shims || []).map((name) => _vendorShimRow(v, name)).join('');
  const add = (v.installed_shims || [])[0]
    ? `<button type="button" class="btn btn-sm" onclick="startProviderFromShim(${jsArg(v.installed_shims[0])})">${esc(t('shimPage.addProvider'))}</button>`
    : '';
  // A loaded copy this source does not own (an orphan, a hand-placed folder,
  // or a pip copy in the image) is reinstalled from here; the installed row
  // only carries the jump.
  const installed = extensionForVendor(_extensions, v.vendor)
    || _orphanExtensionRows().find((row) => row.id === v.vendor)
    || null;
  const action = _vendorActions(src, v, Boolean(installed));
  const reinstall = installed && v.state !== 'installed' && v.selected_by
    ? `<button type="button" class="btn btn-sm" onclick="followDeclaredSource(this, ${jsArg(v.vendor)}, ${jsArg(src.id)})">${esc(t('extMgr.reinstall'))}</button>`
    : '';
  // The installed extension's own row is on this page; a vendor row is where
  // an operator looks for its controls (#1923).
  const manage = installed
    ? `<button type="button" class="btn btn-sm" onclick="scrollToExtension(${jsArg(installed.id)})">${esc(t('extMgr.manage'))}</button>`
    : '';
  return `
    <article class="shim-card shim-src-card${open ? ' is-open' : ''}" data-srcvendor="${esc(key)}">
      <button type="button" class="shim-card-head" aria-expanded="${open}" aria-controls="${bodyId}"
              onclick="toggleShimSourceVendor(${jsArg(key)})">
        <span class="shim-vendor-logo">${logoHtml(v.logo || _vendorMeta(v.vendor).logo, v.vendor, _vendorMeta(v.vendor).logo)}</span>
        <span class="shim-vendor-title">
          <span class="shim-vendor-name" title="${esc(name)}">${esc(name)}</span>
          ${tierTag}${maturity}${state}
        </span>
        <span class="shim-vendor-meta" title="${esc(meta)}">${esc(meta)}</span>
        <svg class="shim-vendor-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="6 9 12 15 18 9"/></svg>
      </button>
      <div class="shim-card-body" id="${bodyId}"${open ? '' : ' hidden'}>
        ${_factsLine(vendorFacts(v, src))}
        ${_maturityLine(v)}
        ${tags ? `<div class="shim-chips">${tags}</div>` : ''}
        <div class="shim-card-shims" role="list" aria-label="${esc(t('shimSrc.shimList'))}">${shims}</div>
        ${_selectedLine(v)}
        ${v.installed ? '' : `<p class="shim-trust" role="note">${esc(t('shimPage.trustWarning'))}</p>`}
        <div class="shim-card-actions"><span class="shim-card-buttons">${action}${reinstall}${manage}${add}</span></div>
      </div>
    </article>`;
}

/** One source's section head: its name, where it is read from, and its state. */
function _sourceHead(src, shown) {
  const states = [];
  if (!src.configured) states.push(`<span class="tag is-square is-plain">${esc(t('shimSrc.sourceImplied'))}</span>`);
  if (!src.ok) states.push(`<span class="tag is-square is-warn">${esc(t('shimSrc.sourceUnreachable'))}</span>`);
  else if (src.stale) states.push(`<span class="tag is-square is-warn">${esc(t('shimSrc.sourceStale'))}</span>`);
  const link = _sourceLink(src.repo || src.url, 'shim-repo');
  return `<div class="shim-section-head shim-source-head">`
    + `<span>${esc(src.label || src.id)}</span>${states.join('')}`
    + `<span class="shim-vendor-meta">${esc(plural(shown, 'shimPage.vendors', 'shimPage.vendorOne'))}</span>`
    + `${link ? `<span class="shim-source-link">${link}</span>` : ''}</div>`;
}

/** Every source, each with the vendor cards the host has not installed. */
function _sourceSections(f) {
  const sources = (_sourceCat && _sourceCat.sources) || [];
  let vendors = 0;
  const html = sources.map((src) => {
    // Available is what can still be installed: a vendor the source already
    // installed belongs to the Installed section, not here.
    const shown = (src.vendors || []).filter((v) => v.state !== 'installed' && !v.installed
      && vendorMatches(v, src, f.q)
      && (!f.tier || (v.tags || []).includes(`tier:${f.tier}`)));
    vendors += shown.length;
    if (!shown.length && src.ok) return '';
    const body = !src.ok
      ? `<p class="shim-source-error" title="${esc(src.error || '')}">${esc(t('shimSrc.sourceError', {error: src.error || ''}))}</p>`
      : `<div class="shim-grid shim-grid-inline">${shown.map((v) => _sourceVendorCard(src, v)).join('')}</div>`;
    return _sourceHead(src, shown.length) + body;
  }).join('');
  return { html, vendors, sources: sources.length };
}

/** The source record and vendor a card names. */
function _sourceVendor(sourceId, vendor) {
  const src = ((_sourceCat && _sourceCat.sources) || []).find((s) => s.id === sourceId);
  const v = src && (src.vendors || []).find((x) => x.vendor === vendor);
  return { src, v };
}

/** Write a `shims` body, reload the sources, and repaint the page. */
async function _writeSources(body) {
  await _mustWrite(() => api.put('/admin/api/config/shims', body));
  const r = await _mustWrite(() => api.post('/admin/api/config/shims/reload', {}));
  S.configData = await api.get('/admin/api/config');
  window.resetShimManifestEditor?.();
  await loadShimsPage();
  return r;
}

/**
 * Select one vendor of a source: add `<source>:<vendor>` to `shims.install`,
 * and the source to `shims.sources` when the declared list does not name it
 * (a config with no `sources` gets the defaults written out plus the
 * source), then reload, which installs it.
 */
export async function selectShimSourceVendor(btn, sourceId, vendor) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v) return;
  const section = (S.configData && S.configData.shims) || {};
  const install = selectVendor(section.install || [], sourceId, vendor, v.tags || []);
  const body = { install };
  const declared = declareSource(section, src.entry ?? (src.key || src.url));
  if (declared.changed) body.sources = declared.sources;
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      const r = await _writeSources(body);
      const failures = (r && r.status && r.status.failure_count) || 0;
      showToast(failures
        ? t('shimPage.installFailed', {key: vendor, count: failures})
        : t('shimSrc.selectDone', {vendor}), failures ? 'error' : undefined);
    } catch (e) {
      showToast(String(e.message || e), 'error');
    }
  });
}

/**
 * Remove one vendor.  Never a refusal (`deselectVendor`): its own entries go,
 * and when a tag, `*` or a shared entry would still install it,
 * `!<source>:<vendor>` is written.
 */
export async function deselectShimSourceVendor(btn, sourceId, vendor) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v || selectedForProvider(v)) return;
  const section = (S.configData && S.configData.shims) || {};
  const plan = deselectVendor(section.install || [], sourceId, vendor, v.tags || []);
  if (plan.refuse) {
    showToast(t(plan.refuse.key, plan.refuse.params), 'error');
    return;
  }
  await withBusyButton(btn, async () => {
    try {
      const r = await _writeSources({ install: plan.install });
      const warnings = (r && r.provider_warnings) || [];
      const exclusion = `!${sourceId}:${vendor}`;
      const done = (plan.install.includes(exclusion)
        ? t('shimSrc.excludeDone', {vendor, selector: exclusion})
        : t('shimSrc.deselectDone', {vendor}))
        + (plan.droppedPin ? ' ' + t('shimSrc.pinDropped', {version: plan.droppedPin}) : '');
      // A provider the reload disabled is worth the error colour, but what
      // the Remove did (the exclusion, a dropped pin) still shows.
      const warned = warnings.length
        ? ' ' + t('toast.providersAutoDisabled', {providers: warnings.map((x) => x.provider).join(', ')})
        : '';
      showToast(done + warned, warnings.length ? 'error' : undefined);
    } catch (e) {
      showToast(String(e.message || e), 'error');
    }
  });
}

/** Hold one vendor at *version* (also "Update to": a newer pin). */
export async function pinShimSourceVendor(btn, sourceId, vendor, version) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v || !version) return;
  const section = (S.configData && S.configData.shims) || {};
  const body = { install: pinVendor(section.install || [], sourceId, vendor, version) };
  const declared = declareSource(section, src.entry ?? (src.key || src.url));
  if (declared.changed) body.sources = declared.sources;
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      const r = await _writeSources(body);
      const failures = (r && r.status && r.status.failure_count) || 0;
      showToast(failures
        ? t('shimPage.installFailed', {key: vendor, count: failures})
        : t('shimSrc.pinDone', {vendor, version}), failures ? 'error' : undefined);
    } catch (e) {
      showToast(String(e.message || e), 'error');
    }
  });
}

/** Drop a pin: the vendor follows the newest installable release again. */
export async function followShimSourceVendor(btn, sourceId, vendor) {
  const { src, v } = _sourceVendor(sourceId, vendor);
  if (!src || !v) return;
  const section = (S.configData && S.configData.shims) || {};
  await withBusyButton(btn, async () => {
    try {
      _openSrcVendors.add(_srcVendorKey(src, v));
      await _writeSources({ install: followLatest(section.install || [], sourceId, vendor) });
      showToast(t('shimSrc.followDone', {vendor}));
    } catch (e) {
      showToast(String(e.message || e), 'error');
    }
  });
}

/** How many vendors a configured source offers that this host has not installed. */
function _availableVendorCount() {
  const seen = new Set();
  let n = 0;
  for (const src of (_sourceCat && _sourceCat.sources) || []) {
    for (const v of src.vendors || []) {
      if (v.state === 'installed' || v.installed || seen.has(v.vendor)) continue;
      seen.add(v.vendor);
      n += 1;
    }
  }
  return n;
}

/** One line under the installed list: what the Available section adds. */
function _paintAvailableHint() {
  const el = document.getElementById('shimInstalledHint');
  if (!el) return;
  const n = _availableVendorCount();
  el.hidden = !_loaded || !n;
  if (!n) return;
  el.innerHTML = `<button type="button" class="btn btn-sm" onclick="setShimsView('available')">`
    + `${esc(t('shimPage.availableMore', {n}))}</button>`;
}

function renderShimsPage() {
  const seg = document.getElementById('shimPageSeg');
  if (seg) {
    seg.querySelectorAll('[data-view]').forEach((b) => {
      const on = b.dataset.view === _view;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
  }
  const installed = document.getElementById('shimInstalled');
  const grid = document.getElementById('shimGrid');
  const catalog = document.getElementById('shimCatalogGrid');
  const sources = document.getElementById('shimPageSources');
  const toolbar = document.getElementById('shimPageToolbar');
  const count = document.getElementById('shimsCount');
  if (!installed || !grid || !catalog) return;
  installed.hidden = _view !== 'installed';
  catalog.hidden = _view !== 'available';
  if (sources) sources.hidden = _view !== 'sources';
  // Search and tier read the same way on both lists; origin and model type
  // only mean something for loaded shims.
  if (toolbar) toolbar.hidden = _view === 'sources';
  const originFilter = document.getElementById('shimOriginFilter');
  if (originFilter) originFilter.hidden = _view !== 'installed';
  const typeFilter = document.getElementById('shimTypeFilter');
  if (typeFilter) typeFilter.hidden = _view !== 'installed';
  const builtinWrap = document.getElementById('shimShowBuiltinWrap');
  if (builtinWrap) builtinWrap.hidden = _view !== 'installed';

  if (_view === 'sources') {
    window.renderShimSources?.();
  } else if (_view === 'installed') {
    const f = _filters();
    const rows = _shims.filter((s) => _matches(s, f));
    const groups = new Map();
    for (const s of rows) {
      const v = s.group || vendorOf(s.name);
      if (!groups.has(v)) groups.set(v, []);
      groups.get(v).push(s);
    }
    for (const rs of groups.values()) rs.sort(shimRowOrder);
    const sorted = [...groups.entries()].sort((a, b) => a[0].localeCompare(b[0]));
    grid.innerHTML = sorted.length
      ? sorted.map(([v, rs]) => _vendorCard(v, rs)).join('')
      : '<div class="shim-empty">' + esc(t('shim.inventory.empty')) + '</div>';
    _paintExtensionRows();
    _paintOrphanRows();
    _paintAvailableHint();
    if (count) {
      count.textContent = !_loaded ? ''
        : t('shimPage.count', {shown: rows.length, total: _shims.length,
                               vendors: plural(sorted.length, 'shimPage.vendors', 'shimPage.vendorOne')});
    }
  } else if (_view === 'available') {
    const f = _filters();
    // The vendors a configured source offers and this host has not installed.
    const sections = _sourceSections(f);
    if (count) {
      count.textContent = !_loaded ? ''
        : plural(sections.vendors, 'shimPage.vendors', 'shimPage.vendorOne');
    }
    catalog.innerHTML = sections.html
      ? sections.html
      : '<div class="shim-empty">' + esc(t('shimSrc.noSources')) + '</div>';
  } else if (count) {
    count.textContent = '';
  }
}

/**
 * Register or unregister one shim for provider types.
 *
 * The switch writes `shims.disabled`, so an off shim keeps its definition but
 * stops appearing as a provider type.  The server refuses while a configured
 * provider still names it; the switch then goes back to where it was, because
 * the state it shows is the state the gateway runs.
 */
export async function shimToggleEnabled(input, name) {
  const enabled = input.checked;
  input.disabled = true;
  try {
    await _mustWrite(() => api.post(`/admin/api/config/shims/${encodeURIComponent(name)}/enabled`, {enabled}));
    // Repaint the row it belongs to, not the page: a full re-render closes
    // and reopens cards under the cursor and loses the operator's place.
    const row = input.closest('.shim-row, .shim-preset-shim');
    if (row && row.classList.contains('shim-preset-shim')) row.classList.toggle('off', !enabled);
    else if (row) {
      row.classList.toggle('is-off', !enabled);
      const add = row.querySelector('.shim-row-add');
      if (add) {
        add.disabled = !enabled;
        add.title = t(enabled ? 'shimPage.addProvider' : 'shimPage.addBlocked');
      }
    }
    const record = _shims.find((s) => s.name === name);
    if (record) record.enabled = enabled;
    // The provider drawer reads the type list from the config; refresh it
    // without touching the board.
    try { S.configData = await api.get('/admin/api/config'); } catch { /* keep the old copy */ }
    showToast(t(enabled ? 'shimPage.enabledDone' : 'shimPage.disabledDone', {name}));
  } catch (e) {
    input.checked = !enabled;
    showToast(String(e.message || e), 'error');
  } finally {
    input.disabled = false;
  }
}

Object.assign(window, {
  loadShimsPage, renderShimsPage, setShimsView, toggleShimVendor, shimToggleEnabled,
  copyExtensionCommand,
  installExtensionProgram,
  checkExtensionUpdates, updateExtensionTo, installExtensionVersion,
  askRemoveExtension, confirmRemoveExtension,
  toggleExtension, toggleOrphanShims, followDeclaredSource, scrollToExtension,
  jumpToAvailableVendor,
  toggleShimSourceVendor, selectShimSourceVendor, deselectShimSourceVendor,
  pinShimSourceVendor, followShimSourceVendor,
  // Repainted on a language change: the per-shim rows carry translated marks.
  repaintShimCatalog: () => { if (_view === 'available') renderShimsPage(); },
});

export { loadShimsPage, renderShimsPage, setShimsView };
