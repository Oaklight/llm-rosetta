/**
 * updates.js — the "a newer release exists" bubble and the changelog dialog.
 *
 * The server does the asking (PyPI, cached for six hours) and the deciding
 * (may this process replace itself); this module only paints the answer.  Two
 * things appear in the corner: a bubble when there is a release to move to,
 * and — once per version — a dialog with what changed, shown the first time
 * the panel loads after an update.
 */

import { S } from './state.js';
import { storageGet, storageSet } from './storage.js';
import { t } from './i18n.js';
import { api, showToast, openModal, closeModal, confirmDialog, esc } from './utils.js';
import { safeUrl } from './html.js';
import { normaliseVersion, parseChangelog, renderEntryHtml } from './changelog.js';

const SEEN_KEY = 'llm-rosetta-changelog-seen';
const RESTART_POLL_MS = 1500;
const RESTART_TIMEOUT_MS = 120000;
const DOCS_CHANGELOG = 'https://llm-rosetta.readthedocs.io/{lang}/latest/changelog/';

let _payload = null;
let _changelog = {lang: null, markdown: ''};
let _shownVersion = '';

function _seen() {
  return storageGet(SEEN_KEY);
}

function _markSeen(version) {
  storageSet(SEEN_KEY, version);
}

function _target() {
  return (_payload && _payload.update) || null;
}

/**
 * How a version pair reads in the popover.
 *
 * The two distributions are versioned independently, so a row names both
 * when they differ and shows the one that exists when only one does.
 */
function _pair(versions) {
  const gateway = (versions && versions.gateway) || '';
  const core = (versions && versions.core) || '';
  if (!core) return gateway;
  if (!gateway) return `core ${core}`;
  if (core === gateway) return gateway;
  return `gateway ${gateway} · core ${core}`;
}

/** The versions the release on offer would install, per distribution. */
function _offered(target) {
  if (!target) return {};
  const offered = {gateway: target.gateway || null, core: target.core || null};
  if (!offered.gateway && !offered.core) offered.gateway = target.version;
  return offered;
}

function _docsLang() {
  return S.currentLang === 'zh' ? 'zh-cn' : 'en';
}

// ===================== The bubble =====================

let _dismissBound = false;

/** Outside click and Escape close the update bubble, like every popup. */
function _bindDismiss() {
  if (_dismissBound || typeof document === 'undefined') return;
  _dismissBound = true;
  document.addEventListener('click', (event) => {
    const pop = document.getElementById('updatePopover');
    if (!pop || pop.hidden) return;
    const target = event.target;
    if (target && typeof target.closest === 'function'
        && (target.closest('#updatePopover') || target.closest('#updateBadge'))) return;
    closeUpdatePopover();
  });
  document.addEventListener('keydown', (event) => {
    if (event.key === 'Escape') closeUpdatePopover();
  });
}

export async function initUpdates() {
  _bindDismiss();
  let payload;
  try { payload = await api.get('/admin/api/updates'); } catch { return; }
  _payload = payload;
  _paintBadge();
  renderAboutVersions();
  await _offerChangelog();
}

export async function refreshUpdates() {
  try { _payload = await api.get('/admin/api/updates?force=1'); } catch { return; }
  _paintBadge();
  renderAboutVersions();
  const pop = document.getElementById('updatePopover');
  if (pop && !pop.hidden) _renderPopover();
}

// ===================== The About pane =====================

/**
 * What the About pane says about one package.
 *
 * `update` wins over everything: a newer release exists.  A development build
 * is never asked about, so it says so rather than claiming to be current, and
 * an unanswered check says nothing instead of "up to date".
 */
export function packageStatus(payload, key) {
  const offered = payload && payload.updates && payload.updates[key];
  if (offered) return {kind: 'update', version: offered};
  if (!payload) return {kind: 'unknown'};
  if (payload.channel === 'dev') return {kind: 'dev'};
  if (payload.checked) return {kind: 'latest'};
  return {kind: 'unknown'};
}

/** Whether the pair the gateway runs is outside the core range it declares. */
export function compatBroken(payload) {
  return !!(payload && payload.compat && payload.compat.ok === false);
}

function _statusTag(status) {
  if (status.kind === 'update') {
    return `<span class="tag is-square is-state">${esc(t('about.status.update', {version: status.version}))}</span>`;
  }
  if (status.kind === 'dev') return `<span class="tag is-square is-plain">${esc(t('about.status.dev'))}</span>`;
  if (status.kind === 'latest') return `<span class="tag is-square is-plain">${esc(t('about.status.latest'))}</span>`;
  return '';
}

/**
 * Paint the version block of the About pane: the two distributions on their
 * own rows, each with what the index says about it, and a warning when the
 * pair no longer fits the range the gateway was built for.
 */
export function renderAboutVersions() {
  const el = document.getElementById('settingsVersion');
  if (!el) return;
  const cfg = S.configData || {};
  const current = Object.assign(
    {gateway: cfg.version || '', core: cfg.core_version || ''},
    (_payload && _payload.current) || {},
  );
  const branded = typeof window !== 'undefined' && window.__branding && window.__branding.version;
  const rows = [
    ['gateway', 'llm-rosetta-gateway', branded || current.gateway],
    ['core', 'llm-rosetta', current.core],
  ].filter(([, , version]) => version).map(([key, name, version]) => `
    <div class="about-pkg">
      <span class="about-pkg-name">${esc(name)}</span>
      <code>v${esc(String(version).replace(/^v/, ''))}</code>
      ${_statusTag(packageStatus(_payload, key))}
    </div>`).join('');
  const broken = compatBroken(_payload);
  const warn = broken
    ? `<p class="about-compat-warn" role="alert">${esc(t('about.compatWarn', {
      core: _payload.compat.core, requirement: _payload.compat.requirement,
    }))}</p>`
    : '';
  const hasUpdate = !!_target();
  const actions = `<div class="about-pkg-actions">`
    + (hasUpdate ? `<button type="button" class="btn btn-sm btn-primary" onclick="toggleUpdatePopover()">${esc(t('about.viewUpdate'))}</button>` : '')
    + `<button type="button" class="btn btn-sm" onclick="checkUpdatesNow(this)">${esc(t('about.checkNow'))}</button></div>`;
  el.innerHTML = rows + warn + actions;
  const dot = document.getElementById('aboutNavDot');
  if (dot) dot.hidden = !(hasUpdate || broken);
}

export async function checkUpdatesNow(button) {
  if (button) button.disabled = true;
  try { await refreshUpdates(); } finally { if (button) button.disabled = false; }
}

function _paintBadge() {
  const badge = document.getElementById('updateBadge');
  if (!badge) return;
  const target = _target();
  badge.hidden = !target;
  if (!target) return;
  // The tag itself is a word, not a number: the version is the hover, and the
  // click goes to the About pane, where both packages are listed.
  const text = document.getElementById('updateBadgeText');
  if (text) text.textContent = t('update.tag');
  badge.title = t('update.badge', {version: target.version});
  badge.setAttribute('aria-label', badge.title);
}

/** Open Settings on the About pane, where the update is described. */
export function openAboutUpdate() {
  closeUpdatePopover();
  window.goToTab?.('settings');
  window.setSettingsPane?.('about');
}

export function toggleUpdatePopover() {
  _bindDismiss();
  const pop = document.getElementById('updatePopover');
  if (!pop) return;
  if (!pop.hidden) { pop.hidden = true; return; }
  _renderPopover();
  pop.hidden = false;
}

export function closeUpdatePopover() {
  const pop = document.getElementById('updatePopover');
  if (pop) pop.hidden = true;
}

/** Repaint the labels after a language change; no request is made. */
export function repaintUpdateLabels() {
  _paintBadge();
  renderAboutVersions();
  const pop = document.getElementById('updatePopover');
  if (pop && !pop.hidden) _renderPopover();
}

function _renderPopover() {
  const body = document.getElementById('updatePopoverBody');
  if (!body) return;
  const current = (_payload && _payload.current) || {};
  const target = _target();
  if (!target) {
    body.innerHTML = `<p class="update-empty">${esc(t('update.none', {version: current.gateway || ''}))}</p>`;
    return;
  }
  const gate = (_payload && _payload.self_update) || {allowed: false, reason: 'refused'};
  const reason = gate.allowed
    ? ''
    : `<p class="update-note">${esc(t('update.reason.' + (gate.reason || 'refused')))}</p>`;
  const docs = DOCS_CHANGELOG.replace('{lang}', _docsLang());
  body.innerHTML = `
    <div class="update-row"><span>${esc(t('update.current'))}</span><code>${esc(_pair(current))}</code></div>
    <div class="update-row"><span>${esc(t('update.latest'))}</span><code>${esc(_pair(_offered(target)))}</code></div>
    ${reason}
    <div class="update-actions">
      <a class="btn btn-sm" href="${esc(safeUrl(docs))}" target="_blank" rel="noopener">${esc(t('update.whatsNew'))}</a>
      <button type="button" class="btn btn-sm btn-primary" id="updateApplyBtn" onclick="applyUpdate()" ${gate.allowed ? '' : 'disabled'}>${esc(t('update.apply'))}</button>
    </div>`;
}

// ===================== Installing =====================

export async function applyUpdate() {
  const target = _target();
  if (!target) return;
  if (!await confirmDialog(t('confirm.selfUpdate', {version: target.version}))) return;
  const button = document.getElementById('updateApplyBtn');
  if (button) { button.disabled = true; button.textContent = t('update.applying'); }
  // `api.post` resolves even when the request failed, so the failure branches
  // below are reached by checking the answer rather than by catching.
  const result = await api.post('/admin/api/updates/apply', {version: target.version});
  if (!result || result.status !== 'restarting') {
    if (button) { button.disabled = false; button.textContent = t('update.apply'); }
    // pip's own output is the only thing that says which step failed; the
    // toast carries the reason, the console carries the detail.
    if (result && result.output) console.error(result.output);
    const reason = result && result.reason ? t('update.reason.' + result.reason) : '';
    showToast(reason || (result && result.error) || t('update.failed'), 'error');
    return;
  }
  showToast(t('update.restarting'));
  // The two distributions may move to different numbers; wait for the pair
  // the server said it installed, or for the gateway's version on an older
  // server that names only the release.
  await _waitForRestart((result && result.targets) || {gateway: target.version});
}

/** Restart the gateway in place, without installing anything. */
export async function restartGateway() {
  if (!await confirmDialog(t('confirm.restart'))) return;
  // `api.post` resolves even when the request failed, so check the answer.
  const result = await api.post('/admin/api/restart', {});
  if (!result || result.status !== 'restarting') {
    const reason = result && result.reason ? t('update.reason.' + result.reason) : '';
    showToast(reason || (result && result.error) || t('restart.failed'), 'error');
    return;
  }
  showToast(t('restart.restarting'));
  // The version stays the same, so the wait starts from what is running now.
  await _waitForRestart(await _runningVersion(), true);
}

async function _runningVersion() {
  try {
    const response = await fetch('/health', {cache: 'no-store'});
    const data = await response.json();
    return (data.versions && data.versions.gateway) || '';
  } catch {
    return '';
  }
}

// `requireDown`: the version does not change on a plain restart, so the old
// process answering with it proves nothing; wait until the port has been seen
// down once before a matching answer counts.
//
// `version`: a version string (the gateway's) or the pair the server said it
// installed — `{gateway, core}`, either of which may be absent.  A key with no
// value is not waited for: it names the distribution that stays put, and the
// server may spell that as `null`.
async function _waitForRestart(version, requireDown = false) {
  const want = typeof version === 'string' ? {gateway: version} : (version || {});
  const wanted = Object.keys(want).filter(key => want[key]);
  if (!wanted.length) {
    // Nothing to match means nothing to wait for; the answer is already in.
    location.reload();
    return;
  }
  const started = Date.now();
  let sawDown = false;
  let mismatches = 0;
  while (Date.now() - started < RESTART_TIMEOUT_MS) {
    await new Promise(resolve => setTimeout(resolve, RESTART_POLL_MS));
    let running = null;
    try {
      const response = await fetch('/health', {cache: 'no-store'});
      if (!response.ok) continue;
      const data = await response.json();
      running = data.versions || {};
    } catch {
      // The old process is gone and the new one has not bound the port yet.
      sawDown = true;
      continue;
    }
    const matches = wanted.every(key => (running[key] || '') === want[key]);
    if (matches && (!requireDown || sawDown)) {
      // The new build answers; a reload picks up its assets and its version.
      location.reload();
      return;
    }
    if (sawDown) {
      // The gateway came back running something else: the restart did not
      // take, and waiting longer will not change the answer.
      mismatches += 1;
      if (mismatches >= 2) {
        showToast(t('update.restartFailed'), 'error');
        return;
      }
    }
  }
  showToast(t('update.restartTimeout'), 'error');
}

// ===================== The changelog dialog =====================

async function _markdown() {
  const lang = S.currentLang === 'zh' ? 'zh' : 'en';
  if (_changelog.lang === lang) return _changelog.markdown;
  let markdown = '';
  try {
    const data = await api.get('/admin/api/changelog?lang=' + lang);
    markdown = (data && data.markdown) || '';
  } catch { markdown = ''; }
  _changelog = {lang, markdown};
  return markdown;
}

async function _offerChangelog() {
  const running = ((_payload || {}).current || {}).gateway || '';
  if (!running || _seen() === running) return;
  await showChangelog(running);
}

/**
 * Open the "what changed" dialog for one version.
 *
 * Returns false when the build carries no entry for it — a development build
 * released from a branch has no changelog section, and an empty dialog would
 * be worse than no dialog.
 */
export async function showChangelog(version) {
  const wanted = normaliseVersion(version);
  const section = parseChangelog(await _markdown(), wanted);
  if (!section) return false;
  _shownVersion = wanted;
  const title = document.getElementById('changelogTitle');
  if (title) title.textContent = t('update.whatsNewVersion', {version: wanted});
  const link = document.getElementById('changelogFullLink');
  if (link) link.href = DOCS_CHANGELOG.replace('{lang}', _docsLang());
  const body = document.getElementById('changelogBody');
  if (body) {
    body.innerHTML = section.groups.map(group => `
      <div class="changelog-group">
        ${group.name ? `<h4>${esc(group.name)}</h4>` : ''}
        <ul>${group.items.map(item => `<li>${renderEntryHtml(item)}</li>`).join('')}</ul>
      </div>`).join('') || `<p class="update-empty">${esc(t('update.noChangelog'))}</p>`;
  }
  openModal('changelogModal');
  return true;
}

/** Close without remembering: the dialog comes back on the next load. */
export function closeChangelog() {
  closeModal('changelogModal');
}

/** Remember this version, so the dialog stops coming back for it. */
export function dismissChangelog() {
  if (_shownVersion) _markSeen(_shownVersion);
  closeModal('changelogModal');
}

// ---- Window bindings for inline handlers ----
Object.assign(window, {
  initUpdates,
  refreshUpdates,
  renderAboutVersions,
  checkUpdatesNow,
  repaintUpdateLabels,
  toggleUpdatePopover,
  openAboutUpdate,
  closeUpdatePopover,
  applyUpdate,
  restartGateway,
  showChangelog,
  closeChangelog,
  dismissChangelog,
});
