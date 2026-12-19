import { S } from './state.js';
import { t, setLang, applyI18n } from './i18n.js';
import { wireSortableHeaders } from './sort.js';
import { initSearchableFilters } from './searchable-select.js';
import { initDateRanges } from './date-range.js';
import { isSegActivationKey, segKeyTargetIndex } from './seg.js';
import {
  setScheme, setMode, setTheme, api, showToast, closeModal, esc, closeMenus,
  paintThemeButton, disableFormHistory,
  _startInactivityTracking, _stopInactivityTracking,
} from './utils.js';
import { checkAuthAndInit, showLoginOverlay, openSettings } from './auth.js';
import { bindScrimDismiss } from './dialog.js';
import { loadConfig, renderProviders, applyProviderHealth, applyProviderRoute } from '../tabs/providers.js';
import { renderModels } from '../tabs/models.js';
import '../components/fetch-models.js';
import { loadKeys, loadLogKeyLabels, renderKeys } from '../tabs/keys.js';
import { _applyOpen } from '../tabs/key-examples.js';
import { loadMetrics, loadDumps, renderPersistence } from '../tabs/dashboard.js';
import { loadLogs, renderLogs, updateFilterOptions, updateKeyFilterOptions } from '../tabs/logs.js';
import { loadOpsLog, switchLogView, populateOpsLogFilters } from '../tabs/ops-log.js';
import { loadJobs } from '../tabs/jobs.js';
import { renderShimSources } from '../tabs/shims.js';
import { loadShimsPage } from '../tabs/shims-page.js';
import { loadExtensionsPage } from '../tabs/extensions-page.js';
import { loadRouting, stopRoutingTimer } from '../tabs/routing.js';
import '../components/test-runner.js';
import { initLogoPicker } from '../components/logo-picker.js';
import { initSchemePicker } from './themes.js';
import { initTypePicker } from '../components/type-picker.js';
import { initUpdates } from './updates.js';
import { syncTopbarTitle } from './topbar.js';
import { installThemeFallback, populateSchemeSelect } from './themes.js';
import { parseHash, buildHash } from './route.js';

// A #dump/<id> link is its own screen in this app, so the session check that
// guards every other screen guards it too.  Captured before any tab
// activation rewrites the hash.
const _initialRoute = parseHash(location.hash);
const _dumpRoute = _initialRoute.tab === 'dump' ? _initialRoute.id : null;

// Disabled tabs from branding — skip data fetching for these
const _dt = (window.__branding && window.__branding.disabled_tabs) || [];
// Branding lists tabs by id; `logs` is the pre-rename name of the
// observability tab, so a config that disables one spelling disables it.
function _tabEnabled(id) {
  const alias = id === 'logs' ? 'observability' : id === 'observability' ? 'logs' : id;
  if (_dt.indexOf(id) !== -1 || _dt.indexOf(alias) !== -1) return false;
  // Two pages are children of another: the shims page is where a provider is
  // added and its routes carry the providers guard, and the job board's
  // routes are guarded by `logs`.  The server lists both in `disabled_tabs`
  // already; this covers branding written by hand downstream.
  if (id === 'shims') return _dt.indexOf('providers') === -1;
  if (id === 'extensions') return _dt.indexOf('providers') === -1 && _dt.indexOf('shims') === -1;
  if (id === 'jobs') return _dt.indexOf('logs') === -1 && _dt.indexOf('observability') === -1;
  return true;
}
// Where a view lands when the tab it named is off: the first tab branding left
// on, in the order the branding lists.  The list is the server's `_VALID_TABS`
// (alphabetical, and still spelling this tab `logs`), so it is translated to
// the rail's own id here and the hidden settings entry is skipped — landing on
// it would paint a panel with no rail button.
const _RAIL_ID = { logs: 'observability', observability: 'observability' };
function _firstEnabledTab() {
  const b = window.__branding || {};
  const order = b.all_tabs || ['providers', 'models', 'routing', 'keys', 'dashboard', 'observability'];
  for (let i = 0; i < order.length; i++) {
    if (order[i] === 'settings') continue;
    const id = _RAIL_ID[order[i]] || order[i];
    if (_tabEnabled(id)) return id;
  }
  return null;
}
function _logRefreshMs() { return S._dashboardRefreshMs > 0 ? S._dashboardRefreshMs : 5000; }

// One place starts the request/ops log refresh timer, so the pause state
// applies to both views and survives tab switches and view switches.
function startLogTimers() {
  if (S.logTimer) { clearInterval(S.logTimer); S.logTimer = null; }
  if (S.opsLogTimer) { clearInterval(S.opsLogTimer); S.opsLogTimer = null; }
  syncLogPauseButton();
  if (S.logPaused) return;
  if (S._logView === 'ops') S.opsLogTimer = setInterval(loadOpsLog, _logRefreshMs());
  else S.logTimer = setInterval(loadLogs, _logRefreshMs());
}

function syncLogPauseButton() {
  const btn = document.getElementById('logPauseBtn');
  if (!btn) return;
  btn.textContent = t(S.logPaused ? 'btn.resumeRefresh' : 'btn.pauseRefresh');
  btn.setAttribute('aria-pressed', S.logPaused ? 'true' : 'false');
  btn.classList.toggle('btn-primary', S.logPaused);
}

function toggleLogPause() {
  S.logPaused = !S.logPaused;
  const btn = document.getElementById('logPauseBtn');
  if (btn) {
    btn.classList.toggle('is-paused', S.logPaused);
    btn.setAttribute('aria-pressed', String(S.logPaused));
    btn.querySelector('.pause-icon')?.toggleAttribute('hidden', S.logPaused);
    btn.querySelector('.play-icon')?.toggleAttribute('hidden', !S.logPaused);
    btn.querySelector('.pause-text')?.toggleAttribute('hidden', S.logPaused);
    btn.querySelector('.play-text')?.toggleAttribute('hidden', !S.logPaused);
  }
  if (!S.logPaused) {
    if (S._logView === 'ops') loadOpsLog();
    else loadLogs();
  }
  startLogTimers();
}

// ===================== Init =====================
function initApp(prefetchedConfig) {
  initSearchableFilters();
  initDateRanges();
  // The routing panel lists the config's models, so it waits for the config
  // this call loads: on a deep link the tab's first activation ran before the
  // session existed and its fetch was refused.
  loadConfig(prefetchedConfig).then(() => {
    if (S.currentTab === 'routing') loadRouting();
    // A `#models/<id>` link can only be resolved once the config is here.
    _applyRoute();
  }).catch(() => { /* the models tab reports it */ });
  initUpdates();
  if (_tabEnabled('keys')) { loadKeys(); loadLogKeyLabels(); }
  api.get('/admin/api/internal-token').then(r => { S.internalToken = r.token; }).catch(() => {});
  api.get('/admin/api/metrics?seconds=1').then(data => {
    renderPersistence(data.persistence, data.lifetime_total_requests ?? data.total_requests);
  }).catch(() => {});
  stopTimers();
  if (S.currentTab === 'dashboard' && _tabEnabled('dashboard')) { loadMetrics(); S.dashboardTimer = (S._dashboardRefreshMs > 0 ? setInterval(loadMetrics, S._dashboardRefreshMs) : null); }
  if (S.currentTab === 'observability' && _tabEnabled('observability')) {
    if (S._logView === 'ops') { loadOpsLog(); }
    else { S.logOffset = 0; loadLogs(); }
    populateOpsLogFilters();
    startLogTimers();
  }
  if (S.currentTab === 'providers') { S.healthTimer = setInterval(applyProviderHealth, 30000); }
  if (S.currentTab === 'settings') { openSettings(); }
  if (location.hash === "#change-password") { goToTab('settings'); }
  if (_dumpRoute) { window.openDumpPage?.(_dumpRoute); }
}

/** Re-run the current tab's loader after a sign-in.

The first paint activates a tab before the session exists, so a deep link --
or the remembered `#shims` -- ran that tab's loader against a 401 and left an
empty view behind the login card.  `initApp` refreshes only the shell's own
data; re-activating the tab is the one path every tab already implements.
*/
function reactivateCurrentTab() {
  const el = document.querySelector('.tab[role="tab"].active');
  if (!el) return;
  const route = parseHash(location.hash);
  // A refresh keeps this tab's local route; a branding fallback starts bare.
  const hash = route.tab === el.dataset.tab ? buildHash(route) : undefined;
  activateTab(el, { push: false, hash });
}

// ===================== Tabs =====================

/** Paint the rail's mode / language buttons from the current state. */
function _syncRailPrefs() {
  paintThemeButton(document.getElementById('railModeBtn'));
  window.renderLoginForm?.();
  const lang = document.getElementById('railLangBtn');
  if (lang) {
    lang.textContent = S.currentLang === 'zh' ? '\u4E2D' : 'EN';
    lang.title = t('label.language');
  }
  // Settings has no entry in the tab list, so the gear in the foot is the only
  // thing that can show the panel is the current one.
  const settingsBtn = document.getElementById('railSettingsBtn');
  if (settingsBtn) settingsBtn.classList.toggle('is-active', S.currentTab === 'settings');
}

function toggleAppMode() {
  const state = S.currentMode || 'light';
  setMode(state === 'light' ? 'dark' : state === 'dark' ? 'system' : 'light');
  _syncRailPrefs();
}

function toggleAppLang() {
  setLang(S.currentLang === 'zh' ? 'en' : 'zh');
  _syncRailPrefs();
}

window.toggleAppMode = toggleAppMode;
window.toggleAppLang = toggleAppLang;
window._syncRailPrefs = _syncRailPrefs;

function activateTab(tab, opts = {}) {
  // Branding can turn a tab off, but the hash, Back/Forward and the keyboard
  // shortcuts can still name it.  Land on a tab that is on instead.
  if (tab && !_tabEnabled(tab.dataset.tab)) {
    const fallback = _firstEnabledTab();
    const target = fallback && document.querySelector(`.tab[data-tab="${fallback}"]`);
    if (!target) return;
    tab = target;
  }
  const prevId = S.currentTab;
  const allTabs = document.querySelectorAll('.tab[role="tab"]');
  allTabs.forEach(t => {
    t.classList.remove('active');
    t.setAttribute('aria-selected', 'false');
    t.setAttribute('tabindex', '-1');
  });
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  tab.classList.add('active');
  tab.setAttribute('aria-selected', 'true');
  tab.setAttribute('tabindex', '0');
  const id = tab.dataset.tab;
  document.getElementById('tab-' + id).classList.add('active');
  S.currentTab = id;
  // A tab is a new page: start at its top instead of carrying the previous
  // page's scroll offset into the new view.
  if (id !== prevId && typeof window.scrollTo === 'function') {
    window.scrollTo(0, 0);
  }
  syncTopbarTitle();
  window._syncRailPrefs?.();
  // The model panel belongs to the models tab; it does not follow the operator
  // to another tab.
  if (id !== 'models' && typeof window.closeModelDrawer === 'function') {
    window.closeModelDrawer();
  }
  localStorage.setItem('llm-rosetta-tab', id);
  // A dump page is an overlay on whichever tab is beneath it; a tab click
  // leaves it, and the #dump/<id> URL stays put while it is open.
  if (typeof window.closeDumpPage === 'function') window.closeDumpPage();
  if (!_dumpRoute) {
    // A user switch is a navigation step, so Back returns to where they were.
    // The initial paint and Back/Forward themselves replace instead of pushing.
    // `opts.hash` carries a route the caller already resolved (an id or
    // filters); a plain tab switch writes the bare tab and drops them.
    const hash = opts.hash || '#' + id;
    if (opts.push !== false && id !== prevId) {
      history.pushState({tab: id}, '', hash);
    } else {
      history.replaceState({tab: id}, '', hash);
    }
  }
  // The observability tab's real pages are its five views, so its URL names
  // one; a plain `#observability` gains the current view (#1521).
  if (id === 'observability' && !_dumpRoute && !parseHash(location.hash).id) {
    const view = S._logView || 'requests';
    try { history.replaceState({ tab: id }, '', '#observability/' + view); } catch { /* file:// */ }
  }
  stopTimers();
  if (id === 'dashboard' && _tabEnabled('dashboard')) { loadMetrics(); S.dashboardTimer = (S._dashboardRefreshMs > 0 ? setInterval(loadMetrics, S._dashboardRefreshMs) : null); }
  if (id === 'observability' && _tabEnabled('observability')) {
    const view = S._logView || 'requests';
    if (view === 'ops') { loadOpsLog(); }
    else if (view === 'dumps') { window.invalidateDumpCache?.(); window.renderDumps?.(); }
    else if (view === 'profiling') { window.loadProfilingStatus?.(); window.loadProfilingResults?.(); }
    else if (view === 'capture') { window.loadCaptureStatus?.(); window.loadCaptureResults?.(); }
    else {
      if (!S._keepLogOffset) S.logOffset = 0;
      S._keepLogOffset = false;
      loadLogs();
    }
    populateOpsLogFilters();
    startLogTimers();
  }
  // Entering the list is a fresh view: a switch flip pins the order only
  // while the operator stays on the page, so the sort runs again here.
  if (id === 'providers') applyProviderRoute(parseHash(location.hash));
  if (id === 'providers' || id === 'models') { loadConfig(); }
  if (id === 'shims' && _tabEnabled('shims')) { loadShimsPage(); }
  if (id === 'extensions' && _tabEnabled('extensions')) { loadExtensionsPage(); }
  if (id === 'routing') { loadRouting(); }
  if (id === 'providers') { S.healthTimer = setInterval(applyProviderHealth, 30000); }
  if (id === 'keys' && _tabEnabled('keys')) {
    loadKeys();
    // The connect panel is part of this page, always; a visit that left it
    // collapsed lands back on it collapsed.
    _applyOpen();
  }
  if (id === 'jobs' && _tabEnabled('jobs')) { window.startJobsBoard?.(); }
  if (id === 'settings') {
    setSettingsPane(localStorage.getItem(SETTINGS_PANE_KEY) || 'appearance');
    openSettings();
  }
}

// ---- Settings groups ----
// One pane at a time on the settings tab; the choice outlives the visit.
// 'shims' moved to its own page (#1526); a stored value for it falls back.
const SETTINGS_PANES = ['appearance', 'behavior', 'mcp', 'rateLimit', 'retention', 'security', 'about'];
const SETTINGS_PANE_KEY = 'llm-rosetta-settings-pane';

function setSettingsPane(name) {
  if (!SETTINGS_PANES.includes(name)) name = 'appearance';
  document.querySelectorAll('.settings-nav-btn').forEach(b => {
    const on = b.dataset.pane === name;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-selected', String(on));
    b.tabIndex = on ? 0 : -1;
  });
  document.querySelectorAll('#tab-settings .settings-pane').forEach(p => {
    p.classList.toggle('is-active', p.id === 'settingsPane-' + name);
  });
  // A stored pane that no longer exists (one moved to another page) would
  // otherwise leave the whole tab blank: no pane is active, and the nav shows
  // nothing selected either.  Fall back to the first pane rather than an
  // empty screen, whatever produced the stale value.
  if (!document.querySelector('#tab-settings .settings-pane.is-active')) {
    const first = document.querySelector('#tab-settings .settings-pane');
    if (first) {
      first.classList.add('is-active');
      name = first.id.replace('settingsPane-', '');
      document.querySelectorAll('.settings-nav-btn').forEach(b => {
        const on = b.dataset.pane === name;
        b.classList.toggle('is-active', on);
        b.setAttribute('aria-selected', String(on));
        b.tabIndex = on ? 0 : -1;
      });
    }
  }
  localStorage.setItem(SETTINGS_PANE_KEY, name);
}
window.setSettingsPane = setSettingsPane;

document.querySelectorAll('.settings-nav-btn').forEach(btn => {
  btn.addEventListener('keydown', e => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const list = [...document.querySelectorAll('.settings-nav-btn')];
    const i = list.indexOf(btn);
    const next = e.key === 'ArrowDown'
      ? list[(i + 1) % list.length]
      : list[(i - 1 + list.length) % list.length];
    e.preventDefault();
    setSettingsPane(next.dataset.pane);
    next.focus();
  });
});

document.querySelectorAll('.tab[role="tab"]').forEach(tab => {
  tab.addEventListener('click', () => activateTab(tab));
  tab.addEventListener('keydown', (e) => {
    const tabs = Array.from(document.querySelectorAll('.tab[role="tab"]'));
    const idx = tabs.indexOf(tab);
    let target = null;
    if (e.key === 'ArrowRight') target = tabs[(idx + 1) % tabs.length];
    else if (e.key === 'ArrowLeft') target = tabs[(idx - 1 + tabs.length) % tabs.length];
    else if (e.key === 'Home') target = tabs[0];
    else if (e.key === 'End') target = tabs[tabs.length - 1];
    if (target) { e.preventDefault(); target.focus(); activateTab(target); }
  });
});

// Hash routing: only an explicit #tab-name opens a tab other than the default.
// A bare /admin is the front door — it lands on the dashboard every time
// rather than resuming whatever the last session had open; #models and the
// like still deep-link.
// `#logs` was this tab's URL before the rail item was named after the page;
// parseHash maps it, so an old bookmark still lands on it.
const _hashTabId = _initialRoute.tab;
const _initialTab = document.querySelector(`.tab[data-tab="${_hashTabId}"]`) ? _hashTabId : 'dashboard';
const _savedTab = document.querySelector(`.tab[data-tab="${_initialTab}"]`);
// The first paint writes the route back in its canonical spelling: `buildHash`
// maps `#logs` to `#observability`, and an id or filter a deep link carried
// survives the activation instead of being replaced by the bare tab.
if (_savedTab) activateTab(_savedTab, {push: false, hash: buildHash(_initialRoute)});

/**
 * Apply the page the address bar names to what is on screen.
 *
 * Tabs own their own screens, so the shell only hands the route over: the
 * models tab opens or closes the drawer and restores its filters, the
 * observability tab shows the view.  Called on load, on Back/Forward and after
 * a tab is activated from the hash.
 */
function _applyRoute() {
  const route = parseHash(location.hash);
  const q = route.params.q || '';
  if (route.tab === 'models') window.applyModelRoute?.(route);
  else if (route.tab === 'observability') window.applyLogRoute?.(route.id);
  else if (route.tab === 'extensions') window.applyExtensionRoute?.(route.id);
  else if (route.tab === 'shims') window.applyShimsRoute?.(route.id);
  else if (route.tab === 'providers') applyProviderRoute(route);
  else if (route.tab === 'keys') {
    const el = document.getElementById('keySearch');
    if (el && el.value !== q) el.value = q;
    window.renderKeys?.();
  } else if (route.tab === 'routing') {
    const el = document.getElementById('routingModelSearch');
    if (el && el.value !== q) el.value = q;
    window.refreshRoutingList?.();
  }
}

/**
 * Rewrite the current route in place — the filters use this, so typing in a
 * search box updates the address bar without adding a history step.
 *
 * @param {{id?: string|null, params?: Record<string,string>}} patch
 *   `id: null` drops the id; an omitted key keeps what the bar already says.
 */
function writeRoute(patch) {
  const route = parseHash(location.hash);
  const id = patch && 'id' in patch ? (patch.id || '') : route.id;
  const params = { ...route.params, ...((patch && patch.params) || {}) };
  for (const [key, value] of Object.entries(params)) if (!value) delete params[key];
  const hash = buildHash({ tab: S.currentTab || route.tab, id, params });
  if (hash !== location.hash) {
    try { history.replaceState({ tab: S.currentTab }, '', hash); } catch { /* file:// */ }
  }
}
window.writeRoute = writeRoute;

window.addEventListener('popstate', () => {
  const route = parseHash(location.hash);
  if (route.tab === 'dump') { window.openDumpPage?.(route.id); return; }
  const tab = document.querySelector(`.tab[data-tab="${route.tab}"]`);
  if (tab && route.tab !== S.currentTab) {
    activateTab(tab, { push: false, hash: location.hash });
  }
  _applyRoute();
  window.closeDumpPage?.();
});

window.addEventListener('hashchange', () => {
  const route = parseHash(location.hash);
  if (route.tab === 'dump') window.openDumpPage?.(route.id);
  else window.closeDumpPage?.();
  _applyRoute();
});

window.applyRoute = _applyRoute;

// ── Keyboard navigation ──
//
// The rail is reachable by number: Alt+1..n matches the order on screen, and
// [ / ] step through it.  Shortcuts never fire while the operator is typing.
const TAB_ORDER = () => [...document.querySelectorAll('.sidebar .tab:not(#tabBtn-settings)')]
  .map(t => t.dataset.tab);

function _isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || el.isContentEditable;
}

function _stepTab(delta) {
  const order = TAB_ORDER();
  const i = order.indexOf(S.currentTab);
  const next = order[(i + delta + order.length) % order.length];
  if (next) window.goToTab(next);
}

document.addEventListener('keydown', (e) => {
  if (e.altKey && !e.ctrlKey && !e.metaKey && /^[1-9]$/.test(e.key)) {
    const next = TAB_ORDER()[Number(e.key) - 1];
    if (next) { e.preventDefault(); window.goToTab(next); }
    return;
  }
  if (_isTypingTarget(document.activeElement)) return;
  if (e.key === '[') { e.preventDefault(); _stepTab(-1); }
  else if (e.key === ']') { e.preventDefault(); _stepTab(1); }
  else if (e.key === '?') { e.preventDefault(); window.showShortcutHelp?.(); }
});

/** The shortcut sheet: what the panel answers to, in one place. */
function showShortcutHelp() {
  const existing = document.getElementById('shortcutHelp');
  if (existing) { existing.remove(); return; }
  const tabs = [...document.querySelectorAll('.sidebar .tab:not(#tabBtn-settings)')]
    .map((el, i) => `<tr><td><kbd>Alt</kbd>+<kbd>${i + 1}</kbd></td><td>${esc(el.querySelector('.tab-label')?.textContent || '')}</td></tr>`)
    .join('');
  const el = document.createElement('div');
  el.id = 'shortcutHelp';
  el.className = 'shortcut-help';
  el.innerHTML = `<div class="sh-panel" role="dialog" aria-modal="true">
      <h3>${t('shortcut.title')}</h3>
      <table>
        ${tabs}
        <tr><td><kbd>[</kbd> / <kbd>]</kbd></td><td>${t('shortcut.prevNext')}</td></tr>
        <tr><td><kbd>?</kbd></td><td>${t('shortcut.thisSheet')}</td></tr>
        <tr><td><kbd>Esc</kbd></td><td>${t('shortcut.closePanel')}</td></tr>
      </table>
    </div>`;
  el.addEventListener('click', (e) => { if (e.target === el) el.remove(); });
  document.body.appendChild(el);
}
window.showShortcutHelp = showShortcutHelp;

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape') document.getElementById('shortcutHelp')?.remove();
});

// Hints on the rail itself, so the shortcuts are discoverable.
document.querySelectorAll('.sidebar .tab:not(#tabBtn-settings)').forEach((el, i) => {
  const key = i < 9 ? `Alt+${i + 1}` : '';
  if (!key) return;
  const base = el.querySelector('.tab-label')?.textContent || '';
  el.title = base ? `${base} (${key})` : key;
});

function goToTab(tabId, callback) {
  if (tabId === 'logs') tabId = 'observability';
  const tab = document.querySelector('.tab[data-tab="' + tabId + '"]');
  if (tab) {
    activateTab(tab);
    if (callback) setTimeout(callback, 300);
  }
}
window.goToTab = goToTab;

function stopTimers() {
  if (S.dashboardTimer) { clearInterval(S.dashboardTimer); S.dashboardTimer = null; }
  if (S.logTimer) { clearInterval(S.logTimer); S.logTimer = null; }
  if (S.opsLogTimer) { clearInterval(S.opsLogTimer); S.opsLogTimer = null; }
  window.stopJobsTimer?.();
  if (S.healthTimer) { clearInterval(S.healthTimer); S.healthTimer = null; }
  stopRoutingTimer();
}

// Filter change handlers
document.getElementById('filterModel').addEventListener('change', () => { S.logOffset = 0; S.expandedLogRows.clear(); loadLogs(); });
document.getElementById('filterProvider').addEventListener('change', () => { S.logOffset = 0; S.expandedLogRows.clear(); loadLogs(); });
document.getElementById('filterStatus').addEventListener('change', () => { S.logOffset = 0; S.expandedLogRows.clear(); loadLogs(); });
document.getElementById('filterApiKey').addEventListener('change', () => { S.logOffset = 0; S.expandedLogRows.clear(); loadLogs(); });
document.getElementById('filterOpsEventType').addEventListener('change', () => { S.opsLogOffset = 0; S.expandedOpsLogRows.clear(); loadOpsLog(); });
document.getElementById('filterOpsSeverity').addEventListener('change', () => { S.opsLogOffset = 0; S.expandedOpsLogRows.clear(); loadOpsLog(); });
document.getElementById('filterOpsSource').addEventListener('change', () => { S.opsLogOffset = 0; S.expandedOpsLogRows.clear(); loadOpsLog(); });

document.querySelectorAll('.modal-overlay').forEach(m => bindScrimDismiss(m, closeModal));

// Close popups/modals on Escape key. Modal dialogs register their own
// handler in openModal (utils.js) when they open, so a picker or dropdown
// inside the dialog runs first and can consume the key.

// ===================== System Clock =====================
//
// One clock, two sources: the gateway's time (the label says so) and the
// browser's.  A click switches between them and the choice is remembered.  The
// offset comes from /health, so the server side is the gateway's real clock
// rather than the browser's time under a misleading label.
//
// The zone is a second toggle: the GMT offset by default, the IANA name
// (`Asia/Shanghai`) on a click, which tells two zones at the same offset
// apart.  A long name is trimmed by CSS so the rail's width does not change.
(function initClock() {
  const el = document.getElementById('systemClock');
  const labelEl = document.getElementById('clockLabel');
  const zoneEl = document.getElementById('clockZone');
  const KEY = 'llm-rosetta-clock';
  const ZONE_KEY = 'llm-rosetta-clock-zone';
  const state = { source: 'server', offsetMs: 0, offsetMin: null, zoneName: null, showName: false };
  try { if (localStorage.getItem(KEY) === 'local') state.source = 'local'; } catch { /* private window */ }
  try { state.showName = localStorage.getItem(ZONE_KEY) === 'name'; } catch { /* private window */ }

  /** `offsetMin` as `GMT+8` / `GMT-5` / `GMT+5:30`. */
  function offsetLabel(offsetMin) {
    const sign = offsetMin < 0 ? '-' : '+';
    const h = Math.floor(Math.abs(offsetMin) / 60);
    const m = Math.abs(offsetMin) % 60;
    return 'GMT' + sign + h + (m ? ':' + String(m).padStart(2, '0') : '');
  }

  /** `ms` shifted by `offsetMin`, rendered as a wall clock without the zone. */
  function fmtTime(ms, offsetMin) {
    return new Date(ms + offsetMin * 60000).toLocaleTimeString(undefined, { timeZone: 'UTC' });
  }

  function localZoneName() {
    try { return Intl.DateTimeFormat().resolvedOptions().timeZone || null; } catch { return null; }
  }

  function updateLabel() {
    if (!labelEl) return;
    // Without a server reading the clock falls back to the browser's, and the
    // label has to say so.
    const local = state.source === 'local' || state.offsetMin == null;
    labelEl.textContent = t(local ? 'label.localTime' : 'label.systemTime');
  }

  function tick() {
    if (!el) return;
    const local = state.source === 'local' || state.offsetMin == null;
    const offsetMin = local ? -new Date().getTimezoneOffset() : state.offsetMin;
    const ms = local ? Date.now() : Date.now() + state.offsetMs;
    el.textContent = fmtTime(ms, offsetMin);
    if (!zoneEl) return;
    const name = local ? localZoneName() : state.zoneName;
    zoneEl.textContent = state.showName && name ? name : offsetLabel(offsetMin);
    // The hint stays in the tooltip; the full name joins it only when the
    // visible text is the trimmed one.
    zoneEl.title = t('hint.clockZone') + (name && name !== zoneEl.textContent ? ' ' + name : '');
  }

  window.toggleClockSource = () => {
    state.source = state.source === 'local' ? 'server' : 'local';
    try { localStorage.setItem(KEY, state.source); } catch { /* private window */ }
    updateLabel();
    tick();
  };
  window.toggleClockZone = () => {
    state.showName = !state.showName;
    try { localStorage.setItem(ZONE_KEY, state.showName ? 'name' : 'offset'); } catch { /* private window */ }
    tick();
  };
  window.updateClockLabel = () => { updateLabel(); tick(); };

  fetch('/health').then(r => r.json()).then(d => {
    if (typeof d.server_time !== 'number') return;
    state.offsetMs = d.server_time - Date.now();
    // Missing offset is absent, not UTC: `0` would label the browser's own
    // time as the gateway's in the gateway's zone.
    state.offsetMin = typeof d.server_tz_offset_minutes === 'number' ? d.server_tz_offset_minutes : null;
    state.zoneName = typeof d.server_tz_name === 'string' && d.server_tz_name ? d.server_tz_name : null;
    updateLabel();
    tick();
  }).catch(() => { /* keep the browser clock */ });

  updateLabel();
  tick();
  setInterval(tick, 1000);
})();

// ===================== Branding =====================
(function applyBranding() {
  const b = window.__branding; if (!b) return;
  const _icons = {
    github:'<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M12 .3a12 12 0 0 0-3.8 23.38c.6.12.83-.26.83-.57L9 20.86c-3.37.73-4.08-1.63-4.08-1.63-.55-1.4-1.34-1.77-1.34-1.77-1.1-.75.08-.73.08-.73 1.21.08 1.85 1.24 1.85 1.24 1.08 1.85 2.83 1.32 3.52 1 .1-.78.42-1.32.76-1.62-2.69-.3-5.52-1.34-5.52-5.98 0-1.32.47-2.4 1.24-3.24-.12-.3-.54-1.54.12-3.2 0 0 1.01-.33 3.3 1.24a11.5 11.5 0 0 1 6.02 0c2.3-1.57 3.3-1.24 3.3-1.24.66 1.66.24 2.9.12 3.2a4.65 4.65 0 0 1 1.24 3.24c0 4.65-2.83 5.67-5.53 5.97.43.37.82 1.1.82 2.22l-.01 3.29c0 .31.22.69.83.57A12 12 0 0 0 12 .3"/></svg>',
    pypi:'<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M14.25.18l.9.2.73.26.59.3.45.32.34.34.25.34.16.33.1.3.04.26.02.2-.01.13V8.5l-.05.63-.13.55-.21.46-.26.38-.3.31-.33.25-.35.19-.35.14-.33.1-.3.07-.26.04-.21.02H8.77l-.69.05-.59.14-.5.22-.41.27-.33.32-.27.35-.2.36-.15.37-.1.35-.07.32-.04.27-.02.21v3.06H3.17l-.21-.03-.28-.07-.32-.12-.35-.18-.36-.26-.36-.36-.35-.46-.32-.59-.28-.73-.21-.88-.14-1.05-.05-1.23.06-1.22.16-1.04.24-.87.32-.71.36-.57.4-.44.42-.33.42-.24.4-.16.36-.1.32-.05.24-.01h.16l.06.01h8.16v-.83H6.18l-.01-2.75-.02-.37.05-.34.11-.31.17-.28.25-.26.31-.23.38-.2.44-.18.51-.15.58-.12.64-.1.71-.06.77-.04.84-.02 1.27.05zm-6.3 1.98l-.23.33-.08.41.08.41.23.34.33.22.41.09.41-.09.33-.22.23-.34.08-.41-.08-.41-.23-.33-.33-.22-.41-.09-.41.09zm13.09 3.95l.28.06.32.12.35.18.36.27.36.35.35.47.32.59.28.73.21.88.14 1.04.05 1.23-.06 1.23-.16 1.04-.24.86-.32.71-.36.57-.4.45-.42.33-.42.24-.4.16-.36.09-.32.05-.24.02-.16-.01h-8.22v.82h5.84l.01 2.76.02.36-.05.34-.11.31-.17.29-.25.25-.31.24-.38.2-.44.17-.51.15-.58.13-.64.09-.71.07-.77.04-.84.01-1.27-.04-1.07-.14-.9-.2-.73-.25-.59-.3-.45-.33-.34-.34-.25-.34-.16-.33-.1-.3-.04-.25-.02-.2.01-.13v-5.34l.05-.64.13-.54.21-.46.26-.38.3-.32.33-.24.35-.2.35-.14.33-.1.3-.06.26-.04.21-.02.13-.01h5.84l.69-.05.59-.14.5-.21.41-.28.33-.32.27-.35.2-.36.15-.36.1-.35.07-.32.04-.28.02-.21V6.07h2.09l.14.01zm-6.47 14.25l-.23.33-.08.41.08.41.23.33.33.23.41.08.41-.08.33-.23.23-.33.08-.41-.08-.41-.23-.33-.33-.23-.41-.08-.41.08z"/></svg>',
    docker:'<svg viewBox="0 0 24 24" width="14" height="14" fill="currentColor"><path d="M13.983 11.078h2.119a.186.186 0 00.186-.185V9.006a.186.186 0 00-.186-.186h-2.119a.185.185 0 00-.185.185v1.888c0 .102.083.185.185.185m-2.954-5.43h2.118a.186.186 0 00.186-.186V3.574a.186.186 0 00-.186-.185h-2.118a.185.185 0 00-.185.185v1.888c0 .102.082.185.185.185m0 2.716h2.118a.187.187 0 00.186-.186V6.29a.186.186 0 00-.186-.185h-2.118a.185.185 0 00-.185.185v1.887c0 .102.082.185.185.186m-2.93 0h2.12a.186.186 0 00.184-.186V6.29a.185.185 0 00-.185-.185H8.1a.185.185 0 00-.185.185v1.887c0 .102.083.185.185.186m-2.964 0h2.119a.186.186 0 00.185-.186V6.29a.185.185 0 00-.185-.185H5.136a.186.186 0 00-.186.185v1.887c0 .102.084.185.186.186m5.893 2.715h2.118a.186.186 0 00.186-.185V9.006a.186.186 0 00-.186-.186h-2.118a.185.185 0 00-.185.185v1.888c0 .102.082.185.185.185m-2.93 0h2.12a.185.185 0 00.184-.185V9.006a.185.185 0 00-.184-.186h-2.12a.185.185 0 00-.184.185v1.888c0 .102.083.185.185.185m-2.964 0h2.119a.185.185 0 00.185-.185V9.006a.185.185 0 00-.184-.186h-2.12a.186.186 0 00-.186.186v1.887c0 .102.084.185.186.185m-2.92 0h2.12a.185.185 0 00.184-.185V9.006a.185.185 0 00-.184-.186h-2.12a.185.185 0 00-.184.185v1.888c0 .102.082.185.185.185M23.763 9.89c-.065-.051-.672-.51-1.954-.51-.338.001-.676.03-1.01.087-.248-1.7-1.653-2.53-1.716-2.566l-.344-.199-.226.327c-.284.438-.49.922-.612 1.43-.23.97-.09 1.882.403 2.661-.595.332-1.55.413-1.744.42H.751a.751.751 0 00-.75.748 11.376 11.376 0 00.692 4.062c.545 1.428 1.355 2.48 2.41 3.124 1.18.723 3.1 1.137 5.275 1.137.983.003 1.963-.086 2.93-.266a12.248 12.248 0 003.823-1.389c.98-.567 1.86-1.288 2.61-2.136 1.252-1.418 1.998-2.997 2.553-4.4h.221c1.372 0 2.215-.549 2.68-1.009.309-.293.55-.65.707-1.046l.098-.288Z"/></svg>',
    docs:'<svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/></svg>'
  };
  function _esc(s) { const d = document.createElement('div'); d.textContent = s; return d.innerHTML; }
  // Header: update the two text nodes so the stone mark keeps its seat.
  const h1 = document.getElementById('brandTitle');
  const brandName = document.getElementById('brandName');
  const brandSub = document.getElementById('brandSubtitle');
  if (h1 && (b.title || b.subtitle)) {
    if (brandName && brandSub) {
      brandName.textContent = b.title || 'llm-rosetta';
      brandSub.textContent = b.subtitle || t('brand.admin');
      // Branding owns this text; a later language switch must not replace it.
      brandSub.removeAttribute('data-i18n');
    } else {
      h1.innerHTML = _esc(b.title || 'llm-rosetta') + ' <span>' + esc(b.subtitle || t('brand.admin')) + '</span>';
    }
  }
  // Login
  const h2 = document.getElementById('brandLoginTitle');
  if (h2 && b.title) {
    h2.innerHTML = '<strong>' + _esc(b.title) + '</strong> <span style="font-weight:400;color:var(--text-dim)">' + _esc(b.subtitle || t('brand.subtitle')) + '</span>';
  }
  // Settings footer — project name
  const fn = document.getElementById('brandFooterName');
  if (fn && b.title) fn.textContent = b.title;
  // Settings footer — version
  if (b.version) {
    const sv = document.getElementById('settingsVersion');
    if (sv) sv.textContent = 'v' + b.version;
  }
  // Settings footer — links
  if (b.links) {
    const fl = document.getElementById('brandFooterLinks');
    if (fl) {
      fl.innerHTML = b.links.map(function(lk) {
        const ico = lk.icon && _icons[lk.icon] ? _icons[lk.icon] + ' ' : '';
        return '<a href="' + _esc(lk.url) + '" target="_blank" rel="noopener" class="about-link">' + ico + _esc(lk.label) + '</a>';
      }).join('');
    }
  }
  // Attribution
  if (b.attribution) {
    const fn2 = document.getElementById('brandFooterName');
    if (fn2) {
      const attr = document.createElement('div');
      attr.style.cssText = 'font-size:11px;color:var(--text-dim);margin-top:4px';
      attr.textContent = b.attribution;
      fn2.parentNode.insertBefore(attr, fn2.nextSibling);
    }
  }
  // Redirect away from disabled tabs
  if (b.disabled_tabs && !_tabEnabled(S.currentTab)) {
    const first = _firstEnabledTab();
    if (first) S.currentTab = first;
    localStorage.setItem('llm-rosetta-tab', S.currentTab);
  }
})();

// Pointer vs keyboard focus modality: the global :focus-visible ring is for
// keyboard navigation, but Chromium matches it on a text input clicked with
// the mouse too (the input needs its caret).  Mark pointer focus so that ring
// is suppressed until the next key press (see base.css).
document.addEventListener('pointerdown', () => {
  document.documentElement.classList.add('pointer-focus');
}, true);
document.addEventListener('keydown', () => {
  document.documentElement.classList.remove('pointer-focus');
}, true);

// Global click handler for the row dropdowns — close on outside click.  The
// toggles and the menus themselves are excluded so the click that opens a
// menu, or lands inside it, does not immediately close it again.  A toggle is
// recognised by `aria-haspopup="true"`, the property that says it opens a
// surface: any button can be a menu anchor without carrying a class of its
// own (#1535).
document.addEventListener('click', function(e) {
  if (e.target.closest('.more-menu') || e.target.closest('.test-menu')
      || e.target.closest('.search-select') || e.target.closest('.date-range')
      || e.target.closest('.menu-filter-input')
      || e.target.closest('[aria-haspopup="true"]') || e.target.closest('.btn-caret')
      || e.target.closest('.provider-multi-btn') || e.target.closest('#fetchProviderBtn')
      || e.target.closest('.provider-picker-btn')
      || e.target.closest('#modelProviderBtn') || e.target.closest('#logProviderBtn')
      || e.target.closest('.cap-menu-toggle')) return;
  closeMenus();
});

// Scrollbars fade while idle: mark the element that just moved (the root for
// page scroll), then drop the mark after a short quiet period.  Capture phase
// catches inner scroll containers too, since their scroll events do not bubble.
const _scrollIdleTimers = new WeakMap();
const _SCROLLBAR_IDLE_MS = 800;
function _markScrolling(el) {
  if (!el || el.nodeType !== 1) return;
  el.classList.add('is-scrolling');
  const timer = _scrollIdleTimers.get(el);
  if (timer) clearTimeout(timer);
  _scrollIdleTimers.set(el, setTimeout(() => {
    el.classList.remove('is-scrolling');
    _scrollIdleTimers.delete(el);
  }, _SCROLLBAR_IDLE_MS));
}
window.addEventListener('scroll', (e) => {
  const target = e.target;
  _markScrolling(
    target === document || target === window ? document.documentElement : target
  );
}, true);
// The menus are position:fixed, so close them on scroll rather than let them
// drift away from the row they belong to.  Capture phase: the table has its
// own scroll container, whose scroll events do not bubble.
window.addEventListener('scroll', (e) => {
  // A menu long enough to scroll (a provider roster) scrolls itself; that is
  // not the page moving under the menu, so it must not close it.
  const t = e.target;
  if (t && t.nodeType === 1 && t.closest
      && (t.closest('.more-menu') || t.closest('.search-select-menu')
          || t.closest('.date-range-menu'))) return;
  closeMenus();
}, true);

// ===================== Seg-control keyboard navigation =====================
// Groups whose items are pseudo-radios (role="radio" on a div/label) have no
// native keyboard activation: Enter and Space do nothing, and Space would
// otherwise scroll the page.  Groups whose items are real <input type=radio>
// return index -1 here, so their native arrow/Space behaviour is untouched and
// only the change handler in the owning module has to keep the styled state in
// sync.
document.querySelectorAll('.seg-control[role="radiogroup"]').forEach(group => {
  group.addEventListener('keydown', (e) => {
    const items = Array.from(group.querySelectorAll('[role="radio"]'));
    const idx = items.indexOf(e.target);
    if (idx < 0) return;
    if (isSegActivationKey(e.key)) {
      e.preventDefault();
      e.target.click();
      return;
    }
    const next = segKeyTargetIndex(items.length, idx, e.key);
    if (next >= 0) {
      e.preventDefault();
      items[next].focus();
      items[next].click();
    }
  });
});

// ===================== Modal focus trap =====================
// Dialogs trap their own Tab (see core/dialog.js): the trap has to know that
// the panel itself can hold focus, which a listener per overlay could not.
// The settings popup is not a modal and keeps its own wrap.
document.querySelectorAll('.settings-popup').forEach(overlay => {
  overlay.addEventListener('keydown', (e) => {
    if (e.key !== 'Tab') return;
    const focusable = overlay.querySelectorAll('button, [href], input:not([type="hidden"]), select, textarea, [tabindex]:not([tabindex="-1"])');
    if (!focusable.length) return;
    const first = focusable[0], last = focusable[focusable.length - 1];
    if (e.shiftKey) { if (document.activeElement === first) { e.preventDefault(); last.focus(); } }
    else { if (document.activeElement === last) { e.preventDefault(); first.focus(); } }
  });
});


// ===================== Smart hint popup positioning =====================
document.addEventListener('mouseenter', (e) => {
  // The capture listener also fires when the pointer enters the document
  // itself, and that target has no closest().
  const icon = e.target instanceof Element ? e.target.closest('.hint-icon') : null;
  if (!icon) return;
  const popup = icon.querySelector('.hint-popup');
  if (!popup) return;
  const rect = icon.getBoundingClientRect();
  const pw = 280;
  // Vertical: prefer above, fall back to below
  popup.style.display = 'block';
  const actualH = popup.offsetHeight;
  const spaceAbove = rect.top;
  const spaceBelow = window.innerHeight - rect.bottom;
  let top;
  if (spaceAbove >= actualH + 8) {
    top = rect.top - actualH - 6;
  } else {
    top = rect.bottom + 6;
  }
  // Horizontal: center on icon, clamp to viewport
  let left = rect.left + rect.width / 2 - pw / 2;
  left = Math.max(8, Math.min(left, window.innerWidth - pw - 8));
  popup.style.top = top + 'px';
  popup.style.left = left + 'px';
  popup.classList.add('hint-visible');
}, true);

document.addEventListener('mouseleave', (e) => {
  // Same guard as the enter path: leaving the document makes it the target.
  const icon = e.target instanceof Element ? e.target.closest('.hint-icon') : null;
  if (!icon) return;
  const popup = icon.querySelector('.hint-popup');
  if (!popup) return;
  // Small delay to allow mouse to move to popup
  setTimeout(() => {
    if (!icon.matches(':hover') && !popup.matches(':hover')) {
      popup.classList.remove('hint-visible');
      popup.style.display = 'none';
    }
  }, 100);
}, true);

// Also hide when mouse leaves popup itself
document.addEventListener('mouseleave', (e) => {
  if (!e.target.classList?.contains('hint-popup')) return;
  const icon = e.target.closest('.hint-icon');
  setTimeout(() => {
    if (!icon?.matches(':hover') && !e.target.matches(':hover')) {
      e.target.classList.remove('hint-visible');
      e.target.style.display = 'none';
    }
  }, 100);
}, true);

// ===================== Scroll affordances =====================
// Tabs and segmented filters hide their scrollbars. Toggle the fade class
// only while an element actually overflows, so a bar that fits its options
// is never dimmed. Content changes at runtime (model types, usage windows,
// a newly revealed tab), hence the observers rather than a single call.
let _overflowTimer = 0;

function updateOverflowHints() {
  document.querySelectorAll('.tabs, .seg-control').forEach((el) => {
    el.classList.toggle('is-scrollable', el.scrollWidth > el.clientWidth + 1);
  });
}

function _scheduleOverflowHints() {
  clearTimeout(_overflowTimer);
  _overflowTimer = setTimeout(updateOverflowHints, 50);
}

window.addEventListener('resize', _scheduleOverflowHints);
new MutationObserver(_scheduleOverflowHints).observe(document.body, {
  subtree: true,
  childList: true,
  attributes: true,
  attributeFilter: ['class', 'style'],
});
_scheduleOverflowHints();

// ===================== Sortable header keyboard access =====================
// Sortable columns are <th class="sortable" onclick=…>, which a keyboard
// cannot reach.  wireSortableHeaders() makes them tab stops and lets Enter or
// Space run the same click handler; a renderer that builds a header row after
// startup calls it on the new subtree.
wireSortableHeaders();

// Browser form-history suggestions are off for every free-text field, not
// only the typed search boxes: the panel builds fields in static markup and
// per-tab templates rather than through one input component.
disableFormHistory();
new MutationObserver((mutations) => {
  for (const mutation of mutations) {
    for (const node of mutation.addedNodes) {
      if (node.nodeType === 1) disableFormHistory(node);
    }
  }
}).observe(document.body, { childList: true, subtree: true });

// ===================== Start =====================
initLogoPicker();
initLogoPicker('logoPickerDark', 'provLogoDark');
initTypePicker();
// The scheme picker is built from the registry the server injected, so a new
// theme needs no HTML change; a theme without a `scheme.<name>` translation
// keeps the registry's own label.  The fallback keeps the panel styled when a
// theme file does not load.
const _schemeLabel = (name, label) => {
  const key = 'scheme.' + name;
  const text = t(key);
  return text === key ? label : text;
};
const _schemeSelect = document.getElementById('settingsSchemeSelect');
populateSchemeSelect(_schemeSelect, _schemeLabel);
initSchemePicker(_schemeSelect, _schemeLabel);
installThemeFallback();
setLang(S.currentLang);
syncTopbarTitle();
checkAuthAndInit();

Object.assign(window, { initApp, reactivateCurrentTab, stopTimers, toggleLogPause, startLogTimers });
