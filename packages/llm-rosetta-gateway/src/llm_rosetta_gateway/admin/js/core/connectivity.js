/**
 * connectivity.js — the Connectivity settings pane.
 *
 * Reads GET /admin/api/connectivity for the live exposure status, the stored
 * section (token omitted) and the refusal reasons; saves through
 * PUT /admin/api/config/connectivity; starts and stops the live exposure
 * without a config change.  The server enforces every rule, including the
 * strong admin password required before exposure can be enabled.
 */

import { api, showToast } from './utils.js';
import { t } from './i18n.js';

let _view = null;

function _el(id) {
  return document.getElementById(id);
}

function _val(id) {
  return _el(id)?.value ?? '';
}

function _num(val) {
  const n = Number(val);
  return val !== '' && Number.isFinite(n) ? n : null;
}

function _optionsFor(provider, storedOptions, tokenSet, storedProvider) {
  const opts = storedProvider && storedProvider === provider && storedOptions
    ? { ...storedOptions }
    : {};
  delete opts.token;
  delete opts.token_file;
  if (provider === 'cloudflare_quick' || provider === 'cloudflare_auth') {
    const binary = _val('connectivityBinary').trim();
    if (binary) opts.binary = binary;
    else delete opts.binary;
    const timeout = _num(_val('connectivityTimeout'));
    if (timeout !== null) opts.timeout = timeout;
    else delete opts.timeout;
    const proxy = _val('connectivityProxy').trim();
    if (proxy) opts.proxy = proxy;
    else delete opts.proxy;
  }
  if (provider === 'cloudflare_auth') {
    const hostname = _val('connectivityHostname').trim();
    if (hostname) opts.hostname = hostname;
    else delete opts.hostname;
    const tokenFile = _val('connectivityTokenFile').trim();
    const token = _val('connectivityToken').trim();
    if (token) opts.token = token;
    else if (tokenFile) opts.token_file = tokenFile;
    else if (tokenSet) { /* the server keeps the stored token */ }
  }
  if (provider === 'reverse_tunnel') {
    const host = _val('connectivityListenHost').trim();
    if (host) opts.listen_host = host;
    else delete opts.listen_host;
    const port = _num(_val('connectivityListenPort'));
    if (port !== null) opts.listen_port = port;
    else delete opts.listen_port;
    const origin = _val('connectivityPublicOrigin').trim();
    if (origin) opts.public_origin = origin;
    else delete opts.public_origin;
  }
  return opts;
}

/**
 * Paint the labels built from translated strings and the cached view: the
 * status badge, whose key follows the live state so a later `applyI18n()`
 * translates the current state instead of the markup's default, and the
 * binary hint, whose text carries the resolved path and so cannot be a
 * `data-i18n-placeholder`.  Called from `_paint()` and on a language change.
 */
function _paintLabels() {
  const view = _view;
  if (!view) return;
  const status = view.status || {};
  const key = 'connectivity.status.' + (status.status || 'disabled');
  const badge = _el('connectivityStatusBadge');
  if (badge) {
    badge.dataset.i18n = key;
    badge.textContent = t(key);
    const tag = badge.closest('.connectivity-state');
    if (tag) tag.dataset.state = status.status || 'disabled';
  }
  const binaryInput = _el('connectivityBinary');
  if (binaryInput) {
    binaryInput.placeholder = view.cloudflared
      ? t('placeholder.connectivityBinaryResolved', { path: view.cloudflared })
      : t('placeholder.connectivityBinary');
  }
}

function _paint() {
  const view = _view;
  if (!view) return;
  const status = view.status || {};
  const cfg = view.connectivity || { provider: 'none', fallback: false, options: {} };
  const opts = cfg.options || {};
  _paintLabels();
  const providerName = _el('connectivityStatusProvider');
  if (providerName) providerName.textContent = status.provider || cfg.provider || 'none';
  const originRow = _el('connectivityOriginRow');
  const originVal = _el('connectivityOriginValue');
  if (originRow && originVal) {
    originVal.textContent = status.origin || '—';
    originRow.hidden = !status.origin;
  }
  const errRow = _el('connectivityErrorRow');
  const errVal = _el('connectivityErrorValue');
  if (errRow && errVal) {
    errVal.textContent = status.error || '';
    errRow.hidden = !status.error;
  }
  const sel = _el('connectivityProvider');
  if (sel) {
    const providers = view.providers || ['none'];
    sel.textContent = '';
    for (const name of providers) {
      const option = document.createElement('option');
      option.value = name;
      option.textContent = name;
      sel.append(option);
    }
    if (!providers.includes(cfg.provider)) sel.append(new Option(cfg.provider, cfg.provider));
    sel.value = cfg.provider || 'none';
  }
  const fb = _el('connectivityFallback');
  if (fb) fb.checked = !!cfg.fallback;
  const set = (id, value) => {
    const el = _el(id);
    if (el) el.value = value == null ? '' : String(value);
  };
  set('connectivityBinary', opts.binary);
  set('connectivityTimeout', opts.timeout);
  set('connectivityProxy', opts.proxy);
  set('connectivityHostname', opts.hostname);
  set('connectivityTokenFile', opts.token_file);
  set('connectivityToken', '');
  set('connectivityListenHost', opts.listen_host || '127.0.0.1');
  set('connectivityListenPort', opts.listen_port);
  set('connectivityPublicOrigin', opts.public_origin);
  _syncProviderFields();
  const pwErr = _el('connectivityPasswordError');
  if (pwErr) {
    pwErr.textContent = view.password_error || '';
    pwErr.hidden = !view.password_error;
  }
  const refusal = _el('connectivityRefusal');
  if (refusal) {
    refusal.textContent = view.refusal || '';
    refusal.hidden = !view.refusal;
  }
  const cfPath = _el('cloudflaredPath');
  if (cfPath) cfPath.textContent = view.cloudflared || '—';
  const cfVersion = _el('cloudflaredVersion');
  if (cfVersion) {
    cfVersion.textContent = view.cloudflared_version || '';
  }
  const cfBadge = document.querySelector('.scope-badge.connectivity-cloudflared');
  const cfBadgeText = _el('cloudflaredBadgeText');
  const cfHint = _el('cloudflaredHint');
  const update = !!view.cloudflared_update_available;
  const supported = view.cloudflared_supported !== false;
  let state = 'missing';
  if (view.cloudflared && update) state = 'update';
  else if (view.cloudflared) state = 'ready';
  if (cfBadge && cfBadgeText) {
    cfBadge.classList.toggle('ok', state === 'ready' && supported);
    cfBadge.classList.toggle('warn', (state !== 'ready' || !supported));
    const labelKey = !supported
      ? 'connectivity.badge.unsupported'
      : state === 'ready'
        ? 'connectivity.badge.ready'
        : state === 'update'
          ? 'connectivity.badge.update'
          : 'connectivity.badge.missing';
    cfBadgeText.setAttribute('data-i18n', labelKey);
    cfBadgeText.textContent = t(labelKey);
    cfBadge.title = view.cloudflared_error || '';
  }
  if (cfHint) {
    cfHint.title = view.cloudflared_error || '';
    if (!supported) {
      cfHint.textContent = t('hint.cloudflaredUnsupported');
    } else if (state === 'ready') {
      cfHint.textContent = t('hint.cloudflaredReady', {version: view.cloudflared_version || view.cloudflared_pinned});
    } else if (state === 'update') {
      cfHint.textContent = t('hint.cloudflaredUpdate', {
        current: view.cloudflared_version || '?',
        version: view.cloudflared_pinned,
      });
    } else {
      cfHint.textContent = t('hint.cloudflaredMissing', {version: view.cloudflared_pinned});
    }
  }
  const cfError = _el('cloudflaredError');
  if (cfError) {
    cfError.textContent = '';
    cfError.hidden = true;
  }
  const errorBox = _el('connectivityError');
  if (errorBox) errorBox.textContent = '';
  _syncButtons();
}

function _syncProviderFields() {
  const provider = _val('connectivityProvider');
  const cf = _el('connectivityCloudflareFields');
  const auth = _el('connectivityAuthFields');
  const rev = _el('connectivityReverseFields');
  const isCf = provider === 'cloudflare_quick' || provider === 'cloudflare_auth';
  if (cf) cf.hidden = !isCf;
  if (auth) auth.hidden = provider !== 'cloudflare_auth';
  if (rev) rev.hidden = provider !== 'reverse_tunnel';
}

function _syncButtons() {
  const provider = _val('connectivityProvider');
  const blocking = !!(_view && (_view.refusal || _view.password_error));
  const enabling = provider !== 'none';
  const savedProvider = _view?.connectivity?.provider || 'none';
  const save = _el('connectivitySaveBtn');
  const start = _el('connectivityStartBtn');
  const stop = _el('connectivityStopBtn');
  if (save) save.disabled = !_view || (enabling && blocking);
  if (start) start.disabled = !_view || savedProvider === 'none' || blocking;
  if (stop) stop.disabled = !_view || _view.status?.status !== 'active';
  const install = _el('cloudflaredInstallBtn');
  if (install) {
    const supported = !!_view && _view.cloudflared_supported !== false;
    const update = !!(_view && _view.cloudflared_update_available);
    const present = !!(_view && _view.cloudflared) && !update;
    install.hidden = !_view || !supported || present;
    install.disabled = !_view || !supported;
    install.textContent = update
      ? t('btn.updateCloudflared')
      : t('btn.installCloudflared');
  }
}

/** Paint the pane from the last loaded view. */
function renderConnectivity() {
  loadConnectivityView();
}

/** Fetch the exposure view and paint the pane. */
async function loadConnectivityView() {
  try {
    _view = await api.get('/admin/api/connectivity');
    _paint();
  } catch (e) {
    const box = _el('connectivityError');
    if (box) box.textContent = String(e.message || e);
  }
}

function _showError(message) {
  const box = _el('connectivityError');
  if (box) box.textContent = message || '';
  if (message) showToast(message, 'error');
}

async function _refreshAfterError(e) {
  await loadConnectivityView();
  _showError(String(e.message || e));
}

async function saveConnectivity() {
  const provider = _val('connectivityProvider');
  const stored = (_view && _view.connectivity && _view.connectivity.options) || {};
  const storedProvider = (_view && _view.connectivity && _view.connectivity.provider) || 'none';
  const tokenSet = !!(_view && _view.token_set);
  const body = {
    provider,
    fallback: !!(_el('connectivityFallback')?.checked),
    options: provider === 'none' ? {} : _optionsFor(provider, stored, tokenSet, storedProvider),
  };
  try {
    _view = await api.put('/admin/api/config/connectivity', body);
    _paint();
    await window.loadConfig?.();
    showToast(t('toast.connectivitySaved'));
  } catch (e) {
    await _refreshAfterError(e);
  }
}

async function startConnectivity() {
  try {
    _view = await api.post('/admin/api/connectivity/start');
    _paint();
    showToast(t('toast.connectivityStarted'));
  } catch (e) {
    await _refreshAfterError(e);
  }
}

async function stopConnectivity() {
  try {
    _view = await api.post('/admin/api/connectivity/stop');
    _paint();
    showToast(t('toast.connectivityStopped'));
  } catch (e) {
    await _refreshAfterError(e);
  }
}

async function installCloudflared() {
  const btn = _el('cloudflaredInstallBtn');
  const label = btn ? btn.textContent : '';
  if (btn) {
    btn.disabled = true;
    btn.textContent = t('toast.installingCloudflared');
  }
  try {
    _view = await api.post('/admin/api/connectivity/install-cloudflared');
    _paint();
    showToast(t('toast.cloudflaredInstalled', {
      version: (_view.installed && _view.installed.version) || 'cloudflared',
    }));
  } catch (e) {
    _showError(String(e.message || e));
    if (btn) {
      btn.textContent = label;
      btn.disabled = false;
    }
  }
}

function onConnectivityProviderChange() {
  _syncProviderFields();
  _syncButtons();
}

Object.assign(window, {
  renderConnectivity,
  loadConnectivityView,
  repaintConnectivityLabels: _paintLabels,
  saveConnectivity,
  startConnectivity,
  stopConnectivity,
  installCloudflared,
  onConnectivityProviderChange,
});
