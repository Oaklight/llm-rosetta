/**
 * providers.js — Provider management module for the admin panel.
 *
 * Handles provider CRUD, provider modal, multi-key management,
 * provider filtering/view toggling, server settings, network
 * diagnostics, and config loading.
 */

import { S, _CAP_ICONS, populateCapIcons } from '../core/state.js';
import { optimisticToggle } from '../core/optimistic-toggle.js';
import { t, capLabel, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, showToast, showToastHtml, closeModal, openModal, esc, copyText, confirmDialog, isFreeEntry, freeEntryLabel, providerTypeName, withBusyButton, syncEnabledLabel, flashTarget } from '../core/utils.js';
import {
  safeLinkUrl, parseRecord, credentialSource, credentialNeedsKey,
  formatCredentialExpiry, formatCountdown, shortAccount,
  credentialLoadedFor, credentialSaveFields, shortCredential,
  credentialSourceId, credentialUiSource, availableCredentialSources,
  credentialFallbackSource, credentialSourceFields, credentialNeedsAttention,
  profileSaveWarnings,
} from '../core/credential.js';
import { initLogoPicker, setLogoPickerValue, getLogoPickerValue } from '../components/logo-picker.js';
import { logoMarkup } from '../components/provider-logo.js';
import { loadingRowHtml, loadingStateHtml } from '../core/loading-state.js';
import { setTypeTree, getSelectedValue, onTypeSelect, createTypePicker } from '../components/type-picker.js';
import { presetShimFor, initialManual, faceOrigin, afterPresetChange } from '../core/face-origin.js';
import { buildPresetTypeModel, buildLlmFaceTypeModel, buildEndpointTypeModel, endpointChoiceConfig, shimBrand, shimGroupKey } from '../core/shim-tree.js';
import { suggestedProviderName, pickDestination } from '../core/provider-pick.js';
import { degradedEndpoints, categoryKey, endpointState, degradedMarker, providerStatus, orderedProviders, nonLlmFormatType } from '../core/provider-endpoints.js';
import { routingRows, blockRow } from '../core/quota-lines.js';
import { shimHintText } from '../core/shim-hint.js';
import { extensionForVendor, unreadyPrograms } from '../core/extension-manage.js';
import { cssValue, html, jsArg, raw, render } from '../core/html.js';
import { ROW_ICONS, iconButton } from '../core/row-icons.js';
import { filteredEmptyHtml } from '../core/empty.js';
import { providerFormError } from '../core/form-validate.js';
import { hoistControlState } from '../core/hoist-lock.js';
import { isDialogPristine, markDialogPristine } from '../core/dialog.js';
import { typeOptionHtml } from '../core/type-switch.js';
import { setSortClass } from '../core/sort.js';
import {
  readFace,
  faceSaveBlock,
  faceHostMismatch,
  faceRow,
  faceCandidateHosts,
} from '../core/face-host.js';
import {
  MODES,
  registrationMode,
  vendorOptions,
  selectedPreset,
  pickChannel,
  registrationPayload,
  registrationSummary,
} from '../core/vendor-registration.js';
import {
  splitChannelId,
  groupStatus,
  groupCaps,
  channelModelImpact,
  sharedModelLanes,
} from '../core/provider-groups.js';

// ── Helpers ─────────────────────────────────────────────────────────

/** Capitalize the first letter of a string. */
function _capitalize(s) { return s.charAt(0).toUpperCase() + s.slice(1); }

/** True when *value* is an environment-variable reference (``${VAR}``). */
function _isEnvKeyPlaceholder(value) {
  return /^\$\{[^}]+\}$/.test(String(value || '').trim());
}

/** Render a provider type's vendor hints as input *placeholders*.
 *
 *  A bare base format is vendor-neutral: its vendor URL / key env is only a
 *  hint (``placeholder_*`` fields from ``_base_formats_payload``), never a
 *  pre-filled value.  A vendor shim's base URL is still auto-filled as a
 *  value by the caller; its key env var is a placeholder. */
function _applyTypePlaceholders(s, { preserveKeyHint = false } = {}) {
  const urlInput = document.getElementById('provBaseUrl');
  const urlHint = (s && (s.placeholder_base_url || s.default_base_url)) || '';
  urlInput.placeholder = urlHint || 'https://api.openai.com/v1';
  if (preserveKeyHint) return;
  const keyInput = document.getElementById('provApiKey');
  const env = (s && (s.placeholder_api_key_env || s.default_api_key_env)) || '';
  keyInput.placeholder = env ? '${' + env + '}' : '${OPENAI_API_KEY}';
}

/** Show the selected shim's hint under the Base URL row.
 *
 *  The element is a single truncated line (see ``.shim-hint``); its ``title``
 *  carries the full text for hover.  Text is inserted as text, never HTML. */
function _applyShimHint(shim) {
  _applyShimNeeds(shim);
  const el = document.getElementById('provShimHint');
  if (!el) return;
  const text = shimHintText(shim && shim.hint_msg, S.currentLang);
  el.textContent = text;
  el.title = text;
  el.hidden = !text;
}

/** Warn, in place, when the selected shim needs a program that is not ready.
 *
 *  The extension listing runs each program's version check, so it is read once
 *  and kept in `S.extensions`; the Shims page refreshes it after an install. */
function _applyShimNeeds(shim) {
  const el = document.getElementById('provShimNeeds');
  if (!el) return;
  if (!shim || !shim.name) {
    el.hidden = true;
    return;
  }
  if (!Array.isArray(S.extensions)) {
    if (S.extensionsLoading) return;
    S.extensionsLoading = true;
    api.get('/admin/api/extensions').then((body) => {
      S.extensions = Array.isArray(body && body.extensions) ? body.extensions : [];
    }).catch(() => { S.extensions = []; }).finally(() => {
      S.extensionsLoading = false;
      refreshShimHint();
    });
    return;
  }
  const ext = extensionForVendor(S.extensions, shim.group || String(shim.name).split('--')[0]);
  const missing = ext ? unreadyPrograms(ext, shim.name) : [];
  el.hidden = !missing.length;
  render(el, html`${missing.map((p) => {
    const pinned = p.install && p.install.version;
    const act = pinned && p.install_command
      ? html`<button type="button" class="btn btn-sm btn-primary" onclick="installExtensionProgram(this, ${raw(jsArg(ext.id))}, ${raw(jsArg(p.name))}, ${raw(jsArg(pinned))})">${t('ext.installBtn')}</button>`
      : (p.install_hint ? html` <code>${p.install_hint}</code>` : '');
    return html`<div class="shim-needs" data-status="${p.status}"><span><b>${t('extMgr.needsWarn', {name: p.name})}</b> ${t('ext.status.' + p.status)}</span>${act}</div>`;
  })}`);
}

/** Re-render the hint for the picker's current selection.
 *
 *  `applyI18n` calls this after a language switch: the modal's static labels
 *  repaint there, and a hint built from the shim payload needs the same
 *  treatment while the dialog is open. */
function refreshShimHint() {
  const name = getSelectedValue();
  const shims = (S.configData && S.configData.registered_shims) || [];
  const baseFormats = (S.configData && S.configData.base_formats) || [];
  const shim = [...baseFormats, ...shims].find(s => s.name === name) || null;
  _applyShimHint(shim);
}

// ── Free sources ────────────────────────────────────────────────────

/** Free-source shims advertised by the server (presented neutrally as "Free"). */
function _freeShims() {
  return ((S.configData && S.configData.registered_shims) || []).filter(s => s.free_source);
}

/** A free *entry*: a keyless provider backed by a free-source shim.
 *  The same source configured with a key is a normal provider.
 *  Shared with models.js via core/utils.js so the rule lives in one place. */
function _isFreeProvider(name) {
  return isFreeEntry(S.configData?.providers, S.configData?.registered_shims, name);
}

/** Display title for a free entry, e.g. "Kilo (Free)". */
function _freeTitle(name) {
  return freeEntryLabel(
    S.configData?.providers, S.configData?.registered_shims, name, t('free.suffix'),
  );
}

/** Model ids currently routed to provider *name*. */
function _modelsForProvider(name) {
  const models = (S.configData && S.configData.models) || {};
  const out = [];
  for (const [mid, entry] of Object.entries(models)) {
    const provs = typeof entry === 'string' ? [entry]
      : entry.providers ? entry.providers.map(p => typeof p === 'string' ? p : p.name)
        : entry.provider ? [entry.provider] : [];
    if (provs.includes(name)) out.push(mid);
  }
  return out;
}

// Key field is collapsed for a keyless provider until the operator asks for it.
let _freeKeyRevealed = false;

function revealProviderKey() {
  _freeKeyRevealed = true;
  _syncKeylessUI();
}

// ── Provider drawer: Basic / Auth ──────────────────────────────────
// One drawer, two panes.  Basic carries identity, transport, a read-only
// summary of where the credential comes from, the model-type checkboxes and
// the endpoint cards.  Auth carries the credential itself: the source cards,
// the key box, the command editor, the sign-in record and the refresh log.
//
// The DOM is static.  Panes are toggled with `hidden`, never rebuilt: an
// innerHTML rebuild of a pane would drop the multi-key rows a source switch
// has to preserve, and a credential record pasted for install.

let _credentialFor = null;   // provider name whose credential is on screen
let _credentialData = null;  // last GET /credential response
let _credSource = null;      // card id: static | config | shim | exchange
let _credSourceOriginal = null;  // card id in effect when the drawer opened
let _credArgv = [];          // editable argv rows
let _credFormDirty = false;  // the operator touched a credential field
let _authFieldSeed = {};     // the setup fields the entry was opened with
let _provPane = 'basic';

function _selectedShim() {
  const typeSel = document.getElementById('provType');
  if (!typeSel) return null;
  return (S.configData?.registered_shims || []).find(s => s.name === typeSel.value) || null;
}

/** The provider entry being edited, or null for a new one. */
function _editingCfg() {
  return _editingProviderName && S.configData
    ? S.configData.providers[_editingProviderName] : null;
}

/** Metadata for the provider being edited when it mints its credential. */
function _credentialShim() {
  const shim = _selectedShim();
  const cfg = _editingCfg();
  if (credentialSource(shim, cfg) === 'static_key') return null;
  if (shim && (shim.mints_credential || shim.vendor_managed)) return shim;
  const type = (cfg && cfg.type) || _editingProviderName;
  return (S.configData?.registered_shims || []).find(s => s.name === type)
    || { manage_usage_url: null };
}

/** Which of the four credential sources is in effect for this edit. */
function _credentialSource() {
  return credentialSource(_selectedShim(), _editingCfg());
}

/** The source card the Auth pane is showing. */
function _uiSource() {
  return _credSource || credentialUiSource(_credentialSource());
}

function _availableSources() {
  return availableCredentialSources(_selectedShim(), _editingCfg());
}

/** Whether the Auth pane shows a source the entry does not have yet. */
function _draftSourceDiffers() {
  return _uiSource() !== credentialUiSource(_credentialSource());
}

/** Whether the source in effect keeps the operator's key as an *input*. */
function _needsKey(ui) {
  const canonical = credentialSourceId(ui || _uiSource());
  if (credentialNeedsKey(canonical, _selectedShim() || {}, _editingCfg() || {})) {
    return true;
  }
  // A command the operator is still typing may introduce an env var that the
  // stored entry does not mention yet.
  return canonical === 'config_command'
    && !!(document.getElementById('provTokenCommandEnv')?.value || '').trim();
}

function _credentialText(key, fallback) {
  if (typeof t !== 'function') return fallback;
  const value = t(key);
  // ``t`` answers with the key itself when the dictionary has no entry; that
  // is a missing translation, not the fallback sentence it was handed.
  return value && value !== key ? value : fallback;
}

function _clearProviderDrawerState(cfg) {
  _credentialFor = null;
  _credentialData = null;
  _credFormDirty = false;
  _credSourceOriginal = credentialUiSource(credentialSource(_selectedShim(), cfg));
  _credSource = _credSourceOriginal;
  _credArgv = Array.isArray(cfg && cfg.token_command) ? [...cfg.token_command] : [];
  _authFieldSeed = (cfg && cfg.auth_fields && typeof cfg.auth_fields === 'object')
    ? { ...cfg.auth_fields } : {};
  _setCredentialError('');
  _setCommandError('');
  _resetCredentialBox();
}

/** The setup fields the selected shim declares, if any. */
function _authFieldDefs() {
  const shim = _selectedShim();
  return Array.isArray(shim && shim.fields) ? shim.fields : [];
}

/** What the declared-field inputs currently hold, keyed like the entry. */
function _authFieldValues() {
  const values = {};
  const host = document.getElementById('provAuthFields');
  if (!host) return values;
  for (const input of host.querySelectorAll('input[data-auth-field]')) {
    const value = (input.value || '').trim();
    if (value) values[input.getAttribute('data-auth-field')] = value;
  }
  return values;
}

/**
 * Render the exchange's setup fields beside the key.
 *
 * They are stored in the provider entry (``auth_fields``), not in a separate
 * record, so the operator fills the key and these together and presses Save
 * once.  A separate "sign-in details" box made "save, then enter, then save
 * again" a required order nobody could infer from the screen.
 */
function _renderAuthFields(seed) {
  const host = document.getElementById('provAuthFields');
  if (!host) return;
  const defs = _authFieldDefs();
  if (!defs.length) {
    host.hidden = true;
    host.textContent = '';
    return;
  }
  // A pane repaint keeps what is on screen; a drawer that just opened has no
  // inputs yet and seeds from the entry.  Without the distinction a re-render
  // would wipe a half-typed value, and a new provider would inherit the last
  // one's.
  const painted = host.querySelector('input[data-auth-field]') !== null;
  const current = seed !== undefined
    ? (seed || {})
    : (painted ? _authFieldValues() : _authFieldSeed);
  host.textContent = '';
  for (const field of defs) {
    const wrap = document.createElement('div');
    wrap.className = 'form-group';
    const label = document.createElement('label');
    label.textContent = field.label + (field.required ? ' *' : '');
    const input = document.createElement('input');
    // An id puts the field in the form snapshot, so closing the drawer with a
    // typed value warns instead of dropping it.
    input.id = `provAuthField_${field.key}`;
    input.type = 'text';
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.setAttribute('autocapitalize', 'off');
    input.setAttribute('data-auth-field', field.key);
    if (field.placeholder) input.placeholder = field.placeholder;
    if (current[field.key]) input.value = current[field.key];
    // A refusal marks the input it named; typing the answer clears the mark,
    // the same rule the name and base-URL fields follow.
    input.addEventListener('input', () => {
      input.removeAttribute('aria-invalid');
      wrap.classList.remove('is-invalid');
    });
    wrap.appendChild(label);
    wrap.appendChild(input);
    if (field.help) {
      const help = document.createElement('div');
      help.className = 'prov-field-hint';
      help.textContent = field.help;
      wrap.appendChild(help);
    }
    host.appendChild(wrap);
  }
  host.hidden = false;
}

/** Switch panes without touching the type picker or its `_applyType` closure. */
const _PROVIDER_PANES = ['basic', 'caps', 'auth'];

/**
 * Show one pane of the provider drawer.
 *
 * Three panes, one subject each: what the provider is and how to reach it
 * (basic), what it serves and how each endpoint is addressed (caps), and where
 * its credential comes from (auth).  Nothing is rebuilt, so a tab switch, a
 * language switch or a failed save never loses a typed key or a multi-key row.
 *
 * @param {'basic'|'caps'|'auth'} pane
 */
function setProviderPane(pane) {
  _provPane = _PROVIDER_PANES.includes(pane) ? pane : 'basic';
  const panes = {
    basic: document.getElementById('provPaneBasic'),
    caps: document.getElementById('provPaneCaps'),
    auth: document.getElementById('provPaneAuth'),
  };
  if (!panes.basic || !panes.caps || !panes.auth) return;
  for (const [name, el] of Object.entries(panes)) el.hidden = _provPane !== name;
  // The expiry row is on the Auth pane only; while it is off screen its
  // countdown has nothing to repaint, so the clock stops.
  if (_provPane !== 'auth') _clearExpiryTimer();
  for (const [id, on] of [['provTabBasic', _provPane === 'basic'],
    ['provTabCaps', _provPane === 'caps'],
    ['provTabAuth', _provPane === 'auth']]) {
    const tab = document.getElementById(id);
    if (!tab) continue;
    tab.classList.toggle('active', on);
    tab.setAttribute('aria-selected', String(on));
  }
  if (_provPane === 'auth') {
    // Re-render what the payload already owns; the panes' inputs keep their
    // values because nothing is rebuilt.
    _syncCredentialUI();
    _renderPreview();
  }
  if (_provPane === 'caps') _renderCapsSummary();
  _renderAuthSummary();
}

function selectCredentialSource(ui) {
  if (_uiSource() === ui) return;
  _credSource = ui;
  _syncCredentialUI();
}

// ── Auth pane: source cards, key, command, exchange, status ────────

function _syncCredentialUI() {
  const shim = _selectedShim();
  const cfg = _editingCfg();
  const avail = availableCredentialSources(shim, cfg);
  const derived = credentialUiSource(credentialSource(shim, cfg));
  if (!_credSource) _credSource = derived;
  // A type change can leave the chosen card unavailable.  Falling back is
  // better than showing a hidden selection the save would silently ignore.
  if (!avail[_credSource]) _credSource = credentialFallbackSource(avail, derived);
  const ui = _uiSource();

  _renderSourceCards(avail, ui);
  // The old panel's literal marker is a repair the operator should see; the
  // save path drops it, so the warning says so.
  const legacy = document.getElementById('provLegacyMarker');
  if (legacy) legacy.hidden = !(cfg && cfg.legacy_credential_marker);
  _renderKeyPanel(ui, shim, cfg);
  _renderCommandPanel(ui, shim, cfg);
  _renderPreview();

  if (ui === 'static') {
    _credentialFor = null;
    _credentialData = null;
    _resetCredentialBox();
    _renderCredentialPanels();
    _renderAuthSummary();
    return;
  }
  if (_draftSourceDiffers()) {
    // The endpoint reports the credential the entry has *now*.  Asking it
    // about a source the operator has only selected answers for the old one
    // (or 409s); the pane says "save first" instead.
    _credentialFor = null;
    _credentialData = null;
    _resetCredentialBox();
    _renderCredentialPanels();
    _renderAuthSummary();
    return;
  }
  const name = _editingProviderName;
  // A new provider has no endpoint to read until it is saved.
  if (!name) {
    _credentialFor = null;
    _credentialData = null;
    _resetCredentialBox();
    _renderCredentialPanels();
    _renderAuthSummary();
    return;
  }
  if (_credentialFor !== name) {
    _credentialFor = name;
    _credentialData = null;
    _credFormDirty = false;
    // A record pasted for the *previous* provider must not be installable
    // into this one: two providers of one shim share a client id.
    _resetCredentialBox();
    _renderCredentialPanels();
    _renderAuthSummary();
    loadProviderCredential(name);
    return;
  }
  _renderCredentialPanels();
  _renderAuthSummary();
}

async function loadProviderCredential(name) {
  try {
    const res = await api.get(`/admin/api/config/providers/${encodeURIComponent(name)}/credential`);
    if (_credentialFor !== name) return;  // the editor moved on
    _credentialData = res;
  } catch (err) {
    if (_credentialFor !== name) return;
    _credentialData = { state: 'error', error: String(err && err.message || err) };
  }
  _seedArgv();
  _renderCommandPanel(_uiSource(), _selectedShim(), _editingCfg());
  _renderCredentialPanels();
  _renderAuthSummary();
  _renderPreview();
}

function _setCredentialError(message) {
  const box = document.getElementById('provCredentialError');
  if (!box) return;
  box.textContent = message || '';
  box.style.display = message ? '' : 'none';
}

function _setCommandError(message) {
  const box = document.getElementById('provCommandError');
  if (!box) return;
  box.textContent = message || '';
  box.style.display = message ? '' : 'none';
}

function _renderSourceCards(avail, ui) {
  const overriding = ui === 'config';
  for (const id of ['static', 'config', 'shim', 'exchange']) {
    const card = document.getElementById('provSourceCard_' + id);
    if (!card) continue;
    // A command in the entry is an *override* of whatever the shim declares,
    // not a peer choice.  While it is active it is the only card on screen:
    // showing the shim's own source beside it would read as "pick one", when
    // the only way back is the Remove override control.
    card.hidden = overriding ? id !== 'config' : (id === 'config' || !avail[id]);
    card.setAttribute('aria-checked', String(id === ui));
  }
  _renderOverrideButton(avail, ui);
  const note = document.getElementById('provSourceNote');
  if (note) note.textContent = _sourceNote(ui, _selectedShim(), _editingCfg());
}

/** The source the shim itself declares, without a config override. */
function _primarySource() {
  const avail = _availableSources();
  if (avail.exchange) return 'exchange';
  if (avail.shim) return 'shim';
  if (avail.static) return 'static';
  return 'config';
}

function _renderOverrideButton(avail, ui) {
  const btn = document.getElementById('provOverrideBtn');
  if (!btn) return;
  const alternatives = ['static', 'shim', 'exchange'].filter(id => avail[id]);
  btn.hidden = alternatives.length === 0;
  const removing = ui === 'config';
  btn.textContent = removing
    ? _credentialText('btn.commandOverrideRemove', 'Remove override')
    : _credentialText('btn.commandOverride', 'Override');
  // The tooltip describes the action *this* button performs; the removal
  // state is the opposite action, so it cannot reuse the override hint.
  btn.title = removing
    ? _credentialText('prov.overrideRemoveHint',
      "Go back to the shim's own credential.")
    : _credentialText('prov.overrideHint',
      "Use a command from this entry instead of the shim's own credential.");
}

/** Flip between the shim's own credential and a command in this entry. */
function toggleCommandOverride() {
  _credSource = _uiSource() === 'config' ? _primarySource() : 'config';
  _syncCredentialUI();
}

/** Why this source is the one the loader will honour, in one sentence. */
function _sourceNote(ui, shim, cfg) {
  const mints = !!(shim ? shim.mints_credential : (cfg && cfg.mints_credential));
  if (ui === 'static') {
    if (shim && shim.keyless) {
      return _credentialText('prov.noteStaticKeyless',
        'This shim needs no key. A paid key stored here would be sent instead.');
    }
    return _credentialText('prov.noteStatic',
      'Stored in this entry, or written as ${VENDOR_API_KEY} for the server to resolve.');
  }
  if (ui === 'config') {
    if (mints) {
      return _credentialText('prov.noteConfigOverrides',
        'This command replaces what the shim declares; sign-in and install do not apply.');
    }
    return _credentialText('prov.noteConfig',
      'The gateway runs this command on start and on each interval. It stores no key.');
  }
  if (ui === 'shim') {
    return _credentialText('prov.noteShim',
      'The command ships with the shim. This entry can only change how often it runs.');
  }
  return _credentialText('prov.noteExchange',
    'The shim signs in. Produce the record where a browser is and install it here.');
}

/**
 * Name the key box by what it holds.  A shim that declares ``key_label`` (a
 * GitHub token, say) replaces the generic "API Key"; beside a sign-in the box
 * is an optional shortcut, so it reads as optional instead of required.
 */
function _paintKeyLabel(ui, shim) {
  const label = document.getElementById('provKeyLabelText');
  const custom = shim && typeof shim.key_label === 'string' ? shim.key_label.trim() : '';
  if (label) {
    if (custom) {
      label.removeAttribute('data-i18n');
      label.textContent = custom;
    } else {
      label.setAttribute('data-i18n', 'label.apiKey');
      label.textContent = _credentialText('label.apiKey', 'API Key');
    }
  }
  if (ui !== 'exchange') return;
  const mark = document.getElementById('provRequiredMark');
  const tag = document.getElementById('provOptionalTag');
  if (mark) mark.style.display = 'none';
  if (tag) tag.style.display = '';
}

/** A sign-in is the way in; its panel goes above the optional token box. */
function _orderCredentialPanels(ui) {
  const keyPanel = document.getElementById('provKeyPanel');
  const exchange = document.getElementById('provExchangePanel');
  if (!keyPanel || !exchange || !keyPanel.parentNode) return;
  if (ui === 'exchange') {
    if (exchange.nextElementSibling !== keyPanel) {
      keyPanel.parentNode.insertBefore(exchange, keyPanel);
    }
  } else if (exchange.previousElementSibling !== document.getElementById('provCommandPanel')) {
    const command = document.getElementById('provCommandPanel');
    if (command) command.after(exchange);
  }
}

function _renderKeyPanel(ui, shim, cfg) {
  const panel = document.getElementById('provKeyPanel');
  const needsKey = _needsKey(ui);
  if (panel) panel.hidden = !(ui === 'static' || needsKey);
  _paintKeyLabel(ui, shim);
  _orderCredentialPanels(ui);
  const hint = document.getElementById('provKeyHint');
  if (!hint) return;
  // Only the static source has something to say about the box.  A minting
  // source already states what it does on its card, and a second sentence
  // here read as a warning about a setting the operator had not chosen.
  hint.textContent = ui === 'static'
    ? _credentialText('prov.keyStaticHint',
      'Stored in the entry, or written as ${VENDOR_API_KEY}.')
    : '';
}

/** The value the save will use for each editable field, already validated. */
function _draftCredentialFields() {
  const ui = _uiSource();
  const canonical = credentialSourceId(ui);
  const loaded = credentialLoadedFor(
    _credentialFor, _editingProviderName, _credentialData) || !_editingProviderName;
  const argv = _normalisedArgv();
  const result = credentialSaveFields({
    source: canonical,
    loaded,
    // A config save always sends the rows on screen: they are the command.
    command: canonical === 'config_command' && argv ? JSON.stringify(argv) : '',
    env: document.getElementById('provTokenCommandEnv')?.value,
    interval: document.getElementById('provTokenRefreshInterval')?.value,
  });
  if (result.fields) {
    Object.assign(result.fields, credentialSourceFields({
      to: canonical,
      needsKey: _needsKey(ui),
    }).fields);
  }
  return result;
}

/** The argv on screen, or null when a row is empty: argv are not filtered. */
function _normalisedArgv() {
  const rows = _credArgv.map(a => String(a || '').trim());
  if (!rows.length) return null;
  if (rows.some(a => a === '')) return null;
  return rows;
}

/** Seed the rows once, from the entry, the live provider, then the shim. */
function _seedArgv() {
  if (_credArgv.length) return;
  const shim = _selectedShim() || {};
  const cfg = _editingCfg();
  const stored = cfg && Array.isArray(cfg.token_command) ? cfg.token_command : null;
  const live = _credentialData && Array.isArray(_credentialData.command)
    ? _credentialData.command : null;
  const fallback = stored || live || (Array.isArray(shim.default_token_command)
    ? shim.default_token_command : []);
  _credArgv = [...fallback];
}

function _renderCommandPanel(ui, shim, cfg) {
  const panel = document.getElementById('provCommandPanel');
  const command = ui === 'config' || ui === 'shim';
  if (panel) panel.hidden = !command;
  // The interval belongs to every minting source, including a sign-in whose
  // command editor is not shown: the save still carries the cadence.
  _fillCommandFields(ui, shim || {}, cfg || {});
  const readonly = ui === 'shim';
  // Repaint the rows even while the panel is hidden: otherwise the previous
  // provider's argv stays in the DOM and shows up on the next source switch.
  _renderArgv(readonly);
  if (!command) return;
  const mode = document.getElementById('provCommandMode');
  if (mode) {
    mode.textContent = readonly
      ? t('prov.commandModeShim', {shim: (shim && (shim.display_name || shim.name)) || 'shim'})
      : _credentialText('prov.commandModeConfig', 'Editable in this entry');
  }
  const envHint = document.getElementById('provCommandEnvHint');
  const env = document.getElementById('provTokenCommandEnv');
  if (envHint) envHint.hidden = !(env && env.value.trim());
}

function _fillCommandFields(ui, shim, cfg) {
  if (_credFormDirty) return;
  const data = _credentialData || {};
  const interval = document.getElementById('provTokenRefreshInterval');
  if (interval) {
    interval.value = String(
      (data.refresh_interval != null ? data.refresh_interval : null)
      || cfg.token_refresh_interval
      || shim.default_token_refresh_interval
      || 3600);
  }
  const env = document.getElementById('provTokenCommandEnv');
  if (env) {
    // On the shim card the field names what the *shim* declares.  The live
    // ``command_env`` can be a leftover override; showing it read-only would
    // describe a value the operator can neither keep nor remove here.
    env.value = ui === 'shim'
      ? (shim.default_token_command_env || '')
      : ((data.command_env != null ? data.command_env : null)
        || cfg.token_command_env
        || shim.default_token_command_env
        || '');
    env.readOnly = ui !== 'config';
  }
  const envRow = document.getElementById('provTokenCommandEnvRow');
  if (envRow) {
    envRow.style.display = (ui === 'config' || (ui === 'shim' && shim.default_token_command_env))
      ? '' : 'none';
  }
}

/** Attach the command form's listeners once; the drawer is static DOM. */
function _wireCredentialFields() {
  const keyInput = document.getElementById('provApiKey');
  if (keyInput && !keyInput.dataset.previewWired) {
    keyInput.dataset.previewWired = '1';
    keyInput.addEventListener('input', () => _renderPreview());
  }
  // The multi-key rows are rebuilt on every edit, so the listener sits on
  // their container and lets the event bubble.
  const multi = document.getElementById('provApiKeyMultiBox');
  if (multi && !multi.dataset.previewWired) {
    multi.dataset.previewWired = '1';
    multi.addEventListener('input', () => _renderPreview());
  }
  const interval = document.getElementById('provTokenRefreshInterval');
  if (interval && !interval.dataset.wired) {
    interval.dataset.wired = '1';
    interval.addEventListener('input', () => {
      _credFormDirty = true;
      // Refresh/Test run the saved command: a draft interval must disable
      // them at once, not on the next pane render.
      _renderCredentialPanels();
      _renderPreview();
    });
  }
  const env = document.getElementById('provTokenCommandEnv');
  if (env && !env.dataset.wired) {
    env.dataset.wired = '1';
    env.addEventListener('input', () => {
      _credFormDirty = true;
      const hint = document.getElementById('provCommandEnvHint');
      if (hint) hint.hidden = !env.value.trim();
      // An env var turns the key into the command's input, so the key panel
      // has to appear for a source that would otherwise store no key.
      _renderKeyPanel(_uiSource(), _selectedShim(), _editingCfg());
      _renderCredentialPanels();
      _renderPreview();
    });
  }
}

function _renderArgv(readonly) {
  const host = document.getElementById('provArgvRows');
  const addBtn = document.getElementById('provAddArgBtn');
  if (!host) return;
  _seedArgv();
  host.textContent = '';
  _credArgv.forEach((arg, i) => {
    const row = document.createElement('div');
    row.className = 'prov-arg-row';
    const input = document.createElement('input');
    input.type = 'text';
    input.value = arg;
    input.spellcheck = false;
    input.autocomplete = 'off';
    input.readOnly = readonly;
    input.setAttribute('aria-label', t('prov.argLabel', {n: i + 1}));
    input.addEventListener('input', () => {
      _credArgv[i] = input.value;
      _credFormDirty = true;
      _renderCredentialPanels();
      _renderPreview();
    });
    row.appendChild(input);
    // A command needs at least one argument, so the last row keeps its ×
    // hidden: emptying the list could only be undone by another save, and
    // the operator would see the stored argv reappear with no explanation.
    if (!readonly && _credArgv.length > 1) {
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'icon-btn is-bordered';
      del.textContent = '×';
      del.setAttribute('aria-label', t('prov.removeArg', {n: i + 1}));
      del.addEventListener('click', () => {
        _credArgv.splice(i, 1);
        _credFormDirty = true;
        _renderArgv(false);
        _renderCredentialPanels();
        _renderPreview();
      });
      row.appendChild(del);
    }
    host.appendChild(row);
  });
  if (!_credArgv.length) {
    const empty = document.createElement('div');
    empty.className = 'prov-field-hint';
    empty.textContent = _credentialText('prov.commandEmpty',
      'No command yet — add its executable and arguments.');
    host.appendChild(empty);
  }
  if (addBtn) addBtn.hidden = readonly;
  const clearHint = document.getElementById('provArgvClearHint');
  if (clearHint) clearHint.hidden = readonly || _credArgv.length !== 1;
}

function addProviderArg() {
  if (_uiSource() !== 'config') return;
  _credFormDirty = true;
  _credArgv.push('');
  _renderArgv(false);
  _renderCredentialPanels();
  _renderPreview();
  const inputs = document.querySelectorAll('#provArgvRows input');
  inputs[inputs.length - 1]?.focus();
}

// ── Auth pane: state that comes from the server ────────────────────

function _renderCredentialPanels() {
  const ui = _uiSource();
  // The setup fields the shim's exchange declares belong to the key box, not
  // to a card: they are painted here because every path that changes the
  // selected shim or re-reads the entry ends up in this function.
  _renderAuthFields();
  _renderExchangePanel(_credentialData, ui);
  _renderStatusCard(_credentialData, ui);
}

function _stateLabel(state) {
  return _credentialText('prov.state.' + state, state);
}

/** `<dl>` pairs the exchange panel and the status card share. */
function _appendRow(host, key, value, bad, title) {
  const dt = document.createElement('dt');
  dt.textContent = key;
  const dd = document.createElement('dd');
  dd.textContent = value;
  if (bad) dd.className = 'bad';
  if (title) dd.title = title;
  host.append(dt, dd);
}

function _appendAction(host, action) {
  let el;
  if (action.kind === 'link') {
    el = document.createElement('a');
    el.href = action.href;
    el.target = '_blank';
    el.rel = 'noopener noreferrer';
    el.className = 'btn btn-sm';
  } else {
    el = document.createElement('button');
    el.type = 'button';
    el.className = 'btn btn-sm' + (action.kind === 'primary' ? ' btn-primary'
      : action.kind === 'danger' ? ' btn-danger' : '');
    if (action.fn) el.setAttribute('onclick', action.fn);
    if (action.disabled) {
      el.disabled = true;
      el.title = action.title || '';
    }
  }
  el.textContent = action.label;
  host.appendChild(el);
}

//: The one live countdown, cleared whenever the exchange panel re-renders.
let _expiryTimer = null;

//: Whether the operator reads the expiry as a countdown.  A refresh re-renders
//: the row; starting over in wall-clock mode would undo their choice behind
//: their back, so the view outlives the render.
let _expiryCountdown = false;

function _clearExpiryTimer() {
  if (_expiryTimer !== null) {
    clearInterval(_expiryTimer);
    _expiryTimer = null;
  }
}

//: The close path lives in utils.js, which cannot import this module; it calls
//: the exported name instead, so a closed drawer leaves no interval behind.
function clearProviderExpiryTimer() {
  _clearExpiryTimer();
}

/**
 * The expiry row, whose value toggles between the wall clock and a live
 * countdown.  A countdown answers "how long do I have"; the absolute time is
 * what an operator compares with a provider page, so neither alone.
 */
function _renderExpiryRow(host, expiresAt) {
  _clearExpiryTimer();
  const dt = document.createElement('dt');
  dt.textContent = _credentialText('label.credentialExpires', 'Access token expires');
  const dd = document.createElement('dd');
  // The value is an action, so it is a button: a bare ``dd`` with a click
  // listener has no accessible name and is unreachable from the keyboard.
  const toggle = document.createElement('button');
  toggle.type = 'button';
  toggle.className = 'prov-expiry-toggle';
  toggle.title = _credentialText('prov.expiryToggle',
    'Click to switch between the expiry time and the countdown.');
  let showCountdown = _expiryCountdown;
  const paint = () => {
    toggle.textContent = showCountdown
      ? formatCountdown(expiresAt, Date.now(),
        _credentialText('prov.expiryExpired', 'expired'))
      : formatCredentialExpiry(expiresAt);
  };
  toggle.addEventListener('click', () => {
    showCountdown = !showCountdown;
    _expiryCountdown = showCountdown;
    if (showCountdown) {
      // Tick only while a countdown is on screen: a timer nobody reads is a
      // leak that outlives the drawer.
      _expiryTimer = setInterval(paint, 1000);
    } else {
      _clearExpiryTimer();
    }
    paint();
  });
  paint();
  // The first render after a refresh has to resume the view, not just the
  // word: a countdown that is not ticking is worse than no countdown.
  if (showCountdown) _expiryTimer = setInterval(paint, 1000);
  dd.append(toggle);
  host.append(dt, dd);
}

function _renderExchangePanel(data, ui) {
  const panel = document.getElementById('provExchangePanel');
  if (panel) panel.hidden = ui !== 'exchange';
  if (ui !== 'exchange') return;
  const rows = document.getElementById('provExchangeRows');
  const acts = document.getElementById('provExchangeActions');
  if (!rows || !acts) return;
  rows.textContent = '';
  acts.textContent = '';
  _clearExpiryTimer();
  const refreshHint = document.getElementById('provExchangeRefreshHint');
  if (refreshHint) { refreshHint.hidden = true; refreshHint.textContent = ''; }

  if (!_editingProviderName) {
    // A credential record is addressed by a provider that exists: the
    // endpoint resolves the name against the loaded config.  So the record
    // cannot be produced here — but the entry can be created here, and the
    // operator should not have to leave the drawer and find their way back.
    _appendRow(rows, _credentialText('prov.stateLabel', 'State'),
      _credentialText('prov.state.unsaved', 'Not saved'), true);
    if (refreshHint) {
      refreshHint.hidden = false;
      refreshHint.textContent = _credentialText('prov.credentialAfterSave',
        'Saving creates the provider entry; sign in or install a record here right after.');
    }
    _appendAction(acts, {kind: 'primary',
      label: _credentialText('btn.saveAndManage', 'Save and continue'),
      fn: 'saveProviderAndManageCredential()'});
    return;
  }
  if (!data) {
    _appendRow(rows, _credentialText('prov.stateLabel', 'State'),
      _draftSourceDiffers()
        ? _credentialText('label.credentialSaveFirst',
          'Save this provider, then come back to manage its credential.')
        : _credentialText('label.loading', 'Loading…'), true);
    return;
  }
  if (data.state === 'error') {
    _appendRow(rows, _credentialText('prov.stateLabel', 'State'), data.error || '', true);
    return;
  }
  // The server describes the credential the entry has now; a source the
  // operator has only selected does not exist until it is saved.
  if (data.source && credentialUiSource(data.source) !== ui) {
    _appendRow(rows, _credentialText('prov.stateLabel', 'State'),
      _credentialText('label.credentialSaveFirst',
        'Save this provider, then come back to manage its credential.'), true);
    return;
  }
  _appendRow(rows, _credentialText('prov.stateLabel', 'State'), _stateLabel(data.state));
  const summary = data.summary || {};
  if (data.state === 'connected') {
    // ``data.account`` is a digest, not a name — only the exchange's own
    // summary can say which account this is.  The subject is a machine id:
    // elide its middle on the row and keep the whole value in the title.
    const account = summary.subject
      || _credentialText('label.thisAccount', 'this account');
    _appendRow(rows, _credentialText('label.credentialConnected', 'Connected as'),
      shortAccount(account) || account, false, account);
    if (formatCredentialExpiry(summary.expires_at)) {
      _renderExpiryRow(rows, summary.expires_at);
    }
    if (refreshHint) {
      // The expiry is not a deadline the operator must act on: say so, or the
      // row reads like a manual-renewal chore.  A vendor-managed sign-in has
      // no gateway token at all, so neither sentence about renewal is true.
      refreshHint.hidden = false;
      if (data.vendor_managed) {
        refreshHint.textContent = _credentialText('prov.vendorManagedHint',
          'The vendor CLI owns this sign-in; the gateway holds no token.');
      } else {
        refreshHint.textContent = data.refresher_enabled === false
          ? _credentialText('label.credentialRefresherOff',
            'Automatic refresh is off — this token will not renew.')
          : _credentialText('prov.autoRefreshOn',
            'The gateway renews this token automatically before it expires.');
      }
    }
  }
  const shim = _credentialShim() || {};
  // A shim is trusted code, but this href lives in the admin origin: keep a
  // `javascript:` value out of it even so.
  const manage = safeLinkUrl(shim.manage_usage_url);
  if (manage && data.state === 'connected') {
    _appendAction(acts, {kind: 'link', href: manage,
      label: _credentialText('btn.manageUsage', 'Manage usage')});
  }
  // A browser-capable exchange keeps the credential record on the gateway.
  // The panel receives only an authorization URL and later a callback URL.
  const browserLogin = !!(data.can_begin_login && data.can_complete_login);
  if (browserLogin) {
    _appendAction(acts, {kind: 'primary',
      label: _credentialText('btn.startBrowserLogin', 'Start browser sign-in'),
      fn: 'beginProviderBrowserLogin()'});
  }
  if (data.can_install !== false) {
    // 501 is what an exchange that never implemented install() answers; the
    // panel asks the endpoint instead of offering a dead button.  A CLI
    // record path stays available even when the browser flow is offered: the
    // two are alternative ways to produce the same record, not versions.
    _appendAction(acts, {kind: browserLogin ? '' : 'primary',
      label: _credentialText('btn.installRecord', 'Install a record'),
      fn: 'toggleProviderCredentialBox(true)'});
  }
  if (data.state === 'connected' && data.can_revoke !== false) {
    _appendAction(acts, {kind: 'danger',
      label: _credentialText('btn.signOut', 'Sign out'),
      fn: 'signOutProviderCredential()'});
  }
  // The card's closing sentence has to describe *this* exchange: a shim that
  // declares setup fields mints from those and the key, one with a browser
  // flow signs in, and one with neither takes a record produced elsewhere.
  const hint = document.getElementById('provCredentialHint');
  if (hint) {
    if (_authFieldDefs().length) {
      hint.textContent = _credentialText('label.credentialFieldsHint',
        'The shim mints the credential from the account key and the details above.');
    } else if (browserLogin) {
      hint.textContent = _credentialText('label.credentialHint',
        'This provider signs in rather than stores a key. Use the browser sign-in above.');
    } else {
      hint.textContent = _credentialText('label.credentialHintInstall',
        'Install a record produced where a browser is.');
    }
  }
}

/** Whether a refresh or test would run something other than the saved state. */
function _credentialDraftDirty() {
  const data = _credentialData;
  if (!data || data.state === 'error') return false;
  const ui = _uiSource();
  if (ui === 'static') return false;
  const interval = parseInt(document.getElementById('provTokenRefreshInterval')?.value || '', 10);
  if (Number.isFinite(interval) && data.refresh_interval != null
      && interval !== data.refresh_interval) return true;
  if (ui === 'config') {
    const saved = Array.isArray(data.command) ? data.command.map(String) : [];
    if (JSON.stringify(_normalisedArgv() || _credArgv.map(a => String(a || '').trim()))
        !== JSON.stringify(saved)) return true;
    if (!_normalisedArgv()) return true;
    const env = (document.getElementById('provTokenCommandEnv')?.value || '').trim();
    if (env !== (data.command_env || '')) return true;
  }
  return false;
}

function _renderStatusCard(data, ui) {
  const card = document.getElementById('provStatusCard');
  if (card) card.hidden = ui === 'static';
  const host = document.getElementById('provCredentialState');
  const actions = document.getElementById('provCredentialActions');
  if (!host || !actions) return;
  if (ui === 'static') {
    host.textContent = '';
    actions.textContent = '';
    return;
  }
  host.textContent = '';
  actions.textContent = '';
  _setCredentialError('');

  const line = (text, muted) => {
    const div = document.createElement('div');
    div.textContent = text;
    if (muted) div.className = 'text-muted';
    host.appendChild(div);
  };

  if (!_editingProviderName) {
    line(_credentialText('prov.credentialAfterSave',
      'Saving creates the provider entry; sign in or install a record here right after.'), true);
    return;
  }
  if (!data) {
    line(_draftSourceDiffers()
      ? _credentialText('label.credentialSaveFirst',
        'Save this provider, then come back to manage its credential.')
      : _credentialText('label.loading', 'Loading…'), true);
    return;
  }
  if (data.state === 'error') {
    // A provider that failed to load is absent from the live config, so the
    // credential endpoint answers 404.  Saying "not found" about an entry the
    // operator is editing is misleading; the truth is that it did not load.
    const notLive = !(_editingCfg() && 'mints_credential' in _editingCfg());
    line(notLive
      ? _credentialText('prov.notLoaded',
        'This provider did not load, so the gateway reports no credential state. Fix the configuration, then save.')
      : _credentialText('label.credentialError', 'Could not read the credential:')
        + ' ' + (data.error || ''), true);
    return;
  }
  if (data.source && credentialUiSource(data.source) !== ui) {
    // The live credential belongs to the source the entry has now.  Actions
    // here would refresh or test something other than the draft.
    line(_credentialText('label.credentialSaveFirst',
      'Save this provider, then come back to manage its credential.'), true);
    return;
  }

  const st = data.token_status || {};
  const vendorManaged = data.vendor_managed === true;
  // A usable token and a refresher that will replace it are two facts; saying
  // "connected" alone would imply the token renews itself.  With no token at
  // all, "will not renew" is noise: there is nothing to renew.  A
  // vendor-managed lane has no gateway token at all, so the token log below
  // must not read like a mint that has not happened yet.
  const hasToken = !vendorManaged
    && (data.state === 'connected' || data.state === 'failing');
  // The exchange panel's hint sits beside the expiry and says this same
  // sentence; the operator gets one warning, not two.
  const hintSaysIt = ui === 'exchange' && data.state === 'connected';
  if (hasToken && data.refresher_enabled === false && !hintSaysIt) {
    line(_credentialText('label.credentialRefresherOff',
      'Automatic refresh is off — this token will not renew.'), true);
  }
  if (vendorManaged) {
    // The token log belongs to the gateway's ring, which this lane never
    // fills.  "No token yet" would read as a mint still pending; the lane
    // needs a sign-in in the vendor CLI, not a token here.
    line(_credentialText('prov.vendorManagedStatus',
      'The vendor CLI manages this sign-in; the gateway stores no token.'), true);
  } else if (st.last_refresh) {
    line(_credentialText('label.credentialLastRefresh', 'Last token') + ' '
      + new Date(st.last_refresh).toLocaleString(), true);
  } else if (!st.last_error) {
    line(_credentialText('label.credentialNever', 'No token yet'), true);
  }
  const failures = Number(st.consecutive_failures || 0);
  if (failures > 0) {
    line(_credentialText('label.credentialFailures', 'Consecutive failures') + ' ' + failures);
  }
  if (st.last_error) {
    line(_credentialText('label.credentialLastError', 'Last error') + ' ' + st.last_error, true);
  }
  if (st.interactive_setup_required && data.state !== 'needs_setup'
      && data.state !== 'unreadable') {
    line(_credentialText('label.credentialNeedsSetup',
      'No credential yet — a sign-in is needed.'));
  }
  const fingerprint = shortCredential(data.credential);
  if (fingerprint) {
    line(_credentialText('label.credentialFingerprint', 'Fingerprint') + ' ' + fingerprint, true);
  }

  // Refresh and Test run the *saved* command.  While the draft differs they
  // would test something else, so they are disabled rather than misleading.
  const stale = _credentialDraftDirty();
  const shim = _credentialShim() || {};
  const manage = safeLinkUrl(shim.manage_usage_url);
  if (manage && !stale && ui === 'config') {
    _appendAction(actions, {kind: 'link', href: manage,
      label: _credentialText('btn.manageUsage', 'Manage usage')});
  }
  const saveFirst = _credentialText('prov.saveFirst',
    'Save this provider first — refresh and test run the saved command.');
  // Refresh mints into the gateway's ring, which a vendor-managed lane never
  // fills; the endpoint answers 409.  Test still drives the lane itself.
  if (!vendorManaged) {
    _appendAction(actions, {
      label: _credentialText('btn.refreshCredential', 'Refresh now'),
      fn: 'refreshProviderCredential()', disabled: stale, title: saveFirst,
    });
  }
  _appendAction(actions, {
    label: _credentialText('btn.testCredential', 'Test credential'),
    fn: 'testProviderCredential()', disabled: stale, title: saveFirst,
  });
}

/** The Basic pane's read-only summary of the credential source. */
function _renderAuthSummary() {
  const ui = _uiSource();
  const data = _credentialData;
  const shim = _selectedShim() || {};
  // The Basic pane states the source in effect; it is not a picker.  Only the
  // current source is shown, so two credential forms never sit side by side
  // as if choosing between them were the same act as overriding one.
  document.querySelectorAll('#provAuthChips .prov-mode-chip').forEach(chip => {
    const current = chip.dataset.source === ui;
    chip.hidden = !current;
    // The chip opens the Auth pane; it is not a toggle, so `aria-pressed`
    // would promise an action it does not perform.
    chip.removeAttribute('aria-pressed');
    if (current) chip.setAttribute('aria-current', 'true');
    else chip.removeAttribute('aria-current');
  });

  const pill = document.getElementById('provAuthPill');
  const detail = document.getElementById('provAuthDetail');
  const badge = document.getElementById('provAuthBadge');
  const legacy = !!(_editingCfg() && _editingCfg().legacy_credential_marker);

  let state = null;
  if (ui === 'static') {
    state = null;
  } else if (_draftSourceDiffers()) {
    state = 'unsaved';
  } else if (!data) {
    state = _editingProviderName ? 'loading' : 'unsaved';
  } else if (data.source && credentialUiSource(data.source) !== ui) {
    state = 'unsaved';
  } else {
    state = data.state || null;
  }
  // The dot is decorative until it is named: its accessible name says what
  // the credential state is, and changes with it.
  if (badge) {
    badge.hidden = !credentialNeedsAttention(ui, data, legacy);
    const label = badge.hidden ? ''
      : _credentialText('prov.authNeedsAttention',
        'This credential needs attention.')
        + (state ? ' · ' + _stateLabel(state) : '');
    badge.title = label;
    badge.setAttribute('aria-label', label);
  }
  if (pill) {
    pill.className = 'prov-pill ' + (state || 'plain');
    pill.textContent = state
      ? _stateLabel(state)
      : _credentialText('prov.state.none', 'No status');
    // A static key has no state to report; a pill saying so is noise.
    pill.hidden = !state;
  }
  if (!detail) return;
  if (ui === 'static') {
    detail.textContent = shim.keyless
      ? _credentialText('prov.detailKeyless', 'No key needed.')
      : '';
    return;
  }
  if (state === 'unsaved') {
    // A new provider: the same sentence the exchange panel shows, so the two
    // surfaces cannot describe the same state two ways.
    detail.textContent = _credentialText('prov.credentialAfterSave',
      'Saving creates the provider entry; sign in or install a record here right after.');
    return;
  }
  if (state === 'loading') {
    detail.textContent = _credentialText('label.loading', 'Loading…');
    return;
  }
  const st = (data && data.token_status) || {};
  if (state === 'connected') {
    detail.textContent = st.last_refresh
      ? t('prov.detailLastToken', {time: new Date(st.last_refresh).toLocaleString()})
      : _credentialText('prov.detailNoToken', 'No token minted yet.');
  } else if (state === 'failing') {
    const n = Number(st.consecutive_failures || 0);
    detail.textContent = t('prov.detailFailures', {count: n})
      + (st.last_error ? ' · ' + st.last_error : '');
  } else if (state === 'initializing') {
    detail.textContent = _credentialText('prov.detailWaiting',
      'Waiting for the first token from the command…');
  } else if (state === 'needs_setup') {
    detail.textContent = _credentialText('label.credentialNeedsSetup',
      'No credential yet — a sign-in is needed.');
  } else if (state === 'unreadable') {
    detail.textContent = _credentialText('label.credentialUnreadable',
      'A record exists but cannot be read. Sign in again to replace it.');
  } else if (state === 'error') {
    const notLive = !(_editingCfg() && 'mints_credential' in _editingCfg());
    detail.textContent = notLive
      ? _credentialText('prov.notLoaded',
        'This provider did not load, so the gateway reports no credential state. Fix the configuration, then save.')
      : (data && data.error) || '';
  } else {
    detail.textContent = (data && data.error) || '';
  }
}

/** The fields the save will write.  A key is named, never rendered. */
function _renderPreview() {
  const host = document.getElementById('provPreviewCode');
  if (!host) return;
  const ui = _uiSource();
  const cfg = _editingCfg();
  const result = _draftCredentialFields();
  const entry = {};
  if (ui === 'static') {
    if (_getKeyFieldValue()) entry.api_key = '<set>';
    else if (cfg && cfg.api_key) entry.api_key = '<kept>';
  } else if (result.fields && result.fields.clear_api_key) {
    entry.api_key = '<cleared>';
  } else if (cfg && cfg.api_key) {
    entry.api_key = '<kept>';
  }
  for (const [key, value] of Object.entries(result.fields || {})) {
    if (key === 'clear_api_key') continue;
    entry[key] = value;
  }
  host.textContent = result.error
    ? JSON.stringify({error: result.error}, null, 2)
    : JSON.stringify(entry, null, 2);
}

/** Repaint text on a language switch; inputs and the record are untouched. */
function refreshProviderAuthPane() {
  if (!document.getElementById('providerModal')?.classList.contains('open')) return;
  // The title carries data-i18n="modal.addProvider", which a language switch
  // repaints; an edit in progress has to say so again.
  const title = document.getElementById('providerModalTitle');
  if (title) {
    title.textContent = _editingProviderName
      ? t('modal.editProvider') : t('modal.addProvider');
  }
  // The Override label and tooltip are built strings, and `applyI18n` only
  // rewrites `data-i18n` attributes — this control's text depends on state.
  _renderSourceCards(_availableSources(), _uiSource());
  _renderCommandPanel(_uiSource(), _selectedShim(), _editingCfg());
  _renderCredentialPanels();
  _renderAuthSummary();
  _renderPreview();
}

/** Re-mint the credential now and re-read the section. */
async function refreshProviderCredential() {
  const name = _credentialFor;
  if (!name) return;
  if (_credentialDraftDirty()) {
    _setCredentialError(_credentialText('prov.saveFirst',
      'Save this provider first — refresh and test run the saved command.'));
    return;
  }
  try {
    const res = await api.post(`/admin/api/config/providers/${encodeURIComponent(name)}/credential/refresh`);
    await loadProviderCredential(name);
    if (res && res.ok) {
      showToast?.(_credentialText('label.credentialRefreshed', 'Credential refreshed'), 'success');
    } else {
      _setCredentialError((res && res.error) || _credentialText('label.credentialRefreshFailed', 'The credential could not be refreshed.'));
    }
  } catch (err) {
    _setCredentialError(String(err && err.message || err));
  }
}

/** Mint a credential and let the upstream accept or reject it. */
async function testProviderCredential() {
  const name = _credentialFor;
  if (!name) return;
  if (_credentialDraftDirty()) {
    _setCredentialError(_credentialText('prov.saveFirst',
      'Save this provider first — refresh and test run the saved command.'));
    return;
  }
  try {
    const res = await api.post(`/admin/api/config/providers/${encodeURIComponent(name)}/credential/test`);
    await loadProviderCredential(name);
    if (res && res.ok) {
      const text = res.transport && res.transport !== 'http'
        ? _credentialText('label.laneTurnSucceeded', 'The agent completed a test turn')
        : _credentialText('label.credentialAccepted', 'The upstream accepted the credential');
      showToast?.(text, 'success');
    } else {
      _setCredentialError((res && res.error) || _credentialText('label.credentialRejected', 'The credential test failed.'));
    }
  } catch (err) {
    _setCredentialError(String(err && err.message || err));
  }
}

function resetProviderBrowserLogin() {
  const box = document.getElementById('provBrowserLoginBox');
  const link = document.getElementById('provBrowserLoginLink');
  const input = document.getElementById('provBrowserCallback');
  if (box) box.hidden = true;
  if (link) { link.hidden = true; link.removeAttribute('href'); link.textContent = ''; }
  const code = document.getElementById('provBrowserLoginUrl');
  if (code) code.textContent = '';
  if (input) {
    input.value = '';
    input.placeholder = _credentialText('prov.browserPastePlaceholder',
      'http://127.0.0.1:1455/auth/callback?code=...&state=...');
  }
  const codeRow = document.getElementById('provDeviceCodeRow');
  if (codeRow) codeRow.hidden = true;
  if (input) input.hidden = false;
  const hint = document.getElementById('provBrowserLoginHint');
  if (hint) {
    hint.textContent = _credentialText('prov.browserLoginHint',
      'Open the sign-in URL in a browser. After authorization, paste the complete callback URL here.');
  }
  _setCredentialError('');
}

async function beginProviderBrowserLogin() {
  const name = _credentialFor;
  if (!name || name !== _editingProviderName) return;
  resetProviderBrowserLogin();
  // Open the tab inside the click, before the await: a popup opened after an
  // async round trip is what browsers block.  The URL is filled in once the
  // server answers, and the panel keeps a visible link as the fallback when
  // the popup was blocked anyway.
  const opened = window.open('about:blank', '_blank');
  try {
    const result = await api.post(
      `/admin/api/config/providers/${encodeURIComponent(name)}/credential/login`
    );
    if (!result || !result.authorization_url) {
      throw new Error(result?.error || 'The server returned no sign-in URL.');
    }
    if (opened) {
      opened.location.href = result.authorization_url;
    }
    const box = document.getElementById('provBrowserLoginBox');
    const link = document.getElementById('provBrowserLoginLink');
    const code = document.getElementById('provBrowserLoginUrl');
    const input = document.getElementById('provBrowserCallback');
    if (link) {
      link.href = result.authorization_url;
      link.textContent = _credentialText('prov.openBrowserLogin', 'Open sign-in page');
      link.hidden = false;
    }
    if (code) code.textContent = result.authorization_url;
    if (box) box.hidden = false;
    // What the operator copies back is the exchange's to say: a loopback
    // redirect yields a callback URL, Globus yields a code on its own page.
    const hint = document.getElementById('provBrowserLoginHint');
    if (hint && result.paste_label) hint.textContent = result.paste_label;
    if (input && result.paste_placeholder) input.placeholder = result.paste_placeholder;
    if (result.display_code) {
      // Device flow: nothing is pasted back, the code is typed on the vendor page.
      const codeRow = document.getElementById('provDeviceCodeRow');
      const codeEl = document.getElementById('provDeviceCode');
      const copyEl = document.getElementById('provDeviceCodeCopy');
      if (codeEl) codeEl.textContent = result.display_code;
      if (copyEl) {
        copyEl.innerHTML = iconButton('copy', {
          label: _credentialText('btn.copy', 'Copy'),
          onclick: `copyText(${jsArg(result.display_code)})`,
        });
      }
      if (codeRow) codeRow.hidden = false;
      if (input) input.hidden = true;
      if (code) code.hidden = true;
    } else {
      if (code) code.hidden = false;
      input?.focus();
    }
  } catch (err) {
    if (opened) opened.close();
    _setCredentialError(String(err && err.message || err));
  }
}

async function completeProviderBrowserLogin() {
  const name = _credentialFor;
  const input = document.getElementById('provBrowserCallback');
  const callbackUrl = input?.value.trim() || '';
  const isDevice = !!document.getElementById('provDeviceCodeRow') && !document.getElementById('provDeviceCodeRow').hidden;
  if (!name || name !== _editingProviderName || (!callbackUrl && !isDevice)) {
    _setCredentialError(_credentialText('prov.callbackRequired', 'Paste the complete callback URL first.'));
    return;
  }
  try {
    const result = await api.post(
      `/admin/api/config/providers/${encodeURIComponent(name)}/credential/login/callback`,
      {callback_url: callbackUrl}
    );
    resetProviderBrowserLogin();
    await loadProviderCredential(name);
    if (result?.error) {
      _setCredentialError(result.error);
    } else {
      showToast?.(_credentialText('label.credentialInstalled', 'Credential installed'), 'success');
    }
  } catch (err) {
    _setCredentialError(String(err && err.message || err));
  }
}

/**
 * Paint the install-record box from the exchange's declared template and help.
 *
 * The template is pre-filled so the operator edits the record's own keys
 * instead of retyping them; the help is the exchange's instructions for
 * producing the record where a browser is.  Both come from the credential
 * GET, and neither carries a credential.  The generic placeholder lives in the
 * HTML and is remembered on first paint, so a template never replaces it for
 * good when the editor moves to an exchange that declares none.
 */
function _paintCredentialBox() {
  const ta = document.getElementById('provCredentialRecord');
  const help = document.getElementById('provCredentialHelp');
  const data = _credentialData || {};
  const template = typeof data.record_template === 'string' ? data.record_template : '';
  if (ta) {
    if (!ta.dataset.defaultPlaceholder) {
      ta.dataset.defaultPlaceholder = ta.getAttribute('placeholder') || '';
    }
    ta.dataset.template = template;
    ta.placeholder = template || ta.dataset.defaultPlaceholder;
  }
  if (help) {
    const text = shimHintText(data.record_help, S.currentLang);
    help.textContent = text;
    help.hidden = !text;
  }
}

/** Close the paste box and forget what was in it. */
function _resetCredentialBox() {
  const box = document.getElementById('provCredentialBox');
  const ta = document.getElementById('provCredentialRecord');
  if (ta) ta.value = '';
  if (box) box.style.display = 'none';
  _setCredentialError('');
  _paintCredentialBox();
}

function toggleProviderCredentialBox(show) {
  const box = document.getElementById('provCredentialBox');
  if (!box) return;
  const open = show === undefined ? box.style.display === 'none' : show;
  box.style.display = open ? '' : 'none';
  _setCredentialError('');
  _paintCredentialBox();
  if (open) {
    const ta = document.getElementById('provCredentialRecord');
    if (ta) { ta.value = ta.dataset.template || ''; ta.focus(); }
  }
}

async function installProviderCredential() {
  const name = _credentialFor;
  const ta = document.getElementById('provCredentialRecord');
  if (!name || !ta) return;
  // Belt and braces: the box is reset when the editor moves on, and the name
  // that installs must still be the one on screen.
  if (_credentialFor !== _editingProviderName) return;
  // The exchange mints against the *saved* entry.  Installing while the
  // drawer holds a different key or different setup fields would store the
  // record and then mint with the values still on disk — which reads as "the
  // key was refused".  Everything else the drawer can hold (above all the
  // record pasted into this very box) never reaches the entry, so asking the
  // whole form whether it is pristine made the box unusable: typing into it
  // dirtied the form it then refused to proceed without saving.
  if (_credentialDrift()) {
    _setCredentialError(_credentialText('prov.saveProviderFirst',
      'The provider has unsaved changes — Save it first, then install the record.'));
    return;
  }
  const record = parseRecord(ta.value);
  if (!record) {
    _setCredentialError(_credentialText('label.credentialBadJson', 'That is not valid JSON.'));
    return;
  }
  try {
    const res = await api.put(`/admin/api/config/providers/${encodeURIComponent(name)}/credential`, record);
    // The record is no longer needed once the request has been made — and if
    // the install half-worked (`installed: true` with `error`), leaving a live
    // credential in the DOM is the one thing to avoid.
    ta.value = '';
    toggleProviderCredentialBox(false);
    // `api.put` does not throw on 4xx; both refusals and a stored-but-unused
    // record are reported in `error`, and the GET is what says which.
    await loadProviderCredential(name);
    if (res && res.error) { _setCredentialError(res.error); return; }
    showToast?.(_credentialText('label.credentialInstalled', 'Credential installed'), 'success');
  } catch (err) {
    _setCredentialError(String(err && err.message || err));
  }
}

async function signOutProviderCredential() {
  const name = _credentialFor;
  if (!name) return;
  if (!await confirmDialog(_credentialText('label.confirmSignOut',
    'Sign out of this account? Requests will fail until a new record is installed.'), { danger: true })) return;
  try {
    const res = await api.del(`/admin/api/config/providers/${encodeURIComponent(name)}/credential`);
    await loadProviderCredential(name);
    // 501 when the exchange cannot remove its own record: say so rather than
    // re-render a "Connected" card and let the operator think it worked.
    if (res && res.error) { _setCredentialError(res.error); return; }
    // `revoked: false` means the shim only forgot its own record (a vendor with
    // no revoke endpoint): the vendor session can still authenticate, and the
    // re-rendered needs-setup card alone does not say so (#1685).
    if (res && res.revoked === false) {
      showToast?.(_credentialText('label.signOutLocalOnly',
        'Local record removed; the vendor session was not revoked and may still be valid.'), 'error');
    }
  } catch (err) {
    _setCredentialError(String(err && err.message || err));
  }
}

/** Collapse the API-key field when the selected shim needs no credential. */
function _syncKeylessUI() {
  const typeSel = document.getElementById('provType');
  if (!typeSel) return;
  const shim = (S.configData?.registered_shims || []).find(s => s.name === typeSel.value);
  const keyless = !!(shim && shim.keyless) && !_freeKeyRevealed;
  const show = k => { const el = document.getElementById(k); if (el) el.style.display = keyless ? 'none' : ''; };
  show('provApiKeyRow');
  show('provApiKeySingleFooter');
  // Hide the required asterisk when the key is optional, so the label never
  // reads "API Key * (optional)".
  show('provRequiredMark');
  const hint = document.getElementById('provKeylessHint');
  if (hint) hint.style.display = keyless ? '' : 'none';
  const optTag = document.getElementById('provOptionalTag');
  if (optTag) optTag.style.display = keyless ? '' : 'none';
  if (keyless) {
    const multiBox = document.getElementById('provApiKeyMultiBox');
    if (multiBox) multiBox.style.display = 'none';
  }
  _syncCredentialUI();
}

/**
 * Fill the free-lane menu with one entry per free-source shim.
 *
 * One menu rather than a button per lane: every new free source would
 * otherwise add another button to the toolbar, and the set of lanes is a
 * server-supplied list that keeps growing.
 */
function renderFreeSourceButtons() {
  const host = document.getElementById('freeProviderHost');
  const menu = document.getElementById('freeProviderMenu');
  if (!host || !menu) return;
  const shims = _freeShims();
  host.style.display = shims.length ? 'contents' : 'none';
  menu.innerHTML = shims.map(s => {
    const label = `${shimBrand(s)} ${t('free.suffix')}`;
    return `<div class="menu-item" role="menuitem" data-free-shim="${esc(s.name)}" aria-label="${esc(label)}" onclick="closeMenus();openFreeProvider(${jsArg(s.name)})">${esc(label)}</div>`;
  }).join('');
}

// ── Module-local state ──────────────────────────────────────────────

let _editingProviderName = null; // original name when editing (for rename)
let _providerViewMode = localStorage.getItem('provider-view') || 'grid';
let _pendingDeleteProvider = '';
let _pendingDeleteImpact = null;
let _keyFieldIsMulti = false;
let _keyFieldVisible = false; // track visibility toggle for multi-key inputs

// ── Provider modal ──────────────────────────────────────────────────

/**
 * Add Provider starts on the shims page: a provider is a shim plus a key, and
 * the shims page already groups the shims by vendor with their "+" per format.
 * A chooser dialog would show the same catalogue a page earlier.
 */
function openShimsForAdd() {
  window.goToTab?.('shims');
  window.setShimsView?.('installed');
}

/**
 * Open the form for one shim row on the shims page: its vendor name, its own
 * URL, and the control that can hold it.
 *
 * This is the whole of what the Add Provider chooser used to decide, and the
 * page now calls it with the row the operator clicked.  The name is suggested
 * against the configured ids, and the capability tick is what shows the
 * control holding the pick: the LLM type tree for a chat shim, the endpoint
 * section for the rest.  Without it the prefill is invisible and Save is
 * refused for "no capability".
 *
 * @param {string} name The shim id, from `registered_shims`.
 */
function startProviderFromShim(name) {
  const shims = (S.configData && S.configData.registered_shims) || [];
  const shim = shims.find(s => s.name === name);
  if (!shim) { openProviderModal(); return; }
  const taken = Object.keys((S.configData && S.configData.providers) || {});
  const suggested = suggestedProviderName(shim, taken);
  const { type, control } = pickDestination(shim);
  // The shim's own URL is passed explicitly: it is a value the operator can
  // edit, unlike a bare format's hint placeholder.
  openProviderModal(suggested, shim.default_base_url || '', '', '',
    control === 'llm' ? shim.name : '', { isNew: true, preset: shim.name });
  _selectPickedCapability(type, control === 'llm' ? '' : shim.name);
}

/** Tick the capability a pick belongs to, and choose the shim where that
 *  capability's control offers a choice (the endpoint sections do; the LLM
 *  type tree already holds the value). */
function _selectPickedCapability(type, shimName) {
  const chk = document.getElementById(`provCap${_capitalize(type)}`);
  if (!chk) return;
  chk.checked = true;
  toggleProvCapSection();
  if (!shimName) return;
  const picker = _endpointPickers.get(type);
  if (picker && picker.has(shimName)) picker.select(shimName);
}

/** A provider whose type is not in any shim (a private gateway, a stand-in). */
function startBlankProvider() {
  openProviderModal();
}

function openProviderModal(name, baseUrl, apiKey, proxy, provType, opts) {
  const isNew = !!(opts && opts.isNew);
  // A suggestion from the chooser prefills the name but is not an edit: the
  // save path must create the entry, not overwrite whatever holds that id.
  _editingProviderName = isNew ? null : (name || null);
  document.getElementById('providerModalTitle').textContent = _editingProviderName ? t('modal.editProvider') : t('modal.addProvider');
  document.getElementById('provName').value = name || '';
  document.getElementById('provName').readOnly = false;


  const registeredShims = (S.configData && S.configData.registered_shims) || [];
  const baseFormats = (S.configData && S.configData.base_formats) || [];
  // Shim entries win on name collision — they carry richer metadata (logo, …).
  const shimMap = Object.fromEntries(
    [...baseFormats, ...registeredShims].map(s => [s.name, s])
  );

  // The preset is a service, so its tree keeps every registered shim — a
  // decisions-only vendor can be a preset too.  The LLM face picker stays
  // LLM-only: a typed shim is chosen in its own endpoint section.
  const typeModel = buildPresetTypeModel(registeredShims, baseFormats);
  const llmTypeModel = buildLlmFaceTypeModel(registeredShims, baseFormats);
  const _storedCfg = name && S.configData ? S.configData.providers[name] : null;
  // A typed shim opens the form on its own preset while the LLM face stays
  // empty: the preset names the service, the face picker is chat-only.
  const initialPreset = (opts && opts.preset)
    || (_storedCfg && _storedCfg.preset) || provType || '';

  // Auto-fill the base URL *value* from a vendor shim's connection default;
  // the API key env var and a bare base format's vendor hints surface as
  // placeholders (never values) — see _applyTypePlaceholders.
  let _prevShimUrl = (shimMap[provType || initialPreset] || {}).default_base_url || '';
  function _applyType(value) {
    // A different type may declare a different credential, so the Auth pane
    // restarts on the new shim's source rather than carrying the old
    // selection into a card the loader would hide.
    _credSource = null;
    _credSourceOriginal = credentialUiSource(credentialSource(shimMap[value], _editingCfg()));
    _credSource = _credSourceOriginal;
    _credArgv = [];
    _credFormDirty = false;
    _credentialFor = null;
    _credentialData = null;
    _followPreset(value);
    _syncKeylessUI();
  }

  // The hoist switch follows the target format: a format whose wire has no
  // inline system role locks it on, so the panel never offers a choice the
  // upstream would answer by dropping the message.
  function _applyHoistState(s, provCfg) {
    const el = document.getElementById('provHoistSystem');
    const stored =
      provCfg && 'hoist_system_messages' in provCfg
        ? provCfg.hoist_system_messages
        : undefined;
    const state = hoistControlState(s, stored);
    el.checked = state.checked;
    el.disabled = state.disabled;
    el.title = state.locked
      ? t(
          'label.hoistSystemLocked',
          'This format has no inline system role, so hoisting is required'
        )
      : '';
  }

  // The entry's host, key variable and per-shim defaults belong to its LLM
  // face, so they follow that face — the preset only moves it when it follows.
  // A face set by hand to another service refills them for itself, and a host
  // the operator wrote is kept: only an empty field, or the previous shim's own
  // default, is replaced.
  _llmShimRefill = function (value) {
    const s = shimMap[value];
    _applyShimHint(s);
    if (!s) return;
    const urlInput = document.getElementById('provBaseUrl');
    const cur = urlInput.value.trim();
    // Only auto-fill when the field is empty or still matches the previous shim's default
    if (s.default_base_url && (!cur || cur === _prevShimUrl)) {
      urlInput.value = s.default_base_url;
    }
    _prevShimUrl = s.default_base_url || '';
    _applyTypePlaceholders(s, {
      preserveKeyHint: !S._credentialVisible && !!_editingProviderName,
    });
    // Update custom tools checkbox to match new shim default
    const provCfg = _editingProviderName && S.configData ? S.configData.providers[_editingProviderName] : null;
    if (!provCfg || !('supports_custom_tools' in provCfg)) {
      document.getElementById('provCustomTools').checked = !!s.supports_custom_tools;
    }
    _applyHoistState(s, provCfg);
    if (!provCfg || !('preflight_token_count' in provCfg)) {
      document.getElementById('provPreflightTokens').checked = false;
    }
  };

  // The rich Top-level dropdown and the plain Base type dropdown drive one value.
  // The preset is stored beside the entry; one saved before that existed
  // stood on its LLM shim, so that is what it opens on.
  setTypeTree(typeModel.roots, initialPreset);
  // Reset the Auth pane for this provider before the first `_syncKeylessUI`
  // paints it: the drawer always opens on Basic, on the source the entry's
  // shim declares.
  _clearProviderDrawerState(_editingCfg());
  onTypeSelect(_applyType);

  document.getElementById('provBaseUrl').value = baseUrl || '';
  const keyInput = document.getElementById('provApiKey');
  keyInput.type = 'password';
  keyInput.readOnly = false;
  _resetKeyField();
  // Hide eye/copy buttons when credential visibility is off
  document.getElementById('provKeyToggleBtn').style.display = S._credentialVisible ? '' : 'none';
  document.getElementById('provKeyCopyBtn').style.display = S._credentialVisible ? '' : 'none';
  const storedEnvKey = S._credentialVisible && _isEnvKeyPlaceholder(apiKey);
  if (!S._credentialVisible) {
    // Don't reveal even masked key; leave empty so user can type a new one
    keyInput.value = '';
    keyInput.placeholder = name ? t('label.keyUnchangedHint', 'Leave blank to keep current key') : '${OPENAI_API_KEY}';
  } else {
    // An ${ENV_VAR} reference is not a secret: show it as the placeholder,
    // never as a password value that renders as bullets and gets copied out.
    keyInput.value = storedEnvKey ? '' : (apiKey || '');
    keyInput.placeholder = storedEnvKey ? apiKey.trim() : '${OPENAI_API_KEY}';
    _syncKeyField();
  }
  // Vendor hint placeholders for the initially selected type.  Preserve the
  // "leave blank to keep current key" hint when editing a stored key.
  const _llmInit = provType || getSelectedValue();
  _applyTypePlaceholders(shimMap[_llmInit] || {}, {
    preserveKeyHint: !S._credentialVisible && !!name,
  });
  if (storedEnvKey) keyInput.placeholder = apiKey.trim();
  // The picker's setTree does not fire the change callback, so the modal's
  // initial selection needs the hint set explicitly.
  _applyShimHint(shimMap[_llmInit] || null);
  document.getElementById('provProxy').value = proxy || '';

  // URL template overrides
  const provCfg = name && S.configData ? S.configData.providers[name] : null;
  document.getElementById('provUrlTemplate').value = (provCfg && provCfg.url_template) || '';
  document.getElementById('provStreamUrlTemplate').value = (provCfg && provCfg.stream_url_template) || '';
  // Custom tools checkbox: config value > shim default
  const customToolsCb = document.getElementById('provCustomTools');
  if (provCfg && 'supports_custom_tools' in provCfg) {
    customToolsCb.checked = !!provCfg.supports_custom_tools;
  } else {
    const shimDefault = (shimMap[_llmInit] || {}).supports_custom_tools;
    customToolsCb.checked = !!shimDefault;
  }
  // Hoist system messages checkbox: a format that has no inline system role
  // locks it on; otherwise config value > shim default.
  _applyHoistState(shimMap[_llmInit] || {}, provCfg);
  // Preflight token count checkbox: config value only (no shim default)
  const preflightCb = document.getElementById('provPreflightTokens');
  preflightCb.checked = !!(provCfg && provCfg.preflight_token_count);
  // Permission widening: config value only (no shim default).  Off is the
  // safe state, so an absent key reads as unchecked.
  document.getElementById('provAllowWidening').checked =
    !!(provCfg && provCfg.allow_permission_widening);
  document.getElementById('provTimeout').value = (provCfg && provCfg.timeout != null) ? provCfg.timeout : '';
  document.getElementById('provTimeout').placeholder = (S.configData.server && S.configData.server.upstream_timeout) || 300;
  const maxToolDescEl = document.getElementById('provMaxToolDescLen');
  maxToolDescEl.value = (provCfg && provCfg.max_tool_description_length != null) ? provCfg.max_tool_description_length : '';
  const _selShim = shimMap[_llmInit] || {};
  maxToolDescEl.placeholder = _selShim.max_tool_description_length || '';
  document.getElementById('provModelsPath').value = (provCfg && provCfg.models_path) || '';
  // A new provider opened from the chooser, the shims page or the free-source
  // menu starts with the vendor's logo; an edit keeps what the entry stores.
  setLogoPickerValue((provCfg && provCfg.logo) || (isNew && (_selShim.logo || '')) || '', 'logoPicker');
  const logoDarkInput = document.getElementById('provLogoDark');
  if (logoDarkInput) {
    logoDarkInput.value = (provCfg && provCfg.logo_dark) || (isNew && (_selShim.logo_dark || '')) || '';
  }
  if (window._detectedHostIp) document.getElementById('provProxy').placeholder = t('placeholder.proxyHost', {host: window._detectedHostIp});
  // Generate capability checkboxes from model_types metadata
  // A new provider starts with nothing selected: which capabilities it serves
  // is the first decision, and pre-ticking one made the other three look like
  // opt-ins rather than peers.
  const provCaps = provCfg ? _getProviderCaps(provCfg, name) : [];
  _buildProvCapCheckboxes();
  for (const desc of S.configData?.model_types || []) {
    const chk = document.getElementById(`provCap${_capitalize(desc.name)}`);
    if (chk) chk.checked = provCaps.includes(desc.name);
  }
  // Generate non-LLM endpoint sections and fill each one's picker.
  _buildProvEndpointSections();
  const llmDesc = (S.configData?.model_types || []).find(d => d.is_llm);
  if (llmDesc) {
    const llmPicker = _ensureLlmFacePicker(llmDesc);
    llmPicker.setTree(llmTypeModel.roots, provType || '');
    _endpointPickers.set(llmDesc.name, llmPicker);
    _initFaceOrigin(llmDesc);
  }
  for (const desc of (S.configData?.model_types || []).filter(d => !d.is_llm)) {
    const picker = _endpointPickers.get(desc.name);
    if (!picker) continue;
    const tree = _endpointTree(desc);
    // The stored shim names the choice; without one, the bare format does.  A
    // shim this config names but that is no longer registered falls back to
    // the format it served.
    const shimName = provCfg ? (_faceValue(provCfg, desc, 'shim') || '') : '';
    const formatName = provCfg ? (_faceValue(provCfg, desc, 'format') || '') : '';
    const preferred = shimName || formatName;
    picker.setTree(tree.roots, preferred);
    // The picker keeps a value the tree does not offer (a dialect this build
    // does not list), so membership is asked explicitly: a shim that no
    // longer loads still falls back to the format it served.  With no format
    // to fall back to — the entry named only an unregistered shim — the shim
    // stays, so reopening the form does not rewrite it to the type default.
    if (preferred && !picker.has(preferred) && formatName) {
      picker.setTree(tree.roots, formatName);
    }
    const pathEl = document.getElementById(`provPath_${desc.name}`);
    if (pathEl) {
      const shimDef = shimMap[shimName] || {};
      const fmt = formatName || shimDef.format || '';
      // The default this choice produces: a change of choice may replace it,
      // and nothing else.  A shim's default path need not equal its format's.
      pathEl.dataset.defaultPath = shimDef.default_path || _descPathFor(desc, fmt);
      pathEl.value = provCfg
        ? (_faceValue(provCfg, desc, 'path') || pathEl.dataset.defaultPath)
        : '';
    }
    // Enabled unless the entry says otherwise; the endpoint keeps its
    // configuration either way, so the operator can turn it back on.
    const enabledEl = document.getElementById(`provTypeEnabled_${desc.name}`);
    if (enabledEl) {
      enabledEl.checked = !(provCfg && _faceValue(provCfg, desc, 'enabled') === false);
      syncEnabledLabel(enabledEl);
    }
    // The face's own host.  Empty means "inherit the provider's base_url", so
    // the placeholder shows what that is: an endpoint on another vendor has to
    // say so here, or it forwards to the chat host (#1595).  `faceRow` reads
    // the stored host and the candidate hosts together, so a face naming only
    // a format is compared against that format's shims rather than against
    // nothing (#1595 review).
    const faceBaseEl = document.getElementById(`provFaceBase_${desc.name}`);
    if (faceBaseEl) {
      const row = faceRow({
        entry: provCfg,
        desc,
        shims: S.configData?.registered_shims || [],
        inherited: provCfg ? undefined : baseUrl,
      });
      faceBaseEl.value = row.host;
      faceBaseEl.placeholder = row.inherited || t('placeholder.endpointBaseUrl');
      faceBaseEl.dataset.inherited = row.inherited;
      faceBaseEl.dataset.shimHosts = JSON.stringify(row.candidates);
      _markFaceHostMismatch(desc, faceBaseEl);
      faceBaseEl.oninput = () => _markFaceHostMismatch(desc, faceBaseEl);
    }
    _renderEndpointStatus(desc, provCfg);
    _initFaceOrigin(desc);
  }
  _renderLlmStatus(provCfg);
  // The LLM endpoint is the provider itself: its switch is `enabled`, the same
  // flag the card's toggle writes.  An automatically disabled provider opens
  // checked — the failure is on the status line, and saving with the box still
  // checked restores it once the shim is fixed.
  const llmEnabledEl = document.getElementById('provLlmEnabled');
  if (llmEnabledEl) {
    const auto = provCfg && provCfg._auto_disabled &&
      typeof provCfg._auto_disabled === 'object';
    llmEnabledEl.checked = auto ? true : !(provCfg && provCfg.enabled === false);
    syncEnabledLabel(llmEnabledEl);
  }
  toggleProvCapSection();
  // Reveal the key field for a free provider that already carries a key.
  _freeKeyRevealed = !!(provCfg && (provCfg.api_key || provCfg.token_command));
  _syncKeylessUI();
  // Reset to Basic on every open; the type closure is never re-run by a tab
  // switch, so choosing a type here and then visiting Auth changes nothing.
  _wireCredentialFields();
  _wireProviderFieldValidation();
  setProviderPane('basic');
  openModal('providerModal');
  // When editing, fetch the real (unmasked) key.  The value the script writes
  // is not an edit, so the drawer stays dismissable with a click outside it.
  if (name && S._credentialVisible) {
    api.get(`/admin/api/config/providers/${encodeURIComponent(name)}/key`).then(res => {
      if (res.api_key) {
        const rawKey = String(res.api_key);
        if (_isEnvKeyPlaceholder(rawKey)) {
          keyInput.value = '';
          keyInput.placeholder = rawKey.trim();
        } else {
          keyInput.value = rawKey;
        }
        _syncKeyField();
      }
    }).catch(() => {});
  }
}

function toggleProvCapSection() {
  for (const desc of S.configData?.model_types || []) {
    const chk = document.getElementById(`provCap${_capitalize(desc.name)}`);
    const sec = _faceSection(desc);
    if (sec) sec.classList.toggle('visible', chk?.checked || false);
    // A face ticked while its picker is still empty starts on the preset's
    // shim, so choosing a service once is enough.
    if (chk?.checked && sec && sec.dataset.manual !== '1' && !_faceShim(desc)) {
      _followPresetFace(desc, getSelectedValue());
      _renderFaceOrigin(desc);
    }
  }
  _renderCapsSummary();
}

/** The capabilities currently ticked, in the registry's order. */
function _tickedCapabilities() {
  return (S.configData?.model_types || []).filter(
    (desc) => document.getElementById(`provCap${_capitalize(desc.name)}`)?.checked,
  );
}

/**
 * Mirror the ticked capabilities on the Basic pane and on the tab itself.
 *
 * The Basic pane is a summary, like its credential card: it says what the
 * provider serves and offers one way to change it.  The count on the tab
 * answers the same question without opening the pane, which is the one thing a
 * hidden form cannot do.
 */
/** One face on the Basic pane: its badge, the shim it uses, and whether the
 *  preset or the operator chose it. */
function _faceSummaryRow(name) {
  const desc = (S.configData?.model_types || []).find(d => d.name === name);
  const shim = desc ? _faceShim(desc) : '';
  const origin = desc ? _faceOrigin(desc) : '';
  const originKey = origin === 'manual' ? 'label.faceOriginManual' : 'label.faceOriginPreset';
  const originTag = origin
    ? `<span class="face-origin${origin === 'manual' ? ' is-manual' : ''}">${esc(t(originKey))}</span>`
    : '';
  return `<div class="face-sum-row">${_capBadgesHtml([name], { cfg: _editingCfg() })}`
    + `<code class="face-sum-shim">${esc(shim || '—')}</code>${originTag}</div>`;
}

function _renderCapsSummary() {
  const ticked = _tickedCapabilities().map((desc) => desc.name);
  const chips = document.getElementById('provCapsChips');
  if (chips) {
    // The card's own tags, colours included: the summary should look like the
    // thing it summarises, and a capability has one visual language in this
    // console.  A grey icon here read as "disabled" on a provider that serves.
    chips.innerHTML = ticked.length
      ? ticked.map(_faceSummaryRow).join('')
      : `<span class="prov-field-hint">${esc(_credentialText('prov.capsNone', 'None selected'))}</span>`;
  }
  const count = document.getElementById('provCapsCount');
  if (count) {
    count.textContent = String(ticked.length);
    count.hidden = ticked.length === 0;
  }
}

// ── Data-driven UI builders ─────────────────────────────────────────

/**
 * Build capability checkboxes inside #provCapChecks from model_types metadata.
 * Called each time the provider modal opens.
 */
function _buildProvCapCheckboxes() {
  const container = document.getElementById('provCapChecks');
  if (!container) return;
  container.innerHTML = '';
  for (const desc of S.configData?.model_types || []) {
    const label = document.createElement('label');
    label.id = `provCap${_capitalize(desc.name)}Wrap`;
    const labelText = typeLabel(desc.name);
    // The icon is the one the capability badges carry, so the checkbox and the
    // badge a saved provider shows are recognisably the same thing.
    const icon = desc.icon_svg || _CAP_ICONS[desc.name] || '';
    label.classList.add('prov-cap-check');
    // The icon keeps the capability's own hue (`cap-badge-*`), the same one its
    // badges wear, so the tick row and the card name each type the same way.
    const inkClass = desc.badge_class ? ` ${desc.badge_class}` : '';
    label.innerHTML = `<input type="checkbox" id="provCap${_capitalize(desc.name)}" onchange="toggleProvCapSection()">`
      + (icon ? `<span class="prov-cap-ico${inkClass}" aria-hidden="true">${icon}</span>` : '')
      + ` <span>${esc(labelText)}</span>`;
    container.appendChild(label);
  }
}

/**
 * Build non-LLM endpoint sections inside #provNonLlmSections from model_types metadata.
 * Called each time the provider modal opens.
 */
/** One endpoint's setting: the face block first, the flat key after it. */
function _faceValue(cfg, desc, field) {
  const flatKey = {
    shim: desc.config_shim_key,
    format: desc.config_format_key,
    path: desc.config_path_key,
    base_url: `${desc.name}_base_url`,
  }[field];
  return readFace(cfg, desc.name, field, flatKey);
}

/** Warn, on the endpoint's own row, when it will forward to the chat host.
 *
 *  The runtime logs this too (`config/typed.py::_face_base_url`); the panel
 *  says it where the operator can act on it.  The comparison is the shared
 *  `faceHostMismatch`, over the same candidate hosts `faceRow` resolved, so
 *  the panel and the gateway agree about what "another vendor" means (origin,
 *  not hostname alone; every shim of the format, not the first one).
 */
function _markFaceHostMismatch(desc, el) {
  let candidates = [];
  try {
    candidates = JSON.parse(el.dataset.shimHosts || '[]');
  } catch {
    candidates = [];
  }
  const mismatch = !el.value.trim()
    && faceHostMismatch(el.dataset.inherited, candidates);
  el.classList.toggle('is-host-mismatch', mismatch);
  el.title = mismatch ? t('hint.endpointHostMismatch') : '';
}

function _buildProvEndpointSections() {
  const container = document.getElementById('provNonLlmSections');
  if (!container) return;
  container.innerHTML = '';
  _endpointPickers.clear();
  for (const desc of (S.configData?.model_types || []).filter(d => !d.is_llm)) {
    const section = document.createElement('div');
    section.className = 'endpoint-section';
    section.id = `provEndpoint_${desc.name}`;
    const endpointLabel = t('label.' + desc.name + 'Endpoint') || (desc.name.charAt(0).toUpperCase() + desc.name.slice(1) + ' Endpoint');
    const pathLabel = t('label.' + desc.name + 'Path') || (desc.name.charAt(0).toUpperCase() + desc.name.slice(1) + ' Path');
    const dotColor = cssValue(desc.color) || 'var(--hairline)';
    // One dropdown, as on the LLM endpoint: a vendor serves one dialect per
    // model type, so the shim and the bare format are the same choice at
    // different levels.  The path is a peer field: with a 58% basis on the
    // picker it was squeezed to about 140px.
    section.innerHTML = `
      <div class="section-label"><span class="dot" style="background:${cssValue(dotColor)}"></span> <span>${esc(endpointLabel)}</span>
        <label class="endpoint-enabled" title="${esc(t('hint.typeEnabled'))}">
          <input type="checkbox" id="provTypeEnabled_${desc.name}" onchange="syncEnabledLabel(this)">
          <span data-enabled-label>${esc(t('label.enabled'))}</span>
        </label>
        <span class="face-origin" id="provFaceOrigin_${esc(desc.name)}" hidden></span>
        <button type="button" class="btn btn-sm face-reset" id="provFaceReset_${esc(desc.name)}" hidden>${esc(t('btn.faceResetPreset'))}</button>
      </div>
      <div class="endpoint-status" id="provTypeStatus_${desc.name}" role="status" hidden></div>
      <div class="form-row">
        <div class="form-group" style="flex:1 1 0;min-width:0">
          <label>${esc(t('label.endpointSource'))}</label>
          <div class="type-picker" id="provEndpointPicker_${desc.name}">
            <button type="button" id="provEndpointTrigger_${desc.name}" class="type-picker-trigger">
              <img id="provEndpointLogo_${desc.name}" class="type-picker-logo" src="" alt="" style="display:none" onerror="this.style.display='none'">
              <span id="provEndpointLabel_${desc.name}" class="tp-trigger-label tp-placeholder"></span>
              <svg class="type-picker-chevron" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="6 9 12 15 18 9"/></svg>
            </button>
            <div class="menu type-picker-dropdown" id="provEndpointDropdown_${desc.name}">
              <div class="tp-list" id="provEndpointList_${desc.name}" role="listbox"></div>
            </div>
          </div>
          <div class="field-hint">${esc(t('hint.endpointSource'))}</div>
          <input type="hidden" id="provShim_${desc.name}">
        </div>
        <div class="form-group" style="flex:1 1 0;min-width:0">
          <label>${esc(pathLabel)}</label>
          <input type="text" id="provPath_${desc.name}" placeholder="${esc(_descPathFor(desc, (desc.formats || [])[0]))}">
        </div>
      </div>
      <div class="form-group">
        <label>${esc(t('label.endpointBaseUrl'))} <span style="font-weight:normal;color:var(--text-dim)">${esc(t('label.inheritsProviderBase'))}</span></label>
        <input type="text" id="provFaceBase_${desc.name}" placeholder="${esc(t('placeholder.endpointBaseUrl'))}">
        <div class="field-hint">${esc(t('hint.endpointBaseUrl'))}</div>
      </div>`;
    container.appendChild(section);
    const picker = createTypePicker({
      wrapper: section.querySelector(`#provEndpointPicker_${desc.name}`),
      trigger: section.querySelector(`#provEndpointTrigger_${desc.name}`),
      dropdown: section.querySelector(`#provEndpointDropdown_${desc.name}`),
      list: section.querySelector(`#provEndpointList_${desc.name}`),
      label: section.querySelector(`#provEndpointLabel_${desc.name}`),
      logo: section.querySelector(`#provEndpointLogo_${desc.name}`),
      hidden: section.querySelector(`#provShim_${desc.name}`),
      viewToggle: false,
      onChange: (value) => _onFaceChange(desc, value),
    });
    picker.init();
    _endpointPickers.set(desc.name, picker);
    section.querySelector(`#provFaceReset_${desc.name}`).addEventListener('click', () => _resetFace(desc));
  }
}

/** The block a face's controls live in: the LLM endpoint is static markup,
 *  the typed endpoints are built per open. */
function _faceSection(desc) {
  return document.getElementById(desc.is_llm ? 'provLlmSection' : `provEndpoint_${desc.name}`);
}

/** A face's own shim value (the LLM face's is the saved `type`). */
function _faceShim(desc) {
  return document.getElementById(`provShim_${desc.name}`)?.value || '';
}

/** One face's picker changed: record who chose, then repaint.  The LLM face
 *  has no path or host to refill, so only the typed faces apply the choice. */
function _onFaceChange(desc, value) {
  if (desc.is_llm) {
    if (_llmShimRefill) _llmShimRefill(value);
  } else {
    _applyEndpointChoice(desc, value);
  }
  // A pick the operator makes is theirs: the preset stops steering this
  // face, unless the pick is the preset's own.
  if (!_presetDriven) {
    _faceSection(desc).dataset.manual = value === _presetShimFor(desc, getSelectedValue()) ? '' : '1';
  }
  _renderFaceOrigin(desc);
  _renderCapsSummary();
}

/** Hand a face back to the preset.  The picker only fires a change when the
 *  value moves; a face that already holds the preset's offer would otherwise
 *  keep its Manual badge while the flag underneath had flipped. */
function _resetFace(desc) {
  _faceSection(desc).dataset.manual = '';
  _followPresetFace(desc, getSelectedValue());
  _renderFaceOrigin(desc);
  _renderCapsSummary();
}

/** The LLM face's picker: the same tree as the preset, in tree view so a
 *  vendor's every base type can be chosen. */
let _llmFacePicker = null;
function _ensureLlmFacePicker(desc) {
  if (_llmFacePicker) return _llmFacePicker;
  const el = id => document.getElementById(id);
  _llmFacePicker = createTypePicker({
    wrapper: el('provLlmPicker'),
    trigger: el('provLlmTrigger'),
    dropdown: el('provLlmDropdown'),
    list: el('provLlmList'),
    label: el('provLlmLabel'),
    logo: el('provLlmLogo'),
    hidden: el('provShim_llm'),
    viewToggle: false,
    view: 'tree',
    onChange: (value) => _onFaceChange(desc, value),
  });
  _llmFacePicker.init();
  el('provFaceReset_llm').addEventListener('click', () => _resetFace(desc));
  return _llmFacePicker;
}

/** Set while the preset (not the operator) moves a face's picker. */
let _presetDriven = false;

/** Set by the open drawer: refill the host, key variable and defaults for a
 *  new LLM shim. */
let _llmShimRefill = null;

/** The shim the preset offers for a typed face: the first registered shim of
 *  that model type from the same vendor as the preset's shim.  Null when the
 *  preset is a bare format, or its vendor has no shim of that type. */
function _presetShimFor(desc, preset) {
  return presetShimFor(S.configData?.registered_shims || [], desc, preset);
}

/** Move one face's picker to what the preset offers (no-op without an offer). */
function _followPresetFace(desc, preset) {
  const picker = _endpointPickers.get(desc.name);
  const target = _presetShimFor(desc, preset);
  if (!picker || !target || !picker.has(target)) return;
  _presetDriven = true;
  try {
    picker.select(target);
  } finally {
    _presetDriven = false;
  }
}

/** The preset changed: every face the operator has not set by hand follows. */
function _followPreset(preset) {
  for (const desc of S.configData?.model_types || []) {
    const section = _faceSection(desc);
    if (section) {
      const next = afterPresetChange({
        manual: section.dataset.manual === '1',
        value: _faceShim(desc),
        target: _presetShimFor(desc, preset),
      });
      if (next.move) _followPresetFace(desc, preset);
      section.dataset.manual = next.manual ? '1' : '';
    }
    _renderFaceOrigin(desc);
  }
  _renderCapsSummary();
}

/** Decide on open whether a stored face follows the preset or was set by
 *  hand.  Derived from the entry, never stored, so an old config opens exactly
 *  as it was written. */
function _initFaceOrigin(desc) {
  const section = _faceSection(desc);
  if (!section) return;
  section.dataset.manual = initialManual(
    _faceShim(desc), _presetShimFor(desc, getSelectedValue())) ? '1' : '';
  _renderFaceOrigin(desc);
}

/** Origin of a face for display: 'preset', 'manual', or '' when the preset
 *  offers nothing for it. */
function _faceOrigin(desc) {
  const section = _faceSection(desc);
  if (!section) return '';
  return faceOrigin({
    preset: getSelectedValue(),
    value: _faceShim(desc),
    target: _presetShimFor(desc, getSelectedValue()),
    manual: section.dataset.manual === '1',
  });
}

function _renderFaceOrigin(desc) {
  const origin = _faceOrigin(desc);
  const tag = document.getElementById(`provFaceOrigin_${desc.name}`);
  const reset = document.getElementById(`provFaceReset_${desc.name}`);
  if (tag) {
    tag.hidden = !origin;
    tag.textContent = origin === 'manual' ? t('label.faceOriginManual') : t('label.faceOriginPreset');
    tag.classList.toggle('is-manual', origin === 'manual');
  }
  if (reset) reset.hidden = origin !== 'manual' || !_presetShimFor(desc, getSelectedValue());
  if (desc.is_llm) _renderLlmPresetHint(desc);
}

/** Tell the operator when the chosen preset has no LLM shim for this face. */
function _renderLlmPresetHint(desc) {
  const el = document.getElementById('provLlmPresetHint');
  if (!el) return;
  const preset = getSelectedValue();
  const show = Boolean(preset) && !_presetShimFor(desc, preset) && !_faceShim(desc);
  el.textContent = show ? t('hint.presetNoLlmShim') : '';
  el.hidden = !show;
}

/** The picker trees of the open provider modal, keyed by model type. */
const _endpointPickers = new Map();

/** The tree one typed endpoint's picker shows: its bare formats and its own
 *  shims, in two sections.  See `buildEndpointTypeModel` for why the two
 *  halves are keyed apart. */
function _endpointTree(desc) {
  const shims = (S.configData?.registered_shims || [])
    .filter(s => s.model_type === desc.name);
  return buildEndpointTypeModel(shims, desc.formats || []);
}

/**
 * Apply a typed endpoint choice: the shim fills the path and connection
 * defaults, a bare format fills the path.  Only empty fields are filled, so
 * the operator's own values win.
 *
 * The path field remembers the *default value* it currently holds, not the
 * format it came from: a shim's default path need not equal its format's, so
 * a format-keyed marker would call a shim default "the operator's own" (and
 * keep it) or replace a value the operator typed (when it happened to equal
 * a type default).
 */
function _applyEndpointChoice(desc, value) {
  const shim = (S.configData?.registered_shims || [])
    .find(s => s.name === value);
  const format = shim ? shim.format : value;
  const nextDefault = (shim && shim.default_path) || _descPathFor(desc, format);
  const pathEl = document.getElementById(`provPath_${desc.name}`);
  if (pathEl) {
    // Replace a path that is still the previous choice's default; keep
    // anything else the operator put there.
    const previousDefault = pathEl.dataset.defaultPath || '';
    if (!pathEl.value.trim() || pathEl.value.trim() === previousDefault) {
      pathEl.value = nextDefault;
    }
    pathEl.dataset.defaultPath = nextDefault;
  }
  // The candidate hosts were resolved from the stored choice when the row
  // opened; this one may be a different shim or a different format, so the set
  // the marker compares against is recomputed here rather than left stale
  // (#1595 review).
  _refreshFaceCandidates(desc);
  if (!shim) return;
  const urlInput = document.getElementById('provBaseUrl');
  if (urlInput && !urlInput.value.trim()) urlInput.value = shim.default_base_url || '';
  const keyInput = document.getElementById('provApiKey');
  if (keyInput && !keyInput.value.trim()) {
    _applyTypePlaceholders(shim, {
      preserveKeyHint: !S._credentialVisible && !!_editingProviderName,
    });
  }
}

/** Re-resolve the endpoint row's candidate hosts from the picker's value.
 *
 *  `dataset.shimHosts` is written when the drawer opens.  Choosing another
 *  shim or another format after that changes which hosts the endpoint would
 *  forward to, and a marker comparing against the old set either stays quiet
 *  on a real mismatch or lights up on a correct configuration.
 */
function _refreshFaceCandidates(desc) {
  const el = document.getElementById(`provFaceBase_${desc.name}`);
  if (!el) return;
  const shims = S.configData?.registered_shims || [];
  const value = document.getElementById(`provShim_${desc.name}`)?.value || '';
  const chosen = shims.find(s => s.name === value);
  el.dataset.shimHosts = JSON.stringify(faceCandidateHosts(shims, {
    modelType: desc.name,
    format: chosen ? chosen.format : value,
    shim: chosen ? chosen.name : '',
  }));
  _markFaceHostMismatch(desc, el);
}

/** The endpoint path a format defaults to, or the type's own default.
 *  Google embeddings put the model in the path, so the format decides. */
function _descPathFor(desc, format) {
  const paths = desc?.default_paths || {};
  return paths[format] || desc?.default_path || '';
}

/** A degraded marker's user-facing words.
 *
 *  The marker's `reason` is the server's own sentence, in English; the visible
 *  text shows the translated category instead, and :func:`_degradedDetail`
 *  appends the reason where there is room (a hover).
 */
function _degradedWhy(marker, fallbackKey = 'provider.endpointDegraded') {
  if (!marker) return t(fallbackKey);
  const key = categoryKey(marker.category);
  return key ? t(key) : t(fallbackKey);
}

/** The words to fall back on when a marker carries no known category.
 *
 *  A whole-provider failure (`_auto_disabled`) reads differently from one
 *  endpoint being skipped, so the tooltip says which happened.
 */
function _degradedFallback(cfg) {
  const whole = cfg && typeof cfg === 'object' ? cfg._auto_disabled : null;
  return whole && typeof whole === 'object' && !Array.isArray(whole)
    ? 'provider.autoDisabled'
    : 'provider.endpointDegraded';
}

/** A marker's hover text: the translated category, then the server's own
 *  sentence.
 *
 *  The category is what the panel can translate; the reason is the only
 *  place the actual fault — which shim, which field — is named, so a hover
 *  carries both rather than hiding the detail behind the gateway log.
 */
function _degradedDetail(marker, fallbackKey = 'provider.endpointDegraded') {
  const why = _degradedWhy(marker, fallbackKey);
  const reason = marker && typeof marker.reason === 'string' ? marker.reason.trim() : '';
  return reason && reason !== why ? `${why} — ${reason}` : why;
}

/** Say what an endpoint is doing when it is not routing.
 *
 *  The switch beside it is the operator's intent, not the endpoint's state: an
 *  endpoint that failed to parse stays "enabled", because unchecking it here
 *  would turn the automatic failure into a manual disable on the next save —
 *  fixing the shim afterwards would leave it off.  The failure is reported on
 *  its own line, with the reason, so the editor never reads as if all is well.
 */
function _renderEndpointStatus(desc, provCfg) {
  const el = document.getElementById(`provTypeStatus_${desc.name}`);
  if (!el) return;
  const state = endpointState(provCfg, desc.name);
  if (state === 'degraded') {
    const marker = degradedMarker(provCfg, desc.name);
    const reason = _degradedWhy(marker, _degradedFallback(provCfg));
    el.hidden = false;
    el.className = 'endpoint-status is-error';
    el.title = _degradedDetail(marker, _degradedFallback(provCfg));
    el.innerHTML = `<span class="endpoint-status-icon" aria-hidden="true">&#9888;</span><span>${esc(t('provider.endpointAutoDisabled', { reason }))}</span>`;
    return;
  }
  if (state === 'disabled') {
    el.hidden = false;
    el.className = 'endpoint-status is-off';
    el.title = '';
    el.textContent = t('provider.endpointOff');
    return;
  }
  el.hidden = true;
  el.className = 'endpoint-status';
  el.title = '';
  el.textContent = '';
}

function _renderLlmStatus(provCfg) {
  const el = document.getElementById('provLlmStatus');
  if (!el) return;
  const marker = provCfg && typeof provCfg._auto_disabled === 'object' && provCfg._auto_disabled
    ? provCfg._auto_disabled : null;
  if (!marker) {
    el.hidden = true;
    el.className = 'endpoint-status';
    el.title = '';
    el.textContent = '';
    return;
  }
  const reason = _degradedWhy(marker, 'provider.autoDisabled');
  el.hidden = false;
  el.className = 'endpoint-status is-error';
  el.title = _degradedDetail(marker, 'provider.autoDisabled');
  el.innerHTML = `<span class="endpoint-status-icon" aria-hidden="true">&#9888;</span><span>${esc(t('provider.endpointAutoDisabled', { reason }))}</span>`;
}

/**
 * Build provider filter seg-control options from model_types metadata.
 * Appends type options after the static "All" option.
 * Called once after config loads.
 */
function _buildProviderSegControls() {
  const seg = document.getElementById('providerSeg');
  if (!seg) return;
  // Remove all children except the static "All" option (first div child)
  const allDiv = seg.querySelector(':scope > div:first-child');
  while (seg.lastChild && seg.lastChild !== allDiv) seg.removeChild(seg.lastChild);
  const types = S.configData?.model_types || [];
  if (!types.some(desc => desc.name === S._providerFilter)) S._providerFilter = 'all';
  if (allDiv) {
    const all = S._providerFilter === 'all';
    allDiv.classList.toggle('active', all);
    allDiv.setAttribute('aria-checked', String(all));
    allDiv.tabIndex = all ? 0 : -1;
  }
  for (const desc of types) {
    // A listener, not an attribute string: an apostrophe in a type name would
    // otherwise end the literal this compiles from (issue #1394).  The option
    // itself, mark included, comes from the shared type-switch builder.
    const holder = document.createElement('div');
    holder.innerHTML = typeOptionHtml(desc.name, {
      checked: S._providerFilter === desc.name,
      label: esc(typeLabel(desc.name)),
    });
    const div = holder.firstElementChild;
    // Same type ink as the Models filter and the model drawer's type switch.
    div.classList.add('model-type-option', desc.badge_class || `cap-badge-${desc.name}`);
    div.addEventListener('click', () => switchProviderFilter(div, desc.name));
    seg.appendChild(div);
  }
}

/**
 * Inject a dynamic <style> tag for dot and endpoint colours from metadata.
 *
 * The type *badge* is not painted here any more (#1487): a tag's colour is a
 * `--tag-*` ink declared by the theme and its fill is the one 8% recipe, so
 * the stylesheet owns both.  What stays dynamic is the dot — decoration, not
 * text — and the endpoint section's tint.
 */
function _injectTypeStyles(modelTypes) {
  let css = '';
  for (const desc of modelTypes) {
    if (desc.color) {
      css += `.dot-${desc.name} { background:${desc.color}; }\n`;
      // Visible endpoint section gets a colored left border and tinted background
      if (!desc.is_llm) {
        css += `#provEndpoint_${desc.name}.visible { border-left-color:${desc.color};background:color-mix(in srgb, ${desc.color} 2%, transparent); }\n`;
      }
    }
  }
  let el = document.getElementById('dynamic-type-styles');
  if (!el) { el = document.createElement('style'); el.id = 'dynamic-type-styles'; document.head.appendChild(el); }
  el.textContent = css;
}

// ── Multi-key management ────────────────────────────────────────────

function _syncKeyField() {
  if (!_keyFieldIsMulti) {
    // Currently in single-input mode — check if value has commas
    const val = document.getElementById('provApiKey').value;
    if (val.includes(',')) {
      const keys = val.split(',').map(k => k.trim()).filter(Boolean);
      _showMultiKeyUI(keys);
    }
  }
  // In multi mode, _syncKeyField is a no-op (entries manage themselves)
}

function _promoteToMultiKey() {
  const input = document.getElementById('provApiKey');
  const currentKey = input.value.trim();
  const keys = currentKey ? [currentKey, ''] : ['', ''];
  _showMultiKeyUI(keys);
  // Focus the new empty entry
  const inputs = document.querySelectorAll('#provApiKeyMultiBox .multi-key-row input');
  if (inputs.length > 1) inputs[inputs.length - 1].focus();
}

function _showMultiKeyUI(keys) {
  document.getElementById('provApiKeyRow').style.display = 'none';
  document.getElementById('provApiKeySingleFooter').style.display = 'none';
  document.getElementById('provApiKeyMultiBox').style.display = '';
  _keyFieldIsMulti = true;
  _keyFieldVisible = document.getElementById('provApiKey').type === 'text';
  _renderMultiKeys(keys);
}

function _renderMultiKeys(keys) {
  const box = document.getElementById('provApiKeyMultiBox');
  const inputType = _keyFieldVisible ? 'text' : 'password';
  const delSvg = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg>';
  const eyeSvg = _keyFieldVisible
    ? '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94"/><path d="M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19"/><line x1="1" y1="1" x2="23" y2="23"/></svg>'
    : '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>';

  let html = '<div class="multi-key-list">';
  keys.forEach((k, i) => {
    html += `<div class="multi-key-row">
      <input type="${inputType}" class="key-input" value="${esc(k)}" data-key-idx="${i}" placeholder="${t('label.apiKeyN', {n: i + 1})}" oncopy="return this.type !== 'password'" oncut="return this.type !== 'password'">
      <button type="button" class="icon-btn" onclick="_removeKeyEntry(${i})" title="${esc(t('btn.remove'))}">${delSvg}</button>
    </div>`;
  });
  html += '</div>';
  html += `<div class="multi-key-footer">
    <button type="button" class="btn btn-sm" onclick="_addKeyEntry()">+ ${t('label.addKey')}</button>
    <button type="button" class="icon-btn" onclick="toggleModalKeyVisibility()" title="${esc(t('btn.toggleVisibility'))}">${eyeSvg}</button>
    <button type="button" class="icon-btn" onclick="copyModalKey()" title="${esc(t('btn.copy'))}"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg></button>
    <span class="key-count">${t('label.keyCount', {count: keys.length})}</span>
  </div>`;
  box.innerHTML = html;
}

function _getMultiKeys() {
  const inputs = document.querySelectorAll('#provApiKeyMultiBox .multi-key-row input');
  return [...inputs].map(el => el.value.trim()).filter(Boolean);
}

function _addKeyEntry() {
  const keys = _getMultiKeys();
  keys.push('');
  _renderMultiKeys(keys);
  // Focus the new empty input
  const inputs = document.querySelectorAll('#provApiKeyMultiBox .multi-key-row input');
  if (inputs.length) inputs[inputs.length - 1].focus();
}

function _removeKeyEntry(idx) {
  const keys = _getMultiKeys();
  keys.splice(idx, 1);
  if (keys.length <= 1) {
    // Switch back to single input
    const input = document.getElementById('provApiKey');
    input.value = keys[0] || '';
    input.type = _keyFieldVisible ? 'text' : 'password';
    document.getElementById('provApiKeyRow').style.display = '';
    document.getElementById('provApiKeySingleFooter').style.display = '';
    document.getElementById('provApiKeyMultiBox').style.display = 'none';
    _keyFieldIsMulti = false;
  } else {
    _renderMultiKeys(keys);
  }
}

function _resetKeyField() {
  document.getElementById('provApiKeyRow').style.display = '';
  document.getElementById('provApiKeySingleFooter').style.display = '';
  document.getElementById('provApiKeyMultiBox').style.display = 'none';
  document.getElementById('provApiKeyMultiBox').innerHTML = '';
  _keyFieldIsMulti = false;
  _keyFieldVisible = false;
}

function _getKeyFieldValue() {
  if (_keyFieldIsMulti) {
    return _getMultiKeys().join(',');
  }
  return document.getElementById('provApiKey').value.trim();
}

function toggleModalKeyVisibility() {
  if (_keyFieldIsMulti) {
    _keyFieldVisible = !_keyFieldVisible;
    const inputs = document.querySelectorAll('#provApiKeyMultiBox .multi-key-row input');
    inputs.forEach(el => { el.type = _keyFieldVisible ? 'text' : 'password'; });
    // Re-render to update eye icon
    _renderMultiKeys(_getMultiKeys());
  } else {
    const input = document.getElementById('provApiKey');
    input.type = input.type === 'password' ? 'text' : 'password';
  }
}

async function copyModalKey() {
  const val = _getKeyFieldValue();
  try {
    await navigator.clipboard.writeText(val);
    if (_editingProviderName) {
      api.post(`/admin/api/config/providers/${encodeURIComponent(_editingProviderName)}/key/copy`).catch(() => {});
    }
    showToast(t('toast.copied'));
  } catch(e) {
    showToast(t('toast.copyFailed'), 'error');
  }
}

// ── Provider filter / view ──────────────────────────────────────────

function _activateSegChild(el) {
  el.parentElement.querySelectorAll(':scope > div').forEach(s => {
    s.classList.remove('active');
    if (s.hasAttribute('role')) { s.setAttribute('aria-checked', 'false'); s.setAttribute('tabindex', '-1'); }
  });
  el.classList.add('active');
  if (el.hasAttribute('role')) { el.setAttribute('aria-checked', 'true'); el.setAttribute('tabindex', '0'); }
}

function switchProviderFilter(el, filter) {
  _activateSegChild(el);
  S._providerFilter = filter;
  if (S.currentTab === 'providers') window.writeRoute?.({ params: { type: filter === 'all' ? '' : filter } });
  _pinnedOrder = null;
  renderProviders();
}

/** The providers page's status facet, with counts over the current slice. */
function _buildProviderStatusSeg(counts) {
  const seg = document.getElementById('providerStatusSeg');
  if (!seg) return;
  const options = [
    ['all', 'providerFilter.all'],
    ['problem', 'providerFilter.problem'],
    ['off', 'providerFilter.off'],
  ];
  seg.innerHTML = options.map(([value, key]) => {
    const active = (S._providerStatus || 'all') === value;
    return `<div class="${active ? 'active' : ''}" role="radio" data-status="${value}"`
      + ` aria-checked="${active}" tabindex="${active ? '0' : '-1'}"`
      + ` onclick="setProviderStatus(${jsArg(value)})"`
      + ` onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();setProviderStatus(${jsArg(value)})}">`
      + `<span data-i18n="${key}">${esc(t(key))}</span><span class="seg-count">${counts[value] ?? 0}</span></div>`;
  }).join('');
}

function setProviderStatus(value) {
  S._providerStatus = value;
  if (S.currentTab === 'providers') window.writeRoute?.({ params: { status: value === 'all' ? '' : value } });
  _pinnedOrder = null;
  renderProviders();
}
window.setProviderStatus = setProviderStatus;

/** The shim ids present in the current config, flat entries and group channels. */
function _providerShimNames(entries, groups) {
  const names = new Set();
  for (const [name, cfg] of entries || []) {
    const shim = providerTypeName(cfg, name);
    if (shim) names.add(shim);
  }
  for (const [, group] of groups || []) {
    for (const channel of Object.values((group && group.channels) || {})) {
      if (!channel) continue;
      const shim = providerTypeName(channel, channel.id || '');
      if (shim) names.add(shim);
    }
  }
  return [...names].sort((a, b) => a.localeCompare(b));
}

/** Rebuild the shim filter choices, keeping the selected one when it exists. */
function _buildProviderShimFilter(entries, groups) {
  const sel = document.getElementById('providerShimFilter');
  if (!sel) return;
  const names = _providerShimNames(entries, groups);
  if (S._providerShimFilter && !names.includes(S._providerShimFilter)) {
    S._providerShimFilter = '';
  }
  sel.innerHTML = `<option value="">${esc(t('providerFilter.allShims'))}</option>`
    + names.map((name) => `<option value="${esc(name)}">${esc(name)}</option>`).join('');
  sel.value = S._providerShimFilter || '';
}

function setProviderShimFilter(value) {
  S._providerShimFilter = value || '';
  if (S.currentTab === 'providers') {
    window.writeRoute?.({ params: { shim: S._providerShimFilter } });
  }
  _pinnedOrder = null;
  renderProviders();
}
window.setProviderShimFilter = setProviderShimFilter;

function sortProviders(key) {
  if (key !== 'shim') return;
  if (S._providerSortKey === 'shim') {
    S._providerSortDir = S._providerSortDir === 'asc' ? 'desc' : 'asc';
  } else {
    S._providerSortKey = 'shim';
    S._providerSortDir = 'asc';
  }
  _pinnedOrder = null;
  renderProviders();
}
window.sortProviders = sortProviders;

function _syncProviderSortHeader() {
  const el = document.getElementById('providerSortShim');
  if (!el) return;
  const active = S._providerSortKey === 'shim';
  setSortClass(el, active, S._providerSortDir);
  el.setAttribute('aria-sort', active
    ? (S._providerSortDir === 'desc' ? 'descending' : 'ascending')
    : 'none');
}

// The order currently on screen, pinned across a switch flip so the row does
// not jump to the tail under the pointer.  A filter change or a fresh visit to
// the tab clears it, which is when the sort is expected to run again.
let _pinnedOrder = null;

/** The provider names in the order the active view shows them. */
function _currentProviderOrder() {
  const sel = _isListView()
    ? '#providerListWrap tr.provider-row[data-provider]'
    : '#providerGrid .provider-card[data-provider]';
  return Array.from(document.querySelectorAll(sel), el => el.dataset.provider);
}

/** Restore the list without turning a history read into a history write. */
export function applyProviderRoute(route) {
  const search = document.getElementById('providerSearch');
  if (search) search.value = route.params.q || '';
  S._providerFilter = route.params.type || 'all';
  S._providerShimFilter = route.params.shim || '';
  const status = route.params.status;
  S._providerStatus = status === 'off' || status === 'problem' ? status : 'all';
  _pinnedOrder = null;
  if (S.configData) {
    _buildProviderSegControls();
    renderProviders();
  }
}

/** Search input: a new query is a fresh view, so the list re-sorts. */
function onProviderSearch() {
  _pinnedOrder = null;
  renderProviders();
  // The search is part of the address, so a reload or a shared link restores
  // it (#1521).
  if (S.currentTab === 'providers') {
    window.writeRoute?.({ params: { q: (document.getElementById('providerSearch')?.value || '').trim() } });
  }
}
window.onProviderSearch = onProviderSearch;

/** Show the shared filter Reset only while a provider filter is active. */
function _syncProviderFilterReset(query) {
  const btn = document.getElementById('providerResetBtn');
  if (!btn) return;
  const active = !!query
    || (S._providerFilter || 'all') !== 'all'
    || !!S._providerShimFilter
    || (S._providerStatus || 'all') !== 'all';
  btn.classList.toggle('visible', active);
}

/** The reset the filtered-empty message offers. */
function clearProviderSearch() {
  const input = document.getElementById('providerSearch');
  if (input) input.value = '';
  S._providerFilter = 'all';
  S._providerShimFilter = '';
  S._providerStatus = 'all';
  _pinnedOrder = null;
  _buildProviderSegControls();
  renderProviders();
  if (S.currentTab === 'providers') window.writeRoute?.({ params: { q: '', type: '', shim: '', status: '' } });
}

// Below this width a row layout has no room left, so list view falls back to
// cards. The preference is still remembered — only the class is dropped.
const _LIST_VIEW_MIN_WIDTH = 700;
const _listViewViable = window.matchMedia(`(min-width: ${_LIST_VIEW_MIN_WIDTH}px)`);

/** Whether the list (table) view is the active one. */
function _isListView() {
  return _providerViewMode === 'list' && _listViewViable.matches;
}

function _applyProviderView() {
  const useList = _isListView();
  const wrap = document.getElementById('providerListWrap');
  const grid = document.getElementById('providerGrid');
  if (wrap) wrap.hidden = !useList;
  if (grid) grid.style.display = useList ? 'none' : '';
}

/** Write rendered rows into whichever view is active. */
function _setProviderMarkup(html) {
  const tbody = document.getElementById('providerTableBody');
  const grid = document.getElementById('providerGrid');
  if (_isListView()) {
    if (tbody) tbody.innerHTML = html;
    if (grid) grid.innerHTML = '';
  } else {
    if (grid) grid.innerHTML = html;
    if (tbody) tbody.innerHTML = '';
  }
  _applyProviderView();
}

/** An empty or "nothing matches" line, in the shape the active view needs. */
function _setProvidersMessage(text) {
  if (_isListView()) {
    _setProviderMarkup(`<tr><td class="provider-empty" colspan="5">${esc(text)}</td></tr>`);
  } else {
    _setProvidersMessageInGrid(text);
  }
}

function _setProvidersMessageInGrid(text) {
  const grid = document.getElementById('providerGrid');
  if (grid) grid.innerHTML = `<p style="color:var(--text-dim)">${esc(text)}</p>`;
  _applyProviderView();
}

/** The filtered-empty message: markup, because it carries the reset control. */
function _setProvidersMessageHtml(html) {
  if (_isListView()) {
    _setProviderMarkup(`<tr><td class="provider-empty" colspan="5">${html}</td></tr>`);
  } else {
    const grid = document.getElementById('providerGrid');
    if (grid) grid.innerHTML = `<p style="color:var(--text-dim)">${html}</p>`;
    _applyProviderView();
  }
}

_listViewViable.addEventListener('change', () => renderProviders());

function setProviderView(mode) {
  _providerViewMode = mode;
  localStorage.setItem('provider-view', mode);
  _updateViewToggle();
  // Deliberately keeps the pin: the two views show the same rows in another
  // layout, so switching between them must not reorder under the pointer.
  renderProviders();
}

function _updateViewToggle() {
  const gridBtn = document.getElementById('viewGridBtn');
  const listBtn = document.getElementById('viewListBtn');
  if (gridBtn) gridBtn.classList.toggle('active', _providerViewMode === 'grid');
  if (listBtn) listBtn.classList.toggle('active', _providerViewMode === 'list');
}

// ── Provider rendering helpers ──────────────────────────────────────

function _getProviderCaps(cfg, provName) {
  const caps = [];
  // Check non-LLM capabilities via metadata-driven format keys
  let hasNonLlmCap = false;
  for (const desc of S.configData?.model_types || []) {
    if (!desc.is_llm && (_faceValue(cfg, desc, 'format') || _faceValue(cfg, desc, 'shim'))) {
      caps.push(desc.name);
      hasNonLlmCap = true;
    }
  }
  // LLM if the provider has LLM models, or has url_template, or has no non-LLM fields at all
  const hasLlmModels = provName && S.configData && S.configData.models && Object.values(S.configData.models).some(m => {
    const p = typeof m === 'string' ? m : m.provider;
    const t = typeof m === 'object' ? (m.type || 'llm') : 'llm';
    return p === provName && t === 'llm';
  });
  // A `type` only implies LLM when it names a registered LLM shim. The
  // registry holds converter shims only, so embedding/rerank providers like
  // voyage or jina carry a `type` that isn't in it.
  const llmShims = (S.configData && S.configData.registered_shims) || [];
  const cfgType = providerTypeName(cfg, provName);
  // A bare `type` can name a non-chat format (`cohere`, `jina`, `voyage`).
  // That is not a shim, but it is still not an LLM provider.  A format that
  // also serves chat (`google_generate`) does not imply one: embeddings need
  // an explicit `<type>_format` or shim before the gateway routes any.
  if (!hasNonLlmCap) {
    const formatType = nonLlmFormatType(S.configData?.model_types, cfgType);
    if (formatType) {
      caps.push(formatType);
      hasNonLlmCap = true;
    }
  }
  const typeIsLlmShim = !!cfgType && llmShims.some(
    s => s.name === cfgType && (s.model_type || 'llm') === 'llm');
  if (hasLlmModels || typeIsLlmShim || cfg.url_template || cfg.stream_url_template || !hasNonLlmCap) caps.unshift('llm');
  if (caps.length === 0) caps.push('llm');
  return caps;
}

function _capBadgesHtml(caps, {compact = false, cfg = null} = {}) {
  const typeMap = {};
  for (const d of S.configData?.model_types || []) typeMap[d.name] = d.badge_class;
  return caps.map(c => {
    const cls = typeMap[c] || `cap-badge-${c}`;
    const icon = _CAP_ICONS[c] || '';
    const label = typeLabel(c);
    // A capability that no longer routes says so on the badge itself: greyed
    // out, with an `!` overlay naming the reason.  The card's warning row
    // spells the reason out; the badge is what makes the *type* readable at a
    // glance.
    const state = endpointState(cfg, c);
    const off = state === 'ok' ? '' : ' is-off';
    const alert = state === 'degraded'
      ? '<span class="tag-alert" aria-hidden="true">!</span>'
      : '';
    const why = state === 'degraded'
      ? _degradedDetail(degradedMarker(cfg, c), _degradedFallback(cfg))
      : state === 'disabled' ? t('provider.typeDisabled') : typeLabelAlt(c);
    const title = why || (compact && icon ? label : '');
    const titleAttr = title ? ` title="${esc(title)}"` : '';
    return compact && icon
      ? `<span class="tag is-square ${cls}${off}"${titleAttr} aria-label="${esc(label)}">${icon}${alert}</span>`
      : `<span class="tag is-square ${cls}${off}"${titleAttr}>${icon}${esc(label)}${alert}</span>`;
  }).join('');
}

/**
 * Count each provider's distinct routed models by lane state, in one pass over
 * the model table:
 *   disabled  — the model entry itself is off (`enabled: false`)
 *   suspended — the model is on, but every lane it has for this provider is off
 *   active    — at least one lane for this provider can serve the model
 * Shorthand entries (a string or a single `provider:` object) have no lane flag,
 * so they are active unless the model entry is disabled.  Several lanes for the
 * same provider count once: active when any lane is on, suspended when all are.
 */
function _providerModelStats(models) {
  const stats = {};
  const bump = (provName, kind) => {
    const s = stats[provName] || (stats[provName] = {
      total: 0, active: 0, suspended: 0, disabled: 0,
    });
    s.total += 1;
    s[kind] += 1;
  };
  for (const entry of Object.values(models || {})) {
    const byProvider = new Map();
    const add = (provName, enabled) => {
      if (!provName) return;
      byProvider.set(provName, (byProvider.get(provName) || false) || enabled);
    };
    if (typeof entry === 'string') {
      add(entry, true);
    } else if (entry && Array.isArray(entry.providers)) {
      for (const p of entry.providers) {
        if (typeof p === 'string') add(p, true);
        else if (p && p.name) add(p.name, p.enabled !== false);
      }
    } else if (entry && entry.provider) {
      add(entry.provider, true);
    }
    const disabled = !!entry && typeof entry === 'object' && entry.enabled === false;
    for (const [provName, anyOn] of byProvider) {
      bump(provName, disabled ? 'disabled' : anyOn ? 'active' : 'suspended');
    }
  }
  return stats;
}

function _countModelsForProvider(provName) {
  // A model served by several providers counts for each of them: the card's
  // number is "models this provider can serve", not "models it owns".
  return _modelsForProvider(provName).length;
}

function goToModelsForProvider(provName) {
  const modelsTab = document.querySelector('[data-tab="models"]');
  if (modelsTab) { modelsTab.click(); }
  S._modelDomain = 'all';
  S.modelOffset = 0;
  const allSeg = document.querySelector('#modelTypeSeg > div:first-child');
  if (allSeg) _activateSegChild(allSeg);
  window.renderModels();
  const filterSelect = document.getElementById('modelProviderFilter');
  filterSelect.value = provName;
  window.renderModels();
  flashTarget(document.querySelector('#modelTable')?.closest('.table-scroll'));
}

function goToProviderFromModel(provName) {
  const provTab = document.querySelector('[data-tab="providers"]');
  if (provTab) { provTab.click(); }
  S._providerFilter = 'all';
  S._providerStatus = 'all';
  _pinnedOrder = null;
  const allSeg = document.querySelector('#providerSeg > div:first-child');
  if (allSeg) _activateSegChild(allSeg);
  renderProviders();
  requestAnimationFrame(() => {
    const split = splitChannelId(provName);
    const card = document.querySelector(`[data-provider="${provName}"]`)
      || (split && document.querySelector(`[data-provider-group="${split.group}"]`));
    if (!card) return;
    // A channel lives inside its account's card; mark the channel row, not the
    // whole account, so the operator lands on the lane they clicked.
    const channel = split ? card.querySelector(`[data-channel="${provName}"]`) : null;
    const target = channel || card;
    flashTarget(target);
  });
}

// ── Provider group cards ────────────────────────────────────────────
//
// A provider group is one account with several LLM channels.  Its compiled
// channels do not appear in the flat `providers` payload, so the card is the
// only place they are editable.  Every action writes the grouped document
// (never the compiled entries), and a removal or a rename names the lanes it
// touches before anything is written.

let _pendingChannelDelete = null;
let _pendingGroupDelete = null;
let _groupAliasCandidates = [];
let _groupAliasGroup = '';
let _groupAliasErrors = [];

function _groupEntries() {
  return Object.entries(S.configData?.provider_groups || {});
}

function _groupStatusFacet(group) {
  const status = groupStatus(group);
  if (status === 'failed') return 'problem';
  if (status === 'off') return 'off';
  return 'ok';
}

function _groupStatusText(status) {
  if (status === 'failed') return t('group.statusFailed');
  if (status === 'off') return t('provider.disabled');
  return t('provider.enabled');
}

function _channelReason(channel) {
  const marker = channel && channel._auto_disabled;
  return marker && typeof marker === 'object' && marker.reason ? marker.reason : '';
}

function _channelTone(channel) {
  if (channel.status === 'failed') return 'fail';
  if (channel.status === 'off') return 'warn';
  return 'ok';
}

/** One channel row inside a group card. */
function _groupChannelRowHtml(groupId, channelId, channel) {
  const g = jsArg(groupId);
  const c = jsArg(channelId);
  const compiled = `${groupId}/${channelId}`;
  const enabled = channel.enabled !== false;
  const failed = channel.status === 'failed';
  const reason = _channelReason(channel);
  const format = channel.format || channel.shim || channel.type || '';
  const modelsPath = channel.models_path || '';
  const modelCount = Number(channel.model_count) || 0;
  const statusTitle = reason || _groupStatusText(channel.status);
  return `<div class="pg-channel${enabled ? '' : ' is-off'}${failed ? ' is-failed' : ''}" data-channel="${esc(compiled)}">
    <div class="pg-ch-head">
      <span class="dot conn-${_channelTone(channel)}" title="${esc(statusTitle)}"></span>
      <b class="pg-ch-name" title="${esc(compiled)}">${esc(channelId)}</b>
      ${format ? `<span class="tag is-square pg-ch-format" title="${esc(channel.shim || format)}">${esc(format)}</span>` : ''}
      <label class="toggle is-sm" title="${esc(enabled ? t('provider.enabled') : t('provider.disabled'))}">
        <input type="checkbox" role="switch" data-group-toggle="${esc(`${g}/${c}`)}" ${enabled ? 'checked' : ''} aria-checked="${enabled}" aria-label="${esc(channelId)}" onchange="toggleGroupChannel(${g},${c},this)">
        <span class="slider"></span>
      </label>
    </div>
    <div class="pg-ch-meta">
      ${channel.base_url ? `<code title="${esc(channel.base_url)}">${esc(channel.base_url)}</code>` : ''}
      ${modelsPath ? `<span title="${esc(t('label.modelsPath'))}">${esc(modelsPath)}</span>` : ''}
      <span class="pg-ch-models" title="${esc(t('group.channelModels'))}">${modelCount}</span>
    </div>
    ${failed ? `<div class="pg-ch-warning" role="status">${esc(reason || t('group.statusFailed'))}</div>` : ''}
    <div class="pg-ch-actions">
      ${iconButton('test', { label: t('btn.test'), onclick: `testGroupChannel(${g},${c},this)`, cls: 'btn-test-conn' })}
      <button class="btn btn-sm" onclick="fetchGroupChannelModels(${g},${c})">${esc(t('btn.fetchModels'))}</button>
      ${iconButton('edit', { label: t('btn.edit'), onclick: `openGroupChannelModal(${g},${c})` })}
      ${iconButton('remove', { label: t('btn.remove'), onclick: `removeGroupChannel(${g},${c})`, cls: 'is-danger' })}
    </div>
  </div>`;
}

/** One group card, with every channel and its own status and actions. */
function _groupCardHtml([groupId, group]) {
  const status = groupStatus(group);
  const channels = Object.entries(group.channels || {});
  const logo = logoMarkup({logo: group.logo || '', logo_dark: group.logo_dark || ''}, 'pc-logo');
  const credential = group.keyless
    ? t('group.keyless')
    : (group.credential_source || '');
  return `<div class="provider-card provider-group-card${status === 'failed' ? ' auto-disabled' : ''}${status === 'off' ? ' disabled' : ''}" data-provider-group="${esc(groupId)}" data-provider="${esc(groupId)}">
    <div class="pc-head">
      <div class="pc-name" title="${esc(groupId)}">${logo}<span class="pc-name-text">${esc(group.label || groupId)}</span><span class="pg-kind">${esc(t('group.kind'))}</span></div>
      <span class="pg-status"><span class="dot conn-${status === 'failed' ? 'fail' : status === 'off' ? 'warn' : 'ok'}"></span>${esc(_groupStatusText(status))}</span>
    </div>
    <div class="pg-meta">
      ${credential ? `<span class="pc-field">${esc(credential)}</span>` : ''}
      <span class="pc-field">${esc(t('group.channelCount', {count: channels.length}))}</span>
    </div>
    <div class="pc-badges">${_capBadgesHtml(groupCaps(group), {compact: true})}</div>
    <div class="pg-channels">${channels.map(([channelId, channel]) => _groupChannelRowHtml(groupId, channelId, channel)).join('')}</div>
    <div class="pc-foot">
      <div class="pc-actions">
        <button class="btn btn-sm" onclick="openGroupChannelModal(${jsArg(groupId)})">+ ${esc(t('group.addChannel'))}</button>
        <button class="btn btn-sm" onclick="openGroupFetchAll(${jsArg(groupId)})">${esc(t('group.fetchAll'))}</button>
        <button class="btn btn-sm" onclick="openGroupAliasModal(${jsArg(groupId)})">${esc(t('group.sharedAlias'))}</button>
        <button class="btn btn-sm btn-danger-text" onclick="removeProviderGroup(${jsArg(groupId)})">${esc(t('group.removeGroup'))}</button>
      </div>
      <span class="pc-models">${esc(t('group.modelCount', {count: Number(group.model_count) || 0}))}</span>
    </div>
  </div>`;
}

/** The group as a table row for the list view: one cell holding the card. */
function _groupRowHtml(entry) {
  return `<tr class="provider-group-row" data-provider="${esc(entry[0])}">
    <td colspan="7">${_groupCardHtml(entry)}</td>
  </tr>`;
}

// ── Group channel editor ────────────────────────────────────────────

function _llmShims() {
  return (S.configData?.registered_shims || []).filter(
    (shim) => (shim.model_type || 'llm') === 'llm',
  );
}

/** The lanes a rename of `group/old` would rewrite, or a removal would touch. */
function _groupChannelImpact(groupId, channelId) {
  return channelModelImpact(
    S.configData?.models || {}, `${groupId}/${channelId}`,
  );
}

function _renderGroupRenameImpact() {
  const note = document.getElementById('gcRenameImpact');
  if (!note) return;
  const groupId = document.getElementById('gcGroup').value;
  const original = document.getElementById('gcOriginal').value;
  const next = document.getElementById('gcChannel').value.trim();
  if (!original || !next || next === original) {
    note.textContent = '';
    return;
  }
  const impact = _groupChannelImpact(groupId, original);
  if (!impact.lanes.length) {
    note.textContent = '';
    return;
  }
  const listed = impact.lanes
    .slice(0, 6)
    .map((lane) => lane.upstream_model
      ? `${lane.model} → ${lane.upstream_model}` : lane.model)
    .join(', ');
  note.textContent = t('group.renameImpact', {count: impact.lanes.length, lanes: listed});
}

function onGroupChannelIdInput() {
  _renderGroupRenameImpact();
}

/** Open the channel form on one channel, or on an empty one to add. */
function openGroupChannelModal(groupId, channelId) {
  const group = (S.configData?.provider_groups || {})[groupId];
  if (!group) return;
  const editing = !!channelId;
  const channel = (group.channels || {})[channelId] || {};
  document.getElementById('groupChannelModalTitle').textContent =
    t(editing ? 'group.editChannel' : 'group.addChannel');
  document.getElementById('gcGroup').value = groupId;
  document.getElementById('gcOriginal').value = channelId || '';
  document.getElementById('gcChannel').value = channelId || '';
  const select = document.getElementById('gcShim');
  const current = channel.shim || channel.type || '';
  const shims = _llmShims();
  const options = shims.map((shim) =>
    `<option value="${esc(shim.name)}"${shim.name === current ? ' selected' : ''}>`
    + `${esc(shim.name)}${shim.format ? ' · ' + esc(shim.format) : ''}</option>`);
  // A bare format is a legal channel identity too; keep it selectable when the
  // file already names one.
  if (current && !shims.some((shim) => shim.name === current)) {
    options.unshift(`<option value="${esc(current)}" selected>${esc(current)}</option>`);
  }
  select.innerHTML = `<option value="">${esc(t('group.pickShim'))}</option>${raw(options.join(''))}`;
  document.getElementById('gcBaseUrl').value = channel.base_url || '';
  document.getElementById('gcModelsPath').value = channel.models_path || '';
  document.getElementById('gcUrlTemplate').value = channel.url_template || '';
  document.getElementById('gcStreamUrlTemplate').value = channel.stream_url_template || '';
  document.getElementById('gcEnabled').checked = channel.enabled !== false;
  _renderGroupRenameImpact();
  openModal('groupChannelModal');
}

async function saveGroupChannel() {
  const groupId = document.getElementById('gcGroup').value;
  const original = document.getElementById('gcOriginal').value;
  const channelId = document.getElementById('gcChannel').value.trim();
  if (!channelId) {
    showToast(t('group.channelIdRequired'), 'error');
    return;
  }
  const body = {
    base_url: document.getElementById('gcBaseUrl').value.trim(),
    models_path: document.getElementById('gcModelsPath').value.trim(),
    url_template: document.getElementById('gcUrlTemplate').value.trim(),
    stream_url_template: document.getElementById('gcStreamUrlTemplate').value.trim(),
    enabled: document.getElementById('gcEnabled').checked,
  };
  const shim = document.getElementById('gcShim').value;
  if (shim) body.shim = shim;
  if (original && original !== channelId) body.rename_from = original;
  const url = '/admin/api/config/provider-groups/'
    + `${encodeURIComponent(groupId)}/channels/${encodeURIComponent(channelId)}`;
  const res = await api.put(url, body);
  if (!res.ok) {
    showToast(res.error || t('toast.error'), 'error');
    return;
  }
  if (Array.isArray(res.renamed_lanes) && res.renamed_lanes.length) {
    showToast(t('group.renamedLanes', {count: res.renamed_lanes.length}));
  }
  closeModal('groupChannelModal');
  await loadConfig();
}

let _providerRefresh = null;

/** Re-read the config after a write settles, not while switches move. */
function _refreshProvidersSoon() {
  if (_providerRefresh) clearTimeout(_providerRefresh);
  _providerRefresh = setTimeout(() => {
    _providerRefresh = null;
    loadConfig();
  }, 400);
}

function _paintGroupChannel(input, enabled) {
  if (input) {
    input.checked = enabled;
    input.setAttribute('aria-checked', String(enabled));
  }
}

function toggleGroupChannel(groupId, channelId, input) {
  if (_providerRefresh) { clearTimeout(_providerRefresh); _providerRefresh = null; }
  const desired = input ? input.checked : true;
  const key = `group:${groupId}/${channelId}`;
  optimisticToggle(key, desired, {
    confirmed: !desired,
    write: async (value) => {
      const res = await api.post(
        '/admin/api/config/provider-groups/'
        + `${encodeURIComponent(groupId)}/channels/${encodeURIComponent(channelId)}/toggle`,
        { enabled: value },
      );
      if (!res || res.ok === false) throw new Error(res?.error || t('toast.error'));
      return res.enabled !== false;
    },
    apply: (value) => _paintGroupChannel(input, value),
    fail: (error) => showToast(String(error.message || error), 'error'),
    done: () => _refreshProvidersSoon(),
  });
}

/** Fetch one channel's model list; the fetch modal owns the add flow. */
function fetchGroupChannelModels(groupId, channelId) {
  window.openFetchModelsModal(`${groupId}/${channelId}`);
}

async function testGroupChannel(groupId, channelId, btn) {
  const url = '/admin/api/config/provider-groups/'
    + `${encodeURIComponent(groupId)}/channels/${encodeURIComponent(channelId)}/test`;
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>'; }
  try {
    const r = await api.post(url, {});
    const lines = [];
    const label = `${groupId}/${channelId}`;
    if (r.reachable) {
      lines.push(`<div class="conn-row"><span class="dot conn-ok"></span><span class="conn-label">${esc(label)}</span><span class="conn-detail">${t('diag.connected')}</span></div>`);
    } else {
      lines.push(`<div class="conn-row"><span class="dot conn-fail"></span><span class="conn-label">${esc(label)}</span><span class="conn-detail">${esc(r.base_error || t('diag.connectionFailed'))}</span></div>`);
    }
    for (const [ep, info] of Object.entries(r.endpoints || {})) {
      if (info.ok) {
        lines.push(`<div class="conn-row"><span class="dot conn-ok"></span><span class="conn-label">${esc(ep)}</span><span class="conn-detail">ok</span></div>`);
      } else {
        const reason = esc(info.status ? `${info.status}` : (info.error || t('diag.failed')));
        lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-label">${esc(ep)}</span><span class="conn-detail">${reason} ${t('diag.maybeUnsupported')}</span></div>`);
      }
    }
    for (const warning of r.warnings || []) {
      lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-detail">${esc(warning)}</span></div>`);
    }
    showToastHtml(lines.join(''), r.reachable ? 'success' : 'error');
  } catch (e) {
    showToast(t('toast.testFailed', {msg: e.message || e}), 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = ROW_ICONS.test; }
  }
}

// ── Group channel removal ───────────────────────────────────────────

function _renderGroupDeleteImpact(impact, mode) {
  const el = document.getElementById('groupDeleteImpact');
  const deleted = mode === 'delete' ? impact.deleted.concat(impact.trimmed) : impact.deleted;
  const trimmed = mode === 'delete' ? [] : impact.trimmed;
  const blocks = [];
  if (deleted.length || impact.lanes.length) {
    const lanes = impact.lanes
      .filter((lane) => deleted.includes(lane.model) || trimmed.includes(lane.model))
      .map((lane) => `<div class="pg-impact-lane">• ${esc(lane.model)}${lane.upstream_model ? ` → ${esc(lane.upstream_model)}` : ''}${deleted.includes(lane.model) ? ` <span class="pg-impact-gone">${esc(t('group.willDelete'))}</span>` : ''}</div>`)
      .join('');
    if (lanes) blocks.push(lanes);
  }
  if (trimmed.length) {
    blocks.push(`<div class="pg-impact-note">${esc(t('group.willTrim', {count: trimmed.length}))}</div>`);
  }
  if (!blocks.length) blocks.push(`<div class="pg-impact-note">${esc(t('group.noImpact'))}</div>`);
  el.innerHTML = blocks.join('');
}

function _setGroupDeleteMode(mode) {
  const select = document.getElementById('groupDeleteCascade');
  if (!select) return;
  select.value = 'trim';
  select.options[0].textContent = t(
    mode === 'group' ? 'group.deleteModeTrimGroup' : 'group.deleteModeTrim',
  );
}

function removeGroupChannel(groupId, channelId) {
  const impact = _groupChannelImpact(groupId, channelId);
  _pendingChannelDelete = {groupId, channelId, impact};
  _pendingGroupDelete = null;
  document.getElementById('groupDeleteTitle').textContent = t('group.removeChannel');
  document.getElementById('groupDeleteModeLabel').textContent = t('group.deleteMode');
  _setGroupDeleteMode('channel');
  document.getElementById('groupDeleteMsg').textContent = t(
    'group.deleteChannelMsg', {channel: `${groupId}/${channelId}`},
  );
  const select = document.getElementById('groupDeleteCascade');
  if (select) select.value = 'trim';
  _renderGroupDeleteImpact(impact, 'trim');
  openModal('groupChannelDeleteModal');
}

/** What removing a whole group would do: every channel's lanes, merged. */
function _groupDeleteImpact(groupId) {
  const group = (S.configData?.provider_groups || {})[groupId] || {};
  const models = S.configData?.models || {};
  const ids = Object.keys(group.channels || {}).map((id) => `${groupId}/${id}`);
  // A typed face compiles to the group id itself; a typed model may name it.
  if ((group.typed_faces || []).length) ids.push(groupId);
  const deleted = new Set();
  const trimmed = new Set();
  const lanes = [];
  for (const id of ids) {
    const impact = channelModelImpact(models, id);
    lanes.push(...impact.lanes);
    impact.deleted.forEach((model) => deleted.add(model));
    impact.trimmed.forEach((model) => trimmed.add(model));
  }
  return {
    lanes,
    deleted: [...deleted].sort(),
    trimmed: [...trimmed].filter((model) => !deleted.has(model)).sort(),
  };
}

function removeProviderGroup(groupId) {
  const group = (S.configData?.provider_groups || {})[groupId];
  if (!group) return;
  const impact = _groupDeleteImpact(groupId);
  _pendingGroupDelete = {groupId, impact};
  _pendingChannelDelete = null;
  document.getElementById('groupDeleteTitle').textContent = t('group.removeGroup');
  document.getElementById('groupDeleteModeLabel').textContent = t('group.deleteModeGroup');
  _setGroupDeleteMode('group');
  document.getElementById('groupDeleteMsg').textContent = t(
    'group.deleteGroupMsg', {group: group.label || groupId},
  );
  const select = document.getElementById('groupDeleteCascade');
  if (select) select.value = 'trim';
  _renderGroupDeleteImpact(impact, 'trim');
  openModal('groupChannelDeleteModal');
}

function onGroupDeleteCascadeChange() {
  const pending = _pendingChannelDelete || _pendingGroupDelete;
  if (!pending) return;
  const mode = document.getElementById('groupDeleteCascade').value;
  _renderGroupDeleteImpact(pending.impact, mode);
}

async function confirmRemoveGroupChannel() {
  const channelPending = _pendingChannelDelete;
  const groupPending = _pendingGroupDelete;
  const pending = channelPending || groupPending;
  if (!pending) return;
  const mode = document.getElementById('groupDeleteCascade').value;
  const base = '/admin/api/config/provider-groups/'
    + encodeURIComponent(pending.groupId);
  const url = channelPending
    ? `${base}/channels/${encodeURIComponent(channelPending.channelId)}`
      + `?cascade=${encodeURIComponent(mode)}`
    : `${base}?cascade=${encodeURIComponent(mode)}`;
  const res = await api.del(url);
  if (!res.ok) {
    // Keep the dialog open: the operator still has the impact list in front of
    // them, and can choose another cascade mode or cancel.
    showToast(res.error || t('toast.error'), 'error');
    return;
  }
  closeModal('groupChannelDeleteModal');
  _pendingChannelDelete = null;
  _pendingGroupDelete = null;
  const parts = [];
  if (res.cascade_trimmed_models?.length) {
    parts.push(t('toast.cascadeTrimmed', {n: res.cascade_trimmed_models.length}));
  }
  if (res.cascade_deleted_models?.length) {
    parts.push(t('toast.cascadeModels', {n: res.cascade_deleted_models.length}));
  }
  const done = channelPending
    ? t('group.channelDeleted', {channel: channelPending.channelId})
    : t('group.groupDeleted', {group: pending.groupId});
  showToast(done + (parts.length ? ` (${parts.join(', ')})` : ''));
  await loadConfig();
}

// ── Shared alias from channels ──────────────────────────────────────

async function _loadGroupAliasCandidates(groupId) {
  const group = (S.configData?.provider_groups || {})[groupId];
  if (!group) return;
  const body = document.getElementById('groupAliasBody');
  const channels = Object.entries(group.channels || {})
    .filter(([, channel]) => channel.enabled !== false);
  const results = await Promise.all(channels.map(async ([channelId]) => {
    const url = '/admin/api/config/provider-groups/'
      + `${encodeURIComponent(groupId)}/channels/${encodeURIComponent(channelId)}/models`;
    try {
      const answer = await api.get(url);
      if (answer && answer.error) {
        return {channelId, error: answer.error};
      }
      return {channelId, models: (answer && answer.models) || [],
        upstream_map: (answer && answer.upstream_map) || {}};
    } catch (e) {
      return {channelId, error: e.message || String(e)};
    }
  }));
  const fetched = {};
  _groupAliasErrors = [];
  for (const result of results) {
    if (result.error) _groupAliasErrors.push(`${result.channelId}: ${result.error}`);
    else fetched[result.channelId] = {models: result.models, upstream_map: result.upstream_map};
  }
  _groupAliasCandidates = sharedModelLanes(fetched);
  _renderGroupAliasCandidates();
  if (!body) return;
}

function _renderGroupAliasCandidates() {
  const body = document.getElementById('groupAliasBody');
  if (!body) return;
  const errors = _groupAliasErrors.length
    ? `<p class="pg-alias-error">${_groupAliasErrors.map(esc).join('<br>')}</p>`
    : '';
  if (!_groupAliasCandidates.length) {
    body.innerHTML = errors + `<p class="field-hint">${esc(t('group.noSharedModels'))}</p>`;
    return;
  }
  body.innerHTML = errors + _groupAliasCandidates.map((candidate, index) => {
    const lanes = candidate.lanes.map((lane) =>
      `<span class="tag is-pill">${esc(lane.channel)}${lane.upstream_model ? ` → ${esc(lane.upstream_model)}` : ''}</span>`).join('');
    return `<div class="pg-alias-row">
      <input id="gaName${raw(index)}" class="pg-alias-name" value="${esc(candidate.model)}" aria-label="${esc(t('group.aliasName'))}">
      <div class="pg-alias-lanes">${raw(lanes)}</div>
      <button class="btn btn-sm btn-primary" onclick="createGroupAlias(${raw(index)})">${esc(t('group.createAlias'))}</button>
    </div>`;
  }).join('');
}

function openGroupAliasModal(groupId) {
  _groupAliasGroup = groupId;
  _groupAliasCandidates = [];
  _groupAliasErrors = [];
  document.getElementById('groupAliasTitle').textContent = t('group.sharedAlias');
  document.getElementById('groupAliasBody').innerHTML =
    `<p class="field-hint">${esc(t('group.aliasLoading'))}</p>`;
  openModal('groupAliasModal');
  _loadGroupAliasCandidates(groupId);
}

async function createGroupAlias(index) {
  const candidate = _groupAliasCandidates[index];
  if (!candidate) return;
  const input = document.getElementById(`gaName${index}`);
  const model = (input && input.value || '').trim();
  if (!model) {
    showToast(t('group.aliasNameRequired'), 'error');
    if (input) input.focus();
    return;
  }
  const url = '/admin/api/config/provider-groups/'
    + `${encodeURIComponent(_groupAliasGroup)}/alias`;
  const res = await api.post(url, {model, lanes: candidate.lanes});
  if (!res.ok) {
    showToast(res.error || t('toast.error'), 'error');
    return;
  }
  showToast(t('group.aliasCreated', {
    name: res.model, count: (res.added || []).length,
  }));
  closeModal('groupAliasModal');
  await loadConfig();
}

// ── Main provider rendering ─────────────────────────────────────────

function renderProviders() {
  // Also reached from applyI18n(), so the collapsed summary is re-translated
  // on a language switch.
  const grid = document.getElementById('providerGrid');
  const providers = S.configData.providers || {};
  const allEntries = Object.entries(providers);
  const modelStats = _providerModelStats(S.configData.models || {});
  const allGroups = _groupEntries();
  const totalCount = allEntries.length + allGroups.length;

  // Show the search row only when > 6 providers
  const searchRow = document.getElementById('providerSearchRow');
  if (searchRow) searchRow.style.display = totalCount > 6 ? '' : 'none';

  // Apply view mode class
  _applyProviderView();
  _updateViewToggle();
  renderFreeSourceButtons();

  if (totalCount === 0) {
    _setProvidersMessage(t('empty.providers'));
    document.getElementById('providerCount').textContent = '';
    _syncProviderFilterReset('');
    return;
  }

  _buildProviderShimFilter(allEntries, allGroups);
  _syncProviderSortHeader();

  // Filter by search query
  const query = (document.getElementById('providerSearch').value || '').trim().toLowerCase();
  _syncProviderFilterReset(query);
  let entries = allEntries;
  let groups = allGroups;
  if (query) {
    entries = entries.filter(([name, cfg]) => {
      const typeName = providerTypeName(cfg, name);
      return name.toLowerCase().includes(query) ||
        typeName.toLowerCase().includes(query) ||
        (cfg.base_url || '').toLowerCase().includes(query);
    });
    groups = groups.filter(([groupId, group]) => {
      if ((group.label || groupId).toLowerCase().includes(query)) return true;
      if (groupId.toLowerCase().includes(query)) return true;
      return Object.entries(group.channels || {}).some(([channelId, channel]) =>
        channelId.toLowerCase().includes(query)
        || String(channel.base_url || '').toLowerCase().includes(query)
        || String(channel.shim || '').toLowerCase().includes(query));
    });
  }

  // Filter by capability
  if (S._providerFilter !== 'all') {
    entries = entries.filter(([name, cfg]) => _getProviderCaps(cfg, name).includes(S._providerFilter));
    groups = groups.filter(([, group]) => groupCaps(group).includes(S._providerFilter));
  }

  // Filter by shim type.  A group row stays when any of its channels uses it.
  if (S._providerShimFilter) {
    entries = entries.filter(([name, cfg]) => providerTypeName(cfg, name) === S._providerShimFilter);
    groups = groups.filter(([, group]) =>
      Object.values((group && group.channels) || {}).some((channel) =>
        channel && providerTypeName(channel, channel.id || '') === S._providerShimFilter));
  }

  // Status facet: counts answer "how many of the rows I am looking at", so
  // they are taken over the slice the other filters left (the same rule the
  // models page follows).  A group counts once, by its worst channel.
  const statusCounts = { all: entries.length + groups.length, problem: 0, off: 0, ok: 0 };
  for (const [name, cfg] of entries) {
    statusCounts[providerStatus(cfg, _getProviderCaps(cfg, name))] += 1;
  }
  for (const [, group] of groups) {
    statusCounts[_groupStatusFacet(group)] += 1;
  }
  _buildProviderStatusSeg(statusCounts);
  if (S._providerStatus && S._providerStatus !== 'all') {
    entries = entries.filter(([name, cfg]) =>
      providerStatus(cfg, _getProviderCaps(cfg, name)) === S._providerStatus);
    groups = groups.filter(([, group]) =>
      _groupStatusFacet(group) === S._providerStatus);
  }

  // Problems first, switched-off last, otherwise the configured order.  A
  // stable sort keeps that order inside each group — except right after a
  // switch flip, when the on-screen order is pinned: re-sorting then is what
  // made the row jump to the tail and vanish from view.
  if (S._providerSortKey === 'shim') {
    const dir = S._providerSortDir === 'desc' ? -1 : 1;
    entries = entries.slice().sort((a, b) => {
      const sa = providerTypeName(a[1], a[0]);
      const sb = providerTypeName(b[1], b[0]);
      return dir * sa.localeCompare(sb) || dir * a[0].localeCompare(b[0]);
    });
  } else {
    entries = orderedProviders(
      entries,
      (cfg, name) => _getProviderCaps(cfg, name),
      _pinnedOrder,
    );
  }
  const groupRank = (group) => {
    const facet = _groupStatusFacet(group);
    return facet === 'problem' ? 0 : facet === 'off' ? 2 : 1;
  };
  // A stable sort keeps the configured order inside a rank.
  groups = groups.slice().sort((a, b) => groupRank(a[1]) - groupRank(b[1]));

  // Update count
  const countEl = document.getElementById('providerCount');
  if (totalCount > 6) {
    countEl.textContent = query
      ? t('provider.count', {shown: entries.length + groups.length, total: totalCount})
      : t('provider.countTotal', {total: totalCount});
  } else {
    countEl.textContent = '';
  }

  const registeredShims = S.configData.registered_shims || [];
  const shimLogo = Object.fromEntries(registeredShims.map(s => [s.name, {logo: s.logo, logo_dark: s.logo_dark}]));
  const shimDefaults = Object.fromEntries(registeredShims.map(s => [s.name, s]));

  if (entries.length === 0 && groups.length === 0) {
    _setProvidersMessageHtml(filteredEmptyHtml('clearProviderSearch()'));
    return;
  }

  // Two renderings from one computation: a table row for the list view (a real
  // <table>, like the model list, so the header, the column widths and the row
  // hover come from the shared table CSS) and a card for the grid view.
  const pieces = ([name, cfg]) => {
    const enabled = cfg.enabled !== false;
    const autoDisabled = !enabled && cfg._auto_disabled &&
      typeof cfg._auto_disabled === 'object';
    // The visible row keeps the panel's own vocabulary — the server's English
    // sentence is too long for the card — while the hover carries both, so the
    // actual fault (which shim, which field) is one hover away rather than only
    // in the gateway log.
    const autoWarningTitle = autoDisabled
      ? _degradedWhy(degradedMarker(cfg, 'llm'), 'provider.autoDisabled')
      : t('provider.autoDisabled');
    const autoWarningHover = autoDisabled
      ? _degradedDetail(degradedMarker(cfg, 'llm'), 'provider.autoDisabled')
      : autoWarningTitle;
    // A provider that serves several model types can lose one endpoint without
    // going away: the card names each degraded endpoint and why (#1106).
    const degraded = degradedEndpoints(cfg);
    // A provider whose own shim failed is disabled whole, and the marker is
    // the only record of why: the card names it in the same row the per-type
    // failures use, so "why is this off" is answered the same way for both.
    const wholeWarning = autoDisabled
      ? `<span class="pc-endpoint-warning" title="${esc(autoWarningHover)}"><span class="pc-endpoint-warning-icon" aria-hidden="true">&#9888;</span><span class="pc-endpoint-type">${esc(typeLabel('llm'))}</span><span class="pc-endpoint-reason">${esc(autoWarningTitle)}</span></span>`
      : '';
    const degradedHtml = (degraded.length === 0 && !wholeWarning) ? '' : `
      <div class="pc-endpoint-warnings" role="status">
        ${wholeWarning}
        ${degraded.map(e => {
          const why = _degradedWhy(e);
          return `<span class="pc-endpoint-warning" title="${esc(_degradedDetail(e))}"><span class="pc-endpoint-warning-icon" aria-hidden="true">&#9888;</span><span class="pc-endpoint-type">${esc(typeLabel(e.type))}</span><span class="pc-endpoint-reason">${esc(why)}</span></span>`;
        }).join('')}
      </div>`;
    const typeName = providerTypeName(cfg, name);
    // A provider stored as a bare format on a typed face has no face shim; its
    // preset still names the service it stands on, so use that shim's logo.
    const shimLight = shimLogo[name] || shimLogo[typeName] || shimLogo[cfg.preset] || {};
    const logoLight = cfg.logo || shimLight.logo || '';
    const logoDark = cfg.logo_dark || shimLight.logo_dark || '';
    const logoHtml = autoDisabled
      ? `<span class="pc-logo pc-logo-warning" role="img" aria-label="${esc(t('provider.autoDisabled'))}" title="${esc(autoWarningHover)}">&#9888;</span>`
      : logoMarkup({logo: logoLight, logo_dark: logoDark}, 'pc-logo');
    const shim = shimDefaults[typeName] || {};
    // The card names the provider and its capabilities only: the wire format
    // repeats what the capability badges and the base URL already say, and a
    // single provider can serve several formats at once (#611).
    const baseUrl = cfg.base_url || '';
    const shimBaseUrl = !baseUrl && shim.default_base_url ? shim.default_base_url : '';
    const isFree = _isFreeProvider(name);
    const title = isFree ? _freeTitle(name) : name;
    const modelStat = modelStats[name] || {total: 0, active: 0, suspended: 0, disabled: 0};
    const modelCount = modelStat.total;
    const modelStatsTitle = t('provider.modelStats', modelStat);
    const nameTitle = isFree ? t('free.disclosure') : (baseUrl || shimBaseUrl || name);
    const toggleHtml = `<label class="pc-toggle toggle" title="${enabled ? t('provider.enabled') : t('provider.disabled')}">
        <input type="checkbox" data-provider-toggle="${esc(name)}" ${enabled ? 'checked' : ''} role="switch" aria-checked="${enabled}" aria-label="${esc(name)}" onchange="this.setAttribute('aria-checked',this.checked);toggleProvider(${jsArg(name)}, this.checked)">
        <span class="slider"></span>
      </label>`;
    const actionsHtml = `<div class="pc-actions">
          ${iconButton('edit', { label: `${t('btn.edit')} ${name}`, onclick: `editProvider(${jsArg(name)})` })}
          ${iconButton('test', { label: `${t('btn.test')} ${name}`, onclick: `testProviderConnectivity(${jsArg(name)})`, cls: 'btn-test-conn' })}
          <button class="icon-btn btn-fetch-models" title="${esc(t('btn.fetchModels'))}" aria-label="${esc(t('btn.fetchModels'))} ${esc(name)}" onclick="openFetchModelsModal(${jsArg(name)})"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 3v12"/><path d="m7 10 5 5 5-5"/><path d="M5 21h14"/></svg></button>
          <button class="icon-btn more-menu-toggle" aria-haspopup="true" aria-expanded="false" aria-label="${t('btn.more')} ${esc(name)}" onclick="toggleMoreMenu(this)">&#8943;</button>
          <div class="menu more-menu" role="menu">
            <div class="menu-item" role="menuitem" onclick="closeMenus();copyProviderEntry(${jsArg(name)})">${t('btn.clone')}</div>
            ${isFree ? `<div class="menu-item" role="menuitem" onclick="closeMenus();refreshFreeModels(${jsArg(name)})">${t('btn.refreshModels')}</div>` : ''}
            <div class="menu-item" role="menuitem" onclick="closeMenus();showProviderQuota(${jsArg(name)})">${t('btn.quota')}</div>
            <div class="menu-sep"></div>
            <div class="menu-item is-danger" role="menuitem" onclick="closeMenus();deleteProvider(${jsArg(name)})">${t('btn.delete')}</div>
          </div>
        </div>`;
    return {
      name, cfg, enabled, isFree, title, nameTitle,
      autoDisabled, autoWarningTitle, autoWarningHover, degraded, degradedHtml, logoHtml,
      capsHtml: _capBadgesHtml(_getProviderCaps(cfg, name), { compact: true, cfg }),
      // A card has room for the name of a capability; the table's 150px column
      // does not, so it keeps the icon alone and the name in the tooltip.  More
      // than three types would wrap the card, so cards also switch to icons.
      capsHtmlFull: _capBadgesHtml(_getProviderCaps(cfg, name), {
        compact: _getProviderCaps(cfg, name).length > 3, cfg,
      }),
      toggleHtml, actionsHtml, modelCount, modelStatsTitle, shimName: typeName,
    };
  };

  const cardHtml = ([name, cfg]) => {
    const p = pieces([name, cfg]);
    const modelLink = p.modelCount > 0
      ? `<span class="pc-models" onclick="goToModelsForProvider(${jsArg(name)})" title="${esc(p.modelStatsTitle)}"><span class="pc-models-n">${p.modelCount}</span><span class="pc-models-unit"> ${p.modelCount === 1 ? t('unit.model') : t('unit.models')} →</span></span>`
      : '<span class="pc-models pc-models-empty"></span>';
    return `
    <div class="provider-card${p.enabled ? '' : ' disabled'}${p.autoDisabled ? ' auto-disabled' : ''}${p.degraded.length ? ' endpoint-degraded' : ''}" data-provider="${esc(name)}">
      <div class="pc-head">
        <div class="pc-name" title="${esc(p.nameTitle)}">${p.logoHtml}<span class="pc-name-text">${esc(p.title)}</span></div>
        ${p.toggleHtml}
      </div>
      <div class="pc-validation-warning" role="status" aria-hidden="true" title="${p.autoDisabled ? esc(p.autoWarningHover) : ''}">${p.autoDisabled ? esc(p.autoWarningTitle) : ''}</div>
      ${p.degradedHtml}
      <div class="pc-badges">${p.capsHtmlFull}</div>
      ${p.isFree ? `<div class="pc-free-note">${esc(t('free.disclosure'))}</div>` : ''}
      <div class="pc-foot">
        ${p.actionsHtml}
        ${modelLink}
      </div>
    </div>`;
  };

  const rowHtml = ([name, cfg]) => {
    const p = pieces([name, cfg]);
    return `
    <tr class="provider-row${p.enabled ? '' : ' disabled'}${p.autoDisabled ? ' auto-disabled' : ''}${p.degraded.length ? ' endpoint-degraded' : ''}" data-provider="${esc(name)}">
      <td class="pc-col-name">
        <div class="pc-name" title="${esc(p.nameTitle)}">${p.logoHtml}<span class="pc-name-text">${esc(p.title)}</span>${p.autoDisabled ? `<span class="pc-row-warning" title="${esc(p.autoWarningHover)}">&#9888;</span>` : ''}</div>
        ${p.degradedHtml}
      </td>
      <td class="pc-col-shim" title="${esc(p.shimName)}"><code>${esc(p.shimName)}</code></td>
      <td class="pc-col-cap col-center"><div class="pc-badges">${p.capsHtml}</div></td>
      <td class="pc-col-toggle col-center">${p.toggleHtml}</td>
      <td class="pc-col-num">${p.modelCount > 0
        ? `<span class="pc-models" onclick="goToModelsForProvider(${jsArg(name)})" title="${esc(p.modelStatsTitle)}">${p.modelCount}</span>`
        : ''}</td>
      <td class="pc-col-quota col-center" data-quota="${esc(name)}"></td>
      <td class="pc-col-actions col-actions">${p.actionsHtml}</td>
    </tr>`;
  };

  // Free sources get their own section; regular providers follow.
  const freeEntries = entries.filter(([name]) => _isFreeProvider(name));
  const regularEntries = entries.filter(([name]) => !_isFreeProvider(name));
  const isList = _isListView();
  const render = isList ? rowHtml : cardHtml;
  const sectionHead = label => isList
    ? `<tr class="provider-section-row"><td colspan="7">${esc(label)}</td></tr>`
    : `<div class="provider-section-head">${esc(label)}</div>`;
  const parts = [];
  // Accounts first: a group is one object the operator configures, and its
  // channels are runtime candidates.  Flattening them into the flat grid is
  // the one thing this card exists to prevent.
  if (groups.length) {
    const groupRender = isList ? _groupRowHtml : _groupCardHtml;
    parts.push(sectionHead(t('group.section')), ...groups.map(groupRender));
  }
  if (freeEntries.length) {
    parts.push(sectionHead(t('free.section')), ...freeEntries.map(render));
  }
  if ((groups.length || freeEntries.length) && regularEntries.length) {
    parts.push(sectionHead(t('provider.section')));
  }
  parts.push(...regularEntries.map(render));
  _setProviderMarkup(parts.join(''));
}

// ── Provider CRUD ───────────────────────────────────────────────────

/** The focus target and the mark for each field the form can name. */
const _PROVIDER_FIELD_TARGETS = {
  name: '#provName',
  base_url: '#provBaseUrl',
  type: '#typePickerTrigger',
  capability: '#provCapChecks input',
};

/** Report the first invalid field: say it, mark it, and put the cursor on it. */
function _rejectProviderField(problem) {
  showToast(t(problem.key), 'error');
  const el = document.querySelector(_PROVIDER_FIELD_TARGETS[problem.field] || '');
  if (!el) return;
  // The field can be on another pane now; a mark the operator cannot see
  // reads as a refusal with no reason.
  const pane = el.closest('.prov-pane')?.id;
  if (pane === 'provPaneCaps') setProviderPane('caps');
  else if (pane === 'provPaneAuth') setProviderPane('auth');
  else if (pane === 'provPaneBasic') setProviderPane('basic');
  // The capability boxes are four inputs behind one label; mark every box of
  // the group so the message points at the group, and focus the first.
  const targets = problem.field === 'capability'
    ? [...document.querySelectorAll(_PROVIDER_FIELD_TARGETS.capability)]
    : [el];
  for (const target of targets) {
    target.setAttribute('aria-invalid', 'true');
    target.closest('.form-group, .prov-cap-check')?.classList.add('is-invalid');
  }
  el.focus?.();
}

/** Remove the marks as soon as the operator touches the field again. */
function _wireProviderFieldValidation() {
  const clear = (el) => {
    el.removeAttribute('aria-invalid');
    el.closest('.form-group, .prov-cap-check')?.classList.remove('is-invalid');
  };
  for (const el of document.querySelectorAll(
    '#provName, #provBaseUrl, #provCapChecks input, #typePickerTrigger')) {
    if (el.dataset.validationWired) continue;
    el.dataset.validationWired = '1';
    el.addEventListener('input', () => clear(el));
    el.addEventListener('change', () => clear(el));
  }
}

/** Whether the open provider form still holds what it opened with.
 *
 *  `dialog.js` owns the rule (an operator edit, not a prefill, makes a panel
 *  dirty), so a drawer opened from a shim — with a suggested name and a
 *  pre-ticked capability — is still dismissed by a click on the page behind
 *  it, and one the operator has typed into is not.
 */
function providerFormPristine() {
  const overlay = document.getElementById('providerModal');
  // A closed form has nothing to lose: the scrim rule only guards an *open*
  // dialog, and this predicate is also asked by the install path.
  if (!overlay || !overlay.classList.contains('open')) return true;
  return isDialogPristine(overlay);
}

/** Whether a save would change what the exchange mints the record against.
 *
 *  Only two things on the drawer reach the entry the exchange reads: the key
 *  and the declared setup fields.  This answers for those two alone, so a
 *  panel-wide "is it pristine" — which any keystroke anywhere clears — does
 *  not block an action that never reads the rest of the form.
 */
function _credentialDrift() {
  if (!_editingProviderName) return true;
  const cfg = _editingCfg() || {};
  const storedKey = typeof cfg.api_key === 'string' ? cfg.api_key : '';
  // An empty box is "keep the stored key", not a change: the panel leaves it
  // blank on purpose whenever credential visibility is off, and the save path
  // omits an empty key for the backend to keep.  Comparing '' against a stored
  // key would report every masked provider as edited.
  const typedKey = _getKeyFieldValue();
  if (typedKey && typedKey !== storedKey) return true;
  const typed = _authFieldValues();
  const seed = _authFieldSeed || {};
  const keys = new Set([...Object.keys(typed), ...Object.keys(seed)]);
  for (const key of keys) {
    if ((typed[key] || '') !== (seed[key] || '')) return true;
  }
  return false;
}

/** The first declared input marked required that the operator left empty.
 *
 *  Only the shim's own sign-in consumes these values, so only that source
 *  makes one required: an entry on a static key or a command stores them and
 *  reads none, and blocking its save would be a rule without a reason.
 */
function _missingAuthField() {
  const host = document.getElementById('provAuthFields');
  if (!host) return null;
  if (credentialSourceId(_uiSource()) !== 'auth_exchange') return null;
  for (const def of _authFieldDefs()) {
    if (!def.required) continue;
    const input = host.querySelector(`input[data-auth-field="${def.key}"]`);
    if (input && !(input.value || '').trim()) return input;
  }
  return null;
}

function saveProvider() {
  // One Save click, one PUT: the button is held until the answer arrives.
  return withBusyButton(document.querySelector('#providerModal .panel-foot .btn-primary'), _saveProvider);
}

/** Set by the Auth pane's "Save and continue": the same save, but the drawer
 *  stays open on the pane whose subject only exists once the entry does. */
let _saveAndManage = false;

function saveProviderAndManageCredential() {
  _saveAndManage = true;
  return saveProvider();
}

async function _saveProvider() {
  // Read and clear: a failed or ordinary save must not leave the next one
  // holding the drawer open.
  const stayOnCredential = _saveAndManage;
  _saveAndManage = false;
  const name = document.getElementById('provName').value.trim();
  const provType = document.getElementById('provShim_llm').value;
  const baseUrl = document.getElementById('provBaseUrl').value.trim();
  const apiKey = _getKeyFieldValue();
  const proxy = document.getElementById('provProxy').value.trim();
  const isLlm = document.getElementById('provCapLlm').checked;
  const anyCap = (S.configData?.model_types || []).some(
    d => document.getElementById(`provCap${_capitalize(d.name)}`)?.checked);
  // One rule decides which field is reported, in the order the operator
  // filled the form: the message names the field they are on, and the mark
  // and the focus go there rather than to the submit button.
  const problem = providerFormError({
    name,
    baseUrl,
    type: provType,
    isLlm,
    anyCap,
    existing: Object.keys((S.configData && S.configData.providers) || {}),
    editing: _editingProviderName,
  });
  if (problem) { _rejectProviderField(problem); return; }
  const missingInput = _missingAuthField();
  if (missingInput) {
    missingInput.setAttribute('aria-invalid', 'true');
    missingInput.closest('.form-group')?.classList.add('is-invalid');
    missingInput.focus();
    showToast(t('error.authFieldRequired', 'Fill every field marked * before saving.'), 'error');
    return;
  }
  const urlTemplate = document.getElementById('provUrlTemplate').value.trim();
  const streamUrlTemplate = document.getElementById('provStreamUrlTemplate').value.trim();
  const body = {base_url: baseUrl, proxy};
  // The LLM section's switch is the provider's own `enabled` flag, so a
  // provider that serves chat and embeddings can still be switched off whole.
  body.enabled = document.getElementById('provLlmEnabled').checked;
  // Empty string clears the type: _build_provider_entry only copies `type`
  // when truthy, so the key is dropped from the saved entry.
  body.type = isLlm ? provType : '';
  // Empty clears it, like the other optional fields.
  body.preset = getSelectedValue() || '';
  if (urlTemplate) body.url_template = urlTemplate;
  if (streamUrlTemplate) body.stream_url_template = streamUrlTemplate;
  body.supports_custom_tools = document.getElementById('provCustomTools').checked;
  // A locked switch stays checked, so saving it records the forced `true`.
  body.hoist_system_messages = document.getElementById('provHoistSystem').checked;
  body.preflight_token_count = document.getElementById('provPreflightTokens').checked;
  body.allow_permission_widening = document.getElementById('provAllowWidening').checked;
  // Non-LLM endpoint config (data-driven from model_types metadata)
  for (const desc of S.configData?.model_types?.filter(d => !d.is_llm) || []) {
    const chk = document.getElementById(`provCap${_capitalize(desc.name)}`);
    if (chk?.checked) {
      // The hidden input is the picker's documented contract, kept in sync by
      // setTree and every commit.  Reading the instance instead ties the save
      // to the map's identity, and an instance rebuilt between open and save
      // would hand back an empty value and rewrite the endpoint.
      const value = document.getElementById(`provShim_${desc.name}`)?.value || '';
      const typeShims = (S.configData?.registered_shims || [])
        .filter(s => s.model_type === desc.name);
      const choice = endpointChoiceConfig(value, typeShims, desc.formats || []);
      // A value this build does not register as a shim goes back to the key it
      // came from.  Writing it as the bare format would turn "unknown shim" —
      // which the panel reports and the operator can fix — into an unknown
      // dialect, which nothing validates.
      const storedCfg = S.configData?.providers?.[_editingProviderName || name];
      const storedShim = desc.config_shim_key
        ? (_faceValue(storedCfg, desc, 'shim') || '')
        : '';
      const keepAsShim = !choice.shim && storedShim && value === storedShim;
      // The endpoint's own block, written whole on every save: it is where the
      // endpoint's host lives, and a save that dropped it would send the lane
      // back to the entry's base_url — the misroute #1595 is about.
      // The block's shape lives in `core/face-host.js` with the reader, so the
      // line that carries the face's host has a test that can red it.
      const baseUrlEl = document.getElementById(`provFaceBase_${desc.name}`);
      const typeEnabled = document.getElementById(`provTypeEnabled_${desc.name}`);
      body[desc.name] = faceSaveBlock({
        host: baseUrlEl ? baseUrlEl.value : '',
        shim: desc.config_shim_key ? (keepAsShim ? storedShim : choice.shim) : '',
        format: keepAsShim ? '' : choice.format,
        path: document.getElementById(`provPath_${desc.name}`)?.value?.trim()
          || _descPathFor(desc, choice.format),
        enabled: !(typeEnabled && !typeEnabled.checked),
      });
    } else {
      // A capability the provider no longer declares has no endpoint to
      // enable or disable; the empty block clears what it held.
      body[desc.name] = {};
    }
  }
  const provTimeoutVal = document.getElementById('provTimeout').value.trim();
  if (provTimeoutVal) body.timeout = parseFloat(provTimeoutVal);
  const maxToolDescVal = document.getElementById('provMaxToolDescLen').value.trim();
  body.max_tool_description_length = maxToolDescVal !== '' ? parseInt(maxToolDescVal, 10) : '';
  body.models_path = document.getElementById('provModelsPath').value.trim();
  body.logo = getLogoPickerValue('logoPicker');
  body.logo_dark = document.getElementById('provLogoDark')?.value || '';
  // The setup fields the shim's exchange declared.  They live in this entry
  // beside the key, so one Save writes both and the exchange can mint
  // immediately.  Sent even when the shim declares none: the backend reads an
  // absent key as "keep what is stored", so omitting it would carry the last
  // shim's values into a shim that has no such input.
  body.auth_fields = _authFieldValues();
  // Credential fields the Auth pane owns.  A static key is stored in the
  // entry; a command or a sign-in stores none of the key box contents, so the
  // pane's choice of source decides which fields exist at all.
  const credUi = _uiSource();
  const credSource = credentialSourceId(credUi);
  // A new provider has no stored command to destroy, so its rows are always
  // the command; an edited one is trusted only after the section read it.
  const credentialLoaded = credentialLoadedFor(
    _credentialFor, _editingProviderName, _credentialData) || !_editingProviderName;
  if (credUi === 'config' && _normalisedArgv() === null) {
    showToast(t('error.tokenCommandArgv',
      'The token command needs a non-empty argument on every row.'), 'error');
    setProviderPane('auth');
    return;
  }
  const storedKey = !!(_editingCfg() && _editingCfg().api_key);
  const shimSel = _selectedShim();
  const keylessShim = !!(shimSel && shimSel.keyless);
  // A shim's connection.api_key_env is a valid implicit credential; an empty
  // box leaves the key unset so the loader reads that variable.
  const envDefaultKey = !!(shimSel && shimSel.default_api_key_env);
  if (credUi === 'static' && !apiKey && !storedKey && !keylessShim && !envDefaultKey) {
    showToast(t('error.staticKeyRequired', 'A static source needs an API key.'), 'error');
    setProviderPane('auth');
    return;
  }
  const needsKey = _needsKey(credUi);
  const credFields = credentialSaveFields({
    source: credSource,
    loaded: credentialLoaded,
    command: credUi === 'config' ? JSON.stringify(_normalisedArgv()) : '',
    env: document.getElementById('provTokenCommandEnv')?.value,
    interval: document.getElementById('provTokenRefreshInterval')?.value,
    // Only an override the entry actually has is removed; a shim's own env
    // var stays the shim's.
    clearCommandEnv: !!(_editingCfg() && _editingCfg().token_command_env),
  });
  if (credFields.error === 'token_command_argv') {
    showToast(t('error.tokenCommandArgv',
      'The token command needs a non-empty argument on every row.'), 'error');
    setProviderPane('auth');
    return;
  }
  if (credFields.error === 'token_refresh_interval') {
    showToast(t('error.tokenRefreshInterval',
      'The refresh interval must be at least 60 seconds.'), 'error');
    setProviderPane('auth');
    return;
  }
  Object.assign(body, credFields.fields);
  Object.assign(body, credentialSourceFields({ to: credSource, needsKey }).fields);
  // An override that the section never read is still in the entry: moving
  // off "config" must remove it even though no empty box could say so.
  if (credUi !== 'config' && !credentialLoaded && _credSourceOriginal === 'config') {
    body.token_command = [];
    body.token_command_env = '';
  }
  // When api_key is empty and we're editing, omit it so backend keeps the original
  if (apiKey) body.api_key = apiKey;
  // If editing and name changed, include rename_from so backend updates model references
  if (_editingProviderName && _editingProviderName !== name) {
    body.rename_from = _editingProviderName;
  }
  const res = await api.put(`/admin/api/config/providers/${encodeURIComponent(name)}`, body);
  const saveWarnings = profileSaveWarnings(res);
  if (res.ok && stayOnCredential) {
    if (saveWarnings.length) showToast(saveWarnings.join(' '), 'error');
    else showToast(t('toast.providerSaved', {name}));
    // The entry is on disk and loaded now, so the drawer becomes an editor of
    // a provider that exists — which is what makes the credential reachable
    // without closing and re-opening it.
    await loadConfig();
    editProvider(name);
    setProviderPane('auth');
    // ``editProvider`` reopens a dialog that is already open, and reopening
    // does not reset it: without this the drawer would still read as edited
    // and refuse the outside-click dismissal it has just earned.
    markDialogPristine(document.getElementById('providerModal'));
    return;
  }
  if (res.ok) {
    if (saveWarnings.length) showToast(saveWarnings.join(' '), 'error');
    else showToast(t('toast.providerSaved', {name}));
    closeModal('providerModal');
    loadConfig();
  }
  else { showToast(res.error || t('toast.error'), 'error'); }
}

/** The lanes a model entry lists, as `(provider, upstream)` pairs. */
function _entryLanes(cfg) {
  if (typeof cfg === 'string') return [[cfg, null]];
  if (!cfg || typeof cfg !== 'object') return [];
  // The config API adds a normalized ``provider`` to multi-lane models, so
  // the original lane list must win when both keys are present.
  if (Array.isArray(cfg.providers)) {
    return cfg.providers.map((item) => (typeof item === 'string'
      ? [item, null] : [item.name || '', item.upstream_model ?? null]));
  }
  return cfg.provider ? [[cfg.provider, cfg.upstream_model ?? null]] : [];
}

/** The models one provider delete touches, split by what happens to each.
 *
 *  Mirrors the backend's cascade: the lanes naming the provider are removed,
 *  and an entry is deleted only when no other lane is left.  An entry the
 *  dialog did not list at all would still change, so both lists have to come
 *  from the same rule the delete applies (#1593).
 */
function _providerModelImpact(name) {
  const deleted = [];
  const trimmed = [];
  for (const [m, cfg] of Object.entries((S.configData && S.configData.models) || {})) {
    const lanes = _entryLanes(cfg);
    const named = lanes.filter(([provider]) => provider === name).length;
    if (!named) continue;
    if (named === lanes.length) deleted.push(m);
    else trimmed.push(m);
  }
  return { deleted, trimmed };
}

/** The impact list for the mode the operator picked.
 *
 *  ``trim`` keeps the backend's split.  ``delete`` removes every affected
 *  entry whole, so every model moves into the deleted list.
 */
function _providerModelImpactForMode(impact, mode) {
  if (mode === 'delete') {
    return { deleted: impact.deleted.concat(impact.trimmed), trimmed: [] };
  }
  return impact;
}

function _renderDeleteImpact(affected) {
  const el = document.getElementById('deleteAffectedModels');
  const blocks = [];
  if (affected.deleted.length > 0) {
    blocks.push(`<div style="color:#cf222e;font-weight:500;margin-bottom:4px">${esc(t('confirm.cascadeDelete', {count: affected.deleted.length}))}</div>`
      + affected.deleted.map(m => `<div style="color:var(--text-dim)">• ${esc(m)}</div>`).join(''));
  }
  if (affected.trimmed.length > 0) {
    blocks.push(`<div style="font-weight:500;margin:${cssValue(blocks.length ? '8px' : '0')} 0 4px">${esc(t('confirm.cascadeTrim', {count: affected.trimmed.length}))}</div>`
      + affected.trimmed.map(m => `<div style="color:var(--text-dim)">• ${esc(m)}</div>`).join(''));
  }
  if (blocks.length > 0) {
    el.innerHTML = blocks.join('');
    el.style.display = 'block';
  } else {
    el.style.display = 'none';
  }
}

function _selectedDeleteMode() {
  const select = document.getElementById('deleteCascadeMode');
  return select && select.value === 'delete' ? 'delete' : 'trim';
}

function deleteProvider(name) {
  _pendingDeleteProvider = name;
  _pendingDeleteImpact = _providerModelImpact(name);
  document.getElementById('deleteConfirmMsg').innerHTML = t('confirm.typeToConfirm', {name: '<strong>' + esc(name) + '</strong>'});
  document.getElementById('deleteConfirmInput').value = '';
  document.getElementById('deleteConfirmBtn').disabled = true;
  const choice = document.getElementById('deleteCascadeChoice');
  const select = document.getElementById('deleteCascadeMode');
  if (select) select.value = 'trim';
  // A model served only by this provider is deleted under either mode.  The
  // choice matters only when at least one model keeps another lane.
  if (choice) choice.style.display = _pendingDeleteImpact.trimmed.length ? 'block' : 'none';
  _renderDeleteImpact(_providerModelImpactForMode(_pendingDeleteImpact, 'trim'));
  openModal('deleteConfirmModal');
  document.getElementById('deleteConfirmInput').focus();
}

function onDeleteCascadeModeChange() {
  if (!_pendingDeleteImpact) return;
  _renderDeleteImpact(
    _providerModelImpactForMode(_pendingDeleteImpact, _selectedDeleteMode())
  );
}

function onDeleteConfirmInput() {
  const matched = document.getElementById('deleteConfirmInput').value === _pendingDeleteProvider;
  document.getElementById('deleteConfirmBtn').disabled = !matched;
}

function onDeleteConfirmClick() {
  const btn = document.getElementById('deleteConfirmBtn');
  if (btn.disabled) {
    const input = document.getElementById('deleteConfirmInput');
    input.style.outline = '2px solid #cf222e';
    input.focus();
    setTimeout(() => { input.style.outline = ''; }, 1200);
    return;
  }
  confirmDeleteProvider();
}

async function confirmDeleteProvider() {
  const name = _pendingDeleteProvider;
  if (!name) return;
  const mode = _selectedDeleteMode();
  const res = await api.del(`/admin/api/config/providers/${encodeURIComponent(name)}?cascade=${mode}`);
  closeModal('deleteConfirmModal');
  _pendingDeleteImpact = null;
  if (res.ok) {
    const deleted = res.cascade_deleted_models || [];
    const trimmed = res.cascade_trimmed_models || [];
    const parts = [];
    if (trimmed.length) parts.push(t('toast.cascadeTrimmed', {n: trimmed.length}));
    if (deleted.length) parts.push(t('toast.cascadeModels', {n: deleted.length}));
    showToast(t('toast.providerDeleted', {name}) + (parts.length ? ` (${parts.join(', ')})` : ''));
    loadConfig();
  } else { showToast(res.error || t('toast.error'), 'error'); }
}

function _paintProviderSwitch(name, enabled) {
  for (const input of document.querySelectorAll(
    `#tab-providers input[data-provider-toggle="${CSS.escape(name)}"]`,
  )) {
    input.checked = enabled;
    input.setAttribute('aria-checked', String(enabled));
  }
  const cfg = S.configData?.providers?.[name];
  if (cfg && typeof cfg === 'object') cfg.enabled = enabled;
}

function toggleProvider(name, desired) {
  if (_providerRefresh) { clearTimeout(_providerRefresh); _providerRefresh = null; }
  const cfg = S.configData?.providers?.[name];
  const confirmed = cfg && typeof cfg === 'object' ? cfg.enabled !== false : true;
  const target = typeof desired === 'boolean' ? desired : !confirmed;
  // The order on screen when the switch was clicked.  Reading it after the
  // response would pin whatever a slow round trip left behind: an edited
  // search clears the pin and re-renders, and the response would then pin that
  // filtered subset past the query it came from.
  _pinnedOrder = _currentProviderOrder();
  if (cfg && typeof cfg === 'object') cfg.enabled = target;
  _paintProviderSwitch(name, target);
  optimisticToggle(`provider:${name}`, target, {
    confirmed,
    write: async (value) => {
      const res = await api.post(
        `/admin/api/config/providers/${encodeURIComponent(name)}/toggle`,
        { enabled: value },
      );
      if (!res || res.ok === false) throw new Error(res?.error || t('toast.error'));
      return res.enabled !== false;
    },
    apply: (value) => _paintProviderSwitch(name, value),
    fail: (error) => showToast(String(error.message || error), 'error'),
    done: (value) => {
      showToast(`${name}: ${t(value ? 'provider.enabled' : 'provider.disabled')}`);
      _refreshProvidersSoon();
      if (value) setTimeout(() => window.refreshProviderQuota?.(name), 600);
    },
  });
}

function editProvider(name) {
  const cfg = S.configData.providers[name] || {};
  const shims = S.configData.registered_shims || [];
  const shim = shims.find(s => s.name === providerTypeName(cfg, name)) || {};
  const baseUrl = cfg.base_url || shim.default_base_url || '';
  // A ``token_command`` provider has no stored key — the gateway mints it — so
  // the editor must carry an empty value.  Handing it the marker string made
  // "open, then save" write the literal word ``token_command`` as the
  // credential, which is exactly the value the backend rejects.
  const apiKey = cfg.api_key || '';
  openProviderModal(name, baseUrl, apiKey, cfg.proxy, providerTypeName(cfg, name));
  if (cfg.token_command) {
    const keyInput = document.getElementById('provApiKey');
    keyInput.value = '';
    keyInput.placeholder = t('label.keyFromCommand', 'Credential is produced by token_command');
  }
}

function copyProviderEntry(name) {
  const cfg = S.configData.providers[name] || {};
  // Open the add form pre-filled with non-sensitive fields; API key is
  // intentionally omitted.  The name is pre-filled too: a clone is a new entry,
  // so the operator confirms a name instead of inventing one.
  openProviderModal('', cfg.base_url, '', cfg.proxy, providerTypeName(cfg, name));
  const nameEl = document.getElementById('provName');
  if (nameEl) {
    nameEl.value = `${name} ${t('clone.suffix')}`;
    nameEl.focus();
    nameEl.select();
  }
}

// ── Server settings ─────────────────────────────────────────────────

async function saveServerSettings() {
  const proxy = document.getElementById('globalProxy').value.trim();
  const res = await api.put('/admin/api/config/server', {proxy});
  if (res.ok) { showToast(t('toast.serverSaved')); loadConfig(); }
  else { showToast(res.error || t('toast.error'), 'error'); }
}

async function runNetDiag() {
  const el = document.getElementById('netDiagResults');
  el.innerHTML = `
    <span class="diag-item"><span class="dot diag-dot loading"></span>${t('diag.ip')}: ${t('diag.testing')}</span>
    <span class="diag-item"><span class="dot diag-dot loading"></span>${t('diag.host')}: ${t('diag.testing')}</span>
    <span class="diag-item"><span class="dot diag-dot loading"></span>${t('diag.google')}: ${t('diag.testing')}</span>`;
  try {
    const data = await api.get('/admin/api/diagnostics/network');
    const ipInfo = data.ip || {};
    const hostInfo = data.host || {};
    const googleInfo = data.google || {};
    // Store detected host IP for provider form hints
    if (hostInfo.ok) window._detectedHostIp = hostInfo.ip;
    const proxyText = data.proxy ? t('diag.via', {proxy: esc(data.proxy)}) : `(${t('diag.direct')})`;
    const ipText = ipInfo.ok ? `${ipInfo.ip} (${ipInfo.city}, ${ipInfo.country})` : (ipInfo.error || t('diag.unknown'));
    const googleText = googleInfo.ok ? t('diag.ok') : (googleInfo.error || t('diag.unreachable'));
    el.innerHTML = `
      <span class="diag-item" style="color:var(--text-dim);font-size:11px">${proxyText}</span>
      <span class="diag-item"><span class="dot diag-dot ${ipInfo.ok ? 'ok' : 'fail'}"></span>${t('diag.ip')}: ${esc(ipText)}</span>
      <span class="diag-item"><span class="dot diag-dot ${hostInfo.ok ? 'ok' : 'fail'}"></span>${t('diag.host')}: ${hostInfo.ok ? esc(hostInfo.ip) : esc(hostInfo.error || t('diag.unknown'))}</span>
      <span class="diag-item"><span class="dot diag-dot ${googleInfo.ok ? 'ok' : 'fail'}"></span>${t('diag.google')}: ${esc(googleText)}</span>`;
  } catch(e) {
    el.innerHTML = `<span class="diag-item"><span class="dot diag-dot fail"></span>Error: ${esc(String(e))}</span>`;
  }
}

// ── Config loading ──────────────────────────────────────────────────

async function loadConfig(prefetchedData) {
  if (!S.configData && !prefetchedData) {
    if (S.currentTab === 'providers') {
      _applyProviderView();
      if (_isListView()) {
        const tbody = document.getElementById('providerTableBody');
        if (tbody && !(tbody.children?.length)) tbody.innerHTML = raw(loadingRowHtml(6));
      } else {
        const grid = document.getElementById('providerGrid');
        if (grid && !(grid.children?.length)) grid.innerHTML = loadingStateHtml();
      }
    } else if (S.currentTab === 'models') {
      const tbody = document.getElementById('modelTable');
      if (tbody && !(tbody.children?.length)) tbody.innerHTML = raw(loadingRowHtml(4));
    }
  }
  try {
    S.configData = prefetchedData || await api.get('/admin/api/config');
    S._credentialVisible = S.configData.credential_visible !== false;
    // Populate data-driven UI from model_types metadata
    if (S.configData.model_types) {
      populateCapIcons(S.configData.model_types);
      _injectTypeStyles(S.configData.model_types);
      _buildProviderSegControls();
    }
    const cpEl = document.getElementById('configPath');
    // It sits in the settings page now, where the whole path is the point.
    const fullPath = S.configData.config_path_full
      || S.configData.config_path || '';
    cpEl.textContent = fullPath;
    cpEl.title = fullPath;
    document.getElementById('globalProxy').value = (S.configData.server && S.configData.server.proxy) || '';
    window.applyAdminCustomCss?.(S.configData.server?.admin_custom_css);
    renderProviders();
    applyProviderHealth();
    window.renderModels();
    // Detect host IP in background (for proxy placeholder hints)
    if (!window._detectedHostIp) {
      api.get('/admin/api/diagnostics/host-ip').then(data => {
        if (data.ok) {
          window._detectedHostIp = data.ip;
          document.getElementById('globalProxy').placeholder = t('placeholder.proxyHost', {host: data.ip});
        }
      }).catch(() => {});
    }
  } catch(e) {
    // While the login overlay is up a 401 is the expected answer: the signed-in
    // path loads the config again after sign-in, so this is not a failure.
    if (!document.body.classList.contains('auth-pending')) {
      console.error('Failed to load config:', e);
    }
  }
}


// ── Vendor registration (single provider or provider group) ──────────

/** Presets loaded for the open dialog; `[]` until the first open. */
let _vendorPresets = [];
/** The dialog's current mode: `group` (default) or `single`. */
let _vendorMode = 'group';
/** The vendor whose per-vendor inputs are rendered; avoids wiping edits. */
let _vendorRendered = null;

function _vg(id) { return document.getElementById(id); }

/** Fill the vendor select from the loaded presets. */
function _renderVendorSelect() {
  const select = _vg('vgVendor');
  if (!select) return;
  const options = vendorOptions(_vendorPresets);
  select.innerHTML = '';
  if (!options.length) {
    const opt = document.createElement('option');
    opt.value = '';
    opt.textContent = t('vendorGroup.noPresets');
    select.appendChild(opt);
    select.disabled = true;
    return;
  }
  select.disabled = false;
  for (const row of options) {
    const opt = document.createElement('option');
    opt.value = row.vendor;
    opt.textContent = row.label;
    opt.disabled = row.disabled;
    select.appendChild(opt);
  }
  const first = options.find((row) => !row.disabled) || options[0];
  select.value = first ? first.vendor : '';
}

/** Fill the channel select for the chosen preset (single mode only). */
function _renderVendorChannelSelect(preset) {
  const select = _vg('vgChannel');
  if (!select) return;
  const current = select.value;
  select.innerHTML = '';
  for (const channel of (preset && preset.channels) || []) {
    const opt = document.createElement('option');
    opt.value = channel.id;
    opt.textContent = `${channel.id} — ${channel.shim}`;
    opt.disabled = channel.available === false;
    select.appendChild(opt);
  }
  select.value = pickChannel(preset, current);
}

/** Render the credentials inputs the vendor's manifest declares. */
function _renderVendorAuthFields(preset) {
  const host = _vg('vgAuthFields');
  if (!host) return;
  host.innerHTML = '';
  for (const field of (preset && preset.auth_fields) || []) {
    const key = String(field.key || '');
    if (!key) continue;
    const group = document.createElement('div');
    group.className = 'form-group';
    const label = document.createElement('label');
    const inputId = `vgField_${key}`;
    label.setAttribute('for', inputId);
    label.textContent = field.label || key;
    const input = document.createElement('input');
    input.id = inputId;
    input.dataset.vgField = key;
    input.autocomplete = 'off';
    if (field.placeholder) input.placeholder = field.placeholder;
    if (field.required) input.required = true;
    group.append(label, input);
    if (field.help) {
      const help = document.createElement('p');
      help.className = 'field-hint';
      help.textContent = field.help;
      group.appendChild(help);
    }
    host.appendChild(group);
  }
}

/** Render per-channel base URL and models path overrides (advanced). */
function _renderVendorOverrides(preset) {
  const host = _vg('vgOverrides');
  if (!host) return;
  host.innerHTML = '';
  const channels = (preset && preset.channels) || [];
  if (!channels.length) return;
  const heading = document.createElement('div');
  heading.className = 'form-group';
  const title = document.createElement('label');
  title.textContent = t('vendorGroup.overrides');
  heading.appendChild(title);
  host.appendChild(heading);
  for (const channel of channels) {
    const block = document.createElement('div');
    block.className = 'form-group';
    block.dataset.vgOverride = channel.id;
    for (const [key, labelKey, placeholder] of [
      ['base_url', 'vendorGroup.baseUrl', 'https://upstream.example.com'],
      ['models_path', 'vendorGroup.modelsPath', '/models'],
    ]) {
      const label = document.createElement('label');
      const inputId = `vg_${key}_${channel.id}`;
      label.setAttribute('for', inputId);
      label.textContent = `${t(labelKey)} — ${channel.id}`;
      const input = document.createElement('input');
      input.id = inputId;
      input.dataset.vgChannel = channel.id;
      input.dataset.vgOverrideKey = key;
      input.placeholder = placeholder;
      input.autocomplete = 'off';
      block.append(label, input);
    }
    host.appendChild(block);
  }
}

/** Refresh the dialog after the vendor or mode changes. */
function onVendorPresetChange() {
  const preset = selectedPreset(_vendorPresets, _vg('vgVendor')?.value);
  _renderVendorChannelSelect(preset);
  if (_vendorRendered !== (preset && preset.vendor)) {
    _renderVendorAuthFields(preset);
    _renderVendorOverrides(preset);
    _vendorRendered = preset ? preset.vendor : null;
  }
  const label = _vg('vgLabel');
  if (label) label.value = (preset && preset.label) || '';
  const name = _vg('vgName');
  if (name) {
    const channel = _vg('vgChannel')?.value || (preset && preset.default_channel) || '';
    name.value = preset ? `${preset.vendor}-${channel}` : '';
  }
  const hint = _vg('vgVendorHint');
  if (hint) {
    const row = vendorOptions(_vendorPresets).find((r) => preset && r.vendor === preset.vendor);
    if (row && row.disabled) {
      hint.textContent = t('vendorGroup.missing', { shims: row.missing.join(', ') });
    } else if (preset && preset.registered) {
      hint.textContent = t('vendorGroup.registeredGroup', { vendor: preset.vendor });
    } else {
      hint.textContent = '';
    }
  }
  _syncVendorMode();
}

/** Show the fields the current mode uses; disable Register when unusable. */
function _syncVendorMode() {
  const preset = selectedPreset(_vendorPresets, _vg('vgVendor')?.value);
  const group = _vendorMode !== 'single';
  if (_vg('vgChannelRow')) _vg('vgChannelRow').hidden = group;
  if (_vg('vgNameRow')) _vg('vgNameRow').hidden = group;
  if (_vg('vgLabelRow')) _vg('vgLabelRow').hidden = !group;
  if (_vg('vgReplaceRow')) {
    _vg('vgReplaceRow').hidden = !(group && preset && preset.registered);
  }
  const selectedChannel = _vg('vgChannel')?.value;
  document.querySelectorAll('#vgOverrides [data-vg-override]').forEach((block) => {
    block.hidden = !group && block.dataset.vgOverride !== selectedChannel;
  });
  const hint = _vg('vgModeHint');
  if (hint) {
    hint.textContent = t(group ? 'vendorGroup.modeGroupHint' : 'vendorGroup.modeSingleHint');
  }
  const row = vendorOptions(_vendorPresets).find((r) => preset && r.vendor === preset.vendor);
  if (_vg('vgSubmit')) _vg('vgSubmit').disabled = !preset || (row ? row.disabled : true);
}

/** Switch the dialog's mode: the two are peers, group is the default. */
function setVendorMode(mode) {
  _vendorMode = registrationMode(mode);
  document.querySelectorAll('#vgMode [data-mode]').forEach((el) => {
    const active = el.dataset.mode === _vendorMode;
    el.classList.toggle('active', active);
    el.setAttribute('aria-checked', active ? 'true' : 'false');
  });
  _syncVendorMode();
}

/** Open the vendor registration dialog and load the installed presets. */
async function openVendorRegistration() {
  _vendorMode = 'group';
  _vendorPresets = [];
  _vendorRendered = null;
  if (_vg('vgResult')) _vg('vgResult').textContent = '';
  if (_vg('vgApiKey')) _vg('vgApiKey').value = '';
  setVendorMode('group');
  _renderVendorSelect();
  openModal('vendorGroupModal');
  try {
    const data = await api.get('/admin/api/config/provider-groups/presets');
    _vendorPresets = data.presets || [];
    _renderVendorSelect();
    onVendorPresetChange();
    const errors = data.errors || [];
    if (errors.length && _vg('vgVendorHint')) {
      _vg('vgVendorHint').textContent = errors.map((e) => e.error).join(' ');
    }
  } catch (e) {
    if (_vg('vgResult')) _vg('vgResult').textContent = String(e.message || e);
  }
}

/** Submit the registration and show what it wrote and bound. */
async function saveVendorRegistration() {
  const preset = selectedPreset(_vendorPresets, _vg('vgVendor')?.value);
  if (!preset) return;
  const authFields = {};
  document.querySelectorAll('#vgAuthFields input[data-vg-field]').forEach((input) => {
    authFields[input.dataset.vgField] = input.value;
  });
  const overrides = {};
  document.querySelectorAll('#vgOverrides input[data-vg-channel]').forEach((input) => {
    const channel = input.dataset.vgChannel;
    if (!overrides[channel]) overrides[channel] = {};
    overrides[channel][input.dataset.vgOverrideKey] = input.value;
  });
  const body = registrationPayload({
    mode: _vendorMode,
    channel: _vg('vgChannel')?.value,
    name: _vg('vgName')?.value,
    label: _vg('vgLabel')?.value,
    apiKey: _vg('vgApiKey')?.value,
    authFields,
    overrides,
    replace: _vg('vgReplace')?.checked === true,
  });
  try {
    const payload = await withBusyButton(
      _vg('vgSubmit'),
      () => api.post(
        `/admin/api/config/provider-groups/presets/${encodeURIComponent(preset.vendor)}/register`,
        body,
      ),
    );
    if (_vg('vgResult')) {
      _vg('vgResult').textContent = registrationSummary(payload).join('\n');
    }
    showToast(t('vendorGroup.done'));
    await loadConfig();
  } catch (e) {
    if (_vg('vgResult')) _vg('vgResult').textContent = String(e.message || e);
    showToast(t('vendorGroup.failed'), 'error');
  }
}

// ── Window bindings ─────────────────────────────────────────────────

Object.assign(window, {
  openProviderModal, openShimsForAdd, startBlankProvider, startProviderFromShim, clearProviderSearch,
  toggleProvCapSection, toggleModalKeyVisibility, copyModalKey,
  _syncKeyField, _promoteToMultiKey, _addKeyEntry, _removeKeyEntry,
  switchProviderFilter, setProviderShimFilter, sortProviders, setProviderView, renderProviders,
  saveProvider, saveProviderAndManageCredential, deleteProvider, providerFormPristine,
  onDeleteConfirmInput, onDeleteConfirmClick, onDeleteCascadeModeChange,
  confirmDeleteProvider, toggleProvider, editProvider, copyProviderEntry,
  saveServerSettings, runNetDiag, loadConfig,
  goToModelsForProvider, goToProviderFromModel, testProviderConnectivity,
  showProviderQuota,
  installProviderCredential, signOutProviderCredential, toggleProviderCredentialBox,
  beginProviderBrowserLogin, completeProviderBrowserLogin, resetProviderBrowserLogin,
  refreshProviderCredential, testProviderCredential,
  setProviderPane, selectCredentialSource, addProviderArg, refreshProviderAuthPane,
  toggleCommandOverride, clearProviderExpiryTimer,
  _activateSegChild,
  openFreeProvider, refreshFreeModels, revealProviderKey,
  refreshShimHint,
  openGroupChannelModal, onGroupChannelIdInput, saveGroupChannel,
  toggleGroupChannel, fetchGroupChannelModels, testGroupChannel,
  removeGroupChannel, onGroupDeleteCascadeChange, confirmRemoveGroupChannel,
  removeProviderGroup,
  openGroupAliasModal, createGroupAlias,
  openVendorRegistration, onVendorPresetChange, setVendorMode,
  saveVendorRegistration,
});

// ── Provider health indicators ───────────────────────────────────────

/** The live-health class for one provider's last window, or `''`. */
function _healthClass(stats) {
  if (!stats || stats.sample_size < 1) return '';
  if (stats.status === 'critical') return 'health-critical';
  if (stats.success_rate < 0.9) return 'health-warn';
  return 'health-ok';
}

async function applyProviderHealth() {
  try {
    const data = await api.get('/admin/api/metrics?seconds=60');
    const health = data.providers || {};
    document.querySelectorAll('#providerGrid .provider-card[data-provider], #providerTableBody tr[data-provider]').forEach(card => {
      card.classList.remove('health-ok', 'health-warn', 'health-critical', 'health-nodata');
      const cls = _healthClass(health[card.dataset.provider]);
      if (cls) card.classList.add(cls);
    });
    // A group's channels are runtime providers too.  The card keeps one status
    // per channel, so live health lands on the channel row, not on the account.
    document.querySelectorAll('.pg-channel[data-channel]').forEach(row => {
      row.classList.remove('health-ok', 'health-warn', 'health-critical');
      const cls = _healthClass(health[row.dataset.channel]);
      if (cls) row.classList.add(cls);
      const dot = row.querySelector('.pg-ch-head .dot');
      if (!dot || !cls) return;
      dot.classList.remove('conn-ok', 'conn-warn', 'conn-fail');
      dot.classList.add(cls === 'health-critical' ? 'conn-fail'
        : cls === 'health-warn' ? 'conn-warn' : 'conn-ok');
    });
  } catch { /* metrics unavailable */ }
}

export { renderProviders, loadConfig, _activateSegChild, _getProviderCaps, applyProviderHealth };

// ── Free source actions ─────────────────────────────────────────────

/** Open the Add-Provider modal preset to a free-source shim (no vendor name). */
function openFreeProvider(shimName) {
  const shims = _freeShims();
  const shim = shims.find(s => s.name === shimName) || shims[0];
  if (!shim) { openProviderModal(); return; }
  const brand = shimBrand(shim).toLowerCase();
  // Prefill the name so a re-click never opens an anonymous Add dialog; if the
  // provider already exists the operator lands on that same (now prefilled) id.
  const id = `${brand}-free`;
  _freeKeyRevealed = false;
  openProviderModal(id, shim.default_base_url || '', '', '', shim.name);
}

/** Re-fetch a free provider's roster (in the Fetch modal) and report the diff. */
async function refreshFreeModels(name) {
  const card = document.querySelector(`.provider-card[data-provider="${name}"]`);
  const btn = card?.querySelector('.btn-refresh-models');
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>'; }
  try {
    // The modal owns the request — calling doFetchModels() here is what fetches;
    // a separate pre-fetch would pull the same roster twice.
    window.openFetchModelsModal();
    const sel = document.getElementById('fetchProvider');
    if (sel) sel.value = name;
    await window.doFetchModels();
    const fetched = S._fetchedModels || [];
    if (fetched.length) {
      const routed = new Set(_modelsForProvider(name));
      const newCount = fetched.filter(m => !routed.has(m)).length;
      showToast(t('toast.freeModelsRefreshed', {total: fetched.length, new: newCount}));
    }
  } catch (e) {
    showToast(String(e.message || e), 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = t('btn.refreshModels'); }
  }
}

// ── Provider Quota ──────────────────────────────────────────────────

/** Read a provider's allowance windows and show them per credential. */
async function showProviderQuota(name) {
  const card = document.querySelector(`.provider-card[data-provider="${name}"]`);
  const btn = card?.querySelector('.btn-quota');
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>'; }
  try {
    const r = await api.get(`/admin/api/config/providers/${encodeURIComponent(name)}/quota?refresh=1`);
    const lines = [];
    const row = ({ tone, text }) => `<div class="conn-row"><span class="dot conn-${tone}"></span><span class="conn-detail">${esc(text)}</span></div>`;
    if (!r.supported) {
      // A lane with no usage endpoint still has a verdict: it is exactly the
      // lane whose exclusion an operator cannot read off any percentage.
      lines.push(row({ tone: 'warn', text: t('quota.none', {reason: r.reason || r.status || '—'}) }));
    }
    for (const entry of (r.credentials || [])) {
      const reading = entry.reading;
      const head = t('quota.credential', {id: entry.credential})
        + (reading?.plan ? ' · ' + t('quota.plan', {plan: reading.plan}) : '');
      if (!reading) {
        lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-label">${esc(head)}</span><span class="conn-detail">—</span></div>`);
        continue;
      }
      if (reading.status !== 'ok') {
        lines.push(`<div class="conn-row"><span class="dot conn-fail"></span><span class="conn-label">${esc(head)}</span><span class="conn-detail">${esc(reading.error || reading.status)}</span></div>`);
        continue;
      }
      for (const w of reading.windows) {
        // The routing line below speaks of what is left; this row speaks of
        // what is spent.  Two different quantities on one panel, so each says
        // which one it is (#1507).
        const pct = w.used_percent == null
          ? '—'
          : t('quota.usedPercent', {percent: `${Math.round(w.used_percent)}%`});
        const reset = w.resets_at ? ` · ${new Date(w.resets_at).toLocaleString()}` : '';
        const cls = w.exhausted ? 'conn-fail' : 'conn-ok';
        lines.push(`<div class="conn-row"><span class="dot ${cls}"></span><span class="conn-label">${esc(head)} · ${esc(w.name)}</span><span class="conn-detail">${esc(pct + reset)}</span></div>`);
      }
      if (reading.read_at) {
        // A reading kept beside the profile survives a restart; say when it
        // was taken so an old window cannot pass for a live one.
        lines.push(row({ tone: 'ok', text: t('quota.readAt', {time: new Date(reading.read_at).toLocaleString()}) }));
      }
      if (entry.demotion) {
        lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-detail">${esc(t('quota.demoted', {until: new Date(entry.demotion.until).toLocaleString(), reason: entry.demotion.reason}))}</span></div>`);
      }
    }
    if (r.warning) {
      // A local read failed while the agent's own turn still had windows:
      // keep the windows, and name the failure beside them.
      lines.push(row({ tone: 'warn', text: r.warning }));
    }
    if (r.supported && !(r.credentials || []).length && r.reason) {
      // A lane whose agent has not spoken yet is supported, but has nothing
      // to render.  The reason tells the operator how to get a reading.
      lines.push(row({ tone: 'warn', text: r.reason }));
    }
    const blocked = blockRow(r.provider_block, t);
    if (blocked) lines.push(row(blocked));
    for (const routingRow of routingRows(r.routing, t)) lines.push(row(routingRow));
    if (!lines.length) {
      lines.push(row({ tone: 'warn', text: t('quota.none', { reason: '—' }) }));
    }
    showToastHtml(lines.join(''), r.supported ? 'success' : 'info');
  } catch (e) {
    showToast(String(e.message || e), 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.textContent = t('btn.quota'); }
  }
}

// ── Provider Connectivity Test ──────────────────────────────────────

async function testProviderConnectivity(name) {
  const card = document.querySelector(`.provider-card[data-provider="${name}"]`);
  const btn = card?.querySelector('.btn-test-conn');
  if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>'; }
  try {
    const r = await api.post(`/admin/api/config/providers/${encodeURIComponent(name)}/test-connectivity`, {});
    const lines = [];
    if (r.reachable) {
      lines.push(`<div class="conn-row"><span class="dot conn-ok"></span><span class="conn-label">${esc(name)}</span><span class="conn-detail">${t('diag.connected')}</span></div>`);
    } else {
      lines.push(`<div class="conn-row"><span class="dot conn-fail"></span><span class="conn-label">${esc(name)}</span><span class="conn-detail">${esc(r.base_error || t('diag.connectionFailed'))}</span></div>`);
    }
    const eps = r.endpoints || {};
    for (const [ep, info] of Object.entries(eps)) {
      if (info.ok) {
        lines.push(`<div class="conn-row"><span class="dot conn-ok"></span><span class="conn-label">${esc(ep)}</span><span class="conn-detail">ok</span></div>`);
      } else {
        const reason = esc(info.status ? `${info.status}` : (info.error || t('diag.failed')));
        lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-label">${esc(ep)}</span><span class="conn-detail">${reason} ${t('diag.maybeUnsupported')}</span></div>`);
      }
    }
    if (r.warnings?.length) {
      for (const w of r.warnings) {
        lines.push(`<div class="conn-row"><span class="dot conn-warn"></span><span class="conn-detail">${esc(w)}</span></div>`);
      }
    }
    showToastHtml(lines.join(''), r.reachable ? 'success' : 'error');
  } catch (e) {
    showToast(t('toast.testFailed', {msg: e.message || e}), 'error');
  } finally {
    if (btn) { btn.disabled = false; btn.innerHTML = ROW_ICONS.test; }
  }
}
