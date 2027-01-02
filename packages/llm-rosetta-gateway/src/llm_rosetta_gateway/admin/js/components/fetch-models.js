// Side-effect-only module: exposes functions via window.* for inline HTML handlers.
import { S } from '../core/state.js';
import { t, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, showToast, closeModal, confirmDialog, esc, openMenu, closeMenus } from '../core/utils.js';
import { providerRowsHtml, syncPickerBtn, openPickerMenu, currentGroups } from './provider-picker.js';
import { providerModelTypes } from '../core/provider-endpoints.js';
import { typeMark } from '../core/type-switch.js';
import { splitChannelId } from '../core/provider-groups.js';
import { jsArg, raw } from '../core/html.js';
import {
  bulkAddOutcome,
  bulkAddResult,
  toastFor,
} from '../core/model-bulk.js';

// ===================== Fetch Models from Provider =====================

let _fetchExpanded = null;

/**
 * Build fetch-models type radios dynamically from model_types metadata.
 * Replaces the previously hardcoded radio buttons in admin.html.
 */
const _CAP_SVGS = {
  text: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 7V4h16v3"/><path d="M12 4v16"/><path d="M8 20h8"/></svg>',
  vision: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
  tools: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 000 1.4l1.6 1.6a1 1 0 001.4 0l3.77-3.77a6 6 0 01-7.94 7.94l-6.91 6.91a2.12 2.12 0 01-3-3l6.91-6.91a6 6 0 017.94-7.94l-3.76 3.76z"/></svg>',
  reasoning: '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 00-4 12.7V17h8v-2.3A7 7 0 0012 2z"/></svg>',
};

function _buildFetchTypeRadios(selectedType = 'llm') {
  const container = document.getElementById('fetchTypeRadios');
  if (!container || !S.configData?.model_types) return;
  container.innerHTML = '';
  const types = S.configData.model_types;
  for (let i = 0; i < types.length; i++) {
    const desc = types[i];
    const label = document.createElement('label');
    const checked = desc.name === selectedType ? ' checked' : '';
    label.className = `fetch-type-option ${desc.badge_class || `cap-badge-${desc.name}`}`;
    // The type name follows the model-type vocabulary, not the interface
    // language: `data-type-name` is the same pass the badges and the model
    // rows use, so "Follow language" reaches this dialog too.
    label.innerHTML = `<input type="radio" name="fetchModelType" value="${esc(desc.name)}"${checked} onchange="onFetchTypeChange()">`
      + `${raw(typeMark(desc.name))}`
      + `<span data-type-name="${esc(desc.name)}" title="${esc(typeLabelAlt(desc.name))}">${esc(typeLabel(desc.name))}</span>`;
    container.appendChild(label);
  }
}

/** Show the chosen provider on the picker's trigger. */
function _syncFetchProviderBtn(name) {
  syncPickerBtn(
    document.getElementById('fetchProviderBtn'), name, t('label.selectOne'), currentGroups(),
  );
}

/** Model types each runtime provider can fetch, and their display order. */
let _fetchProviderTypes = new Map();
let _fetchProviderOrder = [];

/** Fill the provider -> model types map for the modal from the payload. */
function _collectFetchProviders() {
  const data = S.configData || {};
  const shims = data.registered_shims || [];
  const modelTypes = data.model_types || [];
  const baseFormats = data.base_formats || [];
  const types = new Map();
  const order = [];
  const add = (name, cfg) => {
    if (!name || types.has(name)) return;
    order.push(name);
    types.set(name, providerModelTypes({
      name, cfg, shims, modelTypes, baseFormats,
    }));
  };
  for (const [name, cfg] of Object.entries(data.providers || {})) {
    if (cfg && cfg.enabled !== false) add(name, cfg);
  }
  // A group channel is a real runtime id and its own fetch route exists.
  // Typed faces belong to the group account, so a channel serves chat only.
  for (const [groupId, group] of Object.entries(currentGroups('llm') || {})) {
    for (const [channelId, channel] of Object.entries(group.channels || {})) {
      if (channel.enabled === false) continue;
      add(`${groupId}/${channelId}`, {
        ...channel,
        type: channel.type || channel.shim || '',
      });
    }
  }
  _fetchProviderTypes = types;
  _fetchProviderOrder = order;
}

/** The type the dialog starts on: the preset provider's type, else the first
 *  type any configured provider serves. */
function _defaultFetchType(presetProvider) {
  const allTypes = (S.configData?.model_types || []).map((d) => d.name);
  const presetTypes = presetProvider
    ? (_fetchProviderTypes.get(presetProvider) || [])
    : [];
  if (presetTypes.length) {
    return presetTypes.includes('llm') ? 'llm' : presetTypes[0];
  }
  const available = new Set();
  for (const list of _fetchProviderTypes.values()) {
    list.forEach((name) => available.add(name));
  }
  return allTypes.find((name) => available.has(name)) || allTypes[0] || 'llm';
}

/** Check one model-type radio and sync the chat-only controls. */
function _setFetchTypeRadio(typeName) {
  const radios = [...document.querySelectorAll('input[name="fetchModelType"]')];
  const target = radios.find((r) => r.value === typeName) || radios[0];
  if (!target) return;
  target.checked = true;
  _syncFetchCapsRow();
}

function _syncFetchCapsRow() {
  const isLLM = _getFetchModelType() === 'llm';
  document.getElementById('fetchCapsRow').style.display = isLLM ? '' : 'none';
}

/** The fetchable runtime ids for one model type.
 *
 * Group channels are LLM-only (and the metadata is gated until the feature
 * is public), so a non-LLM fetch never offers them.
 */
function _fetchProviderNames(modelType = 'llm') {
  const type = modelType || 'llm';
  const names = _fetchProviderOrder.filter(
    (name) => (_fetchProviderTypes.get(name) || []).includes(type),
  );
  if (!currentGroups(modelType)) return names.filter((name) => !splitChannelId(name));
  return names;
}

/** Fill the provider roster with the providers that serve the checked type. */
function _renderFetchProviderMenu(modelType = '') {
  const menu = document.getElementById('fetchProviderMenu');
  if (!menu) return;
  const type = modelType || _getFetchModelType();
  const allowed = new Set(_fetchProviderNames(type));
  const names = _fetchProviderOrder.filter(
    (name) => (_fetchProviderTypes.get(name) || []).includes(type) && allowed.has(name),
  );
  menu.innerHTML = providerRowsHtml(
    names, n => `selectFetchProvider(${jsArg(n)})`, new Set(), currentGroups(type),
  );
}

/** The model-list URL for one runtime id: a channel has its own group route. */
function _modelsUrl(provider, modelType) {
  const split = splitChannelId(provider);
  const url = !split
    ? `/admin/api/config/providers/${encodeURIComponent(provider)}/models`
    : '/admin/api/config/provider-groups/'
      + `${encodeURIComponent(split.group)}/channels/${encodeURIComponent(split.channel)}/models`;
  // A provider can carry one face per model type (chat, embeddings,
  // decisions); the fetched catalogue depends on the selected type.
  return modelType ? `${url}?model_type=${encodeURIComponent(modelType)}` : url;
}

/** Pick a provider from the roster menu. */
function selectFetchProvider(name) {
  const input = document.getElementById('fetchProvider');
  const supported = _fetchProviderTypes.get(name) || [];
  const current = _getFetchModelType();
  if (supported.length && !supported.includes(current)) {
    const next = supported.includes('llm') ? 'llm' : supported[0];
    _setFetchTypeRadio(next);
    _renderFetchProviderMenu();
  }
  input.value = name;
  _syncFetchProviderBtn(name);
  closeMenus();
  window.doFetchModels();
}
window.selectFetchProvider = selectFetchProvider;

function toggleFetchProviderPicker(btn) {
  const menu = document.getElementById('fetchProviderMenu');
  if (menu.classList.contains('open')) { closeMenus(); return; }
  openPickerMenu(menu, btn, openMenu, closeMenus);
}
window.toggleFetchProviderPicker = toggleFetchProviderPicker;

function _clearFetchSelection() {
  document.getElementById('fetchModelsList').replaceChildren();
  document.getElementById('fetchAddBtn').disabled = true;
}

function openFetchModelsModal(presetProvider) {
  // Build the provider -> model types roster once; the menu is filtered to
  // the selected type and rebuilt when the type changes.
  _collectFetchProviders();
  document.getElementById('fetchProvider').value = '';
  _syncFetchProviderBtn('');
  // Reset state
  _clearFetchSelection();
  S._fetchedModels = [];
  S._fetchUpstreamMap = {};
  S._fetchCapabilities = {};
  S._fetchRowMeta = {};
  S._fetchProvider = '';
  _fetchExpanded = null;
  document.getElementById('fetchModelsContent').style.display = 'none';
  toggleFetchBatch(false);
  document.getElementById('fetchModelsLoading').style.display = 'none';
  document.getElementById('fetchModelsError').style.display = 'none';
  document.getElementById('fetchPrefix').value = '';
  document.getElementById('fetchModelSearch').value = '';
  // Build type radios from metadata and start on the preset provider's type
  // (or the first type a configured provider serves).
  const initialType = _defaultFetchType(presetProvider);
  _buildFetchTypeRadios(initialType);
  _setFetchTypeRadio(initialType);
  const modelType = initialType;
  _renderFetchProviderMenu(modelType);
  document.getElementById('fetchCapText').checked = true;
  document.getElementById('fetchCapVision').checked = false;
  document.getElementById('fetchCapTools').checked = true;
  document.getElementById('fetchCapReasoning').checked = false;
  onFetchTypeChange();
  openModal('fetchModelsModal');
  // The group card's per-channel Fetch action opens this modal on its channel.
  if (presetProvider) selectFetchProvider(presetProvider);
}

function _autoCheckFetchRow(row) {
  if (!row) return;
  const cb = row.querySelector('.fetch-row-check');
  if (!cb || cb.dataset.exists === 'true' || cb.checked) return;
  cb.checked = true;
  _setFetchRowMeta(row.dataset.model, { checked: true });
}

function onFetchTypeChange() {
  _syncFetchCapsRow();
  const input = document.getElementById('fetchProvider');
  const provider = input.value;
  const type = _getFetchModelType();
  const supported = provider ? (_fetchProviderTypes.get(provider) || []) : [];
  if (provider && !supported.includes(type)) {
    // The selected provider has no face for the new type: clear it instead
    // of fetching another type's raw listing.
    ++_fetchSeq;
    input.value = '';
    _syncFetchProviderBtn('');
    S._fetchProvider = '';
    S._fetchedModels = [];
    _clearFetchSelection();
    document.getElementById('fetchModelsContent').style.display = 'none';
    document.getElementById('fetchModelsLoading').style.display = 'none';
    document.getElementById('fetchModelsError').style.display = 'none';
  }
  _renderFetchProviderMenu();
  if (document.getElementById('fetchModelsContent').style.display !== 'none') {
    renderFetchedModels();
  }
  // Each model type has its own face shim and catalogue; changing the type
  // reloads the listing instead of showing the previous type's models.
  if (
    provider && supported.includes(type)
    && document.getElementById('fetchModelsModal').classList.contains('open')
  ) {
    window.doFetchModels();
  }
}

function onFetchGlobalCapsChange() {
  const caps = _getFetchCapabilities();
  document.querySelectorAll('#fetchCapsRow .fetch-global-cap').forEach((label) => {
    const cb = label.querySelector('input');
    label.classList.toggle('active', !!cb?.checked);
  });
  document.querySelectorAll('#fetchModelsList .fetch-row').forEach((row) => {
    const meta = _fetchRowMeta(row.dataset.model);
    if (meta.capsEdited || _fetchRowType(meta) !== 'llm') return;
    row.querySelectorAll('.fetch-row-cap').forEach((cb) => {
      cb.checked = caps.includes(cb.dataset.cap);
      cb.closest('.fetch-cap')?.classList.toggle('active', cb.checked);
    });
  });
}
function onFetchPrefixChange() {
  // A prefix changes displayName, so it can turn a name collision into a fresh
  // model (or back again); rebuild the rows to keep the mode and tags honest.
  const list = document.getElementById('fetchModelsList');
  const top = list ? list.scrollTop : 0;
  renderFetchedModels();
  if (list) list.scrollTop = top;
}
function onFetchModelToggle(cb) {
  _setFetchRowMeta(cb.value, { checked: cb.checked });
  const row = cb.closest('.fetch-row');
  const readonly = row?.dataset.ro === 'true';
  setFetchExpanded(cb.checked && !readonly ? cb.value : (_fetchExpanded === cb.value ? null : _fetchExpanded));
  updateFetchCount();
}

/** Open one row's options; opening another collapses the previous one. */
function setFetchExpanded(modelId) {
  _fetchExpanded = modelId || null;
  document.querySelectorAll('#fetchModelsList .fetch-row').forEach((row) => {
    const on = row.dataset.model === _fetchExpanded;
    row.classList.toggle('is-expanded', on);
    row.querySelector('.fetch-row-head')?.setAttribute('aria-expanded', String(on));
  });
}
function toggleFetchRowExpand(event, modelId) {
  if (event?.target?.closest?.('input,button,select,textarea,a')) return;
  if (event?.target?.closest?.('.fetch-row')?.dataset.ro === 'true') return;
  setFetchExpanded(_fetchExpanded === modelId ? null : modelId);
}
window.toggleFetchRowExpand = toggleFetchRowExpand;
function onFetchAliasInput(input) {
  _setFetchRowMeta(input.dataset.model, { alias: input.value, aliasEdited: true });
  _autoCheckFetchRow(input.closest('.fetch-row'));
  updateFetchCount();
}
function onFetchModeChange(radio) {
  const row = radio.closest('.fetch-row');
  const modelId = row?.dataset.model || radio.dataset.model || '';
  if (!modelId) return;
  const mode = radio.value === 'new' ? 'new' : 'append';
  const meta = _fetchRowMeta(modelId);
  const checked = row?.querySelector('.fetch-row-check')?.checked ?? meta.checked;
  // New-model mode starts with an empty alias: the user must name it, and it
  // must differ from the existing model key.  Join mode locks the name back
  // to the existing model.
  _setFetchRowMeta(modelId, {
    mode,
    alias: '',
    aliasEdited: mode === 'new',
    checked: row?.querySelector('.fetch-row-check')?.dataset.exists === 'true' ? !!checked : true,
  });
  renderFetchedModels();
}
function onFetchRowCap(input) {
  const row = input.closest('.fetch-row');
  const caps = [...row.querySelectorAll('.fetch-row-cap:checked')].map((cb) => cb.dataset.cap);
  input.closest('.fetch-cap')?.classList.toggle('active', input.checked);
  _setFetchRowMeta(row.dataset.model, {
    capabilities: caps.length ? caps : ['text'],
    capsEdited: true,
  });
  _autoCheckFetchRow(row);
  updateFetchCount();
}

function _getFetchCapabilities() {
  const type = document.querySelector('input[name="fetchModelType"]:checked').value;
  // LLM: capabilities come from the checkboxes
  if (type === 'llm') {
    const caps = [];
    if (document.getElementById('fetchCapText').checked) caps.push('text');
    if (document.getElementById('fetchCapVision').checked) caps.push('vision');
    if (document.getElementById('fetchCapTools').checked) caps.push('tools');
    if (document.getElementById('fetchCapReasoning').checked) caps.push('reasoning');
    return caps.length > 0 ? caps : ['text'];
  }
  // Non-LLM types: the type name is the single capability
  return [type];
}

function _getFetchModelType() {
  const checked = document.querySelector('input[name="fetchModelType"]:checked');
  return checked ? checked.value : '';
}

let _fetchSeq = 0;

async function doFetchModels() {
  const seq = ++_fetchSeq;
  const provider = document.getElementById('fetchProvider').value;
  // Callers other than the picker set the value directly; keep the trigger
  // showing whatever is about to be fetched.
  _syncFetchProviderBtn(provider);
  _clearFetchSelection();
  if (!provider) {
    document.getElementById('fetchModelsContent').style.display = 'none';
    return;
  }
  const modelType = _getFetchModelType();
  const supported = _fetchProviderTypes.get(provider) || [];
  if (modelType && supported.length && !supported.includes(modelType)) {
    document.getElementById('fetchModelsContent').style.display = 'none';
    document.getElementById('fetchModelsLoading').style.display = 'none';
    document.getElementById('fetchModelsError').textContent =
      `Provider '${provider}' has no '${modelType}' endpoint configured.`;
    document.getElementById('fetchModelsError').style.display = 'block';
    return;
  }
  S._fetchProvider = provider;
  document.getElementById('fetchModelsContent').style.display = 'none';
  document.getElementById('fetchModelsError').style.display = 'none';
  document.getElementById('fetchModelsLoading').style.display = 'block';

  try {
    const data = await api.get(_modelsUrl(provider, _getFetchModelType()));
    // A type or provider change while this request was in flight started a
    // newer fetch; its answer owns the rows, not this one.
    if (seq !== _fetchSeq) return;
    document.getElementById('fetchModelsLoading').style.display = 'none';
    if (data.error) {
      document.getElementById('fetchModelsError').textContent = data.error;
      document.getElementById('fetchModelsError').style.display = 'block';
      return;
    }
    S._fetchedModels = data.models || [];
    S._fetchUpstreamMap = data.upstream_map || {};
    S._fetchCapabilities = data.capabilities || {};
    if (S._fetchedModels.length === 0) {
      document.getElementById('fetchModelsError').textContent = t('fetch.noModels');
      document.getElementById('fetchModelsError').style.display = 'block';
      return;
    }
    document.getElementById('fetchModelsContent').style.display = 'flex';
    renderFetchedModels();
  } catch (e) {
    if (seq !== _fetchSeq) return;
    document.getElementById('fetchModelsLoading').style.display = 'none';
    document.getElementById('fetchModelsError').textContent = e.message || String(e);
    document.getElementById('fetchModelsError').style.display = 'block';
  }
}

function _getExistingProviders(entry) {
  if (!entry) return [];
  if (entry.providers) return entry.providers.map(p => typeof p === 'string' ? p : p.name);
  if (entry.provider) return [entry.provider];
  return [];
}

/** Every routing lane an existing model entry declares. */
function _existingModelLanes(entry) {
  if (!entry) return [];
  if (typeof entry === 'string') return [{provider: entry, upstream: null}];
  if (Array.isArray(entry.providers)) {
    return entry.providers.map((p) => (
      typeof p === 'string'
        ? {provider: p, upstream: null}
        : {provider: p?.name || '', upstream: p?.upstream_model || null}
    )).filter((lane) => lane.provider);
  }
  if (entry.provider) return [{provider: entry.provider, upstream: entry.upstream_model || null}];
  return [];
}

/** The upstream model a fetched row's lane will ask its provider for. */
function _fetchUpstreamTarget(modelId) {
  return (S._fetchUpstreamMap && S._fetchUpstreamMap[modelId]) || modelId;
}

/** Other aliases that already use the same provider + upstream model. */
function _duplicateAliasesFor(provider, upstream, excludeNames) {
  const models = (S.configData && S.configData.models) || {};
  const excluded = excludeNames instanceof Set ? excludeNames : new Set(excludeNames || []);
  const found = [];
  for (const [alias, entry] of Object.entries(models)) {
    if (excluded.has(alias)) continue;
    for (const lane of _existingModelLanes(entry)) {
      if (lane.provider !== provider) continue;
      if (String(lane.upstream || alias) === String(upstream)) {
        found.push(alias);
        break;
      }
    }
  }
  return found;
}

/** The effective alias a fetched checkbox row will be saved under. */
function _fetchRowAlias(cb, prefix) {
  const m = cb.value;
  const meta = _fetchRowMeta(m);
  if (meta.aliasEdited) return String(meta.alias || '').trim();
  return prefix ? prefix + m : m;
}

function _fetchRowMeta(modelId) {
  return (S._fetchRowMeta && S._fetchRowMeta[modelId]) || {};
}

function _setFetchRowMeta(modelId, patch) {
  if (!S._fetchRowMeta) S._fetchRowMeta = {};
  S._fetchRowMeta[modelId] = { ...(S._fetchRowMeta[modelId] || {}), ...patch };
}

function _fetchRowType(meta) {
  return meta.type || _getFetchModelType();
}

function _fetchRowCaps(meta, rowType, modelId) {
  if (Array.isArray(meta.capabilities)) return meta.capabilities;
  if (rowType !== 'llm') return [rowType];
  const base = _getFetchModelType() === 'llm' ? _getFetchCapabilities() : ['text'];
  // The vendor's own listing may report input modalities; preload `vision`
  // and leave the other capabilities at the dialog's defaults.
  const measured = S._fetchCapabilities && S._fetchCapabilities[modelId];
  if (Array.isArray(measured)) {
    const caps = base.filter((cap) => cap !== 'vision');
    if (measured.includes('vision')) caps.push('vision');
    return caps;
  }
  return base;
}

function _fetchRowTypeHtml(modelId, currentType) {
  const types = (S.configData && S.configData.model_types) || [];
  if (!types.length) return '';
  const name = `fetch-row-type-${modelId}`;
  const options = types.map((desc) => {
    const cls = desc.badge_class || `cap-badge-${desc.name}`;
    const on = desc.name === currentType;
    return `<label class="fetch-type-option fetch-row-type ${esc(cls)}${on ? ' active' : ''}" title="${esc(typeLabelAlt(desc.name))}">`
      + `<input type="radio" name="${esc(name)}" value="${esc(desc.name)}"${on ? ' checked' : ''} onchange="onFetchRowTypeChange(this)">`
      + `${raw(typeMark(desc.name))}`
      + `<span data-type-name="${esc(desc.name)}">${esc(typeLabel(desc.name))}</span></label>`;
  }).join('');
  return `<div class="fetch-row-types" role="radiogroup" aria-label="${esc(t('label.modelType'))}">${raw(options)}</div>`;
}

function onFetchRowTypeChange(input) {
  const row = input.closest('.fetch-row');
  if (!row) return;
  const modelId = row.dataset.model;
  _setFetchRowMeta(modelId, { type: input.value, typeEdited: true });
  _autoCheckFetchRow(row);
  const list = document.getElementById('fetchModelsList');
  const top = list ? list.scrollTop : 0;
  renderFetchedModels();
  if (list) list.scrollTop = top;
}
window.onFetchRowTypeChange = onFetchRowTypeChange;

function _fetchCapHtml(cap, on, modelId) {
  const title = t('probe.title.' + cap);
  return '<span class="cap-item fetch-cap-item">' +
    '<label class="fetch-cap chip cap-chip cap-badge-' + esc(cap) + (on ? ' active' : '') + '">' +
    '<input type="checkbox" class="fetch-row-cap" data-cap="' + esc(cap) + '"' +
    (on ? ' checked' : '') + ' onchange="onFetchRowCap(this)">' +
    '<span class="cap-chip-icon" aria-hidden="true">' + (_CAP_SVGS[cap] || '') + '</span>' +
    '<span>' + esc(t('cap.' + cap)) + '</span></label>' +
    '<button type="button" class="icon-btn cap-probe fetch-cap-probe"' +
    ' data-cap="' + esc(cap) + '" data-model="' + esc(modelId) + '"' +
    ' data-i18n-title="probe.title.' + esc(cap) + '" title="' + esc(title) + '"' +
    ' aria-label="' + esc(title) + '" onclick="probeFetchCapability(this)">' +
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"' +
    ' stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
    '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/></svg></button>' +
    '</span>';
}

/** Probe one capability of a fetched row's model on the selected provider.
 *
 *  The entry is not saved yet, so the request names the configured provider
 *  and the upstream model directly.  A supported answer ticks that row's chip
 *  and checks the row; unsupported leaves the declaration unchanged.
 */
async function probeFetchCapability(btn) {
  if (!btn || btn.dataset.busy === '1') return;
  const row = btn.closest('.fetch-row');
  const model = btn.dataset.model || row?.dataset.model || '';
  const capability = btn.dataset.cap || '';
  const provider = S._fetchProvider || '';
  if (!model || !provider || !capability) {
    showToast(t('probe.saveFirst'), 'error');
    return;
  }
  const upstream = _fetchUpstreamTarget(model);
  const baseKey = btn.dataset.i18nTitle || ('probe.title.' + capability);
  btn.dataset.probeTitle = baseKey;
  btn.dataset.busy = '1';
  btn.disabled = true;
  btn.classList.add('is-probing');
  btn.setAttribute('aria-busy', 'true');
  btn.title = t('probe.running');
  btn.setAttribute('aria-label', t('probe.running'));
  try {
    const start = await api.post(
      `/admin/api/config/providers/${encodeURIComponent(provider)}/probe-capability`,
      { model, upstream_model: upstream, capability },
    );
    if (!start.ok) {
      showToast(start.error || t('toast.error'), 'error');
      return;
    }
    const deadline = Date.now() + 125000;
    while (Date.now() < deadline) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      const r = await api.post(`/admin/api/test/${encodeURIComponent(start.task_id)}/poll`);
      if (!r.ok) {
        showToast(r.error || t('toast.error'), 'error');
        return;
      }
      if (r.status === 'pending') continue;
      if (r.status !== 'done') {
        const reason = r.error || (r.probe_result && r.probe_result.reason) || t('probe.unknownReason');
        showToast(t('probe.unknown', {cap: t('cap.' + capability), reason}), 'error');
        return;
      }
      const probe = r.probe_result || {};
      if (probe.result === 'supported') {
        const liveRow = btn.closest('.fetch-row') || row;
        const cb = liveRow?.querySelector(`.fetch-row-cap[data-cap="${capability}"]`);
        if (cb) {
          cb.checked = true;
          cb.closest('.fetch-cap')?.classList.toggle('active', true);
        }
        if (liveRow) {
          const caps = [...liveRow.querySelectorAll('.fetch-row-cap:checked')].map((x) => x.dataset.cap);
          _setFetchRowMeta(model, {
            capabilities: caps.length ? caps : ['text'],
            capsEdited: true,
          });
          _autoCheckFetchRow(liveRow);
          updateFetchCount();
        }
        showToast(t('probe.supported', {cap: t('cap.' + capability)}));
      } else if (probe.result === 'unsupported') {
        showToast(t('probe.unsupported', {cap: t('cap.' + capability)}), 'error');
      } else {
        showToast(t('probe.unknown', {
          cap: t('cap.' + capability),
          reason: probe.reason || t('probe.unknownReason'),
        }));
      }
      return;
    }
    showToast(t('probe.timeout'), 'error');
  } finally {
    btn.dataset.busy = '';
    btn.disabled = false;
    btn.classList.remove('is-probing');
    btn.removeAttribute('aria-busy');
    const title = t(btn.dataset.probeTitle || baseKey);
    btn.title = title;
    btn.setAttribute('aria-label', title);
  }
}
window.probeFetchCapability = probeFetchCapability;

function renderFetchedModels() {
  const list = document.getElementById('fetchModelsList');
  const query = (document.getElementById('fetchModelSearch').value || '').trim().toLowerCase();
  const existingModels = (S.configData && S.configData.models) || {};
  const prefix = document.getElementById('fetchPrefix')?.value || '';

  let models = S._fetchedModels;
  if (query) {
    models = models.filter(m => m.toLowerCase().includes(query));
  }

  const rowType = _getFetchModelType();
  if (query && models.length === 0) {
    const others = (_fetchProviderTypes.get(S._fetchProvider) || [])
      .filter((name) => name !== rowType)
      .map((name) => typeLabel(name));
    const message = others.length
      ? t('fetch.noMatchOtherTypes', {
          type: typeLabel(rowType), types: others.join(', '),
        })
      : t('fetch.noMatch');
    list.innerHTML = `<div class="fetch-empty">${esc(message)}</div>`;
    updateFetchCount();
    return;
  }
  list.innerHTML = models.map(m => {
    const displayName = prefix ? prefix + m : m;
    const entry = existingModels[displayName];
    const existingProviders = _getExistingProviders(entry);
    const providerAlreadyPresent = existingProviders.includes(S._fetchProvider);
    const meta = _fetchRowMeta(m);
    // An existing row is a read-only marker unless the operator asks to add
    // this upstream again under a fresh alias (`重新添加`).
    const entryExists = !!entry && providerAlreadyPresent;
    const reAdd = entryExists && meta.reAdd === true;
    const canAddProvider = !!entry && !providerAlreadyPresent;
    const exists = entryExists && !reAdd;
    const upstreamId = S._fetchUpstreamMap ? S._fetchUpstreamMap[m] : '';
    const upstreamHint = upstreamId ? ` <span class="fetch-upstream">→ ${esc(upstreamId)}</span>` : '';
    const dupAliases = _duplicateAliasesFor(
      S._fetchProvider,
      _fetchUpstreamTarget(m),
      new Set([displayName]),
    );
    const dupText = dupAliases.length
      ? t('fetch.sameUpstreamWarning', {aliases: dupAliases.join(', ')})
      : '';
    const dupHint = dupText
      ? ` <span class="fetch-dup-warning" title="${esc(dupText)}">⚠ ${esc(dupText)}</span>`
      : '';
    const choice = canAddProvider && meta.mode === 'new' ? 'new' : 'append';
    const checked = Object.prototype.hasOwnProperty.call(meta, 'checked') ? !!meta.checked : exists;
    const alias = (exists || (canAddProvider && choice === 'append'))
      ? displayName
      : (meta.aliasEdited ? (meta.alias || '') : displayName);
    const rowType = _fetchRowType(meta);
    const caps = _fetchRowCaps(meta, rowType, m);
    const locked = exists || (canAddProvider && choice === 'append');
    const expanded = _fetchExpanded === m;
    const custom = !!(meta.typeEdited || meta.capsEdited || meta.aliasEdited || meta.mode);

    let attrs = '';
    let tag = '';
    let style = '';
    if (exists) {
      attrs = (checked ? ' checked' : '') + ' data-exists="true"';
      tag = ` <span class="exists-tag">${t('fetch.exists')}</span>`;
      style = ' style="opacity:0.6"';
    } else if (reAdd) {
      attrs = (checked ? ' checked' : '') + ' data-readd="true"';
      tag = ` <span class="new-model-tag">${esc(t('fetch.newModel'))}</span>`;
    } else if (canAddProvider) {
      attrs = (checked ? ' checked' : '') + ' data-can-add="true"' +
        ` data-mode="${esc(choice)}"`;
      tag = choice === 'new'
        ? ` <span class="new-model-tag">${esc(t('fetch.newModel'))}</span>`
        : ` <span class="add-provider-tag">${esc(t('fetch.addProvider'))}</span>`;
    } else if (checked) {
      attrs = ' checked';
    }
    const modeHtml = canAddProvider
      ? '<span class="fetch-mode" role="radiogroup">' +
        '<label><input type="radio" name="fetch-mode-' + esc(m) + '" value="append"' +
        (choice === 'append' ? ' checked' : '') +
        ' onchange="onFetchModeChange(this)"> ' + esc(t('fetch.mode.append')) + '</label>' +
        '<label><input type="radio" name="fetch-mode-' + esc(m) + '" value="new"' +
        (choice === 'new' ? ' checked' : '') +
        ' onchange="onFetchModeChange(this)"> ' + esc(t('fetch.mode.new')) + '</label>' +
        '</span>'
      : '';
    const capsHtml = rowType === 'llm'
      ? '<div class="fetch-row-caps">' +
        ['text', 'vision', 'tools', 'reasoning'].map(c => _fetchCapHtml(c, caps.includes(c), m)).join('') +
        '</div>'
      : '';
    const typeHtml = _fetchRowTypeHtml(m, rowType);
    const placeholder = (canAddProvider || reAdd) ? t('fetch.newAliasPlaceholder') : displayName;
    const aliasField = locked
      ? `<span class="fetch-alias-fixed">${esc(alias)}</span>`
      : `<input class="fetch-alias-input" data-model="${esc(m)}" value="${esc(alias)}" placeholder="${esc(placeholder)}" oninput="onFetchAliasInput(this)">`;
    const reAddBtn = entryExists && !reAdd
      ? ` <button type="button" class="btn btn-sm fetch-readd-btn" title="${esc(t('fetch.addAgainHint'))}" onclick="event.stopPropagation();startFetchReAdd(event,${jsArg(m)})">${esc(t('fetch.addAgain'))}</button>`
      : '';
    const headAttrs = exists
      ? ` title="${esc(t('fetch.existsReadOnly'))}"`
      : ` role="button" tabindex="0" aria-expanded="${esc(expanded ? 'true' : 'false')}" onclick="toggleFetchRowExpand(event,${jsArg(m)})" onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();toggleFetchRowExpand(event,${jsArg(m)})}"`;
    return `<div class="fetch-row${esc(expanded ? ' is-expanded' : '')}${esc(exists ? ' is-readonly' : '')}" data-model="${esc(m)}" data-ro="${esc(exists ? 'true' : 'false')}"${style}>
      <div class="fetch-row-head"${raw(headAttrs)}>
        <input type="checkbox" class="fetch-row-check" value="${esc(m)}" onchange="onFetchModelToggle(this)"${attrs}>
        <span class="fetch-row-toggle" aria-hidden="true">▸</span>
        <span class="fetch-row-id">${esc(m)}</span>${upstreamHint}${raw(dupHint)}${tag}${custom ? ` <span class="fetch-custom-tag">${esc(t('fetch.customBadge'))}</span>` : ''}${raw(reAddBtn)}
      </div>
      <div class="fetch-row-options">
        <div class="fetch-row-line">${raw(modeHtml)}<label class="fetch-alias-wrap"><span>${esc(t('fetch.alias'))}</span>${raw(aliasField)}<span class="fetch-alias-error" data-alias-error></span></label></div>
        <div class="fetch-row-line">${raw(typeHtml)}${raw(capsHtml)}</div>
      </div>
    </div>`;
  }).join('');

  updateFetchCount();
}

function filterFetchedModels() {
  renderFetchedModels();
}

function toggleAllFetched(checked) {
  const boxes = document.querySelectorAll('#fetchModelsList .fetch-row-check');
  boxes.forEach(cb => {
    if (cb.dataset.exists) return;
    cb.checked = checked;
    _setFetchRowMeta(cb.value, { checked });
  });
  updateFetchCount();
}

function updateFetchCount() {
  const all = [...document.querySelectorAll('#fetchModelsList .fetch-row-check')];
  const checked = all.filter(cb => cb.checked);
  const uncheckedExists = all.filter(cb => cb.dataset.exists === 'true' && !cb.checked);
  all.forEach(cb => _setFetchRowMeta(cb.value, { checked: cb.checked }));
  const existingModels = (S.configData && S.configData.models) || {};
  const prefix = document.getElementById('fetchPrefix')?.value || '';
  const invalid = new Map();
  const newRows = [];
  let addCount = 0;
  let appendCount = 0;
  for (const cb of checked) {
    if (cb.dataset.exists === 'true') continue;
    const m = cb.value;
    const meta = _fetchRowMeta(m);
    const collision = cb.dataset.canAdd === 'true';
    const mode = collision && meta.mode === 'new' ? 'new' : 'append';
    if (collision && mode === 'append') {
      appendCount++;
      continue;
    }
    addCount++;
    const displayName = prefix ? prefix + m : m;
    const alias = meta.aliasEdited ? String(meta.alias || '').trim() : displayName;
    let error = '';
    if (!alias) {
      error = t('fetch.aliasRequired');
    }
    // An alias that hits an existing model is not rejected: Apply will ask
    // to merge this provider's lane into that model instead of overwriting it.
    const mergeTarget = Object.prototype.hasOwnProperty.call(existingModels, alias);
    newRows.push({ m, alias, error, mergeTarget });
  }
  const byAlias = new Map();
  for (const item of newRows) {
    if (item.error || !item.alias) continue;
    const list = byAlias.get(item.alias) || [];
    list.push(item);
    byAlias.set(item.alias, list);
  }
  for (const list of byAlias.values()) {
    if (list.length < 2) continue;
    for (const item of list) item.error = t('fetch.aliasExists');
  }
  for (const item of newRows) {
    if (item.error) invalid.set(item.m, item.error);
  }
  all.forEach((cb) => {
    const row = typeof cb.closest === 'function' ? cb.closest('.fetch-row') : null;
    if (!row) return;
    const error = cb.checked && !cb.dataset.exists ? (invalid.get(cb.value) || '') : '';
    const errorEl = row.querySelector('[data-alias-error]');
    if (errorEl) errorEl.textContent = error;
    row.classList.toggle('is-invalid', !!error);
    const aliasInput = row.querySelector('.fetch-alias-input');
    if (aliasInput) aliasInput.classList.toggle('is-invalid', !!error);
  });
  const hasChanges = uncheckedExists.length > 0 || addCount > 0 || appendCount > 0;
  document.getElementById('fetchCount').textContent = t('fetch.count', {checked: checked.length, total: all.length});
  const overridden = checked.filter((cb) => {
    if (cb.dataset.exists === 'true') return false;
    const meta = _fetchRowMeta(cb.value);
    return !!(meta.typeEdited || meta.capsEdited || meta.aliasEdited || meta.mode);
  }).length;
  const overrideEl = document.getElementById('fetchBatchOverrides');
  if (overrideEl) {
    overrideEl.textContent = overridden > 0
      ? t('fetch.batchOverrideCount', {count: overridden})
      : '';
  }
  const btn = document.getElementById('fetchAddBtn');
  btn.disabled = !hasChanges || invalid.size > 0;
  btn.textContent = t('btn.applyChanges');
}

function startFetchReAdd(event, modelId) {
  event?.stopPropagation?.();
  if (!modelId) return;
  _setFetchRowMeta(modelId, {
    reAdd: true,
    checked: true,
    mode: 'new',
    alias: '',
    aliasEdited: true,
  });
  const list = document.getElementById('fetchModelsList');
  const top = list ? list.scrollTop : 0;
  renderFetchedModels();
  if (list) list.scrollTop = top;
}
window.startFetchReAdd = startFetchReAdd;

function toggleFetchBatch(force) {
  const wrap = document.getElementById('fetchBatch');
  if (!wrap) return;
  const collapsed = wrap.classList.contains('is-collapsed');
  const open = typeof force === 'boolean' ? force : collapsed;
  wrap.classList.toggle('is-collapsed', !open);
  document.getElementById('fetchBatchToggle')?.setAttribute('aria-expanded', String(open));
}
window.toggleFetchBatch = toggleFetchBatch;

async function bulkAddFetchedModels() {
  const prefix = document.getElementById('fetchPrefix').value || '';
  const btn = document.getElementById('fetchAddBtn');
  btn.disabled = true;
  btn.textContent = '...';

  try {
    // A colliding name defaults to joining the existing model.  The row's
    // mode chooses between appending this provider there (models_append) and
    // creating a separately named model (models, with metadata.alias).
    const checkedBoxes = [...document.querySelectorAll('#fetchModelsList .fetch-row-check:checked:not([data-exists="true"])')];
    const existingModels = (S.configData && S.configData.models) || {};
    let toAddBoxes = checkedBoxes.filter(cb =>
      cb.dataset.canAdd !== 'true' || _fetchRowMeta(cb.value).mode === 'new'
    );
    const toAppendBoxes = checkedBoxes.filter(cb =>
      cb.dataset.canAdd === 'true' && _fetchRowMeta(cb.value).mode !== 'new'
    );
    // "New model" under an alias that already exists is a merge, not an
    // overwrite: ask first, then route those rows through models_append.
    const mergeRows = [];
    toAddBoxes = toAddBoxes.filter((cb) => {
      const alias = _fetchRowAlias(cb, prefix);
      if (!alias || !Object.prototype.hasOwnProperty.call(existingModels, alias)) return true;
      mergeRows.push({cb, alias});
      return false;
    });
    const mergeAliases = [...new Set(mergeRows.map((row) => row.alias))];
    if (mergeAliases.length > 0) {
      const ok = await confirmDialog(t('confirm.fetchMergeExisting', {
        names: mergeAliases.join(', '),
        provider: S._fetchProvider,
      }));
      if (!ok) return;
    }
    const mergeAliasByModel = new Map(mergeRows.map((row) => [row.cb.value, row.alias]));
    const appendBoxes = toAppendBoxes.concat(mergeRows.map((row) => row.cb));
    const toRemove = [...document.querySelectorAll('#fetchModelsList .fetch-row-check[data-exists="true"]:not(:checked)')].map(cb => {
      return prefix ? prefix + cb.value : cb.value;
    });
    const toAdd = toAddBoxes.map(cb => cb.value);
    const toAppend = appendBoxes.map(cb => cb.value);
    const metadata = {};
    const recordMeta = (cb, mergeAlias = '') => {
      const m = cb.value;
      const meta = _fetchRowMeta(m);
      const row = cb.closest('.fetch-row');
      const caps = [...(row?.querySelectorAll('.fetch-row-cap:checked') || [])].map(x => x.dataset.cap);
      const rowType = _fetchRowType(meta);
      const entry = { type: rowType };
      if (mergeAlias) {
        entry.alias = mergeAlias;
        entry.upstream_model = _fetchUpstreamTarget(m);
      } else if (meta.aliasEdited && (meta.alias || '').trim()) {
        entry.alias = meta.alias.trim();
      }
      entry.capabilities = rowType === 'llm' ? (caps.length ? caps : ['text']) : [rowType];
      metadata[m] = entry;
    };
    toAddBoxes.forEach(cb => recordMeta(cb));
    appendBoxes.forEach(cb => recordMeta(cb, mergeAliasByModel.get(cb.value) || ''));

    let outcome = bulkAddOutcome(null);
    let removedCount = 0;

    if (toAdd.length > 0 || toAppend.length > 0) {
      const modelType = _getFetchModelType();
      const body = {
        provider: S._fetchProvider,
        models: toAdd,
        prefix: prefix,
        type: modelType,
        capabilities: _getFetchCapabilities(),
        upstream_map: S._fetchUpstreamMap,
        metadata,
      };
      if (toAppend.length > 0) {
        body.models_append = toAppend;
      }
      const res = await api.post('/admin/api/config/models', body);
      // `api.post` resolves with the parsed body whatever the status, so a
      // failure arrives without `ok` (#1436).  Stop here: falling through
      // would replace the error toast with the "nothing changed" wording.
      const result = bulkAddResult(res);
      if (!result.ok) {
        const toast = toastFor(result, {tr: t});
        showToast(toast.text, toast.kind);
        return;
      }
      outcome = result;
    }

    for (const name of toRemove) {
      const res = await api.del(`/admin/api/config/models/${encodeURIComponent(name)}`);
      if (res.ok) removedCount++;
    }

    // A refused entry is reported with its own wording, and a batch that
    // changed nothing and was refused is an error, not "already exist"
    // (#1436).  Every branch lives in toastFor(), which the tests drive.
    const toast = toastFor(outcome, {removedCount, tr: t});
    showToast(toast.text, toast.kind);
    closeModal('fetchModelsModal');
    window.loadConfig();
  } catch (e) {
    showToast(String(e), 'error');
  } finally {
    btn.disabled = false;
    btn.textContent = t('btn.applyChanges');
  }
}

Object.assign(window, {
  startFetchReAdd,
  probeFetchCapability,
  openFetchModelsModal, onFetchTypeChange, onFetchGlobalCapsChange,
  onFetchPrefixChange, onFetchModelToggle, onFetchAliasInput,
  onFetchRowCap, onFetchModeChange, doFetchModels,
  filterFetchedModels, toggleAllFetched, updateFetchCount,
  bulkAddFetchedModels,
});
