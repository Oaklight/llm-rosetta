// Side-effect-only module: exposes functions via window.* for inline HTML handlers.
import { S } from '../core/state.js';
import { t, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, showToast, closeModal, esc, openMenu, closeMenus } from '../core/utils.js';
import { providerRowsHtml, syncPickerBtn, openPickerMenu, currentGroups } from './provider-picker.js';
import { splitChannelId } from '../core/provider-groups.js';
import { jsArg } from '../core/html.js';
import {
  bulkAddOutcome,
  bulkAddResult,
  toastFor,
} from '../core/model-bulk.js';

// ===================== Fetch Models from Provider =====================

/**
 * Build fetch-models type radios dynamically from model_types metadata.
 * Replaces the previously hardcoded radio buttons in admin.html.
 */
function _buildFetchTypeRadios() {
  const container = document.getElementById('fetchTypeRadios');
  if (!container || !S.configData?.model_types) return;
  container.innerHTML = '';
  const types = S.configData.model_types;
  for (let i = 0; i < types.length; i++) {
    const desc = types[i];
    const label = document.createElement('label');
    const checked = desc.is_llm ? ' checked' : '';
    // The type name follows the model-type vocabulary, not the interface
    // language: `data-type-name` is the same pass the badges and the model
    // rows use, so "Follow language" reaches this dialog too.
    label.innerHTML = `<input type="radio" name="fetchModelType" value="${esc(desc.name)}"${checked} onchange="onFetchTypeChange()"> <span data-type-name="${esc(desc.name)}" title="${esc(typeLabelAlt(desc.name))}">${esc(typeLabel(desc.name))}</span>`;
    container.appendChild(label);
  }
}

/** Show the chosen provider on the picker's trigger. */
function _syncFetchProviderBtn(name) {
  syncPickerBtn(
    document.getElementById('fetchProviderBtn'), name, t('label.selectOne'), currentGroups(),
  );
}

/** The model-list URL for one runtime id: a channel has its own group route. */
function _modelsUrl(provider) {
  const split = splitChannelId(provider);
  if (!split) {
    return `/admin/api/config/providers/${encodeURIComponent(provider)}/models`;
  }
  return '/admin/api/config/provider-groups/'
    + `${encodeURIComponent(split.group)}/channels/${encodeURIComponent(split.channel)}/models`;
}

/** Pick a provider from the roster menu. */
function selectFetchProvider(name) {
  const input = document.getElementById('fetchProvider');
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
  // Populate the provider picker: one row per enabled provider, logo first.
  const menu = document.getElementById('fetchProviderMenu');
  const names = S.configData
    ? Object.entries(S.configData.providers)
        .filter(([, cfg]) => cfg.enabled !== false)
        .map(([name]) => name)
    : [];
  // A group channel is not in the flat provider payload, but it is a real
  // runtime id and its own fetch route exists.
  for (const [groupId, group] of Object.entries(S.configData?.provider_groups || {})) {
    for (const [channelId, channel] of Object.entries(group.channels || {})) {
      if (channel.enabled === false) continue;
      names.push(`${groupId}/${channelId}`);
    }
  }
  menu.innerHTML = providerRowsHtml(
    names, n => `selectFetchProvider(${jsArg(n)})`, new Set(), currentGroups(),
  );
  document.getElementById('fetchProvider').value = '';
  _syncFetchProviderBtn('');
  // Reset state
  _clearFetchSelection();
  S._fetchedModels = [];
  S._fetchUpstreamMap = {};
  S._fetchProvider = '';
  document.getElementById('fetchModelsContent').style.display = 'none';
  document.getElementById('fetchModelsLoading').style.display = 'none';
  document.getElementById('fetchModelsError').style.display = 'none';
  document.getElementById('fetchPrefix').value = '';
  document.getElementById('fetchModelSearch').value = '';
  // Build type radios from metadata and reset selectors
  _buildFetchTypeRadios();
  const llmRadio = document.querySelector('input[name="fetchModelType"][value="llm"]');
  if (llmRadio) llmRadio.checked = true;
  document.getElementById('fetchCapText').checked = true;
  document.getElementById('fetchCapVision').checked = false;
  document.getElementById('fetchCapTools').checked = true;
  document.getElementById('fetchCapReasoning').checked = false;
  document.getElementById('fetchCapsRow').style.display = '';
  onFetchTypeChange();
  openModal('fetchModelsModal');
  // The group card's per-channel Fetch action opens this modal on its channel.
  if (presetProvider) selectFetchProvider(presetProvider);
}

function onFetchTypeChange() {
  const isLLM = document.querySelector('input[name="fetchModelType"]:checked').value === 'llm';
  document.getElementById('fetchCapsRow').style.display = isLLM ? '' : 'none';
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
  return document.querySelector('input[name="fetchModelType"]:checked').value;
}

async function doFetchModels() {
  const provider = document.getElementById('fetchProvider').value;
  // Callers other than the picker set the value directly; keep the trigger
  // showing whatever is about to be fetched.
  _syncFetchProviderBtn(provider);
  _clearFetchSelection();
  if (!provider) {
    document.getElementById('fetchModelsContent').style.display = 'none';
    return;
  }
  S._fetchProvider = provider;
  document.getElementById('fetchModelsContent').style.display = 'none';
  document.getElementById('fetchModelsError').style.display = 'none';
  document.getElementById('fetchModelsLoading').style.display = 'block';

  try {
    const data = await api.get(_modelsUrl(provider));
    document.getElementById('fetchModelsLoading').style.display = 'none';
    if (data.error) {
      document.getElementById('fetchModelsError').textContent = data.error;
      document.getElementById('fetchModelsError').style.display = 'block';
      return;
    }
    S._fetchedModels = data.models || [];
    S._fetchUpstreamMap = data.upstream_map || {};
    if (S._fetchedModels.length === 0) {
      document.getElementById('fetchModelsError').textContent = t('fetch.noModels');
      document.getElementById('fetchModelsError').style.display = 'block';
      return;
    }
    document.getElementById('fetchModelsContent').style.display = 'block';
    renderFetchedModels();
  } catch (e) {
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

function renderFetchedModels() {
  const list = document.getElementById('fetchModelsList');
  const query = (document.getElementById('fetchModelSearch').value || '').trim().toLowerCase();
  const existingModels = S.configData.models || {};
  const prefix = document.getElementById('fetchPrefix').value || '';

  let models = S._fetchedModels;
  if (query) {
    models = models.filter(m => m.toLowerCase().includes(query));
  }

  list.innerHTML = models.map(m => {
    const displayName = prefix ? prefix + m : m;
    const entry = existingModels[displayName];
    const existingProviders = _getExistingProviders(entry);
    const providerAlreadyPresent = existingProviders.includes(S._fetchProvider);
    const canAddProvider = entry && !providerAlreadyPresent;
    const exists = entry && providerAlreadyPresent;
    const upstreamId = S._fetchUpstreamMap ? S._fetchUpstreamMap[m] : '';
    const upstreamHint = upstreamId ? ` <span style="font-size:11px;color:var(--text-dim)">→ ${esc(upstreamId)}</span>` : '';

    let attrs = '';
    let tag = '';
    let style = '';
    if (exists) {
      attrs = ' checked data-exists="true"';
      tag = ` <span class="exists-tag" style="font-size:11px;color:var(--text-dim)">${t('fetch.exists')}</span>`;
      style = ' style="opacity:0.6"';
    } else if (canAddProvider) {
      attrs = ' data-can-add="true"';
      tag = ` <span class="add-provider-tag" style="font-size:11px;color:var(--info)">${esc(t('fetch.addProvider'))}</span>`;
    }

    return `<label${style}>
      <input type="checkbox" value="${esc(m)}" onchange="updateFetchCount()"${attrs}>
      <span>${esc(m)}</span>${upstreamHint}${tag}
    </label>`;
  }).join('');

  updateFetchCount();
}

function filterFetchedModels() {
  renderFetchedModels();
}

function toggleAllFetched(checked) {
  const boxes = document.querySelectorAll('#fetchModelsList input[type="checkbox"]');
  boxes.forEach(cb => {
    if (!cb.dataset.exists) cb.checked = checked;
  });
  updateFetchCount();
}

function updateFetchCount() {
  const all = document.querySelectorAll('#fetchModelsList input[type="checkbox"]');
  const checked = document.querySelectorAll('#fetchModelsList input[type="checkbox"]:checked');
  const uncheckedExists = document.querySelectorAll('#fetchModelsList input[type="checkbox"][data-exists="true"]:not(:checked)');
  const checkedNew = document.querySelectorAll('#fetchModelsList input[type="checkbox"]:checked:not([data-exists="true"]):not([data-can-add="true"])');
  const checkedCanAdd = document.querySelectorAll('#fetchModelsList input[type="checkbox"][data-can-add="true"]:checked');
  const hasChanges = uncheckedExists.length > 0 || checkedNew.length > 0 || checkedCanAdd.length > 0;
  document.getElementById('fetchCount').textContent = t('fetch.count', {checked: checked.length, total: all.length});
  const btn = document.getElementById('fetchAddBtn');
  btn.disabled = !hasChanges;
  btn.textContent = t('btn.applyChanges');
}

async function bulkAddFetchedModels() {
  const prefix = document.getElementById('fetchPrefix').value || '';
  const btn = document.getElementById('fetchAddBtn');
  btn.disabled = true;
  btn.textContent = '...';

  try {
    const toAdd = [...document.querySelectorAll('#fetchModelsList input[type="checkbox"]:checked:not([data-exists="true"]):not([data-can-add="true"])')].map(cb => cb.value);
    const toAppend = [...document.querySelectorAll('#fetchModelsList input[type="checkbox"][data-can-add="true"]:checked')].map(cb => cb.value);
    const toRemove = [...document.querySelectorAll('#fetchModelsList input[type="checkbox"][data-exists="true"]:not(:checked)')].map(cb => {
      return prefix ? prefix + cb.value : cb.value;
    });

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
  openFetchModelsModal, onFetchTypeChange, doFetchModels,
  filterFetchedModels, toggleAllFetched, updateFetchCount,
  bulkAddFetchedModels,
});
