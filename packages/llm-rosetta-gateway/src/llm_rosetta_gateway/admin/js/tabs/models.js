// models.js — Model management: modal, CRUD, rendering, filtering, bulk ops
import { S, _CAP_ICONS, MODEL_PAGE_SIZE } from '../core/state.js';
import { createPager } from '../core/pager.js';
import { filteredEmptyRowHtml } from '../core/empty.js';
import { parseHash, buildHash } from '../core/route.js';
import { t, capLabel, typeLabel, typeLabelAlt } from '../core/i18n.js';
import { api, showToast, openModal, closeModal, esc, confirmDialog, closeMenus, openMenu, isFreeEntry, freeEntryLabel, providerTypeName, withBusyButton, flashTarget } from '../core/utils.js';
import { syncAriaSort, setSortClass } from '../core/sort.js';
import { syncChipState } from '../core/chips.js';
import { initLogoSelect, setLogoSelectOptions, syncLogoSelect } from '../components/logo-select.js';
import { logoMarkup } from '../components/provider-logo.js';
import { mergeReasoningOverride } from '../core/reasoning-override.js';
import { providerRowsHtml, syncPickerBtn, openPickerMenu, currentGroups } from '../components/provider-picker.js';
import { providerGroupLabel, splitChannelId, runtimeProviderNames, providerIsDisabled } from '../core/provider-groups.js';
import { laneGripHtml, laneSwitchHtml, laneWeightInputHtml } from '../components/provider-row.js';
import { entryHasLane, findLane, laneBody, laneKey, laneLabel } from '../core/lanes.js';
import { jsArg, raw } from '../core/html.js';
import {
  openDialog, closeDialog, isDialogPristine,
} from '../core/dialog.js';
import { typeOptionHtml, typeMark } from '../core/type-switch.js';
import { optimisticToggle } from '../core/optimistic-toggle.js';

// ── helpers (module-private) ──

let _loadedReasoningOverride = {};
if (!(S._selectedModels instanceof Set)) S._selectedModels = new Set();

function _activateSegChild(el) {
  el.parentElement.querySelectorAll(':scope > div').forEach(s => {
    s.classList.remove('active');
    if (s.hasAttribute('role')) { s.setAttribute('aria-checked', 'false'); s.setAttribute('tabindex', '-1'); }
  });
  el.classList.add('active');
  if (el.hasAttribute('role')) { el.setAttribute('aria-checked', 'true'); el.setAttribute('tabindex', '0'); }
}

function _getModelType(info) {
  if (typeof info === 'string') return 'llm';
  // The payload ships the derived type for every entry, so the console does
  // not keep a second copy of the capability rule.  A missing type is an old
  // payload, and reads as the chat default.
  return info.type || 'llm';
}

/** Look up the badge CSS class for a model type from registry metadata. */
/** The provider's logo, for a lane row; empty when the provider has none. */
function _pmLogo(name) {
  return logoMarkup(_providerLogoPair(name), 'pm-logo');
}

function _typeBadgeClass(typeName) {
  const types = (S.configData && S.configData.model_types) || [];
  const desc = types.find(t => t.name === typeName);
  if (desc && desc.badge_class) return desc.badge_class;
  // Fallback for types not yet in metadata
  return 'cap-badge-' + typeName;
}

/** Return the list of registered model type names from server metadata. */
function _registeredTypeNames() {
  const types = (S.configData && S.configData.model_types) || [];
  return types.map(t => t.name);
}

/**
 * Build the filter seg-control and modal seg-control from model_types
 * metadata.  Called once after config loads and again on every model render.
 *
 * A rebuild replaces the option nodes, so it is only done when the option set
 * actually changed — a keyboard user arrowing through the group would
 * otherwise lose focus to <body> on every step.  The state-only path also
 * keeps the modal's selection intact when a render happens while it is open.
 */
function _buildTypeSegControls() {
  const typeNames = _registeredTypeNames();
  if (!typeNames.length) return;
  _syncFilterTypeSeg(document.getElementById('modelTypeSeg'), typeNames);
  _syncModalTypeSeg(document.getElementById('modelModalTypeSeg'), typeNames);
}

const domain0 = (el) => el.dataset.domain || '';

function _syncFilterTypeSeg(seg, typeNames) {
  if (!seg) return;
  const domains = ['all', ...typeNames];
  const items = Array.from(seg.querySelectorAll(':scope > *'));
  const sameSet = items.length === domains.length &&
    items.every((el, i) => el.dataset.domain === domains[i] &&
      // A switch built before the config arrived has no marks; it has to be
      // rebuilt, not just relabelled.
      (domain0(el) === 'all' || el.querySelector('.seg-icon')));
  if (sameSet) {
    items.forEach((el, i) => {
      const domain = domains[i];
      const active = S._modelDomain === domain;
      if (domain !== 'all') el.classList.add('model-type-option', _typeBadgeClass(domain));
      el.classList.toggle('active', active);
      el.setAttribute('aria-checked', active ? 'true' : 'false');
      el.setAttribute('tabindex', active ? '0' : '-1');
      // The label, not the mark: the first span is the type's own glyph now.
      const span = el.querySelector('span:not(.seg-icon)');
      if (span) span.textContent = domain === 'all' ? t('filter.all') : typeLabel(domain);
    });
    return;
  }
  seg.innerHTML = domains.map((domain) => {
    const active = S._modelDomain === domain;
    // A model type is named in the vocabulary the preference picks; `All` is
    // ordinary interface text and keeps data-i18n.  The mark is the type's
    // own, from the shared type-switch module, so this switch and the
    // Providers one read the same (#1502 §13).
    const attrs = domain === 'all' ? 'data-i18n="filter.all"' : `data-type-name="${esc(domain)}"`;
    const label = domain === 'all' ? t('filter.all') : typeLabel(domain);
    const mark = domain === 'all' ? '' : typeMark(domain);
    const ink = domain === 'all' ? '' : ' model-type-option ' + _typeBadgeClass(domain);
    const cls = ((active ? 'active' : '') + ink).trim();
    return `<div class="${esc(cls)}" role="radio" data-domain="${esc(domain)}"`
      + ` aria-checked="${active}" tabindex="${active ? '0' : '-1'}"`
      + ` onclick="switchModelDomain(this,${jsArg(domain)})">${mark}`
      + `<span ${attrs}>${esc(label)}</span></div>`;
  }).join('');
}

/** The status facet: how much of the fleet can take traffic right now.
 *
 *  Counts are taken over the slice the other filters left, not the whole
 *  table, so the numbers answer "how many of the rows I am looking at".
 */
function _buildStatusSeg(counts) {
  const seg = document.getElementById('modelStatusSeg');
  if (!seg) return;
  const options = [
    ['all', 'modelFilter.all'],
    ['usable', 'modelFilter.usable'],
    ['partial', 'modelFilter.partial'],
    ['off', 'modelFilter.unusable'],
  ];
  seg.innerHTML = options.map(([value, key]) => {
    const active = (S._modelStatus || 'all') === value;
    return `<div class="${active ? 'active' : ''}" role="radio" data-status="${value}"`
      + ` aria-checked="${active}" tabindex="${active ? '0' : '-1'}"`
      + ` onclick="setModelStatus(${jsArg(value)})"`
      + ` onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();setModelStatus(${jsArg(value)})}">`
      + `<span data-i18n="${key}">${esc(t(key))}</span><span class="seg-count">${counts[value] ?? 0}</span></div>`;
  }).join('');
}

function setModelStatus(value) {
  S._modelStatus = value;
  renderModels();
}
window.setModelStatus = setModelStatus;

/** 'usable' (every provider live), 'partial' (some provider entry off) or
 *  'off' (nothing can serve it). */
function _modelStatus(info, disabledProviders) {
  if (!_entryUsable(info, disabledProviders)) return 'off';
  const details = _getProviderDetails(info);
  const live = details.filter(p => !_providerEntryOff(p, disabledProviders)).length;
  return live < details.length ? 'partial' : 'usable';
}

function _syncModalTypeSeg(seg, typeNames) {
  if (!seg) return;
  const items = Array.from(seg.querySelectorAll(':scope > *'));
  const sameSet = items.length === typeNames.length &&
    items.every((el, i) => el.querySelector('input')?.value === typeNames[i]);
  if (sameSet) {
    // The radios own the selection (openModelModal sets it), so only refresh
    // the labels, which is what a language switch needs.
    items.forEach((el, i) => {
      el.classList.add('model-type-option', _typeBadgeClass(typeNames[i]));
      const span = el.querySelector('span:not(.seg-icon)');
      if (span) span.textContent = typeLabel(typeNames[i]);
    });
    return;
  }
  seg.innerHTML = typeNames.map((name, i) => typeOptionHtml(name, {
    checked: i === 0,
    mode: 'radio',
    divAttrs: `onclick="segModelType(this,${jsArg(name)})"`,
    inputAttrs: 'onchange="segModelType(this)"',
  })).join('');
  seg.querySelectorAll(':scope > *').forEach((el, i) => {
    el.classList.add('model-type-option', _typeBadgeClass(typeNames[i]));
  });
}

// ── Model modal ──

function switchModelTab(clicked, showId) {
  // The form lives in the side panel now, which is not a .modal.
  const modal = clicked.closest('.modal') || clicked.closest('.model-form')
    || document.getElementById('modelModal');
  modal.querySelectorAll('.model-tab-content').forEach(el => el.classList.remove('active'));
  modal.querySelector('#' + showId).classList.add('active');
  clicked.parentElement.querySelectorAll('.model-tab').forEach(t => t.classList.remove('active'));
  clicked.classList.add('active');
}

// Called from the option div's click and from the radio's change event: the
// change path is what a keyboard arrow or Space produces, and it must not be
// mistaken for a second activation.  Resolve the option box first, then make
// the checked radio and the styled class agree.
function segModelType(el, value) {
  const box = el.closest('.seg-control > *') || el;
  box.parentElement.querySelectorAll(':scope > *').forEach(l => l.classList.remove('active'));
  box.classList.add('active');
  const radio = box.querySelector('input');
  if (radio) radio.checked = true;
  onModelTypeChange();
}

// The chip is a <label>, so a click anywhere on it (or Space on the focused
// checkbox) toggles the input natively before this runs.  Reading the input's
// state instead of flipping it is what makes the keyboard path work: flipping
// here cancelled the browser's own toggle and left the chip unchanged.
function syncCapChip(el, checkboxId) {
  const cb = document.getElementById(checkboxId);
  syncChipState(el, cb);
  if (checkboxId === 'capReasoning') updateReasoningVisibility();
}

function toggleStreamUrl(el) {
  const group = document.getElementById('modelStreamUrlGroup');
  const icon = el.querySelector('span:first-child');
  if (group.style.display === 'none') {
    group.style.display = 'block';
    icon.textContent = '−';
  } else {
    group.style.display = 'none';
    icon.textContent = '+';
  }
}

/** Show the chosen provider on the form's picker trigger. */
function _syncModelProviderBtn(name) {
  syncPickerBtn(
    document.getElementById('modelProviderBtn'), name, t('label.selectOne'), currentGroups(),
  );
}

/** Rebuild the model-provider roster for one model type.
 *
 * Group channels are LLM-only and hidden unless the feature is public, so a
 * typed model only sees the flat providers.
 */
function _renderModelProviderMenu(modelType = 'llm') {
  const menu = document.getElementById('modelProviderMenu');
  if (!menu) return;
  const providers = (S.configData && S.configData.providers) || {};
  const groups = currentGroups(modelType);
  const providerNames = S.configData ? runtimeProviderNames(providers, groups) : [];
  const muted = new Set(
    providerNames.filter((name) => providerIsDisabled(name, providers, groups)),
  );
  menu.innerHTML = providerRowsHtml(
    providerNames,
    n => `selectModelProvider(${jsArg(n)})`,
    muted,
    groups,
  );
  const current = document.getElementById('modelProvider').value || '';
  if (current && !providerNames.includes(current)) {
    document.getElementById('modelProvider').value = '';
    _syncModelProviderBtn('');
  }
}

/** Pick the provider from the form's roster menu. */
function selectModelProvider(name) {
  document.getElementById('modelProvider').value = name;
  _syncModelProviderBtn(name);
  closeMenus();
  _refreshModelTransformHints();
  _updateModelDuplicateWarning();
}
window.selectModelProvider = selectModelProvider;

/** Show the chosen provider on the lane editor's picker trigger. */
function _syncLaneProviderBtn(name) {
  syncPickerBtn(
    document.getElementById('laneEditProviderBtn'), name, t('label.selectOne'), currentGroups(),
  );
}

/** Pick the provider for one lane from the same roster menu as the model form. */
function selectLaneProvider(name) {
  document.getElementById('laneEditProvider').value = name;
  _syncLaneProviderBtn(name);
  closeMenus();
}
window.selectLaneProvider = selectLaneProvider;

function toggleLaneProviderPicker(btn) {
  const menu = document.getElementById('laneEditProviderMenu');
  if (menu.classList.contains('open')) { closeMenus(); return; }
  openPickerMenu(menu, btn, openMenu, closeMenus);
}
window.toggleLaneProviderPicker = toggleLaneProviderPicker;

/** The shim that supplies a provider's defaults, when it is loaded. */
function _modelProviderShim(name) {
  const cfg = (S.configData && S.configData.providers && S.configData.providers[name]) || {};
  const shimName = cfg.shim || cfg.type || name;
  const all = [
    ...((S.configData && S.configData.base_formats) || []),
    ...((S.configData && S.configData.registered_shims) || []),
  ];
  return all.find(s => s.name === shimName) || null;
}

/** The value a model transform inherits from its provider (or its shim). */
function _inheritedTransform(provider, key, fallback) {
  const cfg = (S.configData && S.configData.providers && S.configData.providers[provider]) || {};
  if (Object.prototype.hasOwnProperty.call(cfg, key)) return cfg[key];
  const shim = _modelProviderShim(provider);
  if (shim && shim[key] !== null && shim[key] !== undefined) return shim[key];
  return fallback;
}

/** State one tri-state select as inherit/on/off and label its inherit row. */
function _setTransformSelect(id, value) {
  const el = document.getElementById(id);
  if (!el) return;
  el.value = value === null || value === undefined ? '' : (value ? 'true' : 'false');
}

/** Existing routing lanes declared by one model entry. */
function _modelEntryLanes(entry) {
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

/** Warn when another alias already asks the same provider for the same upstream. */
function _updateModelDuplicateWarning() {
  const el = document.getElementById('modelDuplicateWarning');
  if (!el) return;
  const nameInput = document.getElementById('modelName');
  const name = nameInput.value.trim();
  const provider = document.getElementById('modelProvider').value || '';
  const upstream = document.getElementById('modelUpstream').value.trim() || name;
  const original = nameInput.dataset.originalName || '';
  const aliases = [];
  if (name && provider && upstream) {
    const models = (S.configData && S.configData.models) || {};
    const excluded = new Set([name, original].filter(Boolean));
    for (const [alias, entry] of Object.entries(models)) {
      if (excluded.has(alias)) continue;
      for (const lane of _modelEntryLanes(entry)) {
        if (lane.provider !== provider) continue;
        if (String(lane.upstream || alias) === String(upstream)) {
          aliases.push(alias);
          break;
        }
      }
    }
  }
  if (aliases.length) {
    el.textContent = t('model.sameUpstreamWarning', {
      provider, upstream, aliases: aliases.join(', '),
    });
    el.style.display = '';
  } else {
    el.textContent = '';
    el.style.display = 'none';
  }
}

function onModelFieldInput() {
  _updateModelDuplicateWarning();
}
window.onModelFieldInput = onModelFieldInput;

/** Refresh the inherited placeholders and option labels for the chosen provider. */
function _refreshModelTransformHints() {
  const provider = document.getElementById('modelProvider')?.value || '';
  const onOff = (v) => (v ? t('label.on') : t('label.off'));
  const markInherit = (id, value) => {
    const el = document.getElementById(id);
    if (!el) return;
    const opt = el.querySelector('option[value=""]');
    if (opt) opt.textContent = `${t('label.inheritProvider')} · ${onOff(value)}`;
  };
  const custom = _inheritedTransform(provider, 'supports_custom_tools', false);
  const hoist = _inheritedTransform(provider, 'hoist_system_messages', true);
  const preflight = _inheritedTransform(provider, 'preflight_token_count', false);
  markInherit('modelSupportsCustomTools', custom);
  markInherit('modelHoistSystemMessages', hoist);
  markInherit('modelPreflightTokenCount', preflight);
  const mtdl = _inheritedTransform(provider, 'max_tool_description_length', null);
  const mtdlInput = document.getElementById('modelMaxToolDescLength');
  if (mtdlInput) mtdlInput.placeholder = mtdl != null ? `(${mtdl})` : '(inherit)';
  const timeout = document.getElementById('modelTimeout');
  if (timeout) {
    const providerTimeout = (S.configData && S.configData.providers && S.configData.providers[provider]?.timeout);
    const fallback = (S.configData && S.configData.server && S.configData.server.upstream_timeout) || 300;
    timeout.placeholder = String(providerTimeout != null ? providerTimeout : fallback);
  }
}

function toggleModelProviderPicker(btn) {
  const menu = document.getElementById('modelProviderMenu');
  if (menu.classList.contains('open')) { closeMenus(); return; }
  openPickerMenu(menu, btn, openMenu, closeMenus);
}
window.toggleModelProviderPicker = toggleModelProviderPicker;

function openModelModal(model, provider, capabilities, upstreamModel, sourceModel, modelType, opts) {
  // sourceModel: when cloning, the original model name to read reasoning from
  // (the visible name field is left blank so the user picks a new name).
  // modelType: the type the payload derived for this entry; a new model is chat.
  // opts.addLane: the "+ add lane" entry point.  It is the one intent that
  //   adds a lane, and it must be explicit: an empty upstream field is also
  //   what an ordinary edit of a multi-lane model sends, and the endpoint
  //   cannot tell "the lane that serves the model's name" from "no lane".
  const addLane = !!(opts && opts.addLane);
  document.getElementById('modelName').dataset.addLane = addLane ? '1' : '';
  document.getElementById('modelModalTitle').textContent = model ? t('modal.editModel') : t('modal.addModel');
  document.getElementById('modelName').value = model || '';
  document.getElementById('modelName').dataset.originalName = model || '';
  document.getElementById('modelUpstream').value = upstreamModel || '';
  // The provider roster is rendered once the model type is known below:
  // group channels are LLM-only and never offered to typed models.
  document.getElementById('modelProvider').value = provider || '';
  _syncModelProviderBtn(provider);
  // Multi-provider indicator
  const multiHint = document.getElementById('modelMultiProviderHint');
  if (multiHint) {
    const modelInfo = model && S.configData ? S.configData.models[model] : null;
    const isMulti = modelInfo && typeof modelInfo === 'object' && modelInfo.providers && modelInfo.providers.length > 1;
    if (isMulti) {
      multiHint.textContent = t('model.multipleProvidersHint', {n: modelInfo.providers.length});
      multiHint.style.display = '';
    } else {
      multiHint.style.display = 'none';
    }
  }
  // Reset to General tab
  const modal = document.getElementById('modelModal');
  modal.querySelectorAll('.model-tab-content').forEach(el => el.classList.remove('active'));
  modal.querySelector('#modelTab-general').classList.add('active');
  modal.querySelectorAll('.model-tab').forEach(t => t.classList.remove('active'));
  modal.querySelector('.model-tab').classList.add('active');
  // Reset stream URL expand
  document.getElementById('modelStreamUrlGroup').style.display = 'none';
  const expandIcon = modal.querySelector('.expand-link span:first-child');
  if (expandIcon) expandIcon.textContent = '+';

  // Set model type via seg-control (data-driven: find the matching radio)
  const caps = capabilities || ['text', 'tools'];
  const detectedType = modelType || 'llm';
  _renderModelProviderMenu(detectedType);
  const segLabels = document.getElementById('modelModalTypeSeg').querySelectorAll(':scope > div');
  segLabels.forEach(l => l.classList.remove('active'));
  // Find the seg-control option matching detectedType
  const matchingRadio = document.querySelector('input[name="modelType"][value="' + detectedType + '"]');
  if (matchingRadio) {
    matchingRadio.checked = true;
    matchingRadio.closest('div').classList.add('active');
  } else if (segLabels.length) {
    // Fallback to first option (LLM)
    segLabels[0].classList.add('active');
    const firstRadio = segLabels[0].querySelector('input');
    if (firstRadio) firstRadio.checked = true;
  }
  // Set capability chips
  const chipMap = {capText: 'text', capVision: 'vision', capTools: 'tools', capReasoning: 'reasoning'};
  for (const [id, cap] of Object.entries(chipMap)) {
    const cb = document.getElementById(id);
    cb.checked = caps.includes(cap);
    cb.closest('.chip').classList.toggle('active', caps.includes(cap));
  }
  // A probe needs the entry to exist: the server resolves its lane from the
  // saved config, so a form that has not been saved — or one adding a lane —
  // has nothing to probe.
  document.querySelectorAll('.cap-probe').forEach(b => {
    const probeable = !!model && !addLane;
    const base = b.dataset.probeTitle || b.dataset.i18nTitle;
    b.dataset.probeTitle = base;
    const key = probeable ? base : 'probe.saveFirst';
    b.dataset.i18nTitle = key;
    b.disabled = !probeable;
    b.title = t(key);
    b.setAttribute('aria-label', t(key));
  });
  // flatten_system — read from model config, or infer auto-detect for gemini
  const fsModel = model && S.configData ? S.configData.models[model] : null;
  const fsCfg = fsModel && fsModel.flatten_system;
  const fsAuto = model && /gemini/i.test(model);
  const modelCfg = model && S.configData.models[model];
  document.getElementById('modelTimeout').value = (typeof modelCfg === 'object' && modelCfg && modelCfg.timeout != null) ? modelCfg.timeout : '';
  const transformKeys = ['supports_custom_tools', 'hoist_system_messages', 'preflight_token_count'];
  for (const key of transformKeys) {
    _setTransformSelect(
      'model' + key.split('_').map(w => w[0].toUpperCase() + w.slice(1)).join(''),
      (typeof modelCfg === 'object' && modelCfg && Object.prototype.hasOwnProperty.call(modelCfg, key))
        ? modelCfg[key] : undefined,
    );
  }
  document.getElementById('modelMaxToolDescLength').value =
    (typeof modelCfg === 'object' && modelCfg && modelCfg.max_tool_description_length != null)
      ? modelCfg.max_tool_description_length : '';
  _refreshModelTransformHints();
  document.getElementById('flattenSystem').checked = fsCfg != null ? !!fsCfg : !!fsAuto;
  // failover_on_error — on by default; an explicit false in either spelling
  // opts the model out.
  const foCfg = (typeof modelCfg === 'object' && modelCfg) ? modelCfg : null;
  document.getElementById('failoverOnError').checked = !(
    foCfg && (foCfg.failover_on_error === false || foCfg.failover_on_quota === false)
  );
  // URL template overrides
  document.getElementById('modelUrlTemplate').value = (fsModel && fsModel.url_template) || '';
  const streamTpl = (fsModel && fsModel.stream_url_template) || '';
  document.getElementById('modelStreamUrlTemplate').value = streamTpl;
  if (streamTpl) {
    document.getElementById('modelStreamUrlGroup').style.display = 'block';
    const ei = modal.querySelector('.expand-link span:first-child');
    if (ei) ei.textContent = '−';
  }
  _updateModelDuplicateWarning();
  onModelTypeChange();

  // Populate reasoning config section.
  // Read from the edited model, or the source model when cloning.
  const lookupName = model || sourceModel;
  const info = lookupName && S.configData ? S.configData.models[lookupName] : null;
  const reasoning = (info && info.reasoning) || {};
  const configOverride = (info && info.reasoning_override) || {};
  // What to merge the form's edits onto when saving: the stored override, which
  // may carry fields these four controls cannot express.
  _loadedReasoningOverride = configOverride;
  const srcBadge = document.getElementById('reasoningSourceBadge');
  srcBadge.textContent = reasoning.source || 'none';
  srcBadge.className = 'tag is-pill' + (reasoning.source === 'config' ? ' tag-cap-tools' : reasoning.source === 'model_override' ? ' tag-cap-reasoning' : '');
  // Update inherit option labels: show "value (inherited)" or just "(inherit)"
  const inh = t('label.inherited');
  const ttInherit = document.querySelector('#reasoningThinkingType option[value=""]');
  const tmSummary = reasoning.thinking_modes ? Object.keys(reasoning.thinking_modes).join('/') : null;
  ttInherit.textContent = tmSummary ? tmSummary + ' (' + inh + ')' : '(' + inh + ')';
  const br = document.getElementById('reasoningBudgetRatio');
  br.placeholder = reasoning.budget_ratio != null ? reasoning.budget_ratio + ' (' + inh + ')' : '(' + inh + ')';
  const dsInherit = document.querySelector('#reasoningDisabled option[value=""]');
  const hasDisabled = reasoning.thinking_modes && reasoning.thinking_modes.disabled;
  dsInherit.textContent = hasDisabled ? 'thinking_disabled (' + inh + ')' : 'omit (' + inh + ')';
  // Set values — config override if present, otherwise blank (inheriting)
  document.getElementById('reasoningThinkingType').value = configOverride.thinking_type || '';
  document.getElementById('reasoningBudgetRatio').value = configOverride.budget_ratio != null ? configOverride.budget_ratio : '';
  document.getElementById('reasoningDisabled').value = configOverride.disabled || '';
  document.getElementById('reasoningReplayMissing').value = configOverride.replay_missing || '';
  document.getElementById('reasoningEffortField').value = configOverride.effort_field || '';
  const range = Array.isArray(configOverride.effort_range) ? configOverride.effort_range : [];
  document.getElementById('reasoningEffortMin').value = range[0] || '';
  document.getElementById('reasoningEffortMax').value = range[1] || '';
  document.getElementById('reasoningUnsignedBlocks').value = configOverride.unsigned_blocks || '';
  const vis = configOverride.visibility_modes || {};
  for (const mode of ['Auto', 'Concise', 'Detailed', 'None']) {
    document.getElementById('reasoningVis' + mode).value = vis[mode.toLowerCase()] || '';
  }
  _renderReasoningEffective(reasoning, configOverride);

  _setDrawerPane('form');
  _openDrawer();
}

/**
 * Show the resolved capability fields the form does not edit.
 *
 * The override the operator saves is merged onto the shim's capability, so the
 * values that actually reach the request come from two places at once.  Reading
 * them here answers "why did this model send `high`?" without opening the shim
 * YAML.  A field overridden on this model is marked, and a field the shim never
 * declares reads "—" rather than a plausible-looking default.
 */
function _renderReasoningEffective(reasoning, override) {
  const box = document.getElementById('reasoningEffective');
  if (!box) return;
  const fmt = (v) => {
    if (v == null || v === '') return '—';
    if (Array.isArray(v)) return v.length ? v.join(' / ') : '—';
    if (typeof v === 'object') {
      const parts = Object.entries(v).filter(([, x]) => x != null).map(([k, x]) => `${k}: ${x}`);
      return parts.length ? parts.join(' · ') : '—';
    }
    return String(v);
  };
  const rows = [
    ['effortField', 'effort_field', override.effort_field],
    ['effortRange', 'effort_range', override.effort_range],
    ['visibilityModes', 'visibility_modes', override.visibility_modes],
    ['unsignedBlocks', 'unsigned_blocks', override.unsigned_blocks],
    ['replayMissing', 'replay_missing', override.replay_missing],
  ];
  box.innerHTML = rows.map(([key, field, overridden]) => {
    const value = fmt(overridden != null ? overridden : reasoning[field]);
    const mark = overridden != null ? ' · ' + t('label.overriddenHere', 'overridden here') : '';
    return `<div><span style="min-width:140px;display:inline-block">${esc(t('label.' + key))}</span>` +
      `<code${overridden != null ? ' style="color:var(--accent)"' : ''}>${esc(value + mark)}</code></div>`;
  }).join('');
}

function onModelTypeChange() {
  const checked = document.querySelector('input[name="modelType"]:checked');
  const type = checked ? checked.value : 'llm';
  const isLLM = type === 'llm';
  document.getElementById('modelCapsGroup').style.display = isLLM ? '' : 'none';
  _renderModelProviderMenu(type);
  updateReasoningVisibility();
}

function updateReasoningVisibility() {
  const isLLM = document.querySelector('input[name="modelType"]:checked').value === 'llm';
  const hasReasoning = isLLM && document.getElementById('capReasoning').checked;
  document.getElementById('modelReasoningGroup').style.display = hasReasoning ? '' : 'none';
}

// ── Capability probe ──

/** Probe one capability of the saved entry the form is editing.
 *
 *  The request names the model entry and its lane; the server resolves the
 *  lane from the saved config and runs the probe through the gateway's own
 *  route, so the browser never sees a base URL or a credential.  A result
 *  ticks the chip only on ``supported``; ``unsupported`` is a warning and
 *  ``unknown`` never narrows the declaration, because a quota, auth or
 *  network failure says nothing about the model.
 */
async function probeCapability(capability, btn) {
  const name = document.getElementById('modelName').dataset.originalName || '';
  if (!name) {
    showToast(t('probe.saveFirst'), 'error');
    return;
  }
  if (btn && btn.dataset.busy === '1') return;

  const provider = document.getElementById('modelProvider').value || '';
  const upstream = document.getElementById('modelUpstream').value.trim();
  const body = { capability };
  if (provider) body.provider = provider;
  if (upstream) body.upstream_model = upstream;

  if (btn) {
    btn.dataset.busy = '1';
    btn.disabled = true;
    btn.classList.add('is-probing');
    btn.setAttribute('aria-busy', 'true');
    btn.title = t('probe.running');
    btn.setAttribute('aria-label', t('probe.running'));
  }
  try {
    const start = await api.post(
      `/admin/api/config/models/${encodeURIComponent(name)}/probe-capability`,
      body,
    );
    if (!start.ok) {
      showToast(start.error || t('toast.error'), 'error');
      return;
    }
    const deadline = Date.now() + 125000;
    while (Date.now() < deadline) {
      await new Promise(resolve => setTimeout(resolve, 500));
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
        const chipId = {
          text: 'capText', vision: 'capVision',
          tools: 'capTools', reasoning: 'capReasoning',
        }[capability];
        const cb = document.getElementById(chipId);
        if (cb) {
          cb.checked = true;
          cb.closest('.chip')?.classList.toggle('active', true);
          if (capability === 'reasoning') updateReasoningVisibility();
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
    if (btn) {
      btn.dataset.busy = '';
      btn.disabled = false;
      btn.classList.remove('is-probing');
      btn.removeAttribute('aria-busy');
      const title = t(btn.dataset.i18nTitle || 'probe.saveFirst');
      btn.title = title;
      btn.setAttribute('aria-label', title);
    }
  }
}
window.probeCapability = probeCapability;

// ── Model filter / sort / domain ──

function switchModelDomain(el, domain) {
  _activateSegChild(el);
  S._modelDomain = domain;
  renderModels();
}

function resetModelFilters() {
  S._modelDomain = 'all';
  const allSeg = document.querySelector('#modelTypeSeg > div:first-child');
  if (allSeg) _activateSegChild(allSeg);
  document.getElementById('modelProviderFilter').value = '';
  syncLogoSelect('modelProviderFilter');
  document.getElementById('modelSearch').value = '';
  S._modelStatus = 'all';
  S.modelOffset = 0;
  renderModels();
}

function sortModels(key) {
  if (S._modelSortKey === key) {
    S._modelSortDir = S._modelSortDir === 'asc' ? 'desc' : 'asc';
  } else {
    S._modelSortKey = key;
    S._modelSortDir = 'asc';
  }
  renderModels();
}

// The narrow-screen layout hides the sortable header, so the toolbar offers
// the same three keys as a select plus a direction toggle.
function setModelSortKey(key) {
  S._modelSortKey = key;
  renderModels();
}

function toggleModelSortDir() {
  S._modelSortDir = S._modelSortDir === 'asc' ? 'desc' : 'asc';
  renderModels();
}

// ── Cross-tab navigation ──

function goToModelsForProvider(provName) {
  const modelsTab = document.querySelector('[data-tab="models"]');
  if (modelsTab) { modelsTab.click(); }
  S._modelDomain = 'all';
  S.modelOffset = 0;
  const allSeg = document.querySelector('#modelTypeSeg > div:first-child');
  if (allSeg) _activateSegChild(allSeg);
  renderModels();
  const filterSelect = document.getElementById('modelProviderFilter');
  filterSelect.value = provName;
  renderModels();
  flashTarget(document.querySelector('#modelTable')?.closest('.table-scroll'));
}

// `goToProviderFromModel` lives in the providers tab, which knows how to land
// on a group channel inside its account's card; its window binding is the one
// inline handlers on this page resolve.

// ── Test menu helpers ──

/** Return the default test kind for the primary test button. */
function _defaultTestKind(modelType) {
  if (modelType === 'embeddings') return 'embedding';
  if (modelType === 'decisions') return 'decision';
  if (modelType === 'rerank') return 'rerank';
  if (modelType === 'llm') return 'text';
  // Unknown types: use the type name as the test kind
  return modelType;
}

/** Build test menu items HTML for a given model type. */
function _testMenuItems(modelType, modelName, {hasTools, hasVision, hasReasoning}, provider) {
  const n = jsArg(modelName);
  // Fourth argument of runTest: pins the request to one provider.  Omitted on
  // the row's own test menu, where routing picks the provider.
  const pArg = provider ? `,null,${jsArg(provider)}` : '';
  if (modelType === 'embeddings') {
    return `
      <div class="menu-item" onclick="runTest(${n},'embedding'${pArg})">${t('test.embedding')}</div>
      <div class="menu-item" onclick="runTest(${n},'embed_batch'${pArg})">${t('test.embedBatch')}</div>
      <div class="menu-item" onclick="promptMatryoshka(${n})">${t('test.matryoshka')}</div>
      <div class="menu-item" onclick="runTest(${n},'embed_multimodal'${pArg})">${t('test.embedMultimodal')}</div>`;
  }
  if (modelType === 'rerank') {
    return `
      <div class="menu-item" onclick="runTest(${n},'rerank'${pArg})">${t('test.rerank')}</div>
      <div class="menu-item" onclick="runTest(${n},'rerank_batch'${pArg})">${t('test.rerankBatch')}</div>`;
  }
  if (modelType === 'decisions') {
    return `<div class="menu-item" onclick="runTest(${n},'decision'${pArg})">${t('test.decision')}</div>`;
  }
  if (modelType === 'llm') {
    return `
      <div class="menu-item" onclick="runTest(${n},'text'${pArg})">${t('test.text')}</div>
      <div class="menu-item" onclick="runTest(${n},'stream'${pArg})">${t('test.stream')}</div>
      <div class="menu-item${hasTools ? '' : ' is-disabled'}" onclick="${hasTools ? `runTest(${n},'tools'${pArg})` : ''}">${t('test.tools')}</div>
      <div class="menu-item${hasVision ? '' : ' is-disabled'}" onclick="${hasVision ? `runTest(${n},'vision'${pArg})` : ''}">${t('test.vision')}</div>
      <div class="menu-item${hasReasoning ? '' : ' is-disabled'}" onclick="${hasReasoning ? `runTest(${n},'reasoning'${pArg})` : ''}">${t('test.reasoning')}</div>`;
  }
  // Fallback for unknown/new types: single test item using type name
  return `
    <div class="menu-item" onclick="runTest(${n},${jsArg(modelType)}${pArg})">${t('btn.test')} ${esc(modelType)}</div>`;
}

/** The Test button with its kind menu.
 *
 *  One builder for every place a model is tested: the model list row, the
 *  drawer's single-provider row and the multi-provider dropdown.  The drawer
 *  used to render a bare button, so the only way to test streaming, tools or
 *  vision there was to leave the drawer.
 *
 *  `provider` pins the request to one provider name; omit it where the test
 *  should go through routing. */
function _testGroup(name, modelType, opts, provider, {extraClass = '', inline = false} = {}) {
  const n = jsArg(name);
  const kind = jsArg(_defaultTestKind(modelType));
  const call = provider
    ? `runTest(${n},${kind},null,${jsArg(provider)})`
    : `runTest(${n},${kind})`;
  const aria = provider ? ` ${esc(provider)}` : '';
  return `<div class="test-group"${inline ? ' style="display:inline-block"' : ''}>` +
    `<button class="btn btn-sm btn-test${extraClass ? ` ${extraClass}` : ''}" onclick="${call}">${t('btn.test')}</button>` +
    `<button class="btn btn-sm btn-caret" aria-haspopup="true" aria-expanded="false" aria-label="${t('btn.test')}${aria}" onclick="toggleTestMenu(this)">&#9662;</button>` +
    `<div class="menu test-menu">${_testMenuItems(modelType, name, opts, provider)}</div></div>`;
}

// ── Multi-provider helpers ──

function _getAllProviders(info) {
  if (typeof info === 'string') return [info];
  if (info.providers && Array.isArray(info.providers)) {
    return info.providers.map(p => typeof p === 'string' ? p : p.name || '');
  }
  return [info.provider || ''];
}

function _getProviderDetails(info) {
  if (typeof info === 'string') return [{name: info, enabled: true}];
  if (info.providers && Array.isArray(info.providers)) {
    return info.providers.map(p => {
      if (typeof p === 'string') return {name: p, enabled: true};
      return {
        name: p.name || '',
        weight: p.weight,
        upstream_model: p.upstream_model,
        capabilities: p.capabilities,
        enabled: p.enabled !== false,
      };
    });
  }
  return [{name: info.provider || '', upstream_model: info.upstream_model, enabled: true}];
}

/** The capability set that decides the test menu: the lane's own when it
 *  declares one, the model's otherwise.  A lane narrowed to `['text']` on a
 *  model that declares tools and vision must not offer those tests — the
 *  proxy refuses them. */
function _laneOpts(info, detail) {
  const caps = (detail && Array.isArray(detail.capabilities))
    ? detail.capabilities
    : (typeof info === 'string' ? ['text'] : (info.capabilities || ['text']));
  return {
    hasTools: caps.includes('tools'),
    hasVision: caps.includes('vision'),
    hasReasoning: caps.includes('reasoning'),
  };
}

/** Label for a provider cell — "<Brand> (Free)" for a free entry, else the name.
 *  The free-entry rule is shared with providers.js via core/utils.js. */
function _providerLabel(providerName) {
  const groups = S.configData?.provider_groups;
  if (splitChannelId(providerName) && groups) {
    return providerGroupLabel(providerName, groups);
  }
  const providers = S.configData?.providers;
  const shims = S.configData?.registered_shims;
  if (!isFreeEntry(providers, shims, providerName)) return providerName;
  return freeEntryLabel(providers, shims, providerName, t('free.suffix'));
}

/** True when this provider entry can take traffic right now.
 *
 *  Two switches can stop it: the provider itself, in the providers section,
 *  and this model's own entry for it. */
function _providerEntryOff(detail, disabledProviders) {
  return detail.enabled === false || disabledProviders.has(detail.name);
}

/** True when at least one of the model's providers can serve it right now. */
function _entryUsable(info, disabledProviders) {
  if (typeof info === 'object' && info && info.enabled === false) return false;
  return _getProviderDetails(info).some(
    p => !_providerEntryOff(p, disabledProviders),
  );
}

function _renderProviderCell(name, info, disabledProviders) {
  const details = _getProviderDetails(info);
  if (details.length <= 1) {
    const p = details[0] || {name: ''};
    // No "(Disabled)" word: the dimmed cell and the switch already say it, and
    // the word is what squeezes a long provider name into the switch.
    return `<button type="button" class="provider-link provider-link-logo" title="${esc(p.name)}" onclick="goToProviderFromModel(${jsArg(p.name)})">${_pmLogo(p.name)}<span>${esc(_providerLabel(p.name))}</span></button>`;
  }
  const live = details.filter(p => !_providerEntryOff(p, disabledProviders)).length;
  return `<button class="btn btn-sm provider-multi-btn" aria-haspopup="true" aria-expanded="false" onclick="toggleProviderMenu(this,${jsArg(name)})">
      <span>${t('model.multipleProviders')}</span><span class="provider-multi-count">${details.length}</span>${live < details.length ? `<span class="provider-multi-off">${details.length - live} ${t('label.off')}</span>` : ''}<span aria-hidden="true">&#9662;</span>
    </button>
    <div class="menu more-menu provider-menu" role="menu">${_providerMenuRows(name, info, disabledProviders)}</div>`;
}

/** The dots a capability list draws: one per capability, its badge's colour.
 *
 *  A dot rather than the badge glyph, because four of them standing in a row
 *  still have to leave the provider name the room it needs.  The title names
 *  the capability, since the dot itself has no text.
 */
function _capDots(caps) {
  if (!caps.length) {
    return '<span class="dot is-sm is-inherit" title="' +
      esc(t('label.providerCaps.inherit')) + '"></span>';
  }
  return caps.map((capability) =>
    '<span class="dot is-sm cap-badge-' + esc(capability) + '" title="' +
    esc(capLabel(capability)) + '"></span>'
  ).join('');
}

/** One provider entry's capability picker: badges, and checkboxes behind them.
 *
 *  The badges are the entry's own list, drawn icon-only like the model row's.
 *  An entry that declares none inherits the provider's, which the button says
 *  with a dash rather than an empty box: "inherit" is a state, not a blank.
 */
function _capPicker(model, provider) {
  const caps = Array.isArray(provider.capabilities) ? provider.capabilities : [];
  const options = ['text', 'vision', 'tools', 'reasoning'].map((capability) =>
    '<label class="menu-item" role="menuitemcheckbox" aria-checked="' +
    caps.includes(capability) + '">' +
    '<input type="checkbox"' + (caps.includes(capability) ? ' checked' : '') +
    ' data-capability="' + capability + '"' +
    ' onchange="toggleProviderCapability(' + jsArg(model) + ',' +
    jsArg(provider.name) + ',' + jsArg(provider.upstream_model || '') + ',this)">' +
    '<span class="dot is-sm cap-badge-' + capability + '" aria-hidden="true"></span>' +
    '<span class="cap-menu-label">' + esc(capLabel(capability)) + '</span></label>'
  ).join('');
  return '<span class="cap-picker">' +
    '<button type="button" class="cap-menu-toggle" aria-haspopup="true"' +
    ' aria-expanded="false" title="' + esc(t('hint.providerCaps')) + '"' +
    ' onclick="toggleCapMenu(this)">' + _capDots(caps) + '</button>' +
    '<div class="menu more-menu cap-menu is-dense" role="menu">' + options + '</div></span>';
}

/** Open or close one capability menu; only one is open at a time. */
function toggleCapMenu(button) {
  const menu = button.nextElementSibling;
  if (!menu) return;
  const wasOpen = menu.classList.contains('open');
  closeMenus();
  if (!wasOpen) openMenu(menu, button);
}

/** Tick or untick one capability, write the list, and redraw the dots.
 *
 *  The whole menu is read rather than the cached entry: ticking several boxes
 *  in a row must not send four snapshots of the same starting state and keep
 *  only the last one.  The newest click owns the badges — an older response
 *  that lands late must not repaint the row with a state the menu no longer
 *  shows.
 */
async function toggleProviderCapability(model, provider, upstream, checkbox) {
  const menu = checkbox.closest('.cap-menu');
  const list = [...menu.querySelectorAll('input[data-capability]')]
    .filter((box) => box.checked)
    .map((box) => box.dataset.capability);
  const seq = String(Number(menu.dataset.seq || 0) + 1);
  menu.dataset.seq = seq;
  const res = await api.post(
    `/admin/api/config/models/${encodeURIComponent(model)}/update-provider`,
    laneBody(provider, upstream, { capabilities: list }),
  );
  if (!res.ok) {
    if (menu.dataset.seq === seq) {
      checkbox.checked = !checkbox.checked;
      showToast(res.error || t('toast.error'), 'error');
    }
    return;
  }
  if (menu.dataset.seq !== seq) return;
  const entry = _providerEntry(S.configData.models[model], provider, upstream);
  if (entry && typeof entry === 'object') {
    if (list.length) entry.capabilities = list;
    else delete entry.capabilities;
  }
  const button = menu.previousElementSibling;
  if (button) button.innerHTML = _capDots(list);
  const row = checkbox.closest('.menu-item');
  if (row) row.setAttribute('aria-checked', String(checkbox.checked));
  showToast(t('toast.capsSet', { provider: laneLabel(provider, upstream) }));
}

/** One menu row per provider: its own on/off switch, weight, test and remove.
 *
 *  The switch reads the lane's own flag, not the provider's: a lane closed
 *  for this model is not the same switch as the provider closed for every
 *  model, and showing the provider's state here would make the click that
 *  turns a lane back on look like it turns the provider back on.  When the
 *  provider is off, the row says so beside the name and the switch still
 *  moves only the lane flag, which takes effect when the provider returns. */
function _providerMenuRows(name, info, disabledProviders) {
  const details = _getProviderDetails(info);
  const modelType = _getModelType(info);
  return details.map(p => {
    const opts = _laneOpts(info, p);
    const laneOff = p.enabled === false;
    const accountOff = disabledProviders.has(p.name);
    const off = laneOff || accountOff;
    const n = esc(name);
    const pn = esc(p.name);
    const w = p.weight || 1;
    // The same provider may hold two lanes, so every control in the row names
    // the lane, not only the provider.
    const upstream = p.upstream_model || '';
    // A multi-provider entry's order is its route order, so the rows are
    // draggable here exactly as they are on the Routing board.  Two lanes of
    // one provider are not draggable: the reorder endpoint takes a list of
    // provider names, so a duplicated name cannot say which row moved —
    // offering the handle would reorder the wrong lane.
    const draggable = details.length > 1
      && new Set(details.map((d) => d.name)).size === details.length;
    const drag = draggable
      ? ` draggable="true" data-pname="${pn}" data-pmodel="${n}"`
      : '';
    const grip = draggable
      ? laneGripHtml({ title: t('model.reorderHint') })
      : '';
    // Two different offs, said once each.  The lane's own is the switch; the
    // provider's is a note, because this row cannot undo it.
    const laneNote = laneOff
      ? `<span class="pm-note">${t('model.laneOff')}</span>`
      : '';
    const accountNote = accountOff
      ? `<span class="pm-note is-account">${t('model.laneAccountOff')}</span>`
      : '';
    const label = laneLabel(p.name, upstream);
    return `<div class="provider-menu-row${off ? ' pm-off' : ''}" role="menuitem"${drag}>
      ${grip}
      ${laneSwitchHtml({
        name: label,
        on: !laneOff,
        title: laneOff ? t('hint.laneOn') : t('hint.laneOff'),
        onchange: `toggleModelProvider(${jsArg(name)},${jsArg(p.name)},${jsArg(upstream)})`,
      })}
      <div class="pm-id">
        <span class="pm-idline">${_pmLogo(p.name)}<button type="button" class="provider-link pm-name" title="${esc(p.name)}" onclick="goToProviderFromModel(${jsArg(p.name)})">${esc(_providerLabel(p.name))}</button></span>
        <span class="pm-upstream">${p.upstream_model ? `→ ${esc(p.upstream_model)}` : ''}${laneNote}${accountNote}</span>
      </div>
      ${modelType === 'llm'
        ? _capPicker(name, p)
        : `<span class="tag is-square ${_typeBadgeClass(modelType)}" title="${esc(typeLabelAlt(modelType))}">${_CAP_ICONS[modelType] || ''}</span>`}
      <div class="pm-actions">
        ${laneWeightInputHtml({ model: name, provider: p.name, upstream, weight: w, title: t('label.weight') })}
        ${_testGroup(name, modelType, opts, p.name)}
        <button class="btn btn-sm pd-edit" title="${t('btn.edit')}" aria-label="${t('btn.edit')} ${esc(label)}" onclick="openLaneEdit(${jsArg(name)},${jsArg(p.name)},${jsArg(upstream)})">✎</button>
        <button class="btn btn-sm pd-remove" title="${t('btn.remove')}" aria-label="${t('btn.remove')} ${esc(label)}" onclick="removeProviderFromModel(${jsArg(name)},${jsArg(p.name)},${jsArg(upstream)})">✕</button>
      </div>
    </div>`;
  }).join('');
}

/** The model shown in the side panel, and which of its two panes is up. */
let _drawerModel = null;
let _drawerPane = 'detail';

/** Where focus was before the panel took it, so closing puts it back. */
let _focusBeforeDrawer = null;

function _openDrawer() {
  const el = document.getElementById('modelDrawer');
  const scrim = document.getElementById('modelDrawerScrim');
  if (el.classList.contains('open')) {
    // Re-rendering the same open panel: keep the dialog entry and the focus.
    _markActiveModelRow();
    return;
  }
  _focusBeforeDrawer = document.activeElement;
  el.classList.add('open');
  el.setAttribute('aria-hidden', 'false');
  if (scrim) scrim.hidden = false;
  document.body.classList.add('model-drawer-open');
  // Same rules as every other dialog: the page stops scrolling, focus starts
  // on the panel and Tab cycles inside it, Escape closes it.
  openDialog(el, { onEscape: () => closeModelDrawer() });
  _markActiveModelRow();
}

/** The row the panel is about, so the table and the panel read as one thing. */
function _markActiveModelRow() {
  document.querySelectorAll('#modelTable tr.model-row-active')
    .forEach(r => r.classList.remove('model-row-active'));
  if (!_drawerModel) return;
  const check = document.querySelector(
    `#modelTable .row-check[data-model="${CSS.escape(_drawerModel)}"]`,
  );
  check?.closest('tr')?.classList.add('model-row-active');
}

/** Swap the panel between the summary and the edit form. */
function _setDrawerPane(which) {
  _drawerPane = which;
  // A pane switch hides one pane and shows another; both are static DOM, so
  // the form keeps what was typed into it.  Marking the panel clean here would
  // let a click outside throw those values away without a warning.
  document.getElementById('drawerDetail').hidden = which !== 'detail';
  document.getElementById('modelModal').hidden = which !== 'form';
  document.getElementById('drawerTitle').textContent = which === 'detail'
    ? (_drawerModel || '')
    : document.getElementById('modelModalTitle').textContent;
  // The panel's own switch, hidden while adding (there is no summary yet).
  const tabs = document.getElementById('drawerTabs');
  if (tabs) {
    tabs.hidden = !_drawerModel;
    tabs.querySelectorAll('.md-tab').forEach((b, i) => {
      const on = (i === 0) === (which === 'detail');
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', String(on));
    });
  }
}

/** Open the form for the model the panel is showing, from the panel itself. */
function openModelEditor() {
  if (!_drawerModel) return;
  if (_drawerPane !== 'form') editModel(_drawerModel, '');
  else _setDrawerPane('form');
}
window.openModelEditor = openModelEditor;

/** Switch the panel's pane from its tab strip. */
function setModelDrawerPane(which) {
  if (which === 'form') { openModelEditor(); return; }
  _setDrawerPane('detail');
  _syncModelDrawer();
}
window.setModelDrawerPane = setModelDrawerPane;

function openModelDrawer(name, opts = {}) {
  _drawerModel = name;
  _setDrawerPane('detail');
  _syncModelDrawer();
  _openDrawer();
  // The drawer is a page of this tab: its own history step, so Back closes it
  // before it leaves the tab, and the URL can be copied or reloaded (#1521).
  if (opts.push !== false) {
    try {
      history.pushState({ tab: 'models', id: name }, '', buildHash({ tab: 'models', id: name, params: _filterParams() }));
    } catch { /* file:// */ }
  }
}
window.openModelDrawer = openModelDrawer;

/** The filters as the address bar carries them. */
function _filterParams() {
  const params = {};
  const q = (document.getElementById('modelSearch')?.value || '').trim();
  if (q) params.q = q;
  const provider = document.getElementById('modelProviderFilter')?.value || '';
  if (provider) params.provider = provider;
  return params;
}

function closeModelDrawer() {
  const el = document.getElementById('modelDrawer');
  const scrim = document.getElementById('modelDrawerScrim');
  if (!el.classList.contains('open')) return;
  el.classList.remove('open');
  el.setAttribute('aria-hidden', 'true');
  if (scrim) scrim.hidden = true;
  closeDialog(el);
  document.body.classList.remove('model-drawer-open');
  document.querySelectorAll('#modelTable tr.model-row-active')
    .forEach(r => r.classList.remove('model-row-active'));
  _drawerModel = null;
  _drawerPane = 'detail';
  if (_focusBeforeDrawer && document.contains(_focusBeforeDrawer)) {
    _focusBeforeDrawer.focus();
  }
  _focusBeforeDrawer = null;
  // Closing the drawer leaves the tab's own route; replacing rather than
  // pushing keeps Back meaningful (it goes to whatever preceded the tab).
  const route = parseHash(location.hash);
  if (route.tab === 'models' && route.id) {
    try {
      history.replaceState({ tab: 'models' }, '', buildHash({ tab: 'models', params: route.params }));
    } catch { /* file:// */ }
  }
}
window.closeModelDrawer = closeModelDrawer;

/**
 * Apply the models route: the filters it names, and the drawer it opens.
 *
 * The shell calls this on load, on Back/Forward and after a hash-driven tab
 * switch.  An id this config does not hold is an empty state, not a blank
 * drawer.
 *
 * @param {{id: string, params: Record<string,string>}} route
 */
function applyModelRoute(route) {
  const search = document.getElementById('modelSearch');
  if (search && search.value !== (route.params.q || '')) search.value = route.params.q || '';
  const provider = document.getElementById('modelProviderFilter');
  if (provider && provider.value !== (route.params.provider || '')) {
    provider.value = route.params.provider || '';
    syncLogoSelect('modelProviderFilter');
  }
  renderModels();
  if (!route.id) { closeModelDrawer(); return; }
  const models = (S.configData && S.configData.models) || {};
  if (!Object.prototype.hasOwnProperty.call(models, route.id)) {
    showToast(t('model.notFound', { name: route.id }), 'error');
    try { history.replaceState({ tab: 'models' }, '', buildHash({ tab: 'models', params: route.params })); } catch { /* file:// */ }
    return;
  }
  S._modelFocus = route.id;
  renderModels();
  openModelDrawer(route.id, { push: false });
}
window.applyModelRoute = applyModelRoute;

/** Provider rows: the dropdown's rows for a multi entry, a plain one otherwise.
 *
 *  A single-provider entry has no list to add to or remove from, so it gets
 *  the name, its upstream and a test button and nothing that would fail.  It
 *  carries a lane switch only when the entry is a one-element `providers[]`:
 *  that shape has a lane flag of its own, and it is the only control that
 *  turns such a lane back on — the model's own switch writes the entry flag,
 *  which is a different key.  The shorthand entry (`provider: x`) has no lane
 *  flag at all, so the drawer's model switch is its control. */
function _detailProviderRows(name, info, disabledProviders) {
  const lanes = info && Array.isArray(info.providers) ? info.providers : null;
  if (lanes && lanes.length > 1) {
    return _providerMenuRows(name, info, disabledProviders);
  }
  const [p] = _getProviderDetails(info);
  if (!p) return '';
  const modelType = _getModelType(info);
  const opts = _laneOpts(info, p);
  const laneOff = p.enabled === false;
  const accountOff = disabledProviders.has(p.name);
  const off = laneOff || accountOff;
  const upstream = p.upstream_model || '';
  const switchHtml = lanes
    ? laneSwitchHtml({
      name: laneLabel(p.name, upstream),
      on: !laneOff,
      title: laneOff ? t('hint.laneOn') : t('hint.laneOff'),
      onchange: `toggleModelProvider(${jsArg(name)},${jsArg(p.name)},${jsArg(upstream)})`,
    })
    : '';
  const note = laneOff
    ? `<span class="pm-note">${t('model.laneOff')}</span>`
    : '';
  const accountNote = accountOff
    ? `<span class="pm-note is-account">${t('model.laneAccountOff')}</span>`
    : '';
  return `<div class="provider-menu-row pd-single${off ? ' pm-off' : ''}">
      ${switchHtml || '<span class="pm-switch-slot" aria-hidden="true"></span>'}
      <span class="pm-id">
        <span class="pm-idline">${_pmLogo(p.name)}<button type="button" class="provider-link pm-name" title="${esc(p.name)}" onclick="goToProviderFromModel(${jsArg(p.name)})">${esc(_providerLabel(p.name))}</button></span>
        <span class="pm-upstream">${p.upstream_model ? `→ ${esc(p.upstream_model)}` : ''}${note}${accountNote}</span>
      </span>
      ${_testGroup(name, modelType, opts, p.name)}
      ${lanes ? `<button class="btn btn-sm pd-edit" title="${t('btn.edit')}" aria-label="${t('btn.edit')} ${esc(laneLabel(p.name, upstream))}" onclick="openLaneEdit(${jsArg(name)},${jsArg(p.name)},${jsArg(upstream)})">✎</button>` : ''}
    </div>`;
}

/** The detail block for one model. */
function _modelDetailHtml(name, info, disabledProviders) {
  const caps = typeof info === 'string' ? ['text'] : (info.capabilities || ['text']);
  const modelEnabled = typeof info === 'object' ? info.enabled !== false : true;
  const capList = caps.map(c =>
    `<span class="tag is-square cap-badge-${c}" title="${esc(capLabel(c))}">${_capIcons[c] || ''}<span>${esc(capLabel(c))}</span></span>`,
  ).join('');
  return `<div class="model-detail">
      <div class="md-row"><span class="md-label">${t('label.capabilities')}</span><span class="md-caps">${capList}</span></div>
      <div class="md-providers">${_detailProviderRows(name, info, disabledProviders)}${_fallbackRowHtml(name, info)}${_addLaneHtml(name)}</div>
      <div class="md-actions">
        <button class="btn btn-sm" onclick="goToModelRouting(${jsArg(name)})">${raw(t('btn.viewRouting'))}</button>
        <button class="btn btn-sm" onclick="toggleModel(${jsArg(name)})">${modelEnabled ? t('btn.disable') : t('btn.enable')}</button>
        <button class="btn btn-sm" onclick="editModel(${jsArg(name)},${jsArg(_getProviderDetails(info)[0]?.name || '')})">${t('btn.edit')}</button>
        <button class="btn btn-sm" onclick="cloneModel(${jsArg(name)})">${t('btn.clone')}</button>
        <button class="btn btn-sm btn-danger" onclick="deleteModel(${jsArg(name)}, this)">${t('btn.delete')}</button>
      </div>
    </div>`;
}

/** The drawer's "one more lane" row.
 *
 *  It opens the editor on this model with no provider chosen and an empty
 *  upstream: saving it names a lane the entry does not have yet, which the
 *  backend answers with a 409 and then adds on confirmation. */
function _addLaneHtml(name) {
  return `<button type="button" class="btn btn-sm md-add-lane"` +
    ` title="${esc(t('hint.addLane'))}"` +
    ` onclick="addModelLane(${jsArg(name)})">+ ${t('model.addLane')}</button>`;
}

/** The entry-level upstream a lane without one falls back to, if any. */
function _upstreamFallback(info) {
  return (typeof info === 'object' && info && info.upstream_model_fallback) || '';
}

/** The fallback row: shown read-only, deleted only on purpose.
 *
 *  The resolver serves a lane that declares no upstream with this value, so
 *  the panel has to show it — a value in effect that no screen mentions is how
 *  a config and its UI drift apart.  It is not edited here: a lane's own
 *  upstream belongs on the lane.  Deleting it is an explicit act because it
 *  changes what those lanes request. */
function _fallbackRowHtml(name, info) {
  const fallback = _upstreamFallback(info);
  if (!fallback) return '';
  return `<div class="provider-menu-row pd-single md-fallback" title="${esc(t('hint.upstreamFallback'))}">
      <span class="pm-id">
        <span class="pm-upstream">${esc(t('label.upstreamFallback'))} → ${esc(fallback)}</span>
      </span>
      <button class="btn btn-sm pd-remove" title="${esc(t('btn.remove'))}" onclick="clearModelUpstreamFallback(${jsArg(name)})">✕</button>
    </div>`;
}

/** Drop the entry-level fallback.  Lanes that declared their own are untouched. */
async function clearModelUpstreamFallback(name) {
  const info = S.configData?.models?.[name];
  const fallback = _upstreamFallback(info);
  if (!fallback) return;
  if (!await confirmDialog(t('confirm.clearUpstreamFallback', { upstream: fallback, model: name }), { danger: true })) return;
  const provider = _getProviderDetails(info)[0]?.name || '';
  const res = await api.put(
    `/admin/api/config/models/${encodeURIComponent(name)}`,
    { provider, clear_upstream_fallback: true },
  );
  if (res.ok) {
    showToast(t('toast.upstreamFallbackCleared', { model: name }));
    window.loadConfig();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}
window.clearModelUpstreamFallback = clearModelUpstreamFallback;

/** Repaint the summary pane; a form in progress is left alone. */
function _syncModelDrawer() {
  if (_drawerPane !== 'detail') return;
  const el = document.getElementById('drawerDetail');
  if (!el) return;
  document.getElementById('drawerTitle').textContent = _drawerModel || '';
  const info = _drawerModel ? S.configData?.models?.[_drawerModel] : null;
  if (!info) {
    el.innerHTML = '';
    return;
  }
  const providers = S.configData.providers || {};
  const disabledProviders = new Set(
    Object.entries(providers).filter(([, cfg]) => cfg.enabled === false).map(([n]) => n),
  );
  el.innerHTML = _modelDetailHtml(_drawerModel, info, disabledProviders);
  _wireProviderDrag(el);
  // No reset here: assigning ``innerHTML`` fires no ``input``/``change``, so
  // the repaint never dirtied the panel — and clearing the flag would discard
  // the record that the *form* pane still holds edits the operator typed.
}

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && document.getElementById('modelDrawer')?.classList.contains('open')) {
    closeModelDrawer();
  }
});

// A click outside the panel closes it — except on another row, which switches
// the panel to that model instead of closing it.  A side drawer dismisses on
// an outside click even after inner interactions, so its way out never
// silently disappears.
document.addEventListener('click', (e) => {
  const el = document.getElementById('modelDrawer');
  if (!el || !el.classList.contains('open')) return;
  if (e.target.closest('#modelDrawer')) return;
  if (e.target.closest('#modelTable tr')) return;
  if (e.target.closest('.modal-overlay.open')) return;
  // A control that opens the panel is, by definition, outside it.
  if (e.target.closest('.drawer-trigger')) return;
  closeModelDrawer();
});

/** Let the provider rows be dragged into a new order.
 *
 *  The order is the route: an ``ordered`` model serves from the first
 *  eligible row, and every other strategy breaks a tie the same way.  The
 *  drop writes the model's ``providers`` list through the same endpoint the
 *  Routing board uses, then reloads from what the config accepted.
 */
function _wireProviderDrag(root) {
  if (!root) return;
  const rows = [...root.querySelectorAll('.provider-menu-row[draggable="true"]')];
  if (rows.length < 2) return;
  let dragged = null;
  rows.forEach((row) => {
    row.addEventListener('dragstart', (event) => {
      dragged = row.dataset.pname;
      row.classList.add('is-dragging');
      event.dataTransfer.effectAllowed = 'move';
      event.dataTransfer.setData('text/plain', dragged);
    });
    row.addEventListener('dragend', () => {
      dragged = null;
      rows.forEach((other) => {
        other.classList.remove('is-dragging', 'is-drop-before', 'is-drop-after');
      });
    });
    row.addEventListener('dragover', (event) => {
      if (!dragged || row.dataset.pname === dragged) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = 'move';
      const box = row.getBoundingClientRect();
      const after = event.clientY > box.top + box.height / 2;
      rows.forEach((other) => {
        other.classList.toggle('is-drop-before', other === row && !after);
        other.classList.toggle('is-drop-after', other === row && after);
      });
    });
    row.addEventListener('dragleave', () => {
      row.classList.remove('is-drop-before', 'is-drop-after');
    });
    row.addEventListener('drop', (event) => {
      event.preventDefault();
      const after = row.classList.contains('is-drop-after');
      const from = dragged;
      rows.forEach((other) => {
        other.classList.remove('is-dragging', 'is-drop-before', 'is-drop-after');
      });
      dragged = null;
      if (!from || from === row.dataset.pname) return;
      // The same model's rows exist twice — the table's menu and the drawer —
      // so the list is read from the container this drag happened in.
      _reorderModelProviders(
        row.dataset.pmodel, from, row.dataset.pname, after,
        row.parentElement || document,
      );
    });
  });
}

/** Move one provider beside another and write the order the rows now show. */
async function _reorderModelProviders(model, lane, target, after, root) {
  const names = [...root.querySelectorAll('.provider-menu-row[data-pname]')].map(
    (row) => row.dataset.pname,
  );
  if (!names.includes(lane) || !names.includes(target)) return;
  // The endpoint addresses rows by provider name, so a duplicated name would
  // make this list say two different orders at once.  Unreachable from the
  // drawer — a duplicated provider gets no drag handle — and the endpoint
  // answers 400 for such a list as well; the guard is the client half of that
  // contract, so a stale DOM cannot post a half-specified order.
  if (new Set(names).size !== names.length) return;
  names.splice(names.indexOf(lane), 1);
  names.splice(names.indexOf(target) + (after ? 1 : 0), 0, lane);
  const res = await api.post(
    `/admin/api/config/models/${encodeURIComponent(model)}/reorder-providers`,
    { providers: names },
  );
  if (!res.ok) {
    showToast(res.error || t('toast.error'), 'error');
    return;
  }
  await loadConfig();
  _syncModelDrawer();
}

/** The model whose provider menu is open, so a re-render can reopen it.
 *
 *  Acting inside the menu — a weight, a switch, a removal — reloads the config
 *  and rebuilds the table.  Without this the menu closes under the pointer
 *  after the first change, and the operator cannot make a second one. */
let _openProviderMenuFor = null;

function toggleProviderMenu(btn, modelName) {
  const menu = btn.nextElementSibling;
  const wasOpen = menu.classList.contains('open');
  closeMenus();
  if (!wasOpen) {
    _openProviderMenuFor = modelName;
    openMenu(menu, btn);
  } else {
    _openProviderMenuFor = null;
  }
}

/** Reopen the provider menu after the table was rebuilt. */
function _restoreProviderMenu() {
  if (!_openProviderMenuFor) return;
  const check = document.querySelector(
    `#modelTable .row-check[data-model="${CSS.escape(_openProviderMenuFor)}"]`,
  );
  const btn = check && check.closest('tr').querySelector('.provider-multi-btn');
  if (!btn) {
    _openProviderMenuFor = null;
    return;
  }
  openMenu(btn.nextElementSibling, btn);
}

// A click outside the menu and its button closes it for good: the next render
// must not bring it back.
document.addEventListener('click', (e) => {
  if (e.target.closest('.provider-menu') || e.target.closest('.provider-multi-btn')) {
    return;
  }
  _openProviderMenuFor = null;
});
window.toggleProviderMenu = toggleProviderMenu;

/** Turn one provider's entry for a model on or off.
 *
 *  This is not the same as disabling the provider: it narrows one model to
 *  its other providers.  `upstream` names the lane, since a provider may hold
 *  two of them. */
async function toggleModelProvider(modelName, providerName, upstream = '') {
  const info = S.configData?.models?.[modelName];
  if (!info) return;
  const detail = findLane(_getProviderDetails(info), providerName, upstream);
  if (!detail) return;
  const next = detail.enabled === false;
  const res = await api.post(
    `/admin/api/config/models/${encodeURIComponent(modelName)}/update-provider`,
    laneBody(providerName, upstream, {enabled: next}),
  );
  if (res.ok) {
    showToast(`${laneLabel(providerName, upstream)}: ${t(next ? 'model.enabled' : 'model.disabled')}`);
    window.loadConfig();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}
window.toggleModelProvider = toggleModelProvider;


async function removeProviderFromModel(modelName, providerName, upstream = '') {
  const lane = laneLabel(providerName, upstream);
  if (!await confirmDialog(t('confirm.removeLane', {lane, model: modelName}), { danger: true })) return;
  const res = await api.post(`/admin/api/config/models/${encodeURIComponent(modelName)}/remove-provider`, laneBody(providerName, upstream));
  if (res.ok) {
    showToast(t('toast.providerRemovedFromModel', {provider: lane, model: modelName}));
    window.loadConfig();
  } else {
    showToast(res.error || t('toast.error'), 'error');
  }
}

/** The mutable `providers[]` entry for one lane, or null when the model
 *  is a single-provider entry. */
function _providerEntry(info, providerName, upstream = '') {
  if (!info || typeof info !== 'object' || !Array.isArray(info.providers)) return null;
  const key = laneKey(providerName, upstream);
  return info.providers.find(
    p => laneKey(typeof p === 'string' ? p : p.name, typeof p === 'string' ? '' : p.upstream_model) === key,
  ) || null;
}

/** Save one provider's weight.
 *
 *  The weight shows nowhere but this menu, so the answer is written back into
 *  the loaded config instead of reloading it: a reload rebuilds the table and
 *  the menu would close under the pointer after every step. */
async function updateProviderWeight(modelName, providerName, upstream, input) {
  const detail = findLane(
    _getProviderDetails(S.configData.models[modelName]), providerName, upstream,
  );
  const previous = detail ? (detail.weight || 1) : 1;
  const w = parseInt(input.value, 10);
  if (isNaN(w) || w < 1 || w > 100) {
    showToast(t('toast.weightRange'), 'error');
    input.value = previous;
    return;
  }
  const res = await api.post(
    `/admin/api/config/models/${encodeURIComponent(modelName)}/update-provider`,
    laneBody(providerName, upstream, {weight: w}),
  );
  if (!res.ok) {
    showToast(res.error || t('toast.error'), 'error');
    input.value = previous;
    return;
  }
  const entry = _providerEntry(S.configData.models[modelName], providerName, upstream);
  if (entry && typeof entry === 'object') entry.weight = w;
  showToast(t('toast.weightSet', {provider: laneLabel(providerName, upstream), w}));
}

/** Set what this provider serves for this model; blank means inherit.
 *
 *  The list is comma-separated in the row, which is the whole edit surface:
 *  the kernel vocabulary is small (text, vision, tools, reasoning). */

function _upstreamModelsUrl(provider, modelType) {
  const split = splitChannelId(provider);
  const url = !split
    ? `/admin/api/config/providers/${encodeURIComponent(provider)}/models`
    : '/admin/api/config/provider-groups/'
      + `${encodeURIComponent(split.group)}/channels/${encodeURIComponent(split.channel)}/models`;
  return modelType ? `${url}?model_type=${encodeURIComponent(modelType)}` : url;
}

/** Fetch one provider's model ids and show them in a menu anchored at *btn*. */
async function _openModelIdMenu(menu, btn, provider, onPick, modelType = '') {
  if (!provider) { showToast(t('fetch.selectProviderFirst'), 'error'); return; }
  if (menu.classList.contains('open')) { closeMenus(); return; }
  try {
    const data = await api.get(_upstreamModelsUrl(provider, modelType));
    if (data.error) throw new Error(data.error);
    const models = data.models || [];
    if (!models.length) { showToast(t('fetch.noModels'), 'error'); return; }
    const map = data.upstream_map || {};
    menu.innerHTML = models.map((m) => {
      const upstream = map[m] || m;
      const mapped = map[m] ? ` <span class="fetch-upstream">→ ${esc(map[m])}</span>` : '';
      return `<div class="menu-item" role="option" onclick="${raw(onPick)}(${jsArg(upstream)})">${esc(m)}${raw(mapped)}</div>`;
    }).join('');
    openMenu(menu, btn);
  } catch (e) {
    showToast(e.message || String(e), 'error');
  }
}
window._openModelIdMenu = _openModelIdMenu;

function toggleUpstreamModelMenu(btn) {
  const menu = document.getElementById('modelUpstreamMenu');
  const provider = document.getElementById('modelProvider').value || '';
  const typeRadio = document.querySelector('input[name="modelType"]:checked');
  _openModelIdMenu(
    menu, btn, provider, 'selectUpstreamModel', typeRadio ? typeRadio.value : '',
  );
}
function selectUpstreamModel(upstream) {
  document.getElementById('modelUpstream').value = upstream || '';
  closeMenus();
  _updateModelDuplicateWarning();
}
window.toggleUpstreamModelMenu = toggleUpstreamModelMenu;
window.selectUpstreamModel = selectUpstreamModel;

/** Open the editor for one lane of a multi-provider model entry. */
function openLaneEdit(model, provider, upstream = '') {
  const info = S.configData?.models?.[model];
  if (!info) return;
  const detail = findLane(_getProviderDetails(info), provider, upstream);
  const providers = (S.configData && S.configData.providers) || {};
  const groups = currentGroups(_getModelType(info));
  const names = runtimeProviderNames(providers, groups);
  const muted = new Set(
    names.filter((name) => providerIsDisabled(name, providers, groups)),
  );
  document.getElementById('laneEditProviderMenu').innerHTML = providerRowsHtml(
    names,
    n => `selectLaneProvider(${jsArg(n)})`,
    muted,
    groups,
  );
  document.getElementById('laneEditProvider').value = provider;
  _syncLaneProviderBtn(provider);
  document.getElementById('laneEditModel').value = model;
  document.getElementById('laneEditOldProvider').value = provider;
  document.getElementById('laneEditOldUpstream').value = upstream || '';
  document.getElementById('laneEditUpstream').value = (detail && detail.upstream_model) || '';
  document.getElementById('laneEditWeight').value = (detail && detail.weight) || 1;
  const type = _getModelType(info);
  const capsGroup = document.getElementById('laneEditCapsGroup');
  const capsWrap = document.getElementById('laneEditCaps');
  capsGroup.style.display = type === 'llm' ? '' : 'none';
  if (type === 'llm') {
    const own = detail && Array.isArray(detail.capabilities) ? detail.capabilities : null;
    const base = own || (typeof info === 'string' ? ['text'] : (info.capabilities || ['text']));
    capsWrap.innerHTML = ['text', 'vision', 'tools', 'reasoning'].map((c) =>
      `<label class="chip cap-chip cap-badge-${esc(c)}${raw(base.includes(c) ? ' active' : '')}">` +
      `<input type="checkbox" data-cap="${esc(c)}"${raw(base.includes(c) ? ' checked' : '')} ` +
      `onchange="this.closest('.chip').classList.toggle('active',this.checked)">` +
      `<span class="cap-chip-icon" aria-hidden="true">${raw(_capIcons[c] || '')}</span>` +
      `<span>${esc(capLabel(c))}</span></label>`
    ).join('');
    capsWrap.dataset.initial = JSON.stringify(base.slice().sort());
  }
  openModal('laneEditModal');
}
window.openLaneEdit = openLaneEdit;

function fetchLaneModels(btn) {
  const provider = document.getElementById('laneEditProvider').value || '';
  const menu = document.getElementById('laneEditModelsMenu');
  const anchor = btn || document.querySelector('#laneEditModal .lane-upstream-row .btn');
  const model = document.getElementById('laneEditModel').value;
  const info = S.configData?.models?.[model];
  _openModelIdMenu(menu, anchor, provider, 'selectLaneModel', info ? _getModelType(info) : '');
}
function selectLaneModel(upstream) {
  document.getElementById('laneEditUpstream').value = upstream || '';
  closeMenus();
}
window.fetchLaneModels = fetchLaneModels;
window.selectLaneModel = selectLaneModel;

async function saveLaneEdit() {
  const model = document.getElementById('laneEditModel').value;
  const oldProvider = document.getElementById('laneEditOldProvider').value;
  const oldUpstream = document.getElementById('laneEditOldUpstream').value || '';
  const newProvider = document.getElementById('laneEditProvider').value;
  const newUpstream = document.getElementById('laneEditUpstream').value.trim();
  const weight = parseInt(document.getElementById('laneEditWeight').value, 10);
  const body = { provider: oldProvider, upstream_model: oldUpstream };
  if (newProvider && newProvider !== oldProvider) body.new_provider = newProvider;
  if (newUpstream !== oldUpstream) body.new_upstream_model = newUpstream;
  if (!Number.isNaN(weight)) body.weight = Math.max(1, Math.min(100, weight));
  const capsGroup = document.getElementById('laneEditCapsGroup');
  if (capsGroup.style.display !== 'none') {
    const caps = [...document.querySelectorAll('#laneEditCaps input:checked')]
      .map((cb) => cb.dataset.cap);
    const initial = JSON.parse(document.getElementById('laneEditCaps').dataset.initial || '[]');
    if (JSON.stringify(caps.slice().sort()) !== JSON.stringify(initial)) {
      body.capabilities = caps;
    }
  }
  const res = await api.post(
    `/admin/api/config/models/${encodeURIComponent(model)}/update-provider`, body,
  );
  if (!res.ok) { showToast(res.error || t('toast.error'), 'error'); return; }
  showToast(t('toast.laneSaved', { lane: laneLabel(oldProvider, oldUpstream) }));
  closeModal('laneEditModal');
  await window.loadConfig();
  _syncModelDrawer();
}
window.saveLaneEdit = saveLaneEdit;

/** Open the editor to add one more lane to an existing model.
 *
 *  No provider is preselected: the point of this entry point is to name a lane
 *  the entry does not have yet, and picking the first provider would read as an
 *  edit of it.  The backend answers a new lane with a 409 and adds it on
 *  confirmation, exactly as it does for a second provider. */
function addModelLane(name) {
  const info = S.configData?.models?.[name];
  if (!info) return;
  const caps = typeof info === 'string' ? ['text'] : (info.capabilities || ['text']);
  const modelType = (typeof info === 'object' && info.type) ? info.type : null;
  openModelModal(name, '', caps, '', undefined, modelType, { addLane: true });
}
window.addModelLane = addModelLane;

// ── Model rendering ──

/** The mark a provider card shows, resolved the same way (config > shim). */
function _providerLogoPair(name) {
  const cfg = (S.configData.providers || {})[name] || {};
  const shims = S.configData.registered_shims || [];
  const shimOf = (key) => shims.find(s => s.name === key) || {};
  const split = splitChannelId(name);
  const group = split ? (S.configData.provider_groups || {})[split.group] : null;
  const channel = group && group.channels ? group.channels[split.channel] : null;
  // A provider stored as a bare format on a typed face has no face shim; its
  // preset still names the service it stands on, so use that shim's logo.
  const presetShim = shimOf(cfg.preset);
  return {
    logo: cfg.logo
      || (group && group.logo)
      || (channel && shimOf(channel.shim).logo)
      || shimOf(name).logo
      || shimOf(providerTypeName(cfg, name)).logo
      || presetShim.logo
      || '',
    logo_dark: cfg.logo_dark
      || (group && group.logo_dark)
      || (channel && shimOf(channel.shim).logo_dark)
      || shimOf(name).logo_dark
      || shimOf(providerTypeName(cfg, name)).logo_dark
      || presetShim.logo_dark
      || '',
  };
}

function _providerLogo(name) {
  return _providerLogoPair(name).logo;
}

const _capIcons = {
  text: '<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="M4 7V4h16v3"/><path d="M12 4v16"/><path d="M8 20h8"/></svg>',
  vision: '<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
  tools: '<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14.7 6.3a1 1 0 000 1.4l1.6 1.6a1 1 0 001.4 0l3.77-3.77a6 6 0 01-7.94 7.94l-6.91 6.91a2.12 2.12 0 01-3-3l6.91-6.91a6 6 0 017.94-7.94l-3.76 3.76z"/></svg>',
  reasoning: '<svg width="9" height="9" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M9 18h6"/><path d="M10 22h4"/><path d="M12 2a7 7 0 00-4 12.7V17h8v-2.3A7 7 0 0012 2z"/></svg>',
};

function _checkRoutingLoops() {
  api.get('/admin/api/config/models/loop-check')
    .then(data => {
      const banner = document.getElementById('loopWarningBanner');
      if (!banner) return;
      if (data.warnings && data.warnings.length) {
        banner.innerHTML = `<strong>${t('error.routingLoop')}</strong> ` +
          data.warnings.map(w => esc(w)).join('<br>');
        banner.style.display = 'block';
      } else {
        banner.style.display = 'none';
      }
    })
    .catch(() => {});
}

function renderModels() {
  // The search box is part of the page's address: a reload, a shared link and
  // Back all restore what was typed.  While a drawer id owns the bar, the
  // filters stay out of it.
  const route = parseHash(location.hash);
  if (route.tab === 'models' && !route.id && S.currentTab === 'models') {
    window.writeRoute?.({ params: _filterParams() });
  }
  // Rebuild type seg-controls from server metadata on each render
  // (cheap DOM update, ensures newly registered types appear immediately)
  _buildTypeSegControls();

  _checkRoutingLoops();

  const tbody = document.getElementById('modelTable');
  const models = S.configData.models || {};
  if (!(S._selectedModels instanceof Set)) S._selectedModels = new Set();
  // A model removed elsewhere cannot stay selected through an unrelated
  // reload: the next bulk action would name a row this config no longer has.
  for (const selected of [...S._selectedModels]) {
    if (!Object.prototype.hasOwnProperty.call(models, selected)) {
      S._selectedModels.delete(selected);
    }
  }
  const totalCount = Object.keys(models).length;

  // Populate provider filter (preserve selection).  A native <select> cannot
  // render the provider logo, so this is a custom listbox over a hidden input.
  initLogoSelect('modelProviderFilter', () => renderModels());
  const provFilter = document.getElementById('modelProviderFilter');
  const prevProv = provFilter.value;
  const provSet = new Set();
  for (const [, info] of Object.entries(models)) {
    _getAllProviders(info).forEach(p => provSet.add(p));
  }
  // Each provider carries how many models it serves, the same count its card
  // shows, so the roster can be read without opening the providers tab.
  const provCount = {};
  for (const [, info] of Object.entries(models)) {
    for (const p of _getAllProviders(info)) provCount[p] = (provCount[p] || 0) + 1;
  }
  setLogoSelectOptions('modelProviderFilter', [
    {value: '', label: t('filter.allProviders'), logo: ''},
    ...[...provSet].sort().map(p => ({
      value: p, label: `${_providerLabel(p)} (${provCount[p] || 0})`, ..._providerLogoPair(p),
    })),
  ], prevProv);

  // Update sort header indicators
  const sortNameEl = document.getElementById('sortName');
  const sortProviderEl = document.getElementById('sortProvider');
  const sortEnabledEl = document.getElementById('sortEnabled');
  for (const [el, key] of [[sortNameEl, 'name'], [sortProviderEl, 'provider'], [sortEnabledEl, 'enabled']]) {
    setSortClass(el, S._modelSortKey === key, S._modelSortDir);
  }
  syncAriaSort([
    [sortNameEl, 'name'],
    [sortProviderEl, 'provider'],
    [sortEnabledEl, 'enabled'],
  ], S._modelSortKey, S._modelSortDir);
  const sortKeyEl = document.getElementById('modelSortKey');
  if (sortKeyEl) sortKeyEl.value = S._modelSortKey;
  const sortDirEl = document.getElementById('modelSortDirBtn');
  if (sortDirEl) {
    sortDirEl.textContent = S._modelSortDir === 'asc' ? '\u2191' : '\u2193';
    sortDirEl.setAttribute('aria-label', t('sort.direction') + ': ' + t(S._modelSortDir === 'asc' ? 'sort.asc' : 'sort.desc'));
  }

  if (totalCount === 0) {
    tbody.innerHTML = `<tr role="row"><td colspan="4" role="cell" class="model-empty">${t('empty.models')}</td></tr>`;
    document.getElementById('modelCount').textContent = '';
    S.modelTotal = 0;
    S.modelOffset = 0;
    _syncModelsPager();
    updateModelBulk();
    return;
  }

  // Filter by provider dropdown and search query
  const selectedProv = provFilter.value;
  const query = (document.getElementById('modelSearch').value || '').trim().toLowerCase();
  let entries = Object.entries(models).map(([name, info]) => {
    const provs = _getAllProviders(info);
    const prov = provs[0] || '';
    return {name, prov, provs, info};
  });
  if (selectedProv) {
    entries = entries.filter(e => e.provs.includes(selectedProv));
  }
  if (query) {
    entries = entries.filter(e => e.name.toLowerCase().includes(query) || e.provs.some(p => p.toLowerCase().includes(query)));
  }

  // Filter by model type (domain)
  if (S._modelDomain !== 'all') {
    entries = entries.filter(e => _getModelType(e.info) === S._modelDomain);
  }

  // Providers that are off altogether, and the status facet over what is left.
  const providers = S.configData.providers || {};
  const disabledProviders = new Set(
    Object.entries(providers).filter(([, cfg]) => cfg.enabled === false).map(([n]) => n),
  );
  const statusCounts = {all: entries.length, usable: 0, partial: 0, off: 0};
  for (const e of entries) statusCounts[_modelStatus(e.info, disabledProviders)] += 1;
  _buildStatusSeg(statusCounts);
  if (S._modelStatus && S._modelStatus !== 'all') {
    entries = entries.filter(e => _modelStatus(e.info, disabledProviders) === S._modelStatus);
  }

  // Show/hide reset button
  const hasFilters = S._modelDomain !== 'all' || selectedProv || query
    || (S._modelStatus && S._modelStatus !== 'all');
  const resetBtn = document.getElementById('modelResetBtn');
  if (resetBtn) resetBtn.classList.toggle('visible', !!hasFilters);


  // Sort.  A model no provider can serve sinks below the usable ones whatever
  // the chosen key is: it cannot take traffic, so it is not what an operator
  // scanning the table is looking for.
  const dir = S._modelSortDir === 'asc' ? 1 : -1;
  entries.sort((a, b) => {
    const ua = _entryUsable(a.info, disabledProviders) ? 0 : 1;
    const ub = _entryUsable(b.info, disabledProviders) ? 0 : 1;
    if (ua !== ub) return ua - ub;
    const va = S._modelSortKey === 'provider' ? a.prov : a.name;
    const vb = S._modelSortKey === 'provider' ? b.prov : b.name;
    return va.localeCompare(vb) * dir;
  });

  // Reset to the first page when the visible view changes.  Redraws that
  // changed nothing (a language switch, a drawer sync) keep the operator's
  // page; the signature covers every control that changes the row set/order.
  const viewKey = JSON.stringify([
    selectedProv, query, S._modelDomain, S._modelStatus || 'all',
    S._modelSortKey, S._modelSortDir,
  ]);
  if (S._modelViewKey !== viewKey) {
    S._modelViewKey = viewKey;
    S.modelOffset = 0;
  }

  // Update count
  const countEl = document.getElementById('modelCount');
  countEl.textContent = t('model.count', {shown: entries.length, total: totalCount});
  S.modelTotal = entries.length;
  const limit = S.modelPageSize || MODEL_PAGE_SIZE;

  if (entries.length === 0) {
    // Rows exist — this page is filtered, and says so, with the way back.
    S.modelOffset = 0;
    tbody.innerHTML = filteredEmptyRowHtml('resetModelFilters()', 6);
    _syncModelsPager();
    updateModelBulk();
    return;
  }

  // A cross-page jump or deep link names the model to bring into view; the
  // page holding it wins over whatever page was open before.
  if (S._modelFocus) {
    const focus = S._modelFocus;
    S._modelFocus = null;
    const index = entries.findIndex(e => e.name === focus);
    if (index >= 0) S.modelOffset = Math.floor(index / limit) * limit;
  }
  if (S.modelOffset >= S.modelTotal) {
    S.modelOffset = Math.floor((S.modelTotal - 1) / limit) * limit;
  }
  if (S.modelOffset < 0) S.modelOffset = 0;
  const pageEntries = entries.slice(S.modelOffset, S.modelOffset + limit);

  tbody.innerHTML = pageEntries.map(({name, prov, provs, info}) => {
    const allProvsDisabled = provs.every(p => disabledProviders.has(p));
    const anyProvEnabled = provs.some(p => !disabledProviders.has(p));
    const modelEnabled = typeof info === 'object' ? info.enabled !== false : true;
    const effectiveEnabled = modelEnabled && anyProvEnabled;
    const rowDimmed = !modelEnabled || allProvsDisabled;
    const caps = typeof info === 'string' ? ['text'] : (info.capabilities || ['text']);
    const modelType = _getModelType(info);
    // Icon only: the column is narrow and the four names repeat on every row.
    // The name stays available as the badge's tooltip and accessible name.
    const capBadges = modelType === 'llm' ? caps.map(c => {
      const cls = 'cap-badge-' + c;
      const icon = _capIcons[c] || '';
      const label = capLabel(c);
      return `<span class="tag is-square ${cls}" title="${esc(label)}" aria-label="${esc(label)}">${icon}</span>`;
    }).join('') : '';
    const hasVision = caps.includes('vision');
    const hasTools = caps.includes('tools');
    const hasReasoning = caps.includes('reasoning');
    const typeBadgeCls = _typeBadgeClass(modelType);
    const typeBadge = modelType === 'llm' ? '' : `<span class="tag is-square ${typeBadgeCls}" title="${esc(typeLabelAlt(modelType))}">${_CAP_ICONS[modelType] || ''}${esc(typeLabel(modelType))}</span>`;
    // The upstream name is the same string on nearly every row and the provider
    // menu already lists it per provider; it stays a tooltip here.
    const upstream = (typeof info === 'object' && info.upstream_model) ? info.upstream_model : '';
    const urlTpl = (typeof info === 'object' && info.url_template) ? info.url_template : '';
    const urlTplTag = urlTpl ? ` <span class="tag is-square cap-badge-text" title="${t('label.urlTemplate')}: ${esc(urlTpl)}">⛓ url</span>` : '';
    return `<tr${rowDimmed ? ' class="model-disabled"' : ''} role="row"
      onclick="if(!event.target.closest('button,input,label,a,.more-menu,.provider-link'))openModelDrawer(${jsArg(name)})">
      <td class="col-check" role="cell" aria-labelledby="thModelSelect"><input type="checkbox" class="row-check" data-model="${esc(name)}" onchange="updateModelBulk()"${raw(S._selectedModels.has(name) ? ' checked' : '')}></td>
      <td class="model-name-cell" role="cell" aria-labelledby="sortName">
        <div class="mn-inner">
          <code class="copyable" role="button" tabindex="0"
                title="${esc(upstream ? name + ' → ' + upstream : name)} · ${esc(t('hint.copyModelName'))}"
                onclick="event.stopPropagation();copyText(${jsArg(name)})"
                onkeydown="if(event.key==='Enter'||event.key===' '){event.preventDefault();event.stopPropagation();copyText(${jsArg(name)})}">${esc(name)}</code>
          <span class="mn-badges">${typeBadge}${capBadges}</span>
        </div>
      </td>
      <td class="model-provider-cell" role="cell" aria-labelledby="sortProvider">${_renderProviderCell(name, info, disabledProviders)}</td>
      <td class="model-actions-cell col-actions" role="cell" aria-labelledby="sortEnabled">
        <label class="toggle is-sm" style="margin-right:6px" title="${allProvsDisabled ? t('provider.disabled') : modelEnabled ? t('model.enabled') : t('model.disabled')}"><input type="checkbox" role="switch" data-model-toggle="${esc(name)}" ${effectiveEnabled ? 'checked' : ''} aria-checked="${effectiveEnabled}" aria-label="${esc(name)}" onchange="toggleModel(${jsArg(name)}, this.checked)"><span class="slider"></span></label>
        ${_testGroup(name, modelType, {hasTools, hasVision, hasReasoning}, null, {extraClass: modelType !== 'llm' ? 'btn-test-embed' : '', inline: true})}
        <button class="icon-btn more-menu-toggle" aria-haspopup="true" aria-expanded="false" aria-label="${t('btn.more')} ${esc(name)}" onclick="toggleMoreMenu(this)">⋯</button>
        <div class="menu more-menu" role="menu">
          <div class="menu-item" role="menuitem" aria-label="${raw(t('btn.viewRouting'))} ${esc(name)}" onclick="closeMenus();goToModelRouting(${jsArg(name)})">${raw(t('btn.viewRouting'))}</div>
          <div class="menu-item" role="menuitem" aria-label="${t('btn.edit')} ${esc(name)}" onclick="closeMenus();editModel(${jsArg(name)},${jsArg(prov)})">${t('btn.edit')}</div>
          <div class="menu-item" role="menuitem" aria-label="${t('btn.clone')} ${esc(name)}" onclick="closeMenus();cloneModel(${jsArg(name)})">${t('btn.clone')}</div>
          <div class="menu-sep" role="separator"></div>
          <div class="menu-item is-danger" role="menuitem" aria-label="${t('btn.delete')} ${esc(name)}" onclick="deleteModel(${jsArg(name)}, this)">${t('btn.delete')}</div>
        </div>
      </td>
    </tr>`;
  }).join('');

  _syncModelDrawer();

  _restoreProviderMenu();
  _wireProviderDrag(tbody);

  // Update filter dropdowns
  window.updateFilterOptions();

  _syncModelsPager();
  updateModelBulk();
}

// ── Model CRUD ──

function saveModel() {
  return withBusyButton(document.querySelector('#modelDrawer .panel-foot .btn-primary'), _saveModel);
}

async function _saveModel() {
  const name = document.getElementById('modelName').value.trim();
  const provider = document.getElementById('modelProvider').value;
  if (!name || !provider) { showToast(t('error.modelRequired'), 'error'); return; }
  const modelType = document.querySelector('input[name="modelType"]:checked').value;
  let capabilities;
  if (modelType !== 'llm') {
    // Non-LLM types: capability is the type name itself
    capabilities = [modelType];
  } else {
    capabilities = [];
    if (document.getElementById('capText').checked) capabilities.push('text');
    if (document.getElementById('capVision').checked) capabilities.push('vision');
    if (document.getElementById('capTools').checked) capabilities.push('tools');
    if (document.getElementById('capReasoning').checked) capabilities.push('reasoning');
    if (capabilities.length === 0) capabilities.push('text');
  }
  const body = {provider, capabilities};
  if (modelType !== 'llm') body.type = modelType;
  const upstreamModel = document.getElementById('modelUpstream').value.trim();
  if (upstreamModel) body.upstream_model = upstreamModel;
  // Collect reasoning override if reasoning capability is enabled
  if (capabilities.includes('reasoning')) {
    const thinkingType = document.getElementById('reasoningThinkingType').value || null;
    const budgetRatioStr = document.getElementById('reasoningBudgetRatio').value;
    const disabledStrategy = document.getElementById('reasoningDisabled').value || null;
    const replayMissing = document.getElementById('reasoningReplayMissing').value || null;
    // Merge onto what was loaded rather than rebuilding: clearing a control
    // must delete its key (an omitted key means "leave it" to the backend), and
    // fields the card shows but cannot edit must survive an unrelated save.
    // Effort range is two boxes but one field: either box alone is an edit,
    // and both empty means "inherit".
    const effMin = document.getElementById('reasoningEffortMin').value.trim();
    const effMax = document.getElementById('reasoningEffortMax').value.trim();
    const visModes = {};
    for (const mode of ['Auto', 'Concise', 'Detailed', 'None']) {
      const v = document.getElementById('reasoningVis' + mode).value;
      if (v) visModes[mode.toLowerCase()] = v;
    }
    body.reasoning_override = mergeReasoningOverride(_loadedReasoningOverride, {
      thinking_type: thinkingType,
      budget_ratio: budgetRatioStr === '' ? null : parseFloat(budgetRatioStr),
      disabled: disabledStrategy,
      replay_missing: replayMissing,
      effort_field: document.getElementById('reasoningEffortField').value.trim() || null,
      // A range is a pair: half of one is not a range, so it is treated as
      // "inherit" rather than sent as a list with a hole in it.
      effort_range: (effMin && effMax) ? [effMin, effMax] : null,
      unsigned_blocks: document.getElementById('reasoningUnsignedBlocks').value || null,
      visibility_modes: Object.keys(visModes).length ? visModes : null,
    });
  }
  // URL template overrides
  const urlTpl = document.getElementById('modelUrlTemplate').value.trim();
  const streamUrlTpl = document.getElementById('modelStreamUrlTemplate').value.trim();
  if (urlTpl) body.url_template = urlTpl;
  if (streamUrlTpl) body.stream_url_template = streamUrlTpl;
  // flatten_system
  const modelTimeoutVal = document.getElementById('modelTimeout').value.trim();
  if (modelTimeoutVal) body.timeout = parseFloat(modelTimeoutVal);
  const triState = (id) => {
    const value = document.getElementById(id).value;
    return value === '' ? null : value === 'true';
  };
  body.supports_custom_tools = triState('modelSupportsCustomTools');
  body.hoist_system_messages = triState('modelHoistSystemMessages');
  body.preflight_token_count = triState('modelPreflightTokenCount');
  const mtdlValue = document.getElementById('modelMaxToolDescLength').value.trim();
  body.max_tool_description_length = mtdlValue === '' ? null : parseInt(mtdlValue, 10);
  body.flatten_system = document.getElementById('flattenSystem').checked;
  body.failover_on_error = document.getElementById('failoverOnError').checked;
  const originalName = document.getElementById('modelName').dataset.originalName;
  if (originalName && originalName !== name) {
    body.rename_from = originalName;
  }
  // The drawer's "+ add lane" says so explicitly: the endpoint adds a lane
  // only on request, because a blank upstream field is also an ordinary edit.
  const addingLane = document.getElementById('modelName').dataset.addLane === '1';
  if (addingLane) body.add_lane = true;
  const res = await api.put(`/admin/api/config/models/${encodeURIComponent(name)}`, body);
  if (res.ok) {
    // A save the server accepted is not yet a save that kept the lane: the
    // endpoint answers with the entry it stored, and the toast must describe
    // that entry, not the request.  This is what made a dropped lane read as
    // "saved".
    if (addingLane && !entryHasLane(res.entry, provider, body.upstream_model)) {
      showToast(t('toast.laneNotSaved', {lane: laneLabel(provider, body.upstream_model)}), 'error');
      window.loadConfig();
      return;
    }
    const msg = res.merged ? t('toast.modelMerged', {name, provider: res.provider}) : t('toast.modelSaved', {name});
    showToast(msg);
    closeModelDrawer();
    window.loadConfig();
  } else if (res.merge_possible && res.existing_provider) {
    const preview = res.merge_preview || {};
    const source = preview.source || originalName || '';
    const added = Array.isArray(preview.lanes_to_add) ? preview.lanes_to_add.length : 0;
    const skipped = Array.isArray(preview.duplicate_lanes) ? preview.duplicate_lanes.length : 0;
    const confirmMsg = res.merge_preview
      ? t('confirm.mergeModelPreview', {source, name, added, skipped})
      : t('confirm.mergeModel', {name, provider: res.existing_provider});
    if (await confirmDialog(confirmMsg, {danger: true})) {
      body.merge = true;
      const res2 = await api.put(`/admin/api/config/models/${encodeURIComponent(name)}`, body);
      if (res2.ok) {
        const result = res2.merge_result || {};
        const msg = res2.merge_result
          ? t('toast.modelMergedSummary', {
              source: result.removed_source || source,
              name,
              added: (result.added_lanes || []).length,
              skipped: (result.duplicate_lanes || []).length,
            })
          : t('toast.modelMerged', {name, provider: body.provider});
        showToast(msg);
        closeModelDrawer();
        window.loadConfig();
      } else { showToast(res2.error || t('toast.error'), 'error'); }
    }
  } else { showToast(res.error || t('toast.error'), 'error'); }
}

async function _doDeleteModel(name) {
  const res = await api.del(`/admin/api/config/models/${encodeURIComponent(name)}`);
  if (res.ok) { showToast(t('toast.modelDeleted',{name})); window.loadConfig(); }
  else { showToast(res.error || t('toast.error'), 'error'); }
}

/** Delete a model after the shared confirmation dialog. */
async function deleteModel(name) {
  if (!await confirmDialog(t('confirm.deleteModel', {name}), {
    danger: true, confirmLabel: t('btn.delete'),
  })) return;
  await _doDeleteModel(name);
}

let _modelRefresh = null;

/** Repaint the model switches from the authoritative value. */
function _paintModelToggle(name, enabled) {
  for (const input of document.querySelectorAll(
    `#tab-models input[data-model-toggle="${CSS.escape(name)}"]`,
  )) {
    input.checked = enabled;
    input.setAttribute('aria-checked', String(enabled));
  }
  const info = S.configData?.models?.[name];
  if (info && typeof info === 'object') info.enabled = enabled;
}

/** Re-read the config after a write settles, not while the switch is moving. */
function _refreshModelsSoon() {
  if (_modelRefresh) clearTimeout(_modelRefresh);
  _modelRefresh = setTimeout(() => {
    _modelRefresh = null;
    window.loadConfig();
  }, 400);
}

function toggleModel(name, desired) {
  if (_modelRefresh) { clearTimeout(_modelRefresh); _modelRefresh = null; }
  const info = S.configData?.models?.[name];
  const confirmed = typeof info === 'object' ? info.enabled !== false : true;
  const target = typeof desired === 'boolean' ? desired : !confirmed;
  if (info && typeof info === 'object') info.enabled = target;
  _paintModelToggle(name, target);
  optimisticToggle(`model:${name}`, target, {
    confirmed,
    write: async (value) => {
      const res = await api.post(
        `/admin/api/config/models/${encodeURIComponent(name)}/toggle`,
        { enabled: value },
      );
      if (!res || res.ok === false) {
        throw new Error(res?.error || t('toast.error'));
      }
      return res.enabled !== false;
    },
    apply: (value) => _paintModelToggle(name, value),
    fail: (error) => showToast(String(error.message || error), 'error'),
    done: (value) => {
      showToast(`${name}: ${t(value ? 'model.enabled' : 'model.disabled')}`);
      _refreshModelsSoon();
    },
  });
}

function editModel(name, provider) {
  const info = S.configData.models[name];
  const caps = (typeof info === 'object' && info.capabilities) ? info.capabilities : ['text'];
  const upstream = (typeof info === 'object' && info.upstream_model) ? info.upstream_model : '';
  const provs = _getAllProviders(info);
  // An omitted provider (the panel's own Edit tab passes none) falls back to
  // the model's own, so the form never opens with an empty roster choice.
  const prov = provs.length > 1 ? (provs.find(p => {
    const cfg = (S.configData.providers || {})[p];
    return cfg && cfg.enabled !== false;
  }) || provs[0]) : (provider || provs[0] || '');
  const modelType = (typeof info === 'object' && info.type) ? info.type : null;
  openModelModal(name, prov, caps, upstream, undefined, modelType);
}

/** Open the Routing page on this model's board. */
function goToModelRouting(name) {
  if (!name) return;
  closeMenus();
  window.goToTab?.('routing');
  if (S.currentTab !== 'routing') return;
  Promise.resolve(window.loadRouting?.(name)).then(() => {
    flashTarget(document.getElementById('routingCurrent'), { scroll: false });
    flashTarget(document.querySelector('#routingModelList .routing-model-item.is-selected'), { scroll: false });
  });
}

/** Open this model's entry (its detail drawer) on the Models page. */
function goToModelEntry(name) {
  if (!name) return;
  closeMenus();
  window.goToTab?.('models');
  if (S.currentTab !== 'models') return;
  const models = (S.configData && S.configData.models) || {};
  if (!Object.prototype.hasOwnProperty.call(models, name)) {
    showToast(t('model.notFound', { name }), 'error');
    return;
  }
  // The row behind the drawer must not be hidden by a filter left over from
  // an earlier Models visit.
  resetModelFilters();
  S._modelFocus = name;
  renderModels();
  openModelDrawer(name);
  flashTarget(document.getElementById('modelDrawer'), { scroll: false });
}

function cloneModel(name) {
  // Open the model modal pre-filled from an existing model, with a blank
  // name so the user picks a new one. Mirrors copyProviderEntry's behavior.
  const models = S.configData.models || {};
  const info = models[name];
  const provider = typeof info === 'string' ? info : (info.provider || '');
  const caps = typeof info === 'string' ? ['text'] : (info.capabilities || ['text']);
  const upstream = (typeof info === 'object' && info.upstream_model) ? info.upstream_model : '';
  const modelType = (typeof info === 'object' && info.type) ? info.type : null;
  // name blank ('') → modal opens in "add" mode; sourceModel feeds reasoning config
  openModelModal('', provider, caps, upstream, name, modelType);
}

// ── Model-list paging ──

let _modelsPager = null;

function _ensureModelsPager() {
  if (_modelsPager) return _modelsPager;
  _modelsPager = createPager({
    ids: {
      prev: 'modelsPrevPage', next: 'modelsNextPage', info: 'modelsPageInfo',
      jump: 'modelsPageJump', go: 'modelsPageGo',
    },
    getState: () => ({
      total: S.modelTotal || 0,
      limit: S.modelPageSize || MODEL_PAGE_SIZE,
      offset: S.modelOffset || 0,
    }),
    setOffset: (offset) => { S.modelOffset = offset; },
    onLoad: () => renderModels(),
  });
  return _modelsPager;
}

function _syncModelsPager() {
  _ensureModelsPager().sync();
}

function onModelsPageSizeChange() {
  const sel = document.getElementById('modelsPageSize');
  if (!sel) return;
  const value = parseInt(sel.value, 10);
  if (!Number.isFinite(value) || value <= 0) return;
  S.modelPageSize = value;
  S.modelOffset = 0;
  renderModels();
}

// ── Bulk operations ──

function _modelsOnPage() {
  return [...document.querySelectorAll('#modelTable .row-check')];
}

/** The header box means "every model on this page"; the Set keeps picks
 *  from other pages when the operator pages away. */
function selectAllModels(headerCb) {
  _modelsOnPage().forEach(cb => {
    cb.checked = headerCb.checked;
    if (headerCb.checked) S._selectedModels.add(cb.dataset.model);
    else S._selectedModels.delete(cb.dataset.model);
  });
  updateModelBulk();
}

function updateModelBulk() {
  if (!(S._selectedModels instanceof Set)) S._selectedModels = new Set();
  const onPage = _modelsOnPage();
  onPage.forEach(cb => {
    if (cb.checked) S._selectedModels.add(cb.dataset.model);
    else S._selectedModels.delete(cb.dataset.model);
  });
  const n = S._selectedModels.size;
  const bar = document.getElementById('modelBulkBar');
  const count = document.getElementById('modelBulkCount');
  if (count) count.textContent = n;
  if (bar) bar.style.display = n > 0 ? 'flex' : 'none';
  const head = document.querySelector('#thModelSelect input.row-check');
  if (head) head.checked = onPage.length > 0 && onPage.every(cb => cb.checked);
}

async function bulkModels(action) {
  const names = [...S._selectedModels];
  if (!names.length) return;
  if (action === 'delete' && !await confirmDialog(t('confirm.bulkDelete', {count: names.length}), { danger: true })) return;
  const res = await api.post('/admin/api/config/models/bulk', {action, models: names});
  if (res.ok) {
    showToast(t('toast.bulkDone', {action, count: res.affected.length}));
    S._selectedModels.clear();
    _modelsOnPage().forEach(cb => { cb.checked = false; });
    updateModelBulk();
    window.loadConfig();
  } else { showToast(res.error || t('toast.error'), 'error'); }
}

function toggleMoreMenu(btn) {
  const menu = btn.nextElementSibling;
  const wasOpen = menu.classList.contains('open');
  closeMenus();
  if (!wasOpen) openMenu(menu, btn);
}

// ── Register on window for cross-module and inline-handler access ──

Object.assign(window, {
  switchModelTab, segModelType, syncCapChip, toggleStreamUrl,
  openModelModal, onModelTypeChange, updateReasoningVisibility,
  switchModelDomain, resetModelFilters, sortModels,
  renderModels, saveModel, toggleModel, editModel, cloneModel,
  selectAllModels, updateModelBulk, bulkModels, toggleMoreMenu,
  deleteModel, goToModelsForProvider, goToModelRouting, goToModelEntry,
  removeProviderFromModel, updateProviderWeight, toggleProviderCapability, toggleCapMenu,
  _buildTypeSegControls,
  toggleModelProvider,
  setModelSortKey, toggleModelSortDir, onModelsPageSizeChange,
});

export { renderModels, _providerLogo, _providerLogoPair };
