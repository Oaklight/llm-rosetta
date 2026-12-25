// Account-level model discovery for one provider group.
import { S } from '../core/state.js';
import { t } from '../core/i18n.js';
import { api, showToast, closeModal, openModal, confirmDialog } from '../core/utils.js';
import { html, raw, render } from '../core/html.js';
import {
  groupFetchApplyPayload,
  groupFetchProgress,
  groupFetchSelectionError,
  mergeGroupFetchModels,
} from '../core/provider-groups.js';

let _groupFetch = null;
let _groupFetchSeq = 0;

function _statusText(status) {
  if (status === 'pending') return t('group.fetchPending');
  if (status === 'error') return t('group.fetchFailed');
  if (status === 'skipped') return t('group.fetchSkipped');
  return t('group.fetchSucceeded');
}

function _selectionErrorText(error) {
  if (error === 'aliasRequired') return t('fetch.aliasRequired');
  if (error === 'aliasExists') return t('group.fetchAliasExists');
  if (error === 'empty') return t('group.fetchNoneSelected');
  return '';
}

function _updateApply() {
  if (!_groupFetch) return;
  const progress = groupFetchProgress(_groupFetch.results);
  const error = groupFetchSelectionError(_groupFetch.models);
  const button = document.getElementById('groupFetchApply');
  if (button) {
    button.disabled = progress.pending > 0 || !!error || _groupFetch.applying;
    button.textContent = _groupFetch.applying ? t('group.fetchApplying') : t('btn.applyChanges');
  }
  const note = document.getElementById('groupFetchSelectionError');
  if (note) note.textContent = progress.pending ? '' : _selectionErrorText(error);
}

function _channelResultHtml(result) {
  const detail = result.status === 'ok'
    ? t('group.fetchModelCount', {count: result.models.length})
    : (result.error || _statusText(result.status));
  return html`<div class="pg-fetch-channel is-${result.status}" data-fetch-channel="${result.channel}">
    <span class="dot conn-${result.status === 'ok' ? 'ok' : result.status === 'error' ? 'fail' : 'warn'}"></span>
    <b>${result.channel}</b>
    <span class="pg-fetch-channel-status">${_statusText(result.status)}</span>
    <span class="pg-fetch-channel-detail">${detail}</span>
  </div>`;
}

function _modelRowHtml(row, index) {
  const lanes = row.lanes.map((lane) => html`<span class="tag is-pill">${lane.channel} → ${lane.upstream_model}</span>`);
  return html`<div class="pg-fetch-model" data-fetch-model="${row.model}">
    <label class="pg-fetch-model-check">
      <input type="checkbox" ${row.selected ? raw('checked') : ''} onchange="onGroupFetchModelToggle(this,${raw(index)})">
      <span class="pg-fetch-model-id">${row.model}</span>
    </label>
    <input class="pg-fetch-model-alias" value="${row.name}" aria-label="${t('group.aliasName')}" oninput="onGroupFetchAliasInput(this,${raw(index)})">
    <div class="pg-fetch-model-lanes">${lanes}</div>
  </div>`;
}

function _render() {
  if (!_groupFetch) return;
  const state = _groupFetch;
  const progress = groupFetchProgress(state.results);
  const title = document.getElementById('groupFetchTitle');
  if (title) title.textContent = t('group.fetchAllTitle', {group: state.label});
  const summary = document.getElementById('groupFetchProgress');
  if (summary) {
    summary.textContent = t('group.fetchProgress', {
      done: progress.succeeded + progress.failed + progress.skipped,
      total: progress.total,
      failed: progress.failed,
      skipped: progress.skipped,
    });
  }
  render(
    document.getElementById('groupFetchChannels'),
    html`${state.results.map((result) => _channelResultHtml(result))}`,
  );
  const partial = progress.failed > 0
    ? html`<p class="pg-fetch-partial" role="alert">${t('group.fetchPartialHint', {count: progress.failed})}</p>`
    : '';
  const rows = state.models.length
    ? state.models.map((row, index) => _modelRowHtml(row, index))
    : html`<p class="field-hint">${t('group.fetchNoModels')}</p>`;
  render(
    document.getElementById('groupFetchModels'),
    html`${partial}<div class="pg-fetch-model-list">${rows}</div>`,
  );
  _updateApply();
}

function _initialResults(group) {
  return Object.entries(group.channels || {}).map(([channel, entry]) => ({
    channel,
    status: entry.enabled === false ? 'skipped' : 'pending',
    models: [],
    upstream_map: {},
    error: entry.enabled === false ? t('provider.disabled') : '',
  }));
}

/** Fetch every enabled channel and merge only the successful catalogues. */
export async function openGroupFetchAll(groupId) {
  const current = (S.configData?.provider_groups || {})[groupId];
  if (!current) return;
  const seq = ++_groupFetchSeq;
  _groupFetch = {
    groupId,
    group: current,
    label: current.label || groupId,
    results: _initialResults(current),
    models: [],
    applying: false,
  };
  openModal('groupFetchAllModal', {onClose: closeGroupFetchAll});
  _render();

  await Promise.all(_groupFetch.results.map(async (result, index) => {
    if (result.status === 'skipped') return;
    const url = '/admin/api/config/provider-groups/'
      + `${encodeURIComponent(groupId)}/channels/${encodeURIComponent(result.channel)}/models?model_type=llm`;
    try {
      const answer = await api.get(url);
      if (seq !== _groupFetchSeq || !_groupFetch) return;
      if (!answer || answer.error) {
        _groupFetch.results[index] = {
          ...result,
          status: 'error',
          error: answer?.error || t('toast.error'),
        };
      } else {
        _groupFetch.results[index] = {
          ...result,
          status: 'ok',
          models: Array.isArray(answer.models) ? answer.models : [],
          upstream_map: answer.upstream_map || {},
          error: '',
        };
      }
    } catch (error) {
      if (seq !== _groupFetchSeq || !_groupFetch) return;
      _groupFetch.results[index] = {
        ...result,
        status: 'error',
        error: error.message || String(error),
      };
    }
    if (seq === _groupFetchSeq && _groupFetch) {
      _groupFetch.models = mergeGroupFetchModels(
        _groupFetch.results, _groupFetch.models,
      );
      _render();
    }
  }));
  if (seq === _groupFetchSeq && _groupFetch) _render();
}

function onGroupFetchModelToggle(input, index) {
  if (!_groupFetch?.models[index]) return;
  _groupFetch.models[index].selected = input.checked;
  _updateApply();
}

function onGroupFetchAliasInput(input, index) {
  if (!_groupFetch?.models[index]) return;
  _groupFetch.models[index].name = input.value;
  _updateApply();
}

function closeGroupFetchAll() {
  ++_groupFetchSeq;
  _groupFetch = null;
}

async function applyGroupFetchAll() {
  if (!_groupFetch || _groupFetch.applying) return;
  const state = _groupFetch;
  const seq = _groupFetchSeq;
  const isCurrent = () => _groupFetch === state && seq === _groupFetchSeq;
  if (groupFetchProgress(state.results).pending || groupFetchSelectionError(state.models)) return;
  state.applying = true;
  _updateApply();
  try {
    const failed = groupFetchProgress(state.results).failed;
    if (failed && !await confirmDialog(t('group.fetchPartialConfirm', {count: failed}))) return;
    // Closing the dialog while confirmation was open cancels the write.
    if (!isCurrent()) return;
    const models = groupFetchApplyPayload(state.models);
    const response = await api.post(
      `/admin/api/config/provider-groups/${encodeURIComponent(state.groupId)}/models/apply`,
      {models},
    );
    if (!isCurrent()) {
      // The write still happened; refresh config, but do not close or paint
      // over a newer dialog the operator has since opened.
      if (response.ok) await window.loadConfig();
      return;
    }
    if (!response.ok) {
      showToast(response.error || t('toast.error'), 'error');
      return;
    }
    showToast(t('group.fetchApplied', {
      added: (response.added || []).length,
      skipped: (response.skipped || []).length,
    }));
    closeModal('groupFetchAllModal');
    await window.loadConfig();
  } catch (error) {
    if (isCurrent()) showToast(error.message || String(error), 'error');
  } finally {
    if (isCurrent()) {
      state.applying = false;
      _updateApply();
    }
  }
}

Object.assign(window, {
  openGroupFetchAll,
  onGroupFetchModelToggle,
  onGroupFetchAliasInput,
  applyGroupFetchAll,
  closeGroupFetchAll,
});
