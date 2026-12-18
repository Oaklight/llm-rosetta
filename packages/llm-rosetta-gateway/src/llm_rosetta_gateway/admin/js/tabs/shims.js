// shims.js — External shim source settings.
//
// The extension-index cache settings live here; the manifest sources are
// edited by shim-sources-editor.js.  The loaded inventory and its update
// badges belong to shims-page.js.
import { S } from '../core/state.js';
import { t } from '../core/i18n.js';
import { api, showToast, copyText, syncEnabledLabel } from '../core/utils.js';
import { renderShimManifestEditor, resetShimManifestEditor } from './shim-sources-editor.js';

function _section() {
  const sec = S.configData && S.configData.shims;
  return sec && typeof sec === 'object' ? sec : {};
}

/** Fill the cache form from the loaded config and render the source editor. */
function renderShimSources() {
  const cacheEl = document.getElementById('shimCacheDirInput');
  if (!cacheEl) return;
  const sec = _section();
  cacheEl.value = sec.cache_dir || '';
  const ttlEl = document.getElementById('shimTtlInput');
  if (ttlEl) ttlEl.value = sec.remote_ttl != null ? sec.remote_ttl : '';
  const strictEl = document.getElementById('shimStrictInput');
  if (strictEl) {
    strictEl.checked = sec.strict === true;
    strictEl.setAttribute('aria-checked', strictEl.checked);
    syncEnabledLabel(strictEl);
  }
  const err = document.getElementById('shimSourcesError');
  if (err) err.textContent = '';
  // Last: every field above must be filled before the form is compared with
  // the saved section, or a config with a cache/TTL/strict value opens dirty.
  _updateShimDirty();
  renderShimManifestEditor();
}

/** Persist the shim sources and reload the config. */
async function saveShimSources() {
  const err = document.getElementById('shimSourcesError');
  if (err) err.textContent = '';

  try {
    const body = {};
    const cacheDir = (document.getElementById('shimCacheDirInput').value || '').trim();
    body.cache_dir = cacheDir;
    const ttlRaw = (document.getElementById('shimTtlInput').value || '').trim();
    body.remote_ttl = ttlRaw === '' ? null : Number(ttlRaw);
    body.strict = document.getElementById('shimStrictInput').checked;
    const r = await api.put('/admin/api/config/shims', body);
    // `api.put` resolves with the body even on 400; without this check the
    // server's refusal (a bad TTL, say) was shown nowhere and the
    // reload below silently reverted the operator's pick.
    if (r && r.error) throw new Error(r.error);
    await window.loadConfig();
    renderShimSources();
    showToast(t('toast.shimsSaved'));
  } catch (e) {
    const msg = String(e.message || e);
    if (err) err.textContent = msg;
    else showToast(msg, 'error');
  }
}

/** Re-apply the declared sources; force a manifest refetch on demand. */
async function reloadShimSources(forceRefresh) {
  try {
    const r = await api.post('/admin/api/config/shims/reload',
      forceRefresh ? { refresh: 'always' } : {});
    // A refetch rewrote the manifest cache; the selection being edited stays.
    resetShimManifestEditor({ keepDraft: true });
    await window.loadConfig();
    renderShimSources();
    const failures = (r && r.status && r.status.failure_count) || 0;
    const providerWarnings = (r && r.provider_warnings) || [];
    if (providerWarnings.length) {
      showToast(t('toast.providersAutoDisabled', {
        providers: providerWarnings.map(x => x.provider).join(', ')
      }), 'error');
    } else if (failures) {
      showToast(t('toast.shimsReloadFailed', { count: failures }), 'error');
    } else {
      showToast(t('toast.shimsReloaded'));
    }
  } catch (e) {
    showToast(String(e.message || e), 'error');
  }
}

/**
 * Whether the form holds changes the saved config does not.
 *
 * Save is the only thing that persists, so the button says so: disabled when
 * there is nothing to write, with a "Unsaved changes" note beside it while
 * there is.  Comparing the form against the saved section (rather than
 * counting keystrokes) means editing a value back to what was saved clears
 * the note again.
 */
function _shimFormDirty() {
  const sec = _section();
  const el = id => document.getElementById(id);
  if ((el('shimCacheDirInput').value || '').trim() !== (sec.cache_dir || '')) return true;
  const ttl = (el('shimTtlInput').value || '').trim();
  const savedTtl = sec.remote_ttl != null ? String(sec.remote_ttl) : '';
  if (ttl !== savedTtl) return true;
  if (el('shimStrictInput').checked !== (sec.strict === true)) return true;
  return false;
}

/** Repaint the Save button and the unsaved note. */
function _updateShimDirty() {
  const dirty = _shimFormDirty();
  const note = document.getElementById('shimSourcesDirty');
  if (note) note.hidden = !dirty;
  const btn = document.getElementById('shimSaveBtn');
  if (btn) btn.disabled = !dirty;
}

/** Copy the definition shown in the shared shim modal. */
async function copyShimYaml() {
  const ta = document.getElementById('shimModalYaml');
  if (ta) await copyText(ta.value, t('shim.copied'));
}

Object.assign(window, {
  renderShimSources, saveShimSources, reloadShimSources, copyShimYaml,
});

export { renderShimSources, saveShimSources, reloadShimSources };
