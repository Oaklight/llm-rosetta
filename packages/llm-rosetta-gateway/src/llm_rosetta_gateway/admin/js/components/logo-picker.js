/**
 * logo-picker.js — Compact icon picker for provider logos.
 *
 * Renders as a clickable icon button. When clicked, opens a dropdown
 * with a search input and grid of lobehub icons from jsdelivr CDN.
 * Empty state shows an SVG placeholder.
 *
 * Two instances share this module: the light-mode logo (`logoPicker`) and
 * the optional dark-mode variant (`logoPickerDark`).  Each keeps its own
 * selection and DOM ids, while the fetched icon catalogue is shared.
 */

import { t } from '../core/i18n.js';
import { logoUrl } from '../core/html.js';

const _ICON_PKG = '@lobehub/icons-static-svg';
const _CDN_BASE = 'https://cdn.jsdelivr.net/npm';
const _ICON_URL = (name) => `${_CDN_BASE}/${_ICON_PKG}@latest/icons/${name}.svg`;
/** What an `<img>` points at: the gateway's copy, not the CDN's (#1522). */
const _ICON_SRC = (name) => logoUrl(_ICON_URL(name));

const _POPULAR_ICONS = [
  'openai', 'anthropic', 'claude', 'google', 'gemini',
  'deepseek', 'meta', 'mistral', 'cohere', 'perplexity',
  'qwen', 'zhipu', 'moonshot', 'minimax', 'groq', 'together',
  'fireworks', 'huggingface', 'cloudflare',
  'aws', 'azure', 'bedrock', 'vertexai',
  'ollama', 'lmstudio', 'nvidia', 'sambanova', 'cerebras', 'xai', 'grok',
];

let _allIcons = null;
let _fetchPromise = null;
const _instances = new Map();

function _newState(prefix, hiddenId) {
  return {
    prefix,
    hiddenId,
    open: false,
    selectedName: '',
    customUrl: '',
    highlightIdx: -1,
  };
}

/** Element ids owned by one picker instance (default ids keep their names). */
function _ids(prefix) {
  return {
    wrapper: `${prefix}Wrapper`,
    trigger: `${prefix}Trigger`,
    input: `${prefix}Input`,
    clear: `${prefix}Clear`,
    dropdown: `${prefix}Dropdown`,
    placeholder: `${prefix}Placeholder`,
    preview: `${prefix}PreviewImg`,
  };
}

export function initLogoPicker(prefix = 'logoPicker', hiddenId = 'provLogo') {
  const ids = _ids(prefix);
  const trigger = document.getElementById(ids.trigger);
  const input = document.getElementById(ids.input);
  const clear = document.getElementById(ids.clear);
  if (!trigger || !input) return;
  const inst = _newState(prefix, hiddenId);
  _instances.set(prefix, inst);

  trigger.addEventListener('click', (e) => {
    e.stopPropagation();
    if (inst.open) _closeDropdown(inst);
    else _openDropdown(inst);
  });
  input.addEventListener('input', () => _onInput(inst));
  input.addEventListener('keydown', (e) => _onKeydown(inst, e));
  clear?.addEventListener('click', (e) => _onClear(inst, e));

  document.addEventListener('click', (e) => {
    const wrapper = document.getElementById(ids.wrapper);
    if (wrapper && !wrapper.contains(e.target)) _closeDropdown(inst);
  }, true);
}

export function setLogoPickerValue(url, prefix = 'logoPicker') {
  const inst = _instances.get(prefix);
  if (!inst) return;
  inst.customUrl = '';
  inst.selectedName = '';
  inst.highlightIdx = -1;
  if (url) {
    const m = url.match(/icons-static-svg[@/][^/]*\/icons\/([^/.]+)\.svg/);
    if (m) inst.selectedName = m[1];
    else inst.customUrl = url;
  }
  _syncUI(inst);
}

export function getLogoPickerValue(prefix = 'logoPicker') {
  const inst = _instances.get(prefix);
  if (!inst) return '';
  if (inst.selectedName) return _ICON_URL(inst.selectedName);
  return inst.customUrl;
}

async function _fetchAllIcons() {
  if ((_allIcons && _allIcons.length > 0) || _fetchPromise) return _allIcons || _fetchPromise;
  _fetchPromise = (async () => {
    try {
      const vr = await fetch(`https://data.jsdelivr.com/v1/packages/npm/${_ICON_PKG}/resolved?specifier=latest`);
      if (!vr.ok) throw new Error(vr.status);
      const { version } = await vr.json();
      if (!version) throw new Error('no version');
      const tr = await fetch(`https://data.jsdelivr.com/v1/packages/npm/${_ICON_PKG}@${version}?structure=tree`);
      if (!tr.ok) throw new Error(tr.status);
      const tree = await tr.json();
      const dir = _findDir(tree, 'icons');
      if (!dir?.files) throw new Error('no icons dir');
      _allIcons = dir.files.filter(f => f.name?.endsWith('.svg')).map(f => f.name.replace(/\.svg$/, '')).sort();
      return _allIcons;
    } catch (e) {
      console.warn('Logo picker: fetch failed:', e.message);
      _allIcons = [];
      return [];
    } finally { _fetchPromise = null; }
  })();
  return _fetchPromise;
}

function _findDir(node, name) {
  for (const e of (node.files || node.directories || [])) {
    if (e.name === name && e.files) return e;
    const s = _findDir(e, name);
    if (s) return s;
  }
  return null;
}

function _openDropdown(inst) {
  if (inst.open) return;
  for (const other of _instances.values()) {
    if (other !== inst) _closeDropdown(other);
  }
  inst.open = true;
  inst.highlightIdx = -1;
  const dd = document.getElementById(_ids(inst.prefix).dropdown);
  dd?.classList.add('open');
  _renderDropdown(inst);
  setTimeout(() => document.getElementById(_ids(inst.prefix).input)?.focus(), 50);
}

/** Load the full icon catalogue — the one action that contacts jsDelivr. */
export function loadLogoCatalog() {
  if (_allIcons?.length) return;
  _fetchAllIcons().then(() => {
    for (const inst of _instances.values()) {
      if (inst.open) _renderDropdown(inst);
    }
  });
}
window.loadLogoCatalog = loadLogoCatalog;

function _closeDropdown(inst) {
  inst.open = false;
  inst.highlightIdx = -1;
  document.getElementById(_ids(inst.prefix).dropdown)?.classList.remove('open');
}

function _renderDropdown(inst) {
  const ids = _ids(inst.prefix);
  const dd = document.getElementById(ids.dropdown);
  if (!dd || !inst.open) return;
  const query = (document.getElementById(ids.input)?.value || '').trim().toLowerCase();
  const popSet = new Set(_POPULAR_ICONS);
  const pop = [], other = [];
  for (const n of _POPULAR_ICONS) if (!query || n.includes(query)) pop.push(n);
  if (_allIcons?.length)
    for (const n of _allIcons) if (!popSet.has(n) && (!query || n.includes(query))) other.push(n);
  const MAX = 80, capped = other.slice(0, MAX);

  let html = '';
  let idx = 0;
  if (pop.length) {
    html += '<div class="lp-section-label">' + t('logo.popular') + '</div><div class="lp-grid">';
    for (const n of pop) {
      const cls = (n === inst.selectedName ? ' lp-active' : '') + (idx === inst.highlightIdx ? ' lp-highlight' : '');
      html += `<div class="lp-item${cls}" data-icon="${n}" data-idx="${idx}"><img class="lp-thumb" src="${_esc(logoUrl(_ICON_URL(n)))}" alt="" loading="lazy" onerror="this.style.visibility='hidden'"><span class="lp-label">${_esc(n)}</span></div>`;
      idx++;
    }
    html += '</div>';
  }
  if (capped.length) {
    html += '<div class="lp-section-label">' + t('logo.other') + '</div><div class="lp-grid">';
    for (const n of capped) {
      const cls = (n === inst.selectedName ? ' lp-active' : '') + (idx === inst.highlightIdx ? ' lp-highlight' : '');
      html += `<div class="lp-item${cls}" data-icon="${n}" data-idx="${idx}"><img class="lp-thumb" src="${_esc(logoUrl(_ICON_URL(n)))}" alt="" loading="lazy" onerror="this.style.visibility='hidden'"><span class="lp-label">${_esc(n)}</span></div>`;
      idx++;
    }
    html += '</div>';
    if (other.length > MAX) html += `<div class="lp-more">${t('logo.more', {n: other.length - MAX})}</div>`;
  }
  if (!_allIcons) {
    html += `<button type="button" class="btn btn-sm lp-load" onclick="loadLogoCatalog()">${t('logo.loadCatalogue')}</button>`
      + `<div class="lp-custom-hint">${t('logo.catalogueHint')}</div>`;
  }
  if (!pop.length && !capped.length) {
    html += query
      ? `<div class="lp-empty">${t('logo.noMatch', {query})}</div><div class="lp-custom-hint">${t('logo.customHint')}</div>`
      : '<div class="lp-empty">' + t('logo.loading') + '</div>';
  }

  // Keep search input, replace content after it
  const searchRow = dd.querySelector('.lp-search-row');
  const frag = document.createElement('div');
  frag.innerHTML = html;
  // Remove old content (everything after search row)
  while (searchRow.nextSibling) dd.removeChild(searchRow.nextSibling);
  while (frag.firstChild) dd.appendChild(frag.firstChild);

  for (const el of dd.querySelectorAll('.lp-item'))
    el.addEventListener('click', () => _selectIcon(inst, el.dataset.icon));
}

function _selectIcon(inst, name) {
  inst.selectedName = name;
  inst.customUrl = '';
  _closeDropdown(inst);
  _syncUI(inst);
}

function _syncUI(inst) {
  const ids = _ids(inst.prefix);
  const placeholder = document.getElementById(ids.placeholder);
  const img = document.getElementById(ids.preview);
  const clear = document.getElementById(ids.clear);
  const hidden = document.getElementById(inst.hiddenId);
  const input = document.getElementById(ids.input);

  const url = inst.selectedName ? _ICON_URL(inst.selectedName) : inst.customUrl;
  if (url) {
    if (img) {
      img.src = logoUrl(url);
      img.style.display = '';
    }
    if (placeholder) placeholder.style.display = 'none';
    if (clear) clear.style.display = '';
    if (hidden) hidden.value = url;
    if (input && !inst.open) input.value = inst.selectedName || inst.customUrl;
  } else {
    if (img) {
      img.src = '';
      img.style.display = 'none';
    }
    if (placeholder) placeholder.style.display = '';
    if (clear) clear.style.display = 'none';
    if (hidden) hidden.value = '';
    if (input && !inst.open) input.value = '';
  }
}

function _onInput(inst) {
  const ids = _ids(inst.prefix);
  const val = (document.getElementById(ids.input)?.value || '').trim();
  if (!val) {
    // Emptying the input is the operator deleting the chosen or custom URL,
    // not just a search with no matches; keep the hidden value in step so a
    // save clears the stored logo.
    inst.selectedName = '';
    inst.customUrl = '';
    inst.highlightIdx = -1;
    _syncUI(inst);
    if (inst.open) _renderDropdown(inst);
    return;
  }
  if (val.startsWith('http://') || val.startsWith('https://') || val.startsWith('data:')) {
    inst.selectedName = '';
    inst.customUrl = val;
    _syncUI(inst);
    _closeDropdown(inst);
    return;
  }
  inst.selectedName = '';
  inst.customUrl = '';
  inst.highlightIdx = -1;
  // Keep the dropdown's search text; _syncUI only rewrites the input while
  // the dropdown is closed, so the preview and hidden value clear without
  // disturbing what is being typed.
  if (inst.open) _syncUI(inst);
  if (!inst.open) _openDropdown(inst);
  else {
    _renderDropdown(inst);
    if (!_allIcons || !_allIcons.length) _fetchAllIcons().then(() => { if (inst.open) _renderDropdown(inst); });
  }
}

function _onClear(inst, e) {
  e.stopPropagation();
  inst.selectedName = '';
  inst.customUrl = '';
  _closeDropdown(inst);
  _syncUI(inst);
}

function _onKeydown(inst, e) {
  const ids = _ids(inst.prefix);
  if (!inst.open) {
    if (e.key === 'ArrowDown' || e.key === 'Enter') { e.preventDefault(); _openDropdown(inst); }
    return;
  }
  const items = document.querySelectorAll(`#${ids.dropdown} .lp-item`);
  const count = items.length;
  if (e.key === 'ArrowDown') { e.preventDefault(); inst.highlightIdx = Math.min(inst.highlightIdx + 1, count - 1); _renderDropdown(inst); _scroll(inst); }
  else if (e.key === 'ArrowUp') { e.preventDefault(); inst.highlightIdx = Math.max(inst.highlightIdx - 1, 0); _renderDropdown(inst); _scroll(inst); }
  else if (e.key === 'Enter') {
    e.preventDefault();
    if (inst.highlightIdx >= 0 && inst.highlightIdx < count) _selectIcon(inst, items[inst.highlightIdx].dataset.icon);
    else {
      const val = document.getElementById(ids.input)?.value?.trim();
      if (val) {
        const all = (_allIcons || []).concat(_POPULAR_ICONS);
        if (all.includes(val)) { _selectIcon(inst, val); return; }
        inst.customUrl = val; inst.selectedName = ''; _closeDropdown(inst); _syncUI(inst);
      }
    }
  } else if (e.key === 'Escape') { e.preventDefault(); _closeDropdown(inst); }
}

function _scroll(inst) {
  const ids = _ids(inst.prefix);
  document.getElementById(ids.dropdown)?.querySelector('.lp-highlight')?.scrollIntoView({ block: 'nearest' });
}
function _esc(s) { return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }

export { _ICON_URL, _ICON_SRC };
