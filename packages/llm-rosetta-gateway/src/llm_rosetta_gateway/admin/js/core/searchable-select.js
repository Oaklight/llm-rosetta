/**
 * searchable-select.js — one filter control for long option lists.
 *
 * A native select only has type-ahead: an operator who wants "claude-3-5"
 * among a hundred models has to type the first letters and hope.  This module
 * turns that select into a button plus a searchable menu.  The select itself
 * stays the source of truth, so every existing change handler and query
 * builder keeps working; typing a value that is not in the list makes a custom
 * option instead of sending the operator to a separate "Custom..." control.
 */

import { closeMenus, openMenu } from './utils.js';
import { t } from './i18n.js';

const FILTER_IDS = [
  'filterModel', 'filterApiKey', 'filterProvider', 'filterStatus',
  'dumpStatusFilter', 'dumpProviderFilter', 'dumpModelFilter',
  'tokenUsageKeyFilter', 'filterOpsEventType', 'filterOpsSeverity', 'filterOpsSource',
  'shimOriginFilter', 'shimTypeFilter', 'shimTierFilter', 'dumpPhaseFilter',
  'modelSortKey', 'keySortKey', 'logPageSize', 'dumpApiKeyFilter',
];

// Filters over a fixed vocabulary: typing narrows the list, but a made-up
// value would never match anything on the server.
const ENUM_IDS = new Set([
  'filterOpsEventType', 'filterOpsSeverity', 'filterOpsSource',
  'shimOriginFilter', 'shimTypeFilter', 'shimTierFilter', 'dumpPhaseFilter',
  'modelSortKey', 'keySortKey', 'logPageSize',
]);

/** Last typed custom value per select, so reopening the menu keeps it. */
const _custom = new WeakMap();
const _controllers = new Set();

function selectedLabel(select) {
  // Keep the button's own label; the "type to filter" hint belongs to the
  // search box inside the open menu, never to the closed control.
  return select.selectedOptions?.[0]?.textContent || '';
}

function syncButton(select, btn) {
  const value = selectedLabel(select);
  const span = btn.querySelector('.ss-value');
  if (span) span.textContent = value;
  btn.title = value;
}

/**
 * Add a search box to a menu built from `.menu-item` rows.  Used by the logo
 * pickers, whose rows are rendered by other components and cannot be replaced
 * by a native select.
 */
export function addMenuFilter(menu, itemSelector = '.menu-item') {
  if (!menu || menu.querySelector(':scope > .menu-filter-input')) return null;
  const input = document.createElement('input');
  input.type = 'search';
  input.className = 'search-select-input menu-filter-input';
  input.dataset.i18nPlaceholder = 'filter.typeToFilter';
  input.placeholder = t('filter.typeToFilter');
  menu.prepend(input);
  const empty = document.createElement('div');
  empty.className = 'search-select-empty';
  empty.textContent = t('filter.noMatches');
  empty.hidden = true;
  menu.append(empty);
  input.addEventListener('input', () => {
    const q = input.value.trim().toLowerCase();
    let shown = 0;
    menu.querySelectorAll(itemSelector).forEach(row => {
      if (row === input || row === empty) return;
      const match = !q || row.textContent.toLowerCase().includes(q);
      row.hidden = !match;
      if (match) shown++;
    });
    empty.hidden = shown > 0;
    empty.textContent = t('filter.noMatches');
  });
  input.addEventListener('keydown', event => {
    if (event.key === 'Escape') { closeMenus(); event.stopPropagation(); }
  });
  return input;
}

/** Clear the search box on a filtered menu and restore all its rows. */
export function resetMenuFilter(menu) {
  if (!menu) return;
  const input = menu.querySelector(':scope > .menu-filter-input');
  if (!input) return;
  input.value = '';
  input.dispatchEvent(new Event('input'));
}

/** Wrap one native select.  Safe to call twice on the same element. */
export function attachSearchableSelect(select) {
  if (!select || select.tagName !== 'SELECT' || select.dataset.searchSelect) return null;
  select.dataset.searchSelect = '1';
  select.classList.add('sr-select');

  const wrap = document.createElement('span');
  wrap.className = 'search-select';
  const btn = document.createElement('button');
  btn.type = 'button';
  btn.className = 'btn btn-sm search-select-btn';
  btn.setAttribute('aria-haspopup', 'listbox');
  btn.setAttribute('aria-expanded', 'false');
  btn.innerHTML = '<span class="ss-value"></span><span aria-hidden="true">▾</span>';
  const menu = document.createElement('div');
  menu.className = 'menu search-select-menu is-dense';
  menu.setAttribute('role', 'listbox');
  const input = document.createElement('input');
  input.type = 'search';
  input.className = 'search-select-input';
  input.dataset.i18nPlaceholder = 'filter.typeToFilter';
  input.placeholder = t('filter.typeToFilter');
  const list = document.createElement('div');
  list.className = 'search-select-list';
  const empty = document.createElement('div');
  empty.className = 'search-select-empty';
  empty.hidden = true;
  list.append(empty);
  menu.append(input, list);
  select.insertAdjacentElement('afterend', wrap);
  wrap.append(btn, menu);
  syncButton(select, btn);

  const allowCustom = !ENUM_IDS.has(select.id);

  function render(query = '') {
    const q = query.trim().toLowerCase();
    const custom = _custom.get(select) || '';
    const options = [...select.options].filter(o => !o.dataset.searchCustom);
    if (custom && allowCustom && !options.some(o => o.value === custom)) {
      const extra = document.createElement('option');
      extra.value = custom;
      extra.textContent = custom;
      extra.dataset.searchCustom = '1';
      select.append(extra);
      options.push(extra);
    }
    list.replaceChildren(empty);
    let shown = 0;
    for (const option of options) {
      if (q && !option.textContent.toLowerCase().includes(q) && !option.value.toLowerCase().includes(q)) continue;
      const row = document.createElement('div');
      row.className = 'menu-item';
      row.setAttribute('role', 'option');
      row.dataset.value = option.value;
      row.classList.toggle('active', option.value === select.value);
      row.textContent = option.textContent;
      row.addEventListener('click', () => choose(option.value));
      list.append(row);
      shown++;
    }
    empty.hidden = shown > 0;
    empty.textContent = t('filter.noMatches');
  }

  function choose(value) {
    select.value = value;
    select.dispatchEvent(new Event('change', { bubbles: true }));
    closeMenus();
    btn.focus();
  }

  function open() {
    closeMenus();
    input.value = allowCustom ? (_custom.get(select) || '') : '';
    render(input.value);
    // Match the trigger, but keep room for a long model or key name.
    menu.style.width = Math.min(320, Math.max(200, Math.round(btn.getBoundingClientRect().width))) + 'px';
    openMenu(menu, btn);
    input.focus({ preventScroll: true });
    input.select();
  }

  btn.addEventListener('click', () => {
    if (menu.classList.contains('open')) closeMenus();
    else open();
  });
  input.addEventListener('input', () => render(input.value));
  input.addEventListener('keydown', event => {
    if (event.key !== 'Enter') return;
    event.preventDefault();
    const typed = input.value.trim();
    if (!typed) return;
    const match = [...select.options].find(o =>
      o.textContent.trim().toLowerCase() === typed.toLowerCase() || o.value.toLowerCase() === typed.toLowerCase());
    if (match) { choose(match.value); return; }
    if (!allowCustom) return;
    _custom.set(select, typed);
    let extra = [...select.options].find(o => o.dataset.searchCustom);
    if (!extra) {
      extra = document.createElement('option');
      extra.dataset.searchCustom = '1';
      select.append(extra);
    }
    extra.value = typed;
    extra.textContent = typed;
    choose(typed);
  });
  function reset(value = '') {
    _custom.delete(select);
    [...select.options]
      .filter(option => option.dataset.searchCustom)
      .forEach(option => option.remove());
    select.value = value;
    input.value = '';
    render('');
    syncButton(select, btn);
  }

  select.addEventListener('change', () => syncButton(select, btn));
  const controller = {
    select,
    btn,
    menu,
    sync: () => syncButton(select, btn),
    reset,
  };
  _controllers.add(controller);
  return controller;
}

/**
 * Clear a programmatically reset filter: its value, button label, custom
 * entry and the search text left in an open menu.
 */
export function resetSearchableSelect(target, value = '') {
  const select = typeof target === 'string' ? document.getElementById(target) : target;
  if (!select) return;
  const controller = [..._controllers].find(c => c.select === select);
  if (controller) {
    controller.reset(value);
    return;
  }
  select.value = value;
}

/** Repaint the trigger labels after a language change. */
function repaintSearchSelects() {
  _controllers.forEach(c => c.sync());
}
window.repaintSearchSelects = repaintSearchSelects;

/** Attach the shared control to every long filter in the shell, once. */
export function initSearchableFilters() {
  FILTER_IDS.forEach(id => attachSearchableSelect(document.getElementById(id)));
}
