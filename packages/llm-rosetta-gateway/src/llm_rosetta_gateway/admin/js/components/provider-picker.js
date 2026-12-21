/** provider-picker.js — logo rows for a provider menu, shared by both pickers.
 *
 *  A native <select> cannot render an image, so every place that picks a
 *  provider from a roster renders the same menu: a logo, then the name.
 *  A provider-group channel is a runtime provider, but the operator thinks in
 *  "account / channel": the roster groups its channels under the account's
 *  label instead of flattening them into the flat list.
 */
import { S } from '../core/state.js';
import { esc } from '../core/utils.js';
import { addMenuFilter, resetMenuFilter } from '../core/searchable-select.js';
import { groupForProvider, providerGroupLabel, providerGroupsForType } from '../core/provider-groups.js';
import { _providerLogoPair } from '../tabs/models.js';
import { logoMarkup } from './provider-logo.js';

/** The logo for *name*, or an empty placeholder when it has none. */
export function providerLogoHtml(name, cls = 'pp-logo') {
  return logoMarkup(_providerLogoPair(name), cls);
}

function _row(name, onclickJs, muted, label, title) {
  const off = muted.has(name) ? ' pm-off' : '';
  return `<div class="menu-item pp-row${off}" role="option" data-provider="${esc(name)}"
      title="${esc(title || name)}"
      onclick="${onclickJs(name)}">${providerLogoHtml(name)}<span class="pp-name">${esc(label)}</span></div>`;
}

/**
 * The roster's rows.
 *
 * @param {string[]} names - provider names, in display order.
 * @param {(name: string) => string} onclickJs - inline handler body per row.
 * @param {Set<string>} [muted] - names to render dimmed (disabled providers).
 * @param {Object<string, object>} [groups] - `provider_groups` metadata.  When
 *   given, a group's channels are listed under one heading, the account's
 *   label, rather than as unrelated flat providers.
 */
export function providerRowsHtml(names, onclickJs, muted = new Set(), groups = null) {
  if (!groups || !Object.keys(groups).length) {
    return names
      .map((name) => _row(name, onclickJs, muted, name))
      .join('');
  }
  const grouped = new Map();
  const rest = [];
  for (const name of names) {
    const found = groupForProvider(name, groups);
    if (!found) {
      rest.push(name);
      continue;
    }
    if (!grouped.has(found.group)) {
      grouped.set(found.group, { meta: found.meta, names: [] });
    }
    grouped.get(found.group).names.push(name);
  }
  const rows = [];
  for (const [groupId, entry] of grouped) {
    const label = entry.meta.label || groupId;
    rows.push(
      `<div class="pp-group-label" role="presentation" data-group="${esc(groupId)}">`
      + `${esc(label)}</div>`,
    );
    for (const name of entry.names) {
      const found = groupForProvider(name, groups);
      rows.push(
        _row(name, onclickJs, muted, found.channel, providerGroupLabel(name, groups)),
      );
    }
  }
  for (const name of rest) {
    rows.push(_row(name, onclickJs, muted, name));
  }
  return rows.join('');
}

/**
 * Show *name* (and its logo) on a picker's trigger, or *placeholder*.
 *
 * A grouped channel shows `Group / channel`; the value the caller stores
 * remains the compiled id.
 */
export function syncPickerBtn(btn, name, placeholder, groups = null) {
  if (!btn) return;
  const label = name ? providerGroupLabel(name, groups) : '';
  btn.querySelector('.pp-value').innerHTML = name
    ? `${providerLogoHtml(name)}<span>${esc(label)}</span>`
    : `<span>${esc(placeholder)}</span>`;
}

/** Open a picker menu at least as wide as the control it belongs to. */
export function openPickerMenu(menu, btn, openMenu, closeMenus) {
  closeMenus();
  // Rows are rebuilt on config changes, so the filter is re-added at open
  // time rather than once at init.
  addMenuFilter(menu);
  resetMenuFilter(menu);
  menu.style.minWidth = `${Math.round(btn.getBoundingClientRect().width)}px`;
  openMenu(menu, btn);
  // Keyboard input goes straight into the filter once the picker opens; on a
  // second open the filter already exists, so read it from the menu.
  const filter = menu.querySelector(':scope > .menu-filter-input');
  if (filter) filter.focus({ preventScroll: true });
}

/** The group metadata the panel's current config carries, or `null`.
 *
 * Only LLM pickers see group channels (the feature is LLM-only and its
 * metadata is gated in the config payload until it is public).
 */
export function currentGroups(modelType = 'llm') {
  return providerGroupsForType(
    S.configData && S.configData.provider_groups,
    modelType,
  );
}
