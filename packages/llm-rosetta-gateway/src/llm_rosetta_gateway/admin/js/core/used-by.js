import { t } from './i18n.js';
import { esc } from './utils.js';

let _seq = 0;

/** Accept both the legacy string[] and the structured {name, enabled}[]. */
export function normalizeUsedBy(value) {
  const rows = Array.isArray(value) ? value : [];
  const byName = new Map();
  let structured = rows.length > 0;
  for (const row of rows) {
    const isObject = row && typeof row === 'object';
    const name = isObject ? (row.name || row.provider || row.id) : row;
    if (typeof name !== 'string' || !name) {
      if (isObject) structured = false;
      continue;
    }
    const known = isObject && typeof row.enabled === 'boolean';
    if (!known) structured = false;
    const enabled = !known || row.enabled;
    const previous = byName.get(name);
    if (previous) {
      previous.enabled = previous.enabled || enabled;
      previous.known = previous.known && isObject;
    } else {
      byName.set(name, { name, enabled, known: isObject });
    }
  }
  const list = [...byName.values()];
  list.sort((a, b) => Number(b.enabled) - Number(a.enabled) || a.name.localeCompare(b.name));
  return { list, structured: structured && list.length > 0 && list.every((row) => row.known) };
}

function _summary(list, structured) {
  if (!list.length) return '';
  let text = t(list.length === 1 ? 'usedBy.countOne' : 'usedBy.count', { n: list.length });
  if (structured) {
    const enabled = list.filter((row) => row.enabled).length;
    text += t('usedBy.breakdown', { on: enabled, off: list.length - enabled });
  }
  return text;
}

export function usedByText(value) {
  const { list, structured } = normalizeUsedBy(value);
  return _summary(list, structured);
}

function _flag(row, structured) {
  if (!structured) return '';
  return `<span class="used-by-flag ${row.enabled ? 'is-on' : 'is-off'}">`
    + `${esc(t(row.enabled ? 'usedBy.enabled' : 'usedBy.disabled'))}</span>`;
}

/** One shared renderer for the provider-reference note on both pages. */
export function usedByHtml(value) {
  const { list, structured } = normalizeUsedBy(value);
  if (!list.length) return '';
  const id = `used-by-tip-${++_seq}`;
  const text = _summary(list, structured);
  const inline = list.map((row) => `<span class="used-by-item">`
    + `<span class="used-by-name">${esc(row.name)}</span><span class="used-by-sep">, </span>`
    + `${_flag(row, structured)}</span>`).join('');
  const full = list.map((row) => `<li>${_flag(row, structured)}${esc(row.name)}</li>`).join('');
  return `<span class="used-by" tabindex="0" role="group" aria-label="${esc(text)}" aria-describedby="${id}">`
    + `<span class="used-by-summary">${esc(text)}</span>`
    + `<span class="used-by-list" aria-hidden="true">${inline}</span>`
    + `<span class="used-by-more" aria-hidden="true" hidden></span>`
    + `<span class="used-by-popover" id="${id}" role="tooltip"><b>${esc(t('usedBy.listTitle'))}</b><ul>${full}</ul></span>`
    + `</span>`;
}

/** Trim the inline list to the space left beside the count and the controls. */
export function layoutUsedBy(root = document) {
  const scope = root && root.querySelectorAll ? root : document;
  scope.querySelectorAll('.used-by').forEach((host) => {
    const list = host.querySelector('.used-by-list');
    const more = host.querySelector('.used-by-more');
    if (!list) return;
    const items = [...list.children].filter((item) => item.classList.contains('used-by-item'));
    const available = list.clientWidth;
    if (!available) return;
    items.forEach((item) => { item.hidden = false; });
    if (more) more.hidden = true;
    let used = 0;
    let visible = 0;
    for (const item of items) {
      const width = item.getBoundingClientRect().width;
      if (visible && used + width > available) break;
      used += width;
      visible += 1;
    }
    items.forEach((item, index) => { item.hidden = index >= visible; });
    if (more) {
      const hiddenCount = items.length - visible;
      more.hidden = hiddenCount <= 0;
      more.textContent = `+${hiddenCount}`;
    }
  });
}

window.addEventListener('resize', () => layoutUsedBy(document));

Object.assign(window, { normalizeUsedBy, usedByText, usedByHtml, layoutUsedBy });
