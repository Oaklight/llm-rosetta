/**
 * row-icons.js — the glyphs of a row's actions, drawn once.
 *
 * Edit, test, copy and the rest used to be a word on one page, a pencil
 * character on another and a hand-copied SVG on a third.  A row action is a
 * glyph in an `.icon-btn`; this module is the one place the glyph and the
 * button around it are written, so every table and card says the same thing
 * the same way.  The label is the tooltip and the accessible name.
 */

import { esc } from './utils.js';

const _svg = (body) => '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
  + 'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
  + `stroke-linejoin="round" aria-hidden="true">${body}</svg>`;

export const ROW_ICONS = {
  edit: _svg('<path d="M17 3a2.85 2.85 0 1 1 4 4L7.5 20.5 2 22l1.5-5.5Z"/>'),
  test: _svg('<path d="M5 3l14 9-14 9V3z"/>'),
  copy: _svg('<rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/>'),
  delete: _svg('<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/><path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>'),
  remove: _svg('<path d="M18 6 6 18"/><path d="M6 6l12 12"/>'),
  rotate: _svg('<path d="M21 12a9 9 0 1 1-2.6-6.3"/><path d="M21 3v6h-6"/>'),
};

/**
 * The markup of one icon button.
 *
 * @param {string} icon - A key of {@link ROW_ICONS}.
 * @param {object} opts
 * @param {string} opts.label - Tooltip and accessible name (plain text).
 * @param {string} opts.onclick - Inline handler body, already escaped.
 * @param {string} [opts.cls] - Extra classes after `icon-btn`.
 * @param {string} [opts.attrs] - Extra attributes, already escaped.
 */
export function iconButton(icon, { label, onclick, cls = '', attrs = '' }) {
  const name = esc(label);
  return `<button type="button" class="icon-btn${cls ? ` ${cls}` : ''}" title="${name}" `
    + `aria-label="${name}" onclick="${onclick}"${attrs ? ` ${attrs}` : ''}>${ROW_ICONS[icon]}</button>`;
}
