/** loading-state.js — the shared loading placeholder for async panel pages.
 *
 *  A page that waits on several reads would otherwise paint its empty state
 *  (or nothing) while the answer is still in flight.  The placeholder gives
 *  the panel a stable status line and shimmering rows, so the operator knows
 *  the page is loading rather than empty.
 */
import { esc } from './html.js';
import { t } from './i18n.js';

/** Markup for an initial panel load; *rows* sets the skeleton height. */
export function loadingStateHtml(label = '', rows = 3) {
  const text = label || t('label.loading');
  const lines = Array.from({ length: Math.max(1, rows) },
    () => '<span class="skeleton-line" aria-hidden="true"></span>').join('');
  return `<div class="page-loading" role="status" aria-live="polite">`
    + `<div class="page-loading-head"><span class="spinner" aria-hidden="true"></span>`
    + `<span>${esc(text)}</span></div>`
    + `<div class="skeleton-rows" aria-hidden="true">${lines}</div></div>`;
}


/** A table body row with the loading placeholder; *colspan* spans the table. */
export function loadingRowHtml(colspan = 1) {
  return '<tr class="table-loading-row" role="row"><td colspan="'
    + (Number(colspan) || 1) + '" role="cell">' + loadingStateHtml() + '</td></tr>';
}
