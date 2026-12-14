/**
 * date-range.js — one button with a calendar for two dates.
 *
 * The log and dump toolbars used to show two bare date inputs that consumed a
 * whole row and could overlap the next control on a narrow screen.  Both
 * inputs now live in one popover; the button carries the chosen range.  The
 * inputs keep their ids, so the existing query builders do not change.
 */

import { t } from './i18n.js';
import { closeMenus, openMenu } from './utils.js';

const _hosts = new Set();

/** Make a marked-up date pair into one trigger and one calendar panel. */
export function initDateRanges() {
  document.querySelectorAll('[data-date-range]:not([data-date-range-bound])').forEach(host => {
    host.dataset.dateRangeBound = '1';
    host.classList.add('date-range');
    const from = document.getElementById(host.dataset.from);
    const to = document.getElementById(host.dataset.to);
    if (!from || !to) return;

    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'btn btn-sm date-range-btn';
    btn.setAttribute('aria-haspopup', 'dialog');
    btn.setAttribute('aria-expanded', 'false');

    const panel = document.createElement('div');
    panel.className = 'menu date-range-menu';
    const fields = document.createElement('div');
    fields.className = 'date-range-fields';
    for (const [input, key] of [[from, 'col.from'], [to, 'col.to']]) {
      const label = document.createElement('label');
      label.className = 'date-range-field';
      const text = document.createElement('span');
      text.dataset.i18n = key;
      text.textContent = t(key);
      label.append(text, input);
      fields.append(label);
    }
    // No close button: the panel closes on an outside click or Escape, like
    // every other menu in the shell.
    panel.append(fields);
    host.replaceChildren(btn, panel);

    function sync() {
      const label = from.value && to.value
        ? `${from.value} → ${to.value}`
        : (from.value || to.value || t('filter.dateRange'));
      btn.textContent = label;
      btn.title = label;
    }
    from.addEventListener('change', sync);
    to.addEventListener('change', sync);
    btn.addEventListener('click', () => {
      if (panel.classList.contains('open')) { closeMenus(); return; }
      closeMenus();
      openMenu(panel, btn);
      // Focusing can scroll the page, and the shell closes fixed menus on
      // scroll; keep the panel put.
      from.focus({ preventScroll: true });
    });
    sync();
    _hosts.add(sync);
  });
}

/** Repaint buttons after a programmatic reset of the inputs. */
export function refreshDateRanges() {
  _hosts.forEach(sync => sync());
}
window.refreshDateRanges = refreshDateRanges;
