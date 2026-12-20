/** quota-window.js — canonical kinds and labels for quota window names.
 *
 *  Providers report human-readable window names ("5 hours", "7 days",
 *  "balance", "Opus week", ...).  The admin shows those labels before each
 *  quota bar, so the known shapes map to i18n keys instead of printing the
 *  probe's English (or an abbreviation) in a Chinese panel.  Unknown
 *  vendor-specific names pass through unchanged.
 */

/** Canonical kind for a reported window name, or null when unknown. */
export function quotaWindowKind(name) {
  const n = String(name || '').trim().toLowerCase();
  if (/^(5\s*hours?|5h|five[ _]hours?)$/.test(n)) return 'h5';
  if (/^(7\s*days?|7d|seven[ _]days?)$/.test(n)) return 'd7';
  if (/^(1\s*month|month|monthly|1m)$/.test(n)) return 'm1';
  if (/^(day|daily|1d)$/.test(n)) return 'd1';
  if (/^(week|weekly|1w)$/.test(n)) return 'w1';
  if (n === 'balance') return 'balance';
  if (n === 'allowance') return 'allowance';
  if (n === 'opus week' || n === 'seven_day_opus') return 'opus_week';
  if (n === 'sonnet week' || n === 'seven_day_sonnet') return 'sonnet_week';
  return null;
}

/**
 * Display label for one quota window, translated through *t*.
 *
 * @param {string} name  raw window name from the quota reading
 * @param {boolean} short  compact form for the list's narrow column
 * @param {(key: string) => string} t  active i18n translator
 */
export function quotaWindowLabel(name, short, t) {
  const kind = quotaWindowKind(name);
  if (!kind) return String(name || '');
  return t(`quota.window.${kind}${short ? '.short' : ''}`);
}

/** Bar colour class for one window: red when nearly spent, else by its kind. */
export function quotaBarClass(name, usedPercent) {
  if (usedPercent >= 90) return 'red';
  const kind = quotaWindowKind(name);
  if (kind === 'h5' || kind === 'balance') return 'green';
  if (kind === 'd7' || kind === 'w1' || kind === 'opus_week' || kind === 'sonnet_week') return 'gold';
  return 'blue';
}
