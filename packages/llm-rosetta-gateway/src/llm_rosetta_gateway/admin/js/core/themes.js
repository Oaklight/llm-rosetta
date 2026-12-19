/**
 * themes.js — the admin theme registry, as the gateway injected it.
 *
 * The list of themes lives in `admin/themes.py` and reaches the page as a JSON
 * script tag (`#adminThemes`).  This module is the page's only reader of it, so
 * a new theme is a stylesheet plus a registry entry — not an edit here
 * (issue #1471).
 *
 * The pure helpers take the registry as an argument so the node tests can
 * exercise them without a DOM; the wrappers below read the injected one.
 */

const REGISTRY_ID = 'adminThemes';
const SHEET_ID = 'themeSheet';
const LEGACY_NAME = 'minimal';

// Compatibility fallback for a server whose injected registry predates the
// `swatch` field: keep the shipped schemes distinguishable until the gateway
// is restarted on the new registry.  The registry's own values win when set.
const FALLBACK_SWATCHES = {
  minimal: { light: '#171717', dark: '#c9ced6' },
  emerald: { light: '#34d59a', dark: '#2fbf93' },
  typesafe: { light: '#d45bb6', dark: '#df7f98' },
};

let _registry = null;

/**
 * Normalise the injected registry.
 *
 * @param {any} raw Parsed JSON (or anything else).
 * @returns {{default: string, themes: Array<{name: string, label: string, url: string}>}}
 */
export function parseRegistry(raw) {
  const themes = Array.isArray(raw && raw.themes)
    ? raw.themes
      .filter((theme) => theme && typeof theme.name === 'string' && theme.name)
      .map((theme) => {
        const item = {
          name: theme.name,
          label: typeof theme.label === 'string' && theme.label ? theme.label : theme.name,
          url: typeof theme.url === 'string' ? theme.url : '',
        };
        const sw = theme.swatch;
        if (sw && typeof sw === 'object'
          && typeof sw.light === 'string' && typeof sw.dark === 'string') {
          item.swatch = { light: sw.light, dark: sw.dark };
        } else if (FALLBACK_SWATCHES[theme.name]) {
          item.swatch = { ...FALLBACK_SWATCHES[theme.name] };
        }
        return item;
      })
    : [];
  const fallback = themes.length ? themes[0].name : '';
  const name = typeof (raw && raw.default) === 'string' ? raw.default : fallback;
  return { default: themes.some((theme) => theme.name === name) ? name : fallback, themes };
}

/** The injected registry, parsed once. */
export function registry() {
  if (_registry) return _registry;
  let raw = null;
  try {
    const el = typeof document !== 'undefined' && document.getElementById(REGISTRY_ID);
    if (el) raw = JSON.parse(el.textContent);
  } catch {
    // A malformed registry must not break the panel: the seed colours keep it
    // readable and `default` being empty leaves every setter a no-op.
    raw = null;
  }
  _registry = parseRegistry(raw);
  return _registry;
}

/** The theme the panel uses when nothing (valid) is stored. */
export function defaultThemeName() { return registry().default; }

/** Whether *name* is one of the injected themes. */
export function themeByName(name) {
  return registry().themes.find((theme) => theme.name === name) || null;
}

/**
 * A stored scheme name, or the default when the build no longer ships it.
 *
 * @param {{default: string, themes: Array<{name: string}>}} reg
 * @param {string|null} stored
 * @returns {string}
 */
export function resolveSchemeIn(reg, stored) {
  return reg.themes.some((theme) => theme.name === stored) ? stored : reg.default;
}

/** {@link resolveSchemeIn} against the injected registry. */
export function resolveScheme(stored) { return resolveSchemeIn(registry(), stored); }

/** The Settings picker's options, in registry order. */
export function schemeChoices() {
  return registry().themes.map((theme) => ({
    name: theme.name,
    label: theme.label,
    swatch: theme.swatch || null,
  }));
}

/**
 * The theme to fall back to after a load failure, or `null` when there is none
 * left to try.  The default is tried once; a default that fails too is not
 * re-requested, so a broken install cannot spin.
 *
 * @param {Set<string>} attempted Theme names already tried.
 * @param {string} defaultName
 * @returns {string|null}
 */
export function pickFallback(attempted, defaultName) {
  if (!defaultName) return null;
  return attempted && attempted.has(defaultName) ? null : defaultName;
}

/** Point the theme sheet at *name* (validated, falling back to the default). */
export function setThemeSheet(name) {
  const link = document.getElementById(SHEET_ID);
  const theme = themeByName(resolveScheme(name));
  if (!link || !theme) return;
  if (link.getAttribute('href') !== theme.url) link.setAttribute('href', theme.url);
}

/**
 * Keep the panel styled when a theme does not load.
 *
 * Two failures are possible: the request fails (`error`), or it answers with
 * something that is not CSS (`load` with `sheet === null`).  Both fall back to
 * the default once; the seed colours in the page keep it readable if even that
 * fails.
 */
export function installThemeFallback() {
  const link = document.getElementById(SHEET_ID);
  if (!link || link.dataset.fallbackWired) return;
  link.dataset.fallbackWired = '1';
  const attempted = new Set();
  const fallback = () => {
    const name = pickFallback(attempted, defaultThemeName());
    if (!name) return;
    attempted.add(name);
    const theme = themeByName(name);
    if (!theme || link.getAttribute('href') === theme.url) return;
    link.setAttribute('href', theme.url);
    document.documentElement.setAttribute('data-scheme', name);
  };
  link.addEventListener('error', fallback);
  link.addEventListener('load', () => {
    if (!link.sheet) fallback();
  });
}

/**
 * Fill the Settings picker from the registry.
 *
 * @param {HTMLSelectElement|null} select
 * @param {(name: string, label: string) => string} labelFor
 *   Translates a theme's label; return *label* unchanged when there is no
 *   translation, and the option keeps the registry's English label.
 */
export function populateSchemeSelect(select, labelFor) {
  if (!select || select.dataset.built) return;
  select.dataset.built = '1';
  select.textContent = '';
  for (const { name, label } of schemeChoices()) {
    const option = document.createElement('option');
    option.value = name;
    // Always carry the i18n key plus the registry label as fallback: a
    // language switch must retranslate an option even when the panel booted
    // in English and its first label matched the registry text.
    option.dataset.i18n = 'scheme.' + name;
    option.dataset.i18nFallback = label;
    option.textContent = labelFor ? labelFor(name, label) : label;
    select.appendChild(option);
  }
}

/** The legacy scheme name, for migrations that need a concrete default. */
export const legacySchemeName = LEGACY_NAME;


let _picker = null;

function _swatchVars(el, swatch) {
  if (!el || !el.style) return;
  if (swatch && typeof el.style.setProperty === 'function') {
    el.style.setProperty('--swatch-light', swatch.light);
    el.style.setProperty('--swatch-dark', swatch.dark);
  } else if (typeof el.style.removeProperty === 'function') {
    el.style.removeProperty('--swatch-light');
    el.style.removeProperty('--swatch-dark');
  }
}

/** Paint the custom scheme picker from the hidden select and registry. */
export function refreshSchemePicker() {
  if (!_picker) return;
  const { select, triggerSwatch, triggerLabel, menu, labelFor } = _picker;
  const name = resolveScheme(select.value);
  const theme = themeByName(name);
  const swatch = theme && theme.swatch ? theme.swatch : null;
  if (triggerSwatch && triggerSwatch.dataset) triggerSwatch.dataset.scheme = name;
  _swatchVars(triggerSwatch, swatch);
  if (triggerLabel) {
    const label = theme ? (labelFor ? labelFor(name, theme.label) : theme.label) : name;
    triggerLabel.textContent = label;
    triggerLabel.dataset.i18n = 'scheme.' + name;
    triggerLabel.dataset.i18nFallback = theme ? theme.label : name;
  }
  for (const item of menu.querySelectorAll('.scheme-option')) {
    const active = item.dataset.scheme === name;
    item.classList.toggle('active', active);
    item.setAttribute('aria-selected', String(active));
    const text = item.querySelector('.scheme-option-label');
    const option = registry().themes.find((theme) => theme.name === item.dataset.scheme);
    if (text && option) {
      text.dataset.i18n = 'scheme.' + option.name;
      text.dataset.i18nFallback = option.label;
      text.textContent = labelFor ? labelFor(option.name, option.label) : option.label;
    }
    const dot = item.querySelector('.scheme-swatch');
    if (dot && dot.dataset) dot.dataset.scheme = item.dataset.scheme;
    _swatchVars(dot, option ? option.swatch : null);
  }
}

/** Wire the custom scheme picker (swatch rows) over the hidden select. */
export function initSchemePicker(select, labelFor) {
  const root = document.getElementById('schemePicker');
  const trigger = document.getElementById('schemeTrigger');
  const menu = document.getElementById('schemeMenu');
  if (!select || !root || !trigger || !menu) return;
  const triggerSwatch = document.getElementById('schemeTriggerSwatch');
  const triggerLabel = document.getElementById('schemeTriggerLabel');
  _picker = { root, trigger, menu, triggerSwatch, triggerLabel, select, labelFor };
  menu.textContent = '';
  for (const { name, label, swatch } of schemeChoices()) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'menu-item scheme-option';
    btn.dataset.scheme = name;
    btn.setAttribute('role', 'option');
    const dot = document.createElement('span');
    dot.className = 'scheme-swatch';
    dot.dataset.scheme = name;
    _swatchVars(dot, swatch);
    const text = document.createElement('span');
    text.className = 'scheme-option-label';
    text.textContent = label;
    text.dataset.i18n = 'scheme.' + name;
    text.dataset.i18nFallback = label;
    btn.append(dot, text);
    btn.addEventListener('click', () => {
      select.value = name;
      select.dispatchEvent(new Event('change'));
      _closePicker();
    });
    menu.append(btn);
  }
  const close = () => _closePicker();
  trigger.addEventListener('click', (e) => {
    e.stopPropagation();
    const open = menu.classList.toggle('open');
    trigger.setAttribute('aria-expanded', String(open));
  });
  document.addEventListener('click', (e) => {
    if (!root.contains(e.target)) close();
  }, true);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape' && menu.classList.contains('open')) {
      close();
      trigger.focus();
    }
  });
  window.refreshSchemePicker = refreshSchemePicker;
  refreshSchemePicker();
}

function _closePicker() {
  if (!_picker) return;
  _picker.menu.classList.remove('open');
  _picker.trigger.setAttribute('aria-expanded', 'false');
}
