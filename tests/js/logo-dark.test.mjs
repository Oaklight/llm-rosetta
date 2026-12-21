import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  here,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');
const LOGO = read('js/components/provider-logo.js');
const PROVIDERS = read('js/tabs/providers.js');
const HTML = read('admin.html');
const CSS = read('css/components.css');
const I18N = read('js/core/i18n.js');
const INIT = read('js/core/init.js');
const PICKER = read('js/components/logo-picker.js');

test('logo markup renders both mode variants and swaps them on mode change', () => {
  assert.match(LOGO, /data-logo-light=/);
  assert.match(LOGO, /data-logo-dark=/);
  assert.match(LOGO, /refreshLogoVariants/);
  assert.match(LOGO, /getAttribute\('data-mode'\) === 'dark'/);
  assert.match(read('js/core/utils.js'), /refreshLogoVariants\?\.\(\)/);
});

test('the contrast chip is added only for low-contrast logos, not blanket dark mode', () => {
  assert.match(LOGO, /classifyProviderLogo/);
  assert.match(LOGO, /logo-on-chip-light/);
  assert.match(LOGO, /logo-on-chip-dark/);
  assert.match(CSS, /\.logo-on-chip-light\s*\{/);
  assert.match(CSS, /\.logo-on-chip-dark\s*\{/);
  assert.doesNotMatch(
    CSS,
    /\[data-mode="dark"\] \.pc-logo:not\(\.pc-logo-empty\)/,
    'dark mode no longer puts every logo on a white chip',
  );
});

test('the provider editor has no dark-logo box but preserves a stored value', () => {
  assert.match(HTML, /id="provLogoDark" type="hidden"/);
  assert.doesNotMatch(HTML, /id="logoPickerDarkTrigger"/);
  assert.doesNotMatch(HTML, /data-i18n="label\.logoDark"/);
  assert.doesNotMatch(INIT, /initLogoPicker\('logoPickerDark'/);
  assert.match(PROVIDERS, /logoDarkInput\.value = \(provCfg && provCfg\.logo_dark\)/);
  assert.match(PROVIDERS, /body\.logo_dark = document\.getElementById\('provLogoDark'\)\?\.value \|\| ''/);
  assert.match(PICKER, /initLogoPicker\(prefix = 'logoPicker', hiddenId = 'provLogo'\)/);
});

test('provider, shim and group dark logos resolve with light fallback', () => {
  assert.match(read('js/tabs/models.js'), /logo_dark: cfg\.logo_dark/);
  assert.match(PROVIDERS, /const logoDark = cfg\.logo_dark \|\| shimLight\.logo_dark/);
  assert.match(read('js/core/shim-tree.js'), /root\.logo_dark = s\.logo_dark/);
});

test('a provider with no stored logo falls back to its preset shim logo', () => {
  // A provider entry can name only a bare format on a typed face (no face
  // shim). Its preset still names the shim it was created from, so the shim's
  // logo is the fallback when the entry stores no logo of its own.
  const MODELS = read('js/tabs/models.js');
  assert.match(MODELS, /shimOf\(cfg\.preset\)/);
  assert.match(MODELS, /presetShim\.logo/);
  assert.match(MODELS, /presetShim\.logo_dark/);
  assert.match(PROVIDERS, /shimLogo\[cfg\.preset\]/);
});
