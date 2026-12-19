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

test('providers can set and save a dark-mode logo', () => {
  assert.match(HTML, /id="provLogoDark"/);
  assert.match(HTML, /id="logoPickerDarkTrigger"/);
  assert.match(INIT, /initLogoPicker\('logoPickerDark', 'provLogoDark'\)/);
  assert.match(PROVIDERS, /setLogoPickerValue\([\s\S]{0,200}'logoPickerDark'\)/);
  assert.match(PROVIDERS, /body\.logo_dark = getLogoPickerValue\('logoPickerDark'\)/);
  assert.match(PICKER, /initLogoPicker\(prefix = 'logoPicker', hiddenId = 'provLogo'\)/);
  assert.match(I18N, /'label\.logoDark':'Dark-mode logo'/);
  assert.match(I18N, /'label\.logoDark':'深色模式 Logo'/);
});

test('provider, shim and group dark logos resolve with light fallback', () => {
  assert.match(read('js/tabs/models.js'), /logo_dark: cfg\.logo_dark/);
  assert.match(PROVIDERS, /const logoDark = cfg\.logo_dark \|\| shimLight\.logo_dark/);
  assert.match(read('js/core/shim-tree.js'), /root\.logo_dark = s\.logo_dark/);
});
