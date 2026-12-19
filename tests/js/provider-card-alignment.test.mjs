/**
 * The grid card's switch shares the provider-name row, and print rows center
 * logo and label on the same line.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN_DIR = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const providers = readFileSync(join(ADMIN_DIR, 'js/tabs/providers.js'), 'utf8');
const css = readFileSync(join(ADMIN_DIR, 'css/components.css'), 'utf8');

test('the card head contains the provider switch', () => {
  assert.match(
    providers,
    /<div class="pc-head">\s*<div class="pc-name"[\s\S]*?<\/div>\s*\$\{p\.toggleHtml\}\s*<\/div>/,
  );
  assert.doesNotMatch(
    providers,
    /<\/div>\s*\$\{p\.toggleHtml\}\s*\n\s*<div class="pc-validation-warning"/,
  );
  assert.doesNotMatch(css, /\.provider-card > \.pc-toggle\s*\{/);
});

test('provider names center logos and use the same line box', () => {
  const name = /(?:^|\n)\.pc-name\s*\{([^}]*)\}/.exec(css);
  const logo = /(?:^|\n)\.pc-logo\s*\{([^}]*)\}/.exec(css);
  const toggle = /(?:^|\n)\.toggle\s*\{([^}]*)\}/.exec(css);
  assert.ok(name && logo && toggle);
  assert.match(name[1], /align-items:\s*center/);
  assert.match(name[1], /line-height:\s*1\.2/);
  assert.match(logo[1], /display:\s*block/);
  assert.match(logo[1], /object-fit:\s*contain/);
  assert.match(toggle[1], /vertical-align:\s*middle/);
});
