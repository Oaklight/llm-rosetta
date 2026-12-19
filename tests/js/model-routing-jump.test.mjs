/**
 * Model entries link to their routing board, tabs reset scroll, and grid
 * provider names carry the card's weight without bolding list rows.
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
const read = (rel) => readFileSync(join(ADMIN_DIR, rel), 'utf8');
const models = read('js/tabs/models.js');
const init = read('js/core/init.js');
const css = read('css/components.css');
const i18n = read('js/core/i18n.js');

test('a model entry opens its routing board', () => {
  assert.match(models, /function goToModelRouting\(name\)/);
  assert.match(models, /window\.goToTab\?\.\('routing'\)/);
  assert.match(models, /window\.loadRouting\?\.\(name\)/);
  assert.match(models, /onclick="goToModelRouting\(\$\{jsArg\(name\)\}\)"/);
  assert.match(models, /onclick="closeMenus\(\);goToModelRouting/);
  assert.match(models, /t\('btn\.viewRouting'\)/);
  assert.match(i18n, /'btn\.viewRouting':'View routing'/);
});

test('switching tabs returns the page to the top', () => {
  assert.match(
    init,
    /if \(id !== prevId && typeof window\.scrollTo === 'function'\) \{\s*window\.scrollTo\(0, 0\);/,
  );
});

test('provider grid names are heavier than list rows', () => {
  const grid = /\.provider-grid:not\(\.list-view\) \.pc-name\s*\{([^}]*)\}/.exec(css);
  const row = /(?:^|\n)\.pc-name\s*\{([^}]*)\}/.exec(css);
  assert.ok(grid && row);
  assert.match(grid[1], /font-weight:\s*600/);
  assert.match(row[1], /font-weight:\s*500/);
});
