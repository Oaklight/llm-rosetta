/**
 * Every confirmation uses the panel's own dialog, never the browser's.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(here, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin');
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');

function jsFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const path = join(dir, entry);
    if (statSync(path).isDirectory()) out.push(...jsFiles(path));
    else if (entry.endsWith('.js')) out.push(path);
  }
  return out;
}

test('no admin script calls the browser confirm()', () => {
  const offenders = [];
  for (const file of jsFiles(join(ADMIN, 'js'))) {
    const src = readFileSync(file, 'utf8')
      .replace(/\/\*[\s\S]*?\*\//g, '')
      .replace(/\/\/[^\n]*/g, '');
    if (/(?<![\w.])confirm\s*\(|window\.confirm\s*\(/.test(src)) offenders.push(file);
  }
  assert.deepEqual(offenders, []);
});

test('the shared confirmation dialog markup and helper exist', () => {
  const html = read('admin.html');
  const utils = read('js/core/utils.js');
  assert.match(html, /<div class="modal-overlay" id="confirmDialogModal">/);
  assert.match(html, /id="confirmDialogMessage"/);
  assert.match(html, /id="confirmDialogOk"/);
  assert.match(html, /id="confirmDialogCancel"/);
  assert.match(utils, /function confirmDialog\(/);
  assert.match(utils, /openModal\('confirmDialogModal', \{ onClose:/);
  assert.match(utils, /if \(onClose\) onClose\(\);/);
  for (const rel of [
    'js/tabs/models.js', 'js/tabs/providers.js', 'js/tabs/keys.js',
    'js/tabs/dashboard.js', 'js/core/updates.js',
  ]) {
    assert.match(read(rel), /await confirmDialog\(/, `${rel} uses the shared dialog`);
  }
});

test('a dialog opened over another dialog paints above it', () => {
  const utils = read('js/core/utils.js');
  assert.match(utils, /function _raiseOverlay\(overlay\)/);
  assert.match(utils, /document\.querySelectorAll\('\.modal-overlay\.open'\)/);
  assert.match(utils, /overlay\.style\.zIndex = String\(top \+ 1\)/);
  const open = utils.slice(utils.indexOf('function openModal('));
  assert.match(open, /overlay\.classList\.add\('open'\);\s*_raiseOverlay\(overlay\);/,
    'openModal raises a dialog above every open overlay');
});
