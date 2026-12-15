/**
 * Blocked switches say why, and the used-by hover survives the pointer.
 *
 * A shim format or extension whose shims a configured provider still names
 * is intentionally disabled.  The control must look disabled, and its
 * tooltip must say that it is still referenced instead of only showing the
 * raw count.  The used-by popover must also be reachable: the pointer crosses
 * a gap between the summary and the panel, and the panel may overlap the
 * fixed DB footer.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const CSS = readFileSync(join(ADMIN, 'css/components.css'), 'utf8');
const SHIMS = readFileSync(join(ADMIN, 'js/tabs/shims-page.js'), 'utf8');
const EXTENSIONS = readFileSync(join(ADMIN, 'js/tabs/extensions-page.js'), 'utf8');

test('a disabled switch is dimmed and shows a not-allowed cursor', () => {
  const rule = CSS.match(/\.toggle input:disabled\s*\+\s*\.slider\s*\{([^}]*)\}/);
  assert.ok(rule, 'the disabled switch rule exists');
  assert.match(rule[1], /opacity:\s*\.45/);
  assert.match(rule[1], /cursor:\s*not-allowed/);
});

test('the used-by popover stays reachable and above the footer', () => {
  const popover = CSS.match(/\.used-by-popover\s*\{([^}]*)\}/);
  assert.ok(popover, 'the used-by popover rule exists');
  assert.match(popover[1], /z-index:\s*60/);
  assert.match(popover[1], /top:\s*100%/);
  const host = CSS.match(/\.used-by\s*\{([^}]*)\}/);
  assert.ok(host, 'the used-by host rule exists');
  assert.match(host[1], /padding-bottom:\s*6px/);
  assert.match(host[1], /margin-bottom:\s*-6px/);
});

test('blocked switches name the provider reference in their tooltip', () => {
  assert.match(
    SHIMS,
    /t\('usedBy\.blockedHint',\s*\{\s*detail:\s*usedByText\(shim\.used_by\)\s*\}\)/,
  );
  assert.match(
    SHIMS,
    /t\('usedBy\.blockedHint',\s*\{\s*detail:\s*usedByText\(rows\.flatMap/,
  );
  assert.match(
    EXTENSIONS,
    /t\('usedBy\.blockedHint',\s*\{\s*detail:\s*usedByText\(usedValues\)\s*\}\)/,
  );
});
