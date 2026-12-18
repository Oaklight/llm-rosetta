/**
 * The stacked toolbars never wrap their rows.
 *
 * `.toolbar` is a wrapping flex container.  With `.is-stacked` it becomes a
 * column, and its `.mt-row` children are themselves wrapping flex rows.  In
 * Firefox, a column-wrap toolbar sizes each labelled row as if its facet
 * label wrapped onto a second line: 53px instead of 28px (28 control + 8
 * row-gap + 17 label line), while still drawing the items on one centred
 * line.  Chromium keeps the row at 28px, so the same page looked loose in
 * Firefox and tight in Chromium.  The rows wrap their own children; the
 * stacked container must set `flex-wrap: nowrap`.
 */

import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const CSS_DIR = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/css',
);
const SHEETS = readdirSync(CSS_DIR)
  .filter((name) => name.endsWith('.css'))
  .map((name) => ({ name, text: readFileSync(join(CSS_DIR, name), 'utf8') }));
const components = SHEETS.find((sheet) => sheet.name === 'components.css');

function ruleFor(sheet, selectorPattern) {
  const text = sheet.text.replace(/\/\*[\s\S]*?\*\//g, '');
  for (const match of text.matchAll(/([^{}]+)\{([^}]*)\}/g)) {
    if (selectorPattern.test(match[1].trim())) return match[2];
  }
  return null;
}

test('a stacked toolbar does not wrap its rows', () => {
  for (const sheet of SHEETS) {
    const rule = ruleFor(sheet, /^\.toolbar\.is-stacked$/);
    if (!rule) continue;
    assert.match(
      rule,
      /flex-wrap:\s*nowrap/,
      `${sheet.name}: a column-wrap toolbar inflates every labelled .mt-row in Firefox`,
    );
  }
  const rule = ruleFor(components, /^\.toolbar\.is-stacked$/);
  assert.ok(rule, 'components.css still defines .toolbar.is-stacked');
  assert.match(rule, /flex-wrap:\s*nowrap/);
});

test('the facet label pins its line-height', () => {
  const label = ruleFor(components, /^\.facet-label$/);
  assert.ok(label, 'components.css still defines .facet-label');
  assert.match(
    label,
    /line-height:\s*1\.2/,
    'line-height: normal follows the CJK fallback font and differs between Firefox and Chromium',
  );
});

test('plain toolbars and rows still wrap', () => {
  const toolbar = ruleFor(components, /^\.toolbar$/);
  assert.ok(toolbar, 'components.css still defines .toolbar');
  assert.match(toolbar, /flex-wrap:\s*wrap/, 'the unstacked toolbar still wraps');
  const row = ruleFor(components, /^\.mt-row$/);
  assert.ok(row, 'components.css still defines .mt-row');
  assert.match(row, /flex-wrap:\s*wrap/, 'a row still wraps its chips on a narrow screen');
});
