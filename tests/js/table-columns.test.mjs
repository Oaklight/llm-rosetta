/**
 * Every table's column count, and the header text at the columns the
 * stylesheet aligns by position.
 *
 * `components.css` right-aligns four tables' value columns.  Two of them by a
 * role class the renderer sets; two by `:nth-child(N)`, because those tables
 * are built from a fixed list of headers and nothing else identifies a column.
 * A positional rule fails silently: insert a column anywhere before the value
 * column and the numbers move left with no error, and the CSS still parses.
 *
 * This test pins what those indices land on.  Each entry is the table's tbody
 * id (the table element itself has no id for the four that a tab builds) and,
 * for the aligned columns, the header text — 1-based, the same numbers the
 * CSS comments carry.  Adding or removing a column reds the count assertion,
 * and renaming one reds the text assertion.
 *
 * The count check covers every table in the document, not only the aligned
 * ones: a new table has to be registered here, so the next positional rule
 * cannot be written against an index nobody measured.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const HTML = readFileSync(
  join(
    HERE,
    '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/admin.html',
  ),
  'utf8',
);

/** Marker → column count and the 1-based columns the CSS aligns.
    The marker is the table's own id, or its tbody's id for the four tables
    a tab builds without one. */
const COLUMNS = {
  // 5 = "Models", a count — `.pc-col-num` on the header and the cell.
  providerTable: { count: 7, aligned: { 5: 'Models' } },
  modelTable: { count: 4, aligned: {} },
  // 7–10 = "Requests", "Input", "Output", "Total" — `.key-*-cell`.
  keysTableEl: {
    count: 11,
    aligned: { 7: 'Requests', 8: 'Input', 9: 'Output', 10: 'Total' },
  },
  // 8 = "Tokens", 9 = "Duration", 10 = "Tok/s" — `.log-tokens`, `.log-duration`, `.log-tps-cell`.
  requestLogTable: { count: 10, aligned: { 8: 'Tokens', 9: 'Duration', 10: 'Tok/s' } },
  opsLogTableEl: { count: 5, aligned: {} },
  // 6 = "Duration" — `#logView-profiling thead th:nth-child(6)`.
  profilingResults: { count: 8, aligned: { 6: 'Duration' } },
  captureResults: { count: 7, aligned: {} },
  jobsTableEl: { count: 7, aligned: {} },
  dumpTableEl: { count: 8, aligned: {} },
  // 2–8 — `#tokenUsageModal … :nth-child(n+2)`; 1 = "Date" stays left.
  tokenUsageTable: {
    count: 8,
    aligned: {
      2: 'Requests',
      3: 'Input',
      4: 'Output',
      5: 'Cache↓',
      6: 'Cache↑',
      7: 'Reasoning',
      8: 'Total',
    },
  },
};

const ENTITIES = {
  '&rarr;': '→',
  '&larr;': '←',
  '&amp;': '&',
  '&lt;': '<',
  '&gt;': '>',
  '&nbsp;': ' ',
};

function headerText(cell) {
  return cell
    .replace(/<[^>]*>/g, '')
    .replace(/&[a-z]+;|&#\d+;/gi, (entity) => ENTITIES[entity] ?? entity)
    .replace(/\s+/g, ' ')
    .trim();
}

/** Every table in the document: marker, header texts, column count. */
function tables() {
  const found = [];
  const tablesRe = /<table\b[^>]*>([\s\S]*?)<\/table>/g;
  let match;
  while ((match = tablesRe.exec(HTML)) !== null) {
    const whole = match[0];
    const outer = whole.slice(0, whole.indexOf('>') + 1);
    const inner = match[1];
    const marker =
      /\bid="([^"]+)"/.exec(outer)?.[1] ??
      /<tbody\b[^>]*\bid="([^"]+)"/.exec(inner)?.[1];
    assert.ok(marker, `a table has neither an id nor an identifiable tbody`);
    const thead = /<thead\b[^>]*>([\s\S]*?)<\/thead>/.exec(inner)?.[1] ?? '';
    const headers = [...thead.matchAll(/<th\b[^>]*>([\s\S]*?)<\/th>/g)].map(
      (cell) => headerText(cell[1]),
    );
    found.push({ marker, headers });
  }
  return found;
}

test('every table in admin.html is registered here', () => {
  const markers = tables().map(({ marker }) => marker);
  assert.deepEqual(
    [...markers].sort(),
    Object.keys(COLUMNS).sort(),
    'a table was added or removed; register it and re-check the aligned indices',
  );
});

test('each table has the column count the stylesheet assumes', () => {
  for (const { marker, headers } of tables()) {
    assert.equal(
      headers.length,
      COLUMNS[marker].count,
      `${marker}: a column was added or removed, so every positional rule after it moved`,
    );
  }
});

test('each right-aligned column is still the one it was measured on', () => {
  for (const { marker, headers } of tables()) {
    for (const [column, text] of Object.entries(COLUMNS[marker].aligned)) {
      assert.equal(
        headers[Number(column) - 1],
        text,
        `${marker}, column ${column}: the alignment rule now lands on a different header`,
      );
    }
  }
});


test('semantic alignment classes are used instead of positional column rules', () => {
  const CSS = readFileSync(
    join(
      HERE,
      '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/css/components.css',
    ),
    'utf8',
  );
  assert.doesNotMatch(CSS, /#logView-profiling thead th:nth-child\(6\)/);
  assert.doesNotMatch(CSS, /#tokenUsageModal thead th:nth-child\(n\+2\)/);
  for (const cls of ['.col-center', '.col-num', '.col-actions', '.col-check']) {
    assert.match(CSS, new RegExp(cls.replace('.', '\\.') + '\\s*\\{'));
  }
  const byMarker = Object.fromEntries(tables().map((t) => [t.marker, t]));
  const html = HTML;
  const tableHtml = (marker) => {
    for (const m of html.matchAll(/<table\b[^>]*>[\s\S]*?<\/table>/g)) {
      if (m[0].includes(`id="${marker}"`)) return m[0];
    }
    return '';
  };
  assert.match(tableHtml('requestLogTable'), /id="thLogStatus" class="col-center"/);
  assert.match(tableHtml('requestLogTable'), /id="thLogTokens" class="col-num"/);
  assert.match(tableHtml('opsLogTableEl'), /id="thOpsEvent" class="col-center"/);
  assert.match(tableHtml('keysTableEl'), /class="[^"]*col-num[^"]*" id="keySortTotal"/);
  assert.match(tableHtml('modelTable'), /class="[^"]*col-actions[^"]*"[^>]*id="sortEnabled"/);
  assert.match(tableHtml('dumpTableEl'), /id="dumpThActions" class="col-actions"/);
  assert.ok(byMarker.providerTable);
});


test('the jobs progress cell stacks the bar and its count as two centred lines', () => {
  const read = (rel) => readFileSync(
    join(HERE, '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin', rel),
    'utf8',
  );
  const jobs = read('js/tabs/jobs.js');
  const css = read('css/components.css');
  assert.match(jobs, /<div class="job-progress-cell"><div class="job-progress">/);
  assert.match(css, /\.job-progress-cell \{[^}]*flex-direction: column;[^}]*align-items: center;/s);
  assert.match(css, /\.job-progress \{[^}]*width: 100%;/s);
  assert.match(css, /\.job-progress-text \{[^}]*white-space: nowrap;/s);
});
