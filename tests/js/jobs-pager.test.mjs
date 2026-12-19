/**
 * The background job board pages both its Ops and Requests tables through
 * the server: the URL carries limit/offset/category/status, the pager uses the
 * server's filtered total, and changing category or filter returns to page 1.
 */

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const ADMIN = join(
  HERE,
  '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin',
);
const read = (rel) => readFileSync(join(ADMIN, rel), 'utf8');

const HTML = read('admin.html');
const JOBS = read('js/tabs/jobs.js');
const STATE = read('js/core/state.js');

function bodyOf(text, signature) {
  const start = text.indexOf(signature);
  assert.notEqual(start, -1, `${signature} exists`);
  const end = text.indexOf('\n}\n', start);
  assert.notEqual(end, -1, `${signature} closes at the top level`);
  return text.slice(start, end);
}

test('the jobs board has a pager in both categories', () => {
  for (const id of [
    'jobsPager', 'jobsPrevPage', 'jobsNextPage', 'jobsPageInfo',
    'jobsPageJump', 'jobsPageGo', 'jobsPageSize',
  ]) {
    assert.match(HTML, new RegExp(`id="${id}"`), `${id} exists`);
  }
  assert.match(HTML, /onchange="onJobsPageSizeChange\(\)"/);
  assert.match(STATE, /jobsOffset:\s*0/);
  assert.match(STATE, /jobsPageSize:\s*JOBS_PAGE_SIZE/);
  assert.match(STATE, /jobsTotal:\s*0/);
});

test('loadJobs sends server-side paging and filter parameters', () => {
  const load = bodyOf(JOBS, 'export async function loadJobs()');
  assert.match(load, /limit=\$\{limit\}&offset=\$\{S\.jobsOffset \|\| 0\}/);
  assert.match(load, /category=\$\{encodeURIComponent\(category\)\}/);
  assert.match(load, /filter === 'active'\) url \+= '&status=queued,running'/);
  assert.match(load, /filter === 'failed'\) url \+= '&status=failed'/);
  assert.match(load, /S\.jobsOffset = Math\.max/);
});

test('the jobs pager uses the shared pager and resets on view changes', () => {
  assert.match(JOBS, /import \{ createPager \} from '\.\.\/core\/pager\.js';/);
  const pager = bodyOf(JOBS, 'function _ensureJobsPager()');
  assert.match(pager, /prev: 'jobsPrevPage'/);
  assert.match(pager, /next: 'jobsNextPage'/);
  assert.match(pager, /info: 'jobsPageInfo'/);
  assert.match(pager, /jump: 'jobsPageJump'/);
  assert.match(pager, /go: 'jobsPageGo'/);
  assert.match(pager, /onLoad: \(\) => loadJobs\(\)/);
  assert.match(bodyOf(JOBS, 'export function setJobsFilter('), /S\.jobsOffset = 0/);
  assert.match(bodyOf(JOBS, 'export function setJobsCategory('), /S\.jobsOffset = 0/);
  const render = bodyOf(JOBS, 'export function renderJobs(');
  assert.match(render, /S\.jobsTotal = Number\.isFinite\(total\)/);
  assert.match(render, /_syncJobsPager\(\)/);
  const size = bodyOf(JOBS, 'function onJobsPageSizeChange()');
  assert.match(size, /S\.jobsPageSize = value/);
  assert.match(size, /S\.jobsOffset = 0/);
  assert.match(JOBS, /Object\.assign\(window, \{[^}]*onJobsPageSizeChange/);
});
