/**
 * Sidebar navigation groups by task and keeps provider-related icons distinct.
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
const admin = readFileSync(join(ADMIN_DIR, 'admin.html'), 'utf8');
const i18n = readFileSync(join(ADMIN_DIR, 'js/core/i18n.js'), 'utf8');

test('the sidebar order puts the daily routing work first', () => {
  const tabs = [...admin.matchAll(/id="tabBtn-([a-z]+)"/g)].map((m) => m[1]);
  assert.deepEqual(tabs, [
    'dashboard',
    'models',
    'routing',
    'providers',
    'shims',
    'extensions',
    'observability',
    'jobs',
    'keys',
    'settings',
  ]);
  assert.match(admin, /data-i18n="nav\.group\.routing"/);
  assert.match(admin, /data-i18n="nav\.group\.providers"/);
  assert.match(admin, /data-i18n="nav\.group\.operations"/);
  assert.match(admin, /data-i18n="nav\.group\.access"/);
});

test('Observability and Jobs have distinct filled icons', () => {
  const obs = admin.slice(
    admin.indexOf('id="tabBtn-observability"'),
    admin.indexOf('id="tabBtn-jobs"'),
  );
  const jobs = admin.slice(
    admin.indexOf('id="tabBtn-jobs"'),
    admin.indexOf('id="tabBtn-keys"'),
  );
  assert.match(obs, /<circle[^>]*fill="currentColor"/);
  assert.doesNotMatch(obs, /M8 6h13/);
  assert.match(jobs, /<circle/);
  assert.match(jobs, /<path[^>]*fill="currentColor"/);
  assert.doesNotMatch(jobs, /<rect/);
});

test('Chinese provider wording is 提供方, never 服务方 or 服务商', () => {
  assert.ok(!i18n.includes('服务方'));
  assert.ok(!i18n.includes('服务商'));
  assert.ok(!i18n.includes('\\u670d\\u52a1\\u65b9'));
  assert.ok(i18n.includes('\u63d0\u4f9b\u65b9'));
});
