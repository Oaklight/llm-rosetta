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
const source = readFileSync(join(ADMIN, 'js/tabs/providers.js'), 'utf8');
const html = readFileSync(join(ADMIN, 'admin.html'), 'utf8');
const css = readFileSync(join(ADMIN, 'css/base.css'), 'utf8')
  + readFileSync(join(ADMIN, 'css/components.css'), 'utf8');
const opsLog = readFileSync(join(ADMIN, 'js/tabs/ops-log.js'), 'utf8');
const i18n = readFileSync(join(ADMIN, 'js/core/i18n.js'), 'utf8');

test('env-var key references are placeholders, not hidden values', () => {
  assert.match(source, /function _isEnvKeyPlaceholder\(/);
  assert.doesNotMatch(
    source,
    /keyInput\.value\s*=\s*'\$\{'\s*\+\s*(?:s|shim)\.default_api_key_env/,
    'a shim default env var must not be written as an input value',
  );
  assert.match(source, /keyInput\.placeholder = storedEnvKey \? apiKey\.trim\(\)/);
  assert.match(source, /keyInput\.placeholder = rawKey\.trim\(\)/);
});

test('a shim default env var still passes save validation without a key', () => {
  assert.match(source, /const envDefaultKey = !!\(shimSel && shimSel\.default_api_key_env\)/);
  assert.match(source, /!apiKey && !storedKey && !keylessShim && !envDefaultKey/);
});

test('hidden key values cannot be selected or copied from the input', () => {
  assert.match(html, /id="provApiKey"[^>]*class="key-input"/);
  assert.match(html, /id="provApiKey"[\s\S]{0,300}oncopy="return this\.type !== 'password'"/);
  assert.match(source, /class="key-input"[^>]*oncopy="return this\.type !== 'password'"/);
  assert.match(css, /--mono-key:/);
  assert.match(css, /\.key-input\[type="password"\][\s\S]{0,120}user-select:\s*none/);
});

test('copying a saved provider key records a credential access', () => {
  const copy = source.slice(source.indexOf('async function copyModalKey()'));
  assert.match(copy, /\/key\/copy`/);
  assert.match(copy, /api\.post\(/);
});

test('credential access has an ops-log label in both languages', () => {
  assert.match(opsLog, /credential_access:\s*'event\.credentialAccess'/);
  assert.match(i18n, /'event\.credentialAccess':'Credential Access'/);
  assert.match(i18n, /'event\.credentialAccess':'凭据访问'/);
});
