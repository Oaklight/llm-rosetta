/**
 * The hoist switch's state for a provider's target format.
 *
 * A format whose wire has no inline system role cannot take a system message
 * in place, so the panel locks the switch on instead of offering a choice the
 * upstream answers by dropping the message.  A format that accepts the role
 * (Messages decides per model) keeps the switch editable.
 *
 * Run with `make test-js` (or `node --test tests/js/`).
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  hoistLocked,
  hoistControlState,
} from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/hoist-lock.js';

const GOOGLE = {
  name: 'google--google_generate',
  format: 'google_generate',
  hoist_system_messages: true,
  requires_system_hoist: true,
};
const OPENAI = {
  name: 'openai--open_responses',
  format: 'open_responses',
  hoist_system_messages: true,
  requires_system_hoist: false,
};

test('a format with no inline system role locks the switch', () => {
  assert.equal(hoistLocked(GOOGLE), true);
  assert.equal(hoistLocked(OPENAI), false);
  assert.equal(hoistLocked(null), false);
  assert.equal(hoistLocked(undefined), false);
  // Only the literal `true` locks: a payload without the key is editable.
  assert.equal(hoistLocked({ hoist_system_messages: true }), false);
});

test('a locked switch is checked and disabled even when off was stored', () => {
  const state = hoistControlState(GOOGLE, false);

  assert.deepEqual(state, { checked: true, disabled: true, locked: true });
});

test('an editable switch follows the stored value', () => {
  assert.deepEqual(hoistControlState(OPENAI, false), {
    checked: false,
    disabled: false,
    locked: false,
  });
  assert.deepEqual(hoistControlState(OPENAI, true), {
    checked: true,
    disabled: false,
    locked: false,
  });
});

test('an editable switch falls back to the shim default', () => {
  assert.equal(hoistControlState(OPENAI, undefined).checked, true);
  assert.equal(
    hoistControlState({ hoist_system_messages: false }, undefined).checked,
    false
  );
  assert.equal(hoistControlState(null, undefined).checked, true);
});
