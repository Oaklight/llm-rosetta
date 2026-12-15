/**
 * The optimistic switch queue.
 *
 * A switch flips in the browser before the handler runs.  The queue must keep
 * that instant feedback, write only the final state of a burst, and never run
 * two writes for one key at once.  These tests use short delays so the
 * coalescing window does not slow the suite.
 */

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { optimisticToggle } from '../../packages/llm-rosetta-gateway/src/llm_rosetta_gateway/admin/js/core/optimistic-toggle.js';

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
let seq = 0;
const key = () => `test:${++seq}`;

test('a burst of flips writes only its final state', async () => {
  const writes = [];
  const applied = [];
  const options = {
    confirmed: true,
    delay: 5,
    write: async (value) => { writes.push(value); return value; },
    apply: (value) => applied.push(value),
  };
  const k = key();
  optimisticToggle(k, false, options);
  optimisticToggle(k, true, options);
  optimisticToggle(k, false, options);
  assert.deepEqual(applied, [false, true, false], 'every click paints at once');
  await sleep(30);
  assert.deepEqual(writes, [false]);
  assert.equal(applied.at(-1), false);
});

test('a flip during an in-flight write is sent once after it settles', async () => {
  const writes = [];
  let release;
  const first = new Promise((resolve) => { release = resolve; });
  const options = {
    confirmed: true,
    delay: 1,
    write: (value) => {
      writes.push(value);
      return writes.length === 1 ? first : Promise.resolve(value);
    },
  };
  const k = key();
  optimisticToggle(k, false, options);
  await sleep(10);
  assert.deepEqual(writes, [false], 'the first write is in flight');
  optimisticToggle(k, true, options);
  release(false);
  await sleep(20);
  assert.deepEqual(writes, [false, true], 'the newer target is written next');
});

test('a burst that returns to the confirmed state writes nothing', async () => {
  const writes = [];
  const options = {
    confirmed: true,
    delay: 5,
    write: async (value) => { writes.push(value); return value; },
  };
  const k = key();
  optimisticToggle(k, false, options);
  // The caller's model is already optimistic here; passing it back must not
  // make the queue forget what the server last confirmed.
  optimisticToggle(k, true, { ...options, confirmed: false });
  await sleep(30);
  assert.deepEqual(writes, []);
});

test('a refusal rolls the control back to the confirmed state', async () => {
  const applied = [];
  let failure;
  const k = key();
  optimisticToggle(k, false, {
    confirmed: true,
    delay: 1,
    write: async () => { throw new Error('still referenced'); },
    apply: (value) => applied.push(value),
    fail: (error) => { failure = error; },
  });
  await sleep(20);
  assert.deepEqual(applied, [false, true], 'the click paints, the refusal restores');
  assert.equal(failure.message, 'still referenced');
});

test('the server value wins when it differs from the requested one', async () => {
  const applied = [];
  const k = key();
  optimisticToggle(k, true, {
    confirmed: false,
    delay: 1,
    write: async () => false,
    apply: (value) => applied.push(value),
  });
  await sleep(20);
  assert.deepEqual(applied, [true, false], 'the authoritative value repaints the control');
});
