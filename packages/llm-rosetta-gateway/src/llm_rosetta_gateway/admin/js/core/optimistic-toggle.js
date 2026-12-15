/**
 * optimistic-toggle.js — latest-wins persistence for a boolean switch.
 *
 * A switch is answered by the browser before any handler runs, so the panel
 * must not hold the interaction hostage to the write.  This queue keeps the
 * UI instant and still writes the final state once: a burst of flips per key
 * is coalesced, and at most one request per key is in flight.  A flip that
 * lands while a request is running is sent after that request settles.
 *
 * The caller paints the control immediately and passes:
 *
 * - ``confirmed`` — the state last known to the server;
 * - ``write(desired)`` — one idempotent write that resolves to the
 *   authoritative boolean (not a toggle endpoint);
 * - ``apply(value)`` — repaint the control from an authoritative value;
 * - ``fail(error)`` — show the refusal after the control has been rolled
 *   back to ``confirmed``;
 * - ``done(value)`` — optional success notice, only when the burst settles.
 *
 * The delay exists to absorb a rapid burst; the first write still starts
 * after it, not on a round trip.
 */

const QUEUES = new Map();

const _later = (fn, delay) => (delay > 0 ? setTimeout(fn, delay) : setTimeout(fn, 0));

/**
 * Record the desired state of one switch and schedule its write.
 *
 * @param {string} key stable identity of the switch (e.g. ``shim:<name>``)
 * @param {boolean} desired state the operator just chose
 * @param {object} options see the module docstring
 */
export function optimisticToggle(key, desired, options) {
  const {
    confirmed, write, apply, fail, done, delay = 180,
  } = options;
  let state = QUEUES.get(key);
  if (!state) {
    state = {
      confirmed: typeof confirmed === 'boolean' ? confirmed : !desired,
      desired,
      timer: null,
      running: false,
    };
    QUEUES.set(key, state);
  } else {
    // ``confirmed`` is the server state that predates this interaction.  A
    // later click passes the optimistically painted value, which must not
    // overwrite the last confirmed one.
    state.desired = desired;
  }
  state.write = write;
  state.apply = apply;
  state.fail = fail;
  state.done = done;
  apply?.(desired);
  if (state.timer) clearTimeout(state.timer);
  state.timer = _later(() => {
    state.timer = null;
    _drain(key);
  }, delay);
}

/** Send the latest desired value when nothing for this key is in flight. */
async function _drain(key) {
  const state = QUEUES.get(key);
  if (!state || state.running || state.desired === state.confirmed) return;
  state.running = true;
  const sent = state.desired;
  try {
    const answer = await state.write(sent);
    const value = typeof answer === 'boolean' ? answer : sent;
    state.confirmed = value;
    if (state.desired === sent) {
      // No flip landed while the request was in flight: the server is the
      // final word, even when it refused to reach ``sent`` (an auto-disabled
      // provider, say).
      state.desired = value;
      state.apply?.(value);
      state.done?.(value);
    }
  } catch (error) {
    state.desired = state.confirmed;
    state.apply?.(state.confirmed);
    state.fail?.(error);
  } finally {
    state.running = false;
    if (state.desired !== state.confirmed && !state.timer) {
      state.timer = _later(() => {
        state.timer = null;
        _drain(key);
      }, 0);
    }
  }
}
