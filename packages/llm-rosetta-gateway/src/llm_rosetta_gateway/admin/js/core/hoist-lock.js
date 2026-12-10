/**
 * hoist-lock.js — the hoist switch's state for a provider's target format.
 *
 * Some wires (Google generateContent and interactions) have no inline
 * `system` role: only a top-level `system_instruction` carries system text, so
 * a system message left in place is dropped.  Hoisting is then the only
 * lossless representation, and the provider panel shows the switch locked on
 * rather than offering a choice the upstream cannot honour.
 *
 * The fact comes from the format catalog (`requires_system_hoist`), carried
 * per shim in the config payload, so a bare base format and its vendor shims
 * answer the same way.
 */

/**
 * Whether the target format forces hoisting.
 *
 * @param {object|null|undefined} shim Shim entry from the config payload.
 * @returns {boolean}
 */
export function hoistLocked(shim) {
  return !!shim && shim.requires_system_hoist === true;
}

/**
 * Resolve the hoist switch's checked/disabled state.
 *
 * A locked switch is always checked: the stored value cannot change the
 * upstream's behaviour, and saving it as false would only hide the hoist.
 *
 * @param {object|null|undefined} shim Shim entry from the config payload.
 * @param {boolean|undefined} stored The provider's saved
 *   `hoist_system_messages`, or `undefined` when it has none.
 * @returns {{checked: boolean, disabled: boolean, locked: boolean}}
 */
export function hoistControlState(shim, stored) {
  if (hoistLocked(shim)) return { checked: true, disabled: true, locked: true };
  const fallback = !(shim && shim.hoist_system_messages === false);
  const checked = stored === undefined ? fallback : !!stored;
  return { checked, disabled: false, locked: false };
}
