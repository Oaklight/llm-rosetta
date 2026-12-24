/**
 * vendor-registration.js — the vendor group registration dialog's rules.
 *
 * A vendor registers in one of two peer modes: a **provider group** (one
 * credential, every channel the vendor declares, models bound to their
 * measured channel) or a **single provider** (one concrete wire format, not
 * grouped).  This module holds the DOM-free part — which vendors are
 * selectable, what the request body is, and how the result reads — so the
 * dialog's call sites and the node test share one rule.
 */

/** The registration modes, in the order the switch shows them. */
export const MODES = ['group', 'single'];

/** Normalize a mode; anything unknown is the group mode, the default. */
export function registrationMode(mode) {
  return mode === 'single' ? 'single' : 'group';
}

/**
 * The vendors a dialog may offer: every preset whose channels are installed.
 *
 * An unavailable preset is still listed, disabled, with the missing shims, so
 * the operator learns that the extension is not installed rather than seeing
 * a vendor silently missing.
 *
 * @param {Array<{vendor: string, label?: string, available?: boolean,
 *   channels?: Array<{shim: string, available?: boolean}>}>} presets
 */
export function vendorOptions(presets) {
  return (presets || [])
    .map((preset) => {
      const missing = (preset.channels || [])
        .filter((channel) => channel.available === false)
        .map((channel) => channel.shim);
      const available = preset.available !== false && missing.length === 0;
      return {
        vendor: preset.vendor,
        label: preset.label || preset.vendor,
        available,
        missing,
        disabled: !available,
      };
    })
    .sort((a, b) => a.vendor.localeCompare(b.vendor));
}

/** The channel a select shows: the current one when the preset still offers
 * it, else the preset's default.  A channel change must not snap back. */
export function pickChannel(preset, current) {
  const channels = (preset && preset.channels) || [];
  if (current && channels.some((c) => c.id === current && c.available !== false)) {
    return current;
  }
  return (preset && preset.default_channel) || '';
}

/** The preset a select value names, or null. */
export function selectedPreset(presets, vendor) {
  return (presets || []).find((preset) => preset.vendor === vendor) || null;
}

/**
 * Build the registration body from the dialog's fields.
 *
 * Only what the operator typed is sent: an empty credential or email is
 * omitted so the server keeps whatever it would otherwise derive.  A single
 * registration names the chosen channel; a group registration carries no
 * channel list and takes every declared channel.
 *
 * @param {Object} form
 * @param {'group'|'single'} form.mode
 * @param {string} [form.channel] single mode's channel id
 * @param {string} [form.name] single mode's provider id
 * @param {string} [form.label] optional group title
 * @param {string} [form.apiKey]
 * @param {Object<string,string>} [form.authFields]
 * @param {boolean} [form.discover]
 */
export function registrationPayload(form) {
  const mode = registrationMode(form && form.mode);
  const body = { mode };
  if (mode === 'single') {
    if (form.channel) body.channel = form.channel;
    if (form.name) body.name = form.name;
  } else if (form.label) {
    body.label = form.label;
  }
  if (form.apiKey) body.api_key = form.apiKey;
  const fields = Object.fromEntries(
    Object.entries(form.authFields || {}).filter(
      ([, value]) => typeof value === 'string' && value !== '',
    ),
  );
  if (Object.keys(fields).length) body.auth_fields = fields;
  if (form.replace === true) body.replace = true;
  if (form.discover === false) body.discover = false;
  const overrides = form.overrides || {};
  const cleaned = {};
  for (const [channel, values] of Object.entries(overrides)) {
    const entry = {};
    for (const key of ['base_url', 'models_path']) {
      if (typeof values[key] === 'string' && values[key] !== '') {
        entry[key] = values[key];
      }
    }
    if (Object.keys(entry).length) cleaned[channel] = entry;
  }
  if (Object.keys(cleaned).length) {
    if (mode === 'single') {
      const one = cleaned[form.channel];
      if (one) body.overrides = one;
    } else {
      body.channel_overrides = cleaned;
    }
  }
  return body;
}

/**
 * The result as short lines: what was written, then what discovery found.
 *
 * A discovery failure is reported per channel and never hidden behind a
 * success summary: the registration wrote the channels, but those models were
 * not bound.
 */
export function registrationSummary(payload) {
  if (!payload) return [];
  const lines = [];
  if (payload.mode === 'single') {
    lines.push(`Provider ${payload.provider} registered (${payload.shim || 'one lane'}).`);
  } else {
    const channels = (payload.channels || []).join(', ');
    lines.push(`Group ${payload.group} registered with ${channels || 'no channel'}.`);
  }
  const created = payload.created_models || [];
  if (created.length) lines.push(`Bound ${created.length} model(s): ${created.join(', ')}.`);
  const unbound = payload.unbound || [];
  if (unbound.length) {
    lines.push(`Left unbound (reported by more than one channel): ${unbound.join(', ')}.`);
  }
  const errors = payload.discovery_errors || {};
  for (const [channel, message] of Object.entries(errors)) {
    lines.push(`Discovery failed for ${channel}: ${message}`);
  }
  if (payload.discovery_error) {
    lines.push(`Discovery failed: ${payload.discovery_error}`);
  }
  return lines;
}
