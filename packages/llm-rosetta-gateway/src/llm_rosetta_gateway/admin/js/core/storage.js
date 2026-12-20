/**
 * storage.js — `localStorage` that never throws.
 *
 * A private window, blocked site data or a full quota make every access throw,
 * and the page has to render the same without it.  Kept free of imports so it
 * can be unit-tested under node.
 */

/** The stored string for *key*, or *fallback* when it is missing or unreadable. */
export function storageGet(key, fallback = '') {
  try {
    const value = localStorage.getItem(key);
    return value === null ? fallback : value;
  } catch { return fallback; }
}

/** Store *value* under *key*; returns whether it was written. */
export function storageSet(key, value) {
  try { localStorage.setItem(key, value); return true; } catch { return false; }
}

/** The JSON value stored under *key*, or *fallback* when absent or corrupt. */
export function storageGetJson(key, fallback = null) {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : JSON.parse(raw);
  } catch { return fallback; }
}

/** Store *value* as JSON under *key*; returns whether it was written. */
export function storageSetJson(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}
