/**
 * pager.js — Shared pager wiring for paginated admin views.
 */

import { pageCount, clampPage, offsetForPage, shouldResync } from "./pagination.js";

/**
 * Wire a pager control set.
 * @param {object} opts
 * @param {object} opts.ids - { prev, next, info, jump, go, pageSize }
 * @param {() => {total:number, limit:number, offset:number}} opts.getState
 * @param {(offset:number) => void} opts.setOffset
 * @param {() => void} opts.onLoad
 * @returns {{sync:()=>void, destroy:()=>void}}
 */
export function createPager({ ids, getState, setOffset, onLoad }) {
  const els = {};
  for (const [k, id] of Object.entries(ids || {})) {
    if (id) els[k] = document.getElementById(id);
  }
  let shown = 1;
  let dirty = false;
  const listeners = [];
  function on(el, evt, fn) {
    if (!el) return;
    el.addEventListener(evt, fn);
    listeners.push([el, evt, fn]);
  }
  function pageInfoText(page, totalPages, total) {
    const tr = typeof window !== "undefined" && typeof window.t === "function" ? window.t : null;
    if (tr) {
      try { return tr("page.info", { current: page, total: totalPages, count: total }); } catch (_) {}
    }
    return `Page ${page} of ${totalPages}`;
  }
  function sync() {
    const { total, limit, offset } = getState();
    const totalPages = pageCount(total, limit);
    const page = Math.min(Math.floor((offset || 0) / (limit || 1)) + 1, totalPages || 1);
    if (els.prev) els.prev.disabled = (offset || 0) <= 0;
    if (els.next) els.next.disabled = (offset || 0) + limit >= total;
    if (els.info) els.info.textContent = pageInfoText(page, totalPages || 1, total);
    if (els.jump) {
      els.jump.max = String(totalPages || 1);
      els.jump.disabled = (totalPages || 0) <= 1;
      const focused = document.activeElement === els.jump;
      if (shouldResync(els.jump.value, shown, { focused, dirty })) {
        els.jump.value = String(page);
        shown = page;
      }
    }
    if (els.pageSize) els.pageSize.value = String(limit);
  }
  function jump() {
    if (!els.jump) return;
    const { limit } = getState();
    const totalPages = pageCount(getState().total, limit);
    const page = clampPage(els.jump.value, totalPages);
    if (page === null) {
      const { total, offset } = getState();
      const tp = pageCount(total, limit);
      const cur = Math.min(Math.floor((offset || 0) / (limit || 1)) + 1, tp || 1);
      els.jump.value = String(cur); shown = cur; dirty = false; return;
    }
    els.jump.value = String(page); shown = page; dirty = false;
    setOffset(offsetForPage(page, limit));
    onLoad();
  }
  on(els.prev, "click", () => { const { limit, offset } = getState(); setOffset(Math.max(0, (offset || 0) - limit)); dirty = false; onLoad(); });
  on(els.next, "click", () => { const { limit, offset } = getState(); setOffset((offset || 0) + limit); dirty = false; onLoad(); });
  on(els.jump, "input", () => { dirty = true; });
  on(els.jump, "blur", () => { dirty = false; });
  on(els.jump, "keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); jump(); } });
  on(els.go, "click", jump);
  if (els.pageSize) {
    on(els.pageSize, "change", () => {
      const v = parseInt(els.pageSize.value, 10);
      if (!Number.isFinite(v) || v <= 0) return;
      els.pageSize.dispatchEvent(new CustomEvent("pager:pageSizeChange", { detail: { limit: v }, bubbles: true }));
      setOffset(0); dirty = false; onLoad();
    });
  }
  sync();
  function destroy() { for (const [el, evt, fn] of listeners) el.removeEventListener(evt, fn); }
  return { sync, destroy };
}
