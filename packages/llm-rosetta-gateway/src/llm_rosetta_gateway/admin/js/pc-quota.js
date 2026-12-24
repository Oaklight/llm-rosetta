import { cssValue } from './core/html.js';
import { t } from './core/i18n.js';
import { quotaWindowLabel, quotaBarClass } from './core/quota-window.js';
import { quotaWindows } from './core/quota-lines.js';
import { storageGetJson, storageSetJson } from './core/storage.js';


(function(){
  // Last good reading per provider, kept in localStorage so a reload, a failed
  // probe or a slow response still shows the most recent numbers.
  const KEY = 'llmr.quota.v1';
  const REFRESH_MS = 60000;
  const store = storageGetJson(KEY, {}) || {};
  const lastTry = {};
  const inflight = {};
  function save(){ storageSetJson(KEY, store); }
  async function fetchQuota(name, probe){
    try{
      const r = await fetch(`/admin/api/config/providers/${encodeURIComponent(name)}/quota${probe ? '?refresh=1' : ''}`);
      return quotaWindows(await r.json());
    }catch(e){ return null; }
  }
  // Return the cached windows now; refresh in the background when stale.
  // A failed refresh keeps the previous value.
  async function refresh(name, force, probe){
    if(inflight[name]) return inflight[name];
    if(!force && Date.now() - (lastTry[name]||0) < REFRESH_MS) return false;
    lastTry[name] = Date.now();
    inflight[name] = (async()=>{
      const wins = await fetchQuota(name, probe);
      delete inflight[name];
      if(!wins) return false;
      store[name] = {windows: wins, ts: Date.now()};
      save();
      return true;
    })();
    return inflight[name];
  }
  function renderCompact(windows){
    if(!windows||!windows.length) return "";
    const avail = windows.filter(w=>w.used_percent!=null);
    if(!avail.length) return "";
    const tip = avail.map(w=>t('quota.window.tip', {name: quotaWindowLabel(w.name, false, t), percent: Math.round(w.used_percent), date: w.resets_at?new Date(w.resets_at).toLocaleDateString():"—"})).join("&#10;");
    const detail = avail.map(w=>{
      const used=Math.round(w.used_percent);
      const cls = quotaBarClass(w.name, used);
      const isList = !!document.getElementById('providerTable')?.offsetParent;
    // list bars: minimal label
      const label=quotaWindowLabel(w.name, isList, t);
      return `<div class="q-row"><span>${label}</span><div class="q-bar ${cls}"><i style="transform:scaleX(${cssValue(w.used_percent/100)})"></i></div><span>${used}%</span></div>`;
    }).join('');
    return `<div class="pc-quota-compact" title="${tip.replace(/"/g,'&quot;')}"><div class="pc-quota-bars">${detail}</div></div>`;
  }
  function paint(host, name, replaceCell){
    const wins = store[name]?.windows;
    const html = wins ? renderCompact(wins) : "";
    const old = host.querySelector('.pc-quota-compact');
    if(!html){ return; }
    if(replaceCell){ if(host.innerHTML !== html) host.innerHTML = html; return; }
    if(old){ if(old.outerHTML !== html) old.outerHTML = html; return; }
    const anchor = host.querySelector('.pc-badges');
    if(anchor) anchor.insertAdjacentHTML('afterend', html);
  }
  function targets(){
    const out = [];
    for(const card of document.querySelectorAll('.provider-card:not(.provider-group-card)')){
      const name = card.querySelector('.pc-name-text')?.innerText.trim();
      if(name) out.push([card, name, false]);
    }
    for(const row of document.querySelectorAll('#providerTable tr.provider-row')){
      const cell = row.querySelector('.pc-col-quota');
      const name = row.querySelector('.pc-name-text')?.innerText.trim();
      if(cell && name) out.push([cell, name, true]);
    }
    return out;
  }
  async function injectAll(force){
    const items = targets();
    for(const [host, name, cell] of items) paint(host, name, cell);   // cached values first
    const names = [...new Set(items.map(i=>i[1]))];
    const changed = await Promise.all(names.map(n=>refresh(n, force===true)));
    if(changed.some(Boolean)) for(const [host, name, cell] of targets()) paint(host, name, cell);
  }
  function waitForGrid(){
    const grid=document.getElementById('providerGrid');
    const list=document.getElementById('providerTable');
    if(grid){
      let injecting=false;
      const onMut=()=>{ if(injecting) return; injecting=true; injectAll(); setTimeout(()=>{ injecting=false; }, 200); };
      const obs=new MutationObserver(onMut);
      obs.observe(grid,{childList:true,subtree:true});
      if(list) obs.observe(list,{childList:true,subtree:true});
      injectAll(); setTimeout(injectAll, 1200);
      setInterval(()=>{ if(!document.hidden) injectAll(true); }, REFRESH_MS);
    } else setTimeout(waitForGrid, 300);
  }
  waitForGrid();
  // A provider that was just switched on is probed at once, not on the next tick.
  window.refreshProviderQuota = async function(name){
    if(await refresh(name, true, true)) for(const [host, n, cell] of targets()) if(n===name) paint(host, n, cell);
  };
})();
