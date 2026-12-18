import { cssValue } from './core/html.js';


(function(){
  const cache = {};
  async function fetchQuota(name){
    try{
      const r = await fetch(`/admin/api/config/providers/${encodeURIComponent(name)}/quota`);
      const d = await r.json();
      if(!d.supported) return null;
      const cred = (d.credentials||[])[0];
      return cred?.reading?.windows || null;
    }catch(e){ return null; }
  }
  function winColor(name){
    const n=(name||"").toLowerCase();
    if(n.includes("5 hour") || n.includes("balance")) return "#1a7f37";
    if(n.includes("7 days") || n.includes("week")) return "#c79c2a";
    return "#2b6ef2";
  }
  function winShort(name){
    const n=name.toLowerCase();
    if(n.includes("5 hour")) return "5h";
    if(n.includes("7 days")) return "7d";
    if(n.toLowerCase().includes("month")) return "1M";
    return name;
  }
  function renderCompact(windows){
    if(!windows||!windows.length) return "";
    const avail = windows.filter(w=>w.used_percent!=null);
    if(!avail.length) return "";
    const tip = avail.map(w=>`${w.name}: ${Math.round(w.used_percent)}% (resets ${w.resets_at?new Date(w.resets_at).toLocaleDateString():"—"})`).join("&#10;");
    const detail = avail.map(w=>{
      const used=Math.round(w.used_percent);
      const cls = used>=90 ? "red" : w.name.toLowerCase().includes("5 hour")||w.name.toLowerCase().includes("balance") ? "green" : w.name.toLowerCase().includes("7") ? "gold" : "blue";
      const isList = !!document.getElementById('providerTable')?.offsetParent;
    // list bars: minimal label
      const label=isList?winShort(w.name):w.name;
      return `<div class="q-row"><span>${label}</span><div class="q-bar ${cls}"><i style="transform:scaleX(${cssValue(w.used_percent/100)})"></i></div><span>${used}%</span></div>`;
    }).join('');
    return `<div class="pc-quota-compact" title="${tip.replace(/"/g,'&quot;')}"><div class="pc-quota-bars">${detail}</div></div>`;
  }
  async function injectAll(){
    for(const card of document.querySelectorAll('.provider-card')){
      if(card.querySelector('.pc-quota-compact')) continue;
      const name=card.querySelector('.pc-name-text')?.innerText.trim();
      if(!name) continue;
      let wins=cache[name];
      if(wins===undefined){ wins=await fetchQuota(name); cache[name]=wins; }
      if(!wins||!wins.length) continue;
      const html=renderCompact(wins);
      const anchor=card.querySelector('.pc-badges');
      if(anchor) anchor.insertAdjacentHTML('afterend', html);
    }
    for(const row of document.querySelectorAll('#providerTable tr.provider-row')){
      const cell=row.querySelector('.pc-col-quota');
      if(!cell || cell.querySelector('.pc-quota-compact')) continue;
      const name=row.querySelector('.pc-name-text')?.innerText.trim();
      if(!name) continue;
      let wins=cache[name];
      if(wins===undefined){ wins=await fetchQuota(name); cache[name]=wins; }
      if(!wins||!wins.length) continue;
      cell.innerHTML=renderCompact(wins);
    }
  }
  const css = `.pc-quota-compact{font-size:10px;color:var(--text-dim);margin:2px 0 0;cursor:default}
.pc-quota-bars{margin-top:1px}
.q-microbar{display:inline-flex;gap:1px;align-items:center;height:6px;flex-shrink:0}
.pc-quota-bars .q-row{display:flex;align-items:center;gap:4px;margin:0;font-size:10px;color:var(--text-dim);line-height:1.3}
.pc-quota-bars .q-row span:first-child{width:44px;flex-shrink:0}
.pc-quota-bars .q-bar{flex:1;height:2px;background:var(--hairline);border-radius:99px;overflow:hidden;position:relative}
.pc-quota-bars .q-bar i{position:absolute;inset:0;transform-origin:left}
.pc-quota-bars .q-bar.green i{background:#1a7f37}
.pc-quota-bars .q-bar.gold i{background:#c79c2a}
.pc-quota-bars .q-bar.blue i{background:#2b6ef2}
.pc-quota-bars .q-bar.red i{background:#d33}
.provider-card{position:relative}`;
  const st=document.createElement('style'); st.textContent=css; document.documentElement.appendChild(st);
  function waitForGrid(){
    const grid=document.getElementById('providerGrid');
    const list=document.getElementById('providerTable');
    if(grid){
      let injecting=false;
      const onMut=()=>{ if(injecting) return; injecting=true; injectAll(); setTimeout(()=>{ injecting=false; }, 200); };
      const obs=new MutationObserver(onMut);
      obs.observe(grid,{childList:true});
      if(list) obs.observe(list,{childList:true});
      injectAll(); setTimeout(injectAll, 1200);
    } else setTimeout(waitForGrid, 300);
  }
  waitForGrid();
})();
