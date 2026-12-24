from pathlib import Path
import re,html,xml.etree.ElementTree as ET
root=Path(__file__).resolve().parents[1]/'public/assets'
for lang in ['en','zh-cn']:
 zh=lang!='en'
 d=root/lang/'images'
 for dark in [False,True]:
  suffix='-dark' if dark else ''
  fg='#e4eaf0' if dark else '#243247'; muted='#a9b7c7' if dark else '#64748b'; line='#415363' if dark else '#cbd5e1'; bg='#17232d' if dark else '#f8fafc'; card='#202e39' if dark else '#ffffff'; green='#69d6aa' if dark else '#087d59'; tint='#203b32' if dark else '#e9f5ef'
  def txt(x,y,s,size=14,weight=400,color=fg,anchor='start'):
   return f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>'
  def rect(x,y,w,h,fill=card,stroke=line,r=12):
   return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}"/>'
  def wire(path):
   return f'<path d="{path}" fill="none" stroke="{line}" stroke-width="1.6" marker-end="url(#arrow)"/>'
  def start(w,h):
   return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" role="img"><defs><marker id="arrow" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto"><path d="M0 0L7 3.5L0 7Z" fill="{line}"/></marker></defs><g font-family="Inter, system-ui, sans-serif">'
  def save(name,s):
   s+='</g></svg>';ET.fromstring(s);(d/(name+suffix+'.svg')).write_text(s)
  s=start(960,330)
  s+=txt(20,24,'客户端' if zh else 'CLIENTS',12,650,muted)+txt(740,24,'上游服务' if zh else 'UPSTREAMS',12,650,muted)
  left=[('Agent CLI','Claude Code · Codex'),('SDK','OpenAI · Anthropic'),('应用程序' if zh else 'Applications','HTTP / REST')]
  right=[('托管 API' if zh else 'Hosted APIs','OpenAI · Anthropic · Google'),('本地模型' if zh else 'Local models','Ollama · LM Studio'),('CLI 传输' if zh else 'CLI transports','Extensions / ACP')]
  for i,(a,b) in enumerate(left):
   y=42+i*82;s+=wire(f'M220 {y+32} H238 V155 H260')+rect(20,y,200,64)+txt(34,y+25,a,15,650)+txt(34,y+46,b,12,400,muted)
  for i,(a,b) in enumerate(right):
   y=42+i*82;s+=wire(f'M700 155 H720 V{y+32} H740')+rect(740,y,200,64)+txt(754,y+25,a,15,650)+txt(754,y+46,b,11,400,muted)
  s+=rect(260,42,440,228,bg,line,16)+txt(280,70,'LLM-Rosetta Gateway',19,650)+txt(280,91,'路由 · 密钥 · 故障转移 · 用量' if zh else 'Routing · Keys · Failover · Usage',12,400,muted)
  s+=rect(280,105,400,125,card,line)+txt(294,127,'Python 转换库' if zh else 'Python conversion library',13,650)
  for x,label in [(294,'解码' if zh else 'Decode'),(434,'IR'),(574,'编码' if zh else 'Encode')]:
   s+=rect(x,141,92,36,tint if label=='IR' else bg,green if label=='IR' else line,7)+txt(x+46,164,label,14,650,green if label=='IR' else fg,'middle')
  s+=wire('M386 159 H432')+wire('M526 159 H572')+txt(480,199,'请求 · 响应 · 流式' if zh else 'Requests · Responses · Streams',12,400,muted,'middle')+txt(480,216,'工具 · 推理 · 多模态' if zh else 'Tools · Reasoning · Multimodal',12,400,muted,'middle')
  s+=txt(480,252,'Provider shims · HTTP / CLI transport',13,500,muted,'middle')+txt(480,309,'Chat Completions  /  Responses  /  Messages  /  Google Generate Content  /  Interactions',12,400,muted,'middle')
  save('architecture',s)
  for p in d.glob('perf-*.svg'):
   if p.stem.endswith('-dark') or p.stem=='perf-paths':continue
   original=p.read_text(); tree=ET.fromstring(original); ns='{http://www.w3.org/2000/svg}'
   texts=list(tree.iter(ns+'text')); bars=[e for e in tree.iter(ns+'rect') if float(e.get('height','0'))==15]
   if not bars:continue
   # Preserve all original labels and exact bar geometry; add chart grid and a clearer legend.
   target=d/(p.stem+suffix+'.svg')
   raw=original
   raw=re.sub(r'@media\(prefers-color-scheme:dark\)\{text\{[^}]*\}\}','',raw)
   raw=raw.replace('system-ui,sans-serif','Inter,system-ui,sans-serif').replace('font-size:13px','font-size:13px').replace('font-size:16px;font-weight:600','font-size:18px;font-weight:650')
   raw=raw.replace('#344054',fg).replace('#9ca3af','#8795a5' if dark else '#a0adbb').replace('#477fae','#65b8df' if dark else '#167ba4').replace('rx="2"','rx="4"')
   if 'data-chart-grid' not in raw:
    y0=min(float(e.get('y')) for e in bars)-5;y1=max(float(e.get('y'))+15 for e in bars)+6
    grid='<g data-chart-grid="true" stroke="'+line+'" stroke-width="0.7" opacity=".65">'+''.join(f'<path d="M{x} {y0} V{y1}"/>' for x in [150,250,350,450,550])+'</g>'
    pos=raw.index('</style>')+8;raw=raw[:pos]+grid+raw[pos:]
   ET.fromstring(raw);target.write_text(raw)
