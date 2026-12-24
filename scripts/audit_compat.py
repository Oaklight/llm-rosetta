from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.request import build_opener,ProxyHandler
import json
root=Path(__file__).resolve().parents[1]
jobs=[]
for lang,folder,prefix in [('en','docs',''),('zh','zh-cn','/zh-cn')]:
 for p in (root/'original'/('en' if lang=='en' else 'zh-cn')).rglob('*.md'):
  rel=p.relative_to(root/'original'/('en' if lang=='en' else 'zh-cn'))
  slug=str(rel.parent) if rel.name=='index.md' else str(rel.with_suffix(''))
  slug='' if slug=='.' else slug+'/'
  jobs.extend([(lang,'legacy-html',prefix+'/'+slug),(lang,'preview-html',('/docs' if lang=='en' else prefix)+'/'+slug),(lang,'markdown',prefix+'/'+str(rel))])
 for f in ['llms.txt','llms-full.txt']:jobs.append((lang,'llms',prefix+'/'+f))
def check(job):
 lang,kind,path=job
 try:
  with build_opener(ProxyHandler({})).open('http://127.0.0.1:8003'+path,timeout=30) as r:
   data=r.read();ok=r.status==200 and bool(data)
   if kind in ('markdown','llms'):ok=ok and b'<!DOCTYPE html>' not in data[:100] and b'<!doctype html>' not in data[:100]
   return [lang,kind,path,r.status,ok]
 except Exception as e:return [lang,kind,path,str(e),False]
with ThreadPoolExecutor(max_workers=4) as pool:
 results=list(pool.map(check,jobs))
Path('/tmp/rosetta-compat.json').write_text(json.dumps(results,ensure_ascii=False))
from collections import Counter
print(Counter((x[0],x[1],x[-1]) for x in results))
