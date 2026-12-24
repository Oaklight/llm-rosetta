from pathlib import Path
from urllib.request import build_opener,ProxyHandler
from urllib.parse import urljoin, urlsplit,quote
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
import json
base='http://127.0.0.1:8003'
class Parser(HTMLParser):
 def __init__(self):super().__init__();self.links=set();self.ids=set()
 def handle_starttag(self,tag,attrs):
  a=dict(attrs)
  if tag=='a' and a.get('href'):self.links.add(a['href'])
  if a.get('id'):self.ids.add(a['id'])
def fetch(path):
 try:
  with build_opener(ProxyHandler({})).open(base+path,timeout=45) as r:
   p=Parser();p.feed(r.read().decode());return path,{'status':r.status,'links':sorted(p.links),'ids':sorted(p.ids)}
 except Exception as e:return path,{'error':str(e)}
paths=[]
for lang in ['docs','zh-cn']:
 for p in (Path('content')/lang).rglob('*.md'):
  r=p.relative_to(Path('content')/lang).with_suffix('')
  parts=list(r.parts)
  if parts[-1]=='index':parts.pop()
  paths.append('/'+lang+'/'+('/'.join(map(quote,parts))+'/' if parts else ''))
with ThreadPoolExecutor(max_workers=4) as pool: results=dict(pool.map(fetch,paths))
bad=[]
for path,r in results.items():
 for link in r.get('links',[]):
  u=urlsplit(urljoin(base+path,link))
  if u.netloc!='127.0.0.1:8003':continue
  if u.path.startswith(('/docs/','/zh-cn/')) and u.path not in results and u.path.rstrip('/')+'/' not in results:bad.append((path,link,u.path))
Path('/tmp/rosetta-page-audit.json').write_text(json.dumps({'pages':results,'unmatched_links':bad},ensure_ascii=False))
print('pages',len(results),'errors',sum('error' in r for r in results.values()),'unmatched links',len(bad))
