import json,re
from pathlib import Path
for lang,route in [('en','docs'),('zh','zh-cn')]:
 tree=json.loads(Path(f'lib/nav-{lang}.json').read_text())
 root=Path('content')/route
 def walk(nodes):
  for node in nodes:
   if node['type']!='folder':continue
   children=node['children']
   # An overview/index page is the section landing page.
   first=children[0] if children else {}
   if first.get('type')=='page':
    slug=first['url'].removeprefix('/'+route+'/').strip('/')
    p=root/(slug+'.md')
    if not p.exists():p=root/slug/'index.md'
    name=first['name'].lower()
    if p.exists() and (p.name=='index.md' or name in ('overview','概览','概述','总览','简介','api overview','system overview','系统概览','系统总览') or any(c['type']=='page' and c['url'].startswith(first['url'].rstrip('/')+'-') for c in children[1:])):
     def links(items,depth=0):
      lines=[]
      for item in items:
       if item['type']=='page':lines.append('  '*depth+'- ['+item['name']+']('+item['url']+')')
       else:
        lines.append('  '*depth+'- **'+item['name']+'**')
        lines.extend(links(item['children'],depth+1))
      return lines
     s=p.read_text()
     s=re.sub(r'\n<!-- section-nav:start -->.*?<!-- section-nav:end -->\n','\n',s,flags=re.S)
     s+='\n<!-- section-nav:start -->\n\n## '+('In this section' if lang=='en' else '本节内容')+'\n\n'+'\n'.join(links(children[1:]))+'\n\n<!-- section-nav:end -->\n'
     p.write_text(s)
     print(route,p.relative_to(root),len(children)-1)
   walk(children)
 walk(tree['children'])
