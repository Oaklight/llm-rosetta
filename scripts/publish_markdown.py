from pathlib import Path
import json,re
root=Path(__file__).resolve().parents[1]
for lang,folder,prefix in [('en','docs',''),('zh','zh-cn','zh-cn')]:
 src=root/'content'/folder
 dst=root/'public'/prefix
 dst.mkdir(parents=True,exist_ok=True)
 entries=[]
 full=['# LLM-Rosetta']
 for p in sorted(src.rglob('*.md')):
  rel=p.relative_to(src)
  s=p.read_text()
  m=re.match(r'---\ntitle: (.*?)\n---\n',s)
  title=json.loads(m[1]) if m else p.stem
  body=('# '+title+'\n'+s[m.end():]) if m else s
  out=dst/rel;out.parent.mkdir(parents=True,exist_ok=True);out.write_text(body)
  entries.append(f'- [{title}]({rel.as_posix()})')
  full.append(body)
 (dst/'llms.txt').write_text('# LLM-Rosetta\n\n> AI API interoperability documentation.\n\n## Documentation\n\n'+'\n'.join(entries)+'\n')
 (dst/'llms-full.txt').write_text('\n\n'.join(full)+'\n')
 print(lang,len(entries))
