from pathlib import Path
import re, shutil, sys
root=Path(sys.argv[1])
target=Path(sys.argv[2])
target.mkdir(parents=True,exist_ok=True)
for p in root.rglob('*.md'):
 rel=p.relative_to(root)
 s=p.read_text()
 s=re.sub(r'\A---\n.*?\n---\n','',s,flags=re.S)
 m=re.search(r'^# (.+)$',s,re.M)
 title=m.group(1) if m else p.stem.replace('-',' ').title()
 if m:s=s[:m.start()]+s[m.end():]
 # Preserve Markdown rather than interpreting literal braces as JSX.
 s=re.sub(r'\]\(([^)]+)\.md(#[^)]*)?\)',lambda m:']('+m[1]+('/' if not m[1].endswith('index') else '/../')+(m[2] or '')+')',s)
 import json
 out=target/rel
 out.parent.mkdir(parents=True,exist_ok=True)
 out.write_text('---\ntitle: '+json.dumps(title,ensure_ascii=False)+'\n---\n'+s)
