"""Publish raw markdown, llms.txt and llms-full.txt for the selected language into public/."""
from pathlib import Path
import json, os, re, shutil
root = Path(__file__).resolve().parents[1]
lang = os.environ.get('DOCS_LANG', 'en')
src = root / 'content' / ('zh-cn' if lang == 'zh' else 'docs')
dst = root / 'public' / '_md'
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
entries, full = [], ['# LLM-Rosetta']
for p in sorted(src.rglob('*.md')):
    rel = p.relative_to(src)
    s = p.read_text()
    m = re.match(r'---\ntitle: (.*?)\n---\n', s)
    title = json.loads(m[1]) if m else p.stem
    body = ('# ' + title + '\n' + s[m.end():]) if m else s
    out = dst / rel; out.parent.mkdir(parents=True, exist_ok=True); out.write_text(body)
    entries.append(f'- [{title}]({rel.as_posix()})')
    full.append(body)
(dst / 'llms.txt').write_text('# LLM-Rosetta\n\n> AI API interoperability documentation.\n\n## Documentation\n\n' + '\n'.join(entries) + '\n')
(dst / 'llms-full.txt').write_text('\n\n'.join(full) + '\n')
# Flatten into public/ so they are served from the site root.
for f in dst.rglob('*'):
    if f.is_file():
        t = root / 'public' / f.relative_to(dst); t.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, t)
shutil.rmtree(dst)
print(lang, len(entries))
