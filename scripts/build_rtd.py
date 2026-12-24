"""Build one language of the docs for Read the Docs.

DOCS_LANG selects the language (default: en, or zh when the RTD project language is zh-cn).
The site is exported at the root of the RTD canonical URL, so the original
/en/latest/<slug>/ and /zh-cn/latest/<slug>/ URLs keep working.
"""
import os, shutil, subprocess
from pathlib import Path
from urllib.parse import urlparse

env = os.environ.copy()
env.setdefault('DOCS_LANG', 'zh' if env.get('READTHEDOCS_LANGUAGE', 'en').startswith('zh') else 'en')
env['DOCS_BASE_PATH'] = urlparse(env.get('READTHEDOCS_CANONICAL_URL', '')).path.rstrip('/')
stage = Path('content/current')
shutil.rmtree(stage, ignore_errors=True)
shutil.copytree(Path('content') / ('zh-cn' if env['DOCS_LANG'] == 'zh' else 'docs'), stage)
shutil.rmtree('out', ignore_errors=True)
subprocess.run(['python', 'scripts/publish_markdown.py'], env=env, check=True)
subprocess.run(['npm', 'run', 'build'], env=env, check=True)
if env.get('READTHEDOCS_OUTPUT'):
    shutil.copytree('out', Path(env['READTHEDOCS_OUTPUT']) / 'html', dirs_exist_ok=True)
