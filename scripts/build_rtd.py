import os
import subprocess
from urllib.parse import urlparse
from pathlib import Path
import shutil
env=os.environ.copy()
env['DOCS_BASE_PATH']=urlparse(env.get('READTHEDOCS_CANONICAL_URL','')).path.rstrip('/')
subprocess.run(['npm','run','build'],env=env,check=True)
shutil.copytree('out',Path(env['READTHEDOCS_OUTPUT'])/'html',dirs_exist_ok=True)
