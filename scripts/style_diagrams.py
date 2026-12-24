from pathlib import Path
import re
root=Path(__file__).resolve().parents[1]
dark={'#e8eff7':'#202f42','#e3f1eb':'#19372c','#f6eddf':'#3b3020','#eee9f6':'#30283f','#f0f3f6':'#252c32','#f1f5f8':'#222b33','#f8fafc':'#1c252c','#e2edf6':'#22374a','#dce5ed':'#334653','#283341':'#e1e8ef','#536170':'#b7c5d2','#718096':'#aab9c8','#334155':'#dbe5ef','#303b48':'#dbe5ef','#252e39':'#e4edf5','#29445c':'#b8d7f0','#245d86':'#8dc5ef','#344054':'#dbe5ef','#d1d5db':'#46525e','#9ca3af':'#8793a1','#477fae':'#6ea9db'}
for lang in ('en','zh-cn'):
 for p in (root/'public/assets'/lang/'images').glob('*.svg'):
  if p.stem=='rosetta_stone' or p.stem.endswith('-dark'):continue
  s=p.read_text()
  s=re.sub(r'font-family="[^"]+"','font-family="Inter, system-ui, sans-serif"',s)
  s=re.sub(r'rx="(?:5|6|7)"','rx="10"',s)
  s=re.sub(r'font-weight="600"','font-weight="650"',s)
  p.write_text(s)
  p.with_name(p.stem+'-dark.svg').write_text(re.sub(r'#[0-9a-fA-F]{6}',lambda m:dark.get(m[0].lower(),m[0]),s))
