"""Run in publication/: pip install typst==0.15.2; python build.py [font directory containing Noto Serif CJK SC]."""
import sys
from pathlib import Path
import typst

for lang in ('zh','en'):
    try:
        data, warnings = typst.compile_with_warnings('paper.typ', font_paths=sys.argv[1:], sys_inputs={'lang':lang})
    except typst.TypstError as e:
        sys.exit(e.diagnostic)
    for warning in set(map(str, warnings)):
        print(warning)
    if any('noto serif cjk sc' in str(w).lower() for w in warnings):
        sys.exit('Install Noto Serif CJK SC or supply its directory.')
    Path(f'LLMDS-{lang}.pdf').write_bytes(data)
