from pathlib import Path
import os, sys
from eix.generate import main

PARTS=['core','scaling','compute','adversarial','phase','pareto','science','finalize']

if __name__=='__main__':
    root=Path(__file__).resolve().parent; out=root/'results'
    idx=int(os.environ.get('EIX_STAGE','0'))
    if idx < len(PARTS):
        part=PARTS[idx]
        print(f'[EIX] {part}', flush=True)
        main(part,str(out))
        env=os.environ.copy(); env['EIX_STAGE']=str(idx+1)
        os.execve(sys.executable,[sys.executable,str(Path(__file__).resolve())],env)
    else:
        print(f'Generated reproducible EIX artifacts in {out}')
