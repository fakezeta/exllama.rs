#!/usr/bin/env python3
"""Prepare isolated sm_80/sm_120 GEMV PTX variants for a CUDA A/B.

Usage: python tests/qwen35_ptx_target_prepare.py ARTIFACT_DIR
Run in the repository on a CUDA 13 host with nvcc, ptxas and a host compiler
on PATH. Writes only under ARTIFACT_DIR, never replaces repository PTX. Both
variants use the same source, compiler and flags except the architecture.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if len(sys.argv)!=2:raise SystemExit('usage: qwen35_ptx_target_prepare.py ARTIFACT_DIR')
out=Path(sys.argv[1]).resolve();out.mkdir(parents=True,exist_ok=True)
source=Path('third_party/exllamav3/exl3_gemv_ptx.cu')
if not source.is_file():raise SystemExit('run from the project root')
version=subprocess.check_output(['nvcc','--version'],text=True)
if 'release 13.' not in version:raise SystemExit('this diagnostic is pinned to CUDA 13.x')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest={'nvcc':version,'source':str(source),'source_sha256':sha(source),'artifacts':[]}
for arch in ('sm_80','sm_120'):
    directory=out/arch;directory.mkdir(exist_ok=True)
    for kind,flag in (('f32',None),('f16','-DEXLLAMA_GEMV_HALF_OUTPUT')):
        name='exllamav3_gemv'+('_f16' if flag else '')+'.ptx'
        target=directory/name
        cmd=['nvcc','-ptx','-O3','-std=c++17',f'-arch={arch}','-diag-suppress','177',
             '-I','third_party/exllamav3']+([flag] if flag else [])+[str(source),'-o',str(target)]
        print('COMPILE',arch,kind,flush=True)
        subprocess.run(cmd,check=True)
        target.write_bytes(target.read_bytes().replace(b'\r\n',b'\n'))
        text=target.read_text(encoding='utf-8')
        if f'.target {arch}' not in text:raise ValueError(f'{target}: wrong target')
        asm=subprocess.run(['ptxas','-v',f'-arch={arch}',str(target),'-o',str(directory/(kind+'.cubin'))],
                           check=True,text=True,capture_output=True)
        (directory/(kind+'-ptxas.log')).write_text(asm.stdout+asm.stderr)
        manifest['artifacts'].append({'arch':arch,'kind':kind,'path':str(target),'sha256':sha(target)})
        print('DONE',arch,kind,sha(target),flush=True)
(out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
