#!/usr/bin/env python3
"""Build isolated server/test executables for the PTX target A/B (Windows).

Usage: python tests/qwen35_ptx_target_build.py ARTIFACT_DIR
Requires artifacts from qwen35_ptx_target_prepare.py, project build.bat and
run_cuda_one.bat, and exclusive access to this scratch tree/device. Temporarily
replaces two checked-in PTX files and restores their exact bytes in a finally
block. Artifacts must be outside the repository. Never run concurrent builds.
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
if len(sys.argv)!=2:raise SystemExit('usage: qwen35_ptx_target_build.py ARTIFACT_DIR')
root=Path.cwd().resolve();out=Path(sys.argv[1]).resolve()
if out==root or root in out.parents:raise SystemExit('artifact directory must be outside repository')
files=('exllamav3_gemv.ptx','exllamav3_gemv_f16.ptx')
paths={name:root/'src'/name for name in files}
original={name:path.read_bytes() for name,path in paths.items()}
normal_server=root/'target/release/exllama-server.exe'
normal_server_original=normal_server.read_bytes() if normal_server.exists() else None
build_log=root/'build_console.log'
build_log_original=build_log.read_bytes() if build_log.exists() else None
def normal(x):return x.replace(b'\r\n',b'\n').rstrip()
for name in files:
    if normal(original[name])!=normal((out/'sm_80'/name).read_bytes()):
        raise SystemExit(f'{name}: regenerated sm_80 differs from checked-in PTX')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
manifest=[]
try:
    for arch in ('sm_80','sm_120'):
        print('BUILD',arch,flush=True)
        for name,path in paths.items():path.write_bytes((out/arch/name).read_bytes())
        # Ensure mtime-based build systems can observe the changed include.
        time.sleep(1.1)
        target=out/f'target-{arch}'
        env=dict(os.environ,CARGO_TARGET_DIR=str(target))
        build=subprocess.run(['cmd','/c','build.bat'],text=True,capture_output=True,timeout=600,env=env)
        (out/arch/'build-wrapper.log').write_text(build.stdout+build.stderr,encoding='utf-8')
        shutil.copy2(root/'build_console.log',out/arch/'build-console.log')
        if build.returncode!=0 or 'Finished `release`' not in (out/arch/'build-console.log').read_text(errors='replace'):
            raise RuntimeError(f'{arch}: release build failed or did not finish')
        server=out/arch/'exllama-server.exe'
        shutil.copy2(target/'release/exllama-server.exe',server)
        test=subprocess.run(['cmd','/c','run_cuda_one.bat','cuda_exllamav3_gemv_matches_host_reference'],
                            text=True,capture_output=True,timeout=600,env=env)
        (out/arch/'test.log').write_text(test.stdout+test.stderr,encoding='utf-8')
        if test.returncode!=0 or '1 passed; 0 failed' not in test.stdout or 'CUDA unavailable' in (test.stdout+test.stderr):
            raise RuntimeError(f'{arch}: CUDA parity test failed or skipped')
        candidates=glob.glob(str(target/'release/build/exllama-server-*/out/exllama_server-*.exe'))+glob.glob(str(target/'release/build/exllama-server/*/out/exllama_server-*.exe'))
        if not candidates:raise RuntimeError('test binary missing')
        exe=Path(max(candidates,key=lambda f:Path(f).stat().st_mtime))
        test_exe=out/arch/'exllama-server-test.exe';shutil.copy2(exe,test_exe)
        manifest.append({'arch':arch,'server_sha256':sha(server),'test_sha256':sha(test_exe)})
        print('DONE',arch,manifest[-1],flush=True)
    if manifest[0]['server_sha256']==manifest[1]['server_sha256']:
        raise RuntimeError('architecture server binaries unexpectedly identical')
    (out/'build-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
finally:
    for name,path in paths.items():path.write_bytes(original[name])
    if any(path.read_bytes()!=original[name] for name,path in paths.items()):
        raise RuntimeError('could not restore checked-in PTX bytes')
    if normal_server_original is None:
        if normal_server.exists():raise RuntimeError('build unexpectedly created normal release server')
    elif not normal_server.exists() or normal_server.read_bytes()!=normal_server_original:
        raise RuntimeError('build modified the normal release server; restore it before serving A/Bs')
    if build_log_original is None:
        if build_log.exists():build_log.unlink()
    else:build_log.write_bytes(build_log_original)
    print('RESTORED_REPOSITORY_PTX_AND_BUILD_ARTIFACTS',flush=True)
