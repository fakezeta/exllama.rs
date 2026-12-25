#!/usr/bin/env python3
"""Opt-in Windows host harness; run from the CUDA scratch source tree.

Set G5A_MODEL_2B, G5A_MODEL_27B, UPSTREAM_SRC, TORCH_EXTENSIONS_DIR,
CUDA_HOME; compile the ignored cuda_matched_decode_benchmark test first.
The parent samples total GPU memory and preserves logs and token IDs per run.
"""
import glob
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

out = Path(os.environ.get('MATCHED_OUTPUT', '../matched-upstream'))
out.mkdir(parents=True, exist_ok=True)
tests = (glob.glob('target/release/build/exllama-server-*/out/exllama_server-*.exe')
         + glob.glob('target/release/build/exllama-server/*/out/exllama_server-*.exe'))
if not tests:
    raise SystemExit('compile the gpu-cuda test executable first')
test = max(tests, key=os.path.getmtime)
print('RUST_TEST',test,'SHA256',hashlib.sha256(Path(test).read_bytes()).hexdigest(),flush=True)
base = dict(os.environ)
# Do not inherit a developer's graph override into the upstream default leg.
for key in ('EXL3_BC_GDN', 'EXL3_BC_ATTN', 'EXLLAMA_UPSTREAM_FP32_GEMV', 'EXLLAMA_UPSTREAM_PAIR_GEMV', 'EXLLAMA_GPU_EMBEDDING_CPU'):
    base.pop(key, None)
base['PYTHONPATH'] = base['UPSTREAM_SRC']
base['EXL3_BC_ATTN_TRACE'] = '1'
base['EXLLAMA_BATCHED_PREFILL'] = '1'
base['EXLLAMA_PACKED_FP16_ACTIVATIONS'] = base.get('MATCHED_RUST_ACTIVATIONS', '0')
models = {'2B': base['G5A_MODEL_2B'], '27B': base['G5A_MODEL_27B']}
selected_models = set(base.get('MATCHED_MODELS', '2B,27B').split(','))
modes = base.get('MATCHED_MODES', 'upstream,upstream-no-bc,rust-eager,rust-graph').split(',')
repeats = int(base.get('MATCHED_REPEATS', '2'))
if selected_models - models.keys() or set(modes) - {'upstream', 'upstream-no-bc', 'rust-eager', 'rust-graph', 'rust-upstream4', 'rust-cpu-embed', 'rust-paired', 'rust-combined', 'rust-mcg-head-probe'} or repeats < 1:
    raise SystemExit('invalid MATCHED_MODELS, MATCHED_MODES, or MATCHED_REPEATS')
for label, model in models.items():
    if label not in selected_models:
        continue
    for repeat in range(repeats):
        for mode in (modes if repeat % 2 == 0 else list(reversed(modes))):
            name=f'{label}-{mode}-{repeat}'
            env=dict(base)
            env.pop('MATCHED_MCG_HEAD_TEST_ONLY', None)
            env.pop('EXLLAMA_MCG6_HEAD_GEMM', None)
            result=(out/(name+'.json')).resolve()
            if mode.startswith('upstream'):
                if mode == 'upstream-no-bc':
                    env.update(EXL3_BC_GDN='0', EXL3_BC_ATTN='0')
                cmd=[sys.executable, 'tests/qwen35_upstream_decode_bench.py',model,str(result)]
            else:
                if mode == 'rust-mcg-head-probe':
                    if label != '2B':
                        raise ValueError('MCG output-head probe is limited to the 2B fixture')
                    env['MATCHED_MCG_HEAD_TEST_ONLY'] = '1'
                    env['EXLLAMA_MCG6_HEAD_GEMM'] = '1'
                if mode in ('rust-cpu-embed','rust-combined'):
                    env['EXLLAMA_GPU_EMBEDDING_CPU'] = '1'
                if mode in ('rust-upstream4','rust-paired','rust-combined'):
                    env['EXLLAMA_UPSTREAM_FP32_GEMV'] = '1'
                    if mode in ('rust-paired','rust-combined') or base.get('MATCHED_PAIR_GEMV') == '1':
                        env['EXLLAMA_UPSTREAM_PAIR_GEMV'] = '1'
                env.update(EXLLAMA_BASELINE_MODEL=model, EXLLAMA_BASELINE_OUTPUT=str(result), EXLLAMA_CUDA_GRAPH='1' if mode=='rust-graph' else '0')
                cmd=[test,'cuda_matched_decode_benchmark','--ignored','--test-threads=1','--nocapture']
            peak=[0]
            stop=threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        val=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5)
                        peak[0]=max(peak[0],int(val.strip().splitlines()[0]))
                    except Exception:
                        pass
                    stop.wait(.25)
            t=threading.Thread(target=monitor);t.start()
            print('START',name,flush=True)
            try:
                with (out/(name+'.log')).open('wb') as log:
                    p=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
            finally:
                stop.set();t.join()
            info={'status':p.returncode,'sampled_peak_mib':peak[0]}
            (out/(name+'.meta.json')).write_text(json.dumps(info))
            print('FINISH',name,info,flush=True)
print('DONE',flush=True)
