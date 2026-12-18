#!/usr/bin/env python3
"""Opt-in concurrent/long-request pair GEMV A/B on Windows CUDA.

Uses two independent server instances, not grouped decode, to exercise eager
pairing while requests overlap. Environment: G5A_MODEL_2B/G5A_MODEL_27B,
MATCHED_OUTPUT, MATCHED_MODELS (comma separated), MATCHED_REPEATS (default 2),
MATCHED_TOKENS (default 128). Server binary must be built ahead of time.
Each process is stopped before the next; run exclusively on the CUDA device.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

root=Path(os.environ.get('MATCHED_OUTPUT','../pair-concurrent-ab'))
root.mkdir(parents=True,exist_ok=True)
models={'2B':os.environ['G5A_MODEL_2B'],'27B':os.environ['G5A_MODEL_27B']}
selected=set(os.environ.get('MATCHED_MODELS','2B,27B').split(','))
repeats=int(os.environ.get('MATCHED_REPEATS','2'))
tokens=int(os.environ.get('MATCHED_TOKENS','128'))
if selected-models.keys() or repeats<1 or tokens<1 or tokens>512:
    raise SystemExit('invalid MATCHED_MODELS, MATCHED_REPEATS or MATCHED_TOKENS')
url='http://127.0.0.1:18092'
prompts=['List the integers from one to one hundred, spelled out in English, with a comma between them.',
         'Explain how a bicycle works, describing the roles of its components in detail.']
def request(path,body=None):
    payload=None if body is None else json.dumps(body).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(url+path,payload,{'Content-Type':'application/json'}),timeout=600))
def chat(prompt,n):
    t=time.perf_counter()
    response=request('/v1/chat/completions',{'messages':[{'role':'user','content':prompt}],
        'max_tokens':n,'temperature':0,'seed':42,'enable_thinking':False,'logprobs':True,'top_logprobs':1})
    elapsed=time.perf_counter()-t
    return {'seconds':elapsed,'usage':response['usage'],'reason':response['choices'][0]['finish_reason'],
            'ids':[v['token_id'] for v in response['choices'][0]['logprobs']['content']]}
for model,path in models.items():
    if model not in selected: continue
    for rep in range(repeats):
        modes=('import','pair') if rep%2==0 else ('pair','import')
        for mode in modes:
            name=f'{model}-{mode}-s4-{rep}'
            env=dict(os.environ,EXLLAMA_CUDA_GRAPH='0',EXLLAMA_BATCHED_PREFILL='1',
                     EXLLAMA_PACKED_FP16_ACTIVATIONS='1',EXLLAMA_UPSTREAM_FP32_GEMV='1',
                     EXLLAMA_UPSTREAM_FP32_GEMV_KSPLIT='4')
            # Keep unrelated opt-in kernels from changing either leg.
            for key in ('EXLLAMA_UPSTREAM_PAIR_GEMV','EXLLAMA_PACKED_EXACT','EXLLAMA_PACKED_INT8',
                        'EXLLAMA_PACKED_F16','EXLLAMA_PACKED_DP4A','EXLLAMA_DISABLE_FUSED'):
                env.pop(key,None)
            if mode=='pair': env['EXLLAMA_UPSTREAM_PAIR_GEMV']='1'
            peak=[0]; stop=threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        val=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5)
                        peak[0]=max(peak[0],int(val.strip().splitlines()[0]))
                    except Exception: pass
                    stop.wait(.25)
            thread=threading.Thread(target=monitor); thread.start()
            print('START',name,flush=True)
            try:
                with (root/(name+'.log')).open('wb') as log:
                    p=subprocess.Popen([r'target\release\exllama-server.exe','--host','127.0.0.1','--port','18092',
                        '--model',path,'--gpu-weight-mode','packed','--recurrent-state-dtype','fp16',
                        '--instances','2','--independent-concurrency','--context-size','1024',
                        '--prefill-batch-size','32','--max-tokens',str(tokens)],stdout=log,stderr=log,env=env)
                    try:
                        for _ in range(300):
                            if p.poll() is not None: raise RuntimeError(f'{name}: server exited {p.returncode}')
                            try: request('/v1/models'); break
                            except OSError: time.sleep(1)
                        else: raise RuntimeError(f'{name}: server not ready')
                        warm=chat('Name twelve animals in a comma-separated list.',16)
                        barrier=threading.Barrier(len(prompts)+1)
                        def task(prompt): barrier.wait(); return chat(prompt,tokens)
                        with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                            futures=[pool.submit(task,prompt) for prompt in prompts]
                            start=time.perf_counter(); barrier.wait()
                            results=[f.result() for f in futures]
                            wall=time.perf_counter()-start
                        # Whole-device usage after requests, while the warmed server
                        # remains alive; not an allocator-owned-byte measurement.
                        time.sleep(.5)
                        retained=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5).strip().splitlines()[0])
                        result={'model':path,'warm':warm,'results':results,'wall_seconds':wall,'peak_mib':peak[0],
                                'retained_mib':retained, 'tokens_per_second':sum(r['usage']['completion_tokens'] for r in results)/wall}
                        (root/(name+'.json')).write_text(json.dumps(result))
                    finally:
                        p.terminate(); p.wait(timeout=30)
            finally:
                stop.set(); thread.join()
            print('FINISH',name,'peak_mib',peak[0],'aggregate_tps',result['tokens_per_second'],flush=True)
print('DONE',flush=True)
