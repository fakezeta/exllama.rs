#!/usr/bin/env python3
"""Opt-in single-lane serving A/B of upstream 4-bpw FP32 GEMV on Windows CUDA.

Set G5A_MODEL_2B and G5A_MODEL_27B, run from the CUDA scratch source tree;
MATCHED_OUTPUT selects the artifact directory. The server must already be built.
"""
import json
import os
from pathlib import Path
import subprocess
import threading
import time
import urllib.request

out = Path(os.environ.get('MATCHED_OUTPUT', '../upstream-gemv4-serving'))
out.mkdir(parents=True, exist_ok=True)
models = {'2B': os.environ['G5A_MODEL_2B'], '27B': os.environ['G5A_MODEL_27B']}
url = 'http://127.0.0.1:18092'

def req(path, body=None):
    payload = None if body is None else json.dumps(body).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request(url + path, payload, {'Content-Type':'application/json'}), timeout=600))

def chat(prompt, n):
    response = req('/v1/chat/completions', {'messages':[{'role':'user','content':prompt}], 'max_tokens':n,
                   'temperature':0, 'seed':42, 'enable_thinking':False, 'logprobs':True, 'top_logprobs':1})
    return {'usage':response['usage'], 'reason':response['choices'][0]['finish_reason'],
            'ids':[v['token_id'] for v in response['choices'][0]['logprobs']['content']]}

prompts = ['List the integers from one to one hundred, spelled out in English, with a comma between them.',
           'Explain how a bicycle works, describing the roles of its components.',
           'Describe the history of lighthouses and how their design changed.']
for model, path in models.items():
    for repeat in range(2):
        for mode in (('baseline','import') if repeat == 0 else ('import','baseline')):
            name = f'{model}-{mode}-{repeat}'
            env = dict(os.environ, EXLLAMA_CUDA_GRAPH='0',
                       EXLLAMA_PACKED_FP16_ACTIVATIONS=os.environ.get('MATCHED_RUST_ACTIVATIONS', '0'),
                       EXLLAMA_BATCHED_PREFILL='1')
            env.pop('EXLLAMA_UPSTREAM_FP32_GEMV', None)
            if mode == 'import':
                env['EXLLAMA_UPSTREAM_FP32_GEMV'] = '1'
            peak = [0]
            stop = threading.Event()
            def monitor():
                while not stop.is_set():
                    try:
                        value = subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'], text=True, timeout=5)
                        peak[0] = max(peak[0], int(value.strip().splitlines()[0]))
                    except Exception:
                        pass
                    stop.wait(.25)
            thread = threading.Thread(target=monitor)
            thread.start()
            print('START',name,flush=True)
            try:
                with (out / (name+'.log')).open('wb') as log:
                    p = subprocess.Popen([r'target\release\exllama-server.exe','--host','127.0.0.1','--port','18092',
                                          '--model',path,'--gpu-weight-mode','packed','--recurrent-state-dtype','fp16',
                                          '--instances','1','--context-size','1024','--prefill-batch-size','32','--max-tokens','64'],
                                         stdout=log,stderr=log,env=env)
                    try:
                        for _ in range(300):
                            if p.poll() is not None:
                                raise RuntimeError(f'server exited {p.returncode}')
                            try:
                                req('/v1/models')
                                break
                            except OSError:
                                time.sleep(1)
                        else:
                            raise RuntimeError('server not ready')
                        warm = chat('Name twelve animals in a comma-separated list.',16)
                        results = [chat(prompt,64) for prompt in prompts]
                        (out / (name+'.json')).write_text(json.dumps({'model':path, 'warm':warm, 'results':results,'peak_mib':peak[0]}))
                    finally:
                        p.terminate()
                        p.wait(timeout=30)
            finally:
                stop.set()
                thread.join()
            print('FINISH',name,'peak_mib',peak[0],flush=True)
print('DONE',flush=True)
