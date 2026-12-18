#!/usr/bin/env python3
"""Opt-in Windows CUDA graph A/B; set G5A_MODEL_2B and G5A_MODEL_27B."""
import json,os,pathlib,subprocess,threading,time,urllib.request
out=pathlib.Path(os.environ.get('G5A_OUTPUT', '../g5a-ab'));out.mkdir(exist_ok=True)
url='http://127.0.0.1:18092'
models={'2B':os.environ['G5A_MODEL_2B'],'27B':os.environ['G5A_MODEL_27B']}
def req(path,body=None):
 return json.load(urllib.request.urlopen(urllib.request.Request(url+path,None if body is None else json.dumps(body).encode(),{'Content-Type':'application/json'}),timeout=1200))
def chat(prompt,n):
 t=time.monotonic();r=req('/v1/chat/completions',dict(messages=[dict(role='user',content=prompt)],max_tokens=n,temperature=0,seed=42,enable_thinking=False,logprobs=True,top_logprobs=1));return {'usage':r['usage'],'reason':r['choices'][0]['finish_reason'],'ids':[x['token_id'] for x in r['choices'][0]['logprobs']['content']],'wall_s':time.monotonic()-t}
for model,path in models.items():
 for graph in ('0','1'):
  name=f'{model}-packed-{graph}';print('START',name,flush=True);peak=[0];stop=threading.Event()
  def monitor():
   while not stop.is_set():
    try:
     v=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=5);peak[0]=max(peak[0],int(v.strip().splitlines()[0]))
    except Exception: pass
    stop.wait(.5)
  env=dict(os.environ,EXLLAMA_CUDA_GRAPH=graph,EXLLAMA_PACKED_FP16_ACTIVATIONS='0',EXLLAMA_BATCHED_PREFILL='1')
  logpath=out/(name+'.log');monitor_thread=threading.Thread(target=monitor);monitor_thread.start()
  try:
   with logpath.open('wb') as log:
    p=subprocess.Popen([r'target\release\exllama-server.exe','--host','127.0.0.1','--port','18092','--model',path,'--gpu-weight-mode','packed','--recurrent-state-dtype','fp16','--instances','1','--context-size','1024','--prefill-batch-size','32','--max-tokens','32'],stdout=log,stderr=log,env=env)
    try:
     for _ in range(300):
      if p.poll() is not None: raise RuntimeError(f'server exited {p.returncode}')
      try: req('/v1/models');break
      except OSError: time.sleep(1)
     else: raise RuntimeError('server not ready')
     warm=chat('Name animals in a comma-separated list.',8)
     results=[chat(p,32) for p in ['List all the integers from one to one hundred, spelled out in English, with a comma between them.','Explain how a bicycle works, describing the roles of its components.']]
     (out/(name+'.json')).write_text(json.dumps({'model':path,'warm':warm,'results':results,'peak_mib':peak[0]}))
    finally: p.terminate();p.wait(timeout=30)
  except Exception as e: print('ERROR',name,repr(e),flush=True)
  finally: stop.set();monitor_thread.join()
  print('FINISH',name,'peak_mib',peak[0],flush=True)
print('DONE',flush=True)
