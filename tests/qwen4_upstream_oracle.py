"""Opt-in upstream Qwen4 full-logit fixture; requires pinned ExLlamaV3 + CUDA.

Usage: python tests/qwen4_upstream_oracle.py CHECKPOINT OUTPUT_JSON
"""
import json
import sys
import torch
from exllamav3 import Config,Model,Cache
if len(sys.argv) != 3:
    raise SystemExit('usage: qwen4_upstream_oracle.py CHECKPOINT OUTPUT_JSON')
path, out = sys.argv[1:]
print('CUDA',torch.cuda.get_device_name(0),flush=True)
c=Config.from_directory(path)
print('CONFIG',type(c).__name__,flush=True)
m=Model.from_config(c)
print('MODEL',type(m).__name__,flush=True)
cache=Cache(m,max_num_tokens=2048)
print('LOADING',flush=True)
m.load(progressbar=False)
print('LOADED',flush=True)
ids=[9419,11,1814,0,198,64,65,66]
params={'attn_mode':'flash_attn','cache':cache,'past_len':0,'batch_shape':(1,2048)}
m.prefill(input_ids=torch.tensor([ids[:3]],dtype=torch.long),params=params)
states=params.get('recurrent_states')
rows=[]
for i in range(3,len(ids)):
 params={'attn_mode':'flash_attn','cache':cache,'past_len':i,'batch_shape':(1,2048),'recurrent_states':states}
 with torch.inference_mode(): v=m.forward(input_ids=torch.tensor([[ids[i]]],dtype=torch.long),params=params)
 rows.append(v.float().cpu().reshape(-1).tolist())
 print('POSITION',i,'VOCAB',len(rows[-1]),'ARGMAX',max(range(len(rows[-1])),key=rows[-1].__getitem__),flush=True)
if states:
 for s in states:s.free()
with open(out,'w') as f:json.dump({'ids':ids,'logits':rows},f,allow_nan=False)
print('FIXTURE_COMPLETE',out,flush=True)
