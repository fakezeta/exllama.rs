#!/usr/bin/env python3
"""Opt-in upstream memory/device inventory for the fixed 1024-token workload.

Usage: python qwen35_upstream_memory_inventory.py CHECKPOINT OUTPUT_JSON
Run on the pinned upstream CUDA venv in isolation. Torch allocator counters
exclude raw CUDA allocations by extensions; driver free memory is not a WDDM
headroom guarantee. The inventories describe logical module placement, not a
complete enumeration of C++-owned tensors or shared storages.
"""
from collections import Counter
import json
from pathlib import Path
import sys
import torch
from exllamav3 import Model,Cache
from exllamav3.architecture.qwen3_5 import Qwen3_5VLBaseConfig,Qwen3_5VLModel
if len(sys.argv)!=3: raise SystemExit('usage: qwen35_upstream_memory_inventory.py CHECKPOINT OUTPUT_JSON')
path,out=sys.argv[1:]
class TextOnlyQwen35Config(Qwen3_5VLBaseConfig):
    arch_string='Qwen3_5ForConditionalGeneration'
config=TextOnlyQwen35Config(path,text_model=Qwen3_5VLModel)
model=Model.from_config(config)
cache=Cache(model,max_num_tokens=1024,max_batch_size=1,recurrent_dtype=torch.float16)
def snap(label):
    torch.cuda.synchronize()
    free,total=torch.cuda.mem_get_info()
    d={'label':label,'torch_allocated_bytes':torch.cuda.memory_allocated(),
       'torch_reserved_bytes':torch.cuda.memory_reserved(),
       'torch_peak_allocated_bytes':torch.cuda.max_memory_allocated(),
       'torch_peak_reserved_bytes':torch.cuda.max_memory_reserved(),
       'driver_free_bytes':free,'driver_total_bytes':total}
    print('MEMORY',json.dumps(d),flush=True)
    return d
snapshots=[snap('before_load')]
model.load(progressbar=False,max_chunk_size=256)
snapshots.append(snap('after_load'))
placement=[]
for m in model.modules:
    key=getattr(m,'key',None)
    if key is not None:
        placement.append({'key':key,'type':type(m).__name__,'device':str(getattr(m,'device',None))})
print('PLACEMENT',dict(Counter(row['device'] for row in placement)),flush=True)
embeddings=[]
for m in model.modules:
    if 'embed_tokens' not in (getattr(m,'key',None) or ''): continue
    obj=getattr(m,'embedding',None)
    weight=getattr(obj,'weight',None)
    row={'key':m.key,'module_device':str(getattr(m,'device',None)),'embedding_type':type(obj).__name__}
    if torch.is_tensor(weight):
        row.update(weight_device=str(weight.device),weight_dtype=str(weight.dtype),weight_shape=list(weight.shape),weight_bytes=weight.numel()*weight.element_size())
    embeddings.append(row)
    print('EMBEDDING',json.dumps(row),flush=True)
prompt=[9419,11,1814,0,198,64,65,66]*4
params={'attn_mode':'flash_attn','cache':cache,'past_len':0,'batch_shape':(1,1024)}
with torch.inference_mode():
    model.prefill(input_ids=torch.tensor([prompt[:-1]],dtype=torch.long),params=params)
    p={'attn_mode':'flash_attn','cache':cache,'past_len':len(prompt)-1,'batch_shape':(1,1024),'recurrent_states':params.get('recurrent_states')}
    logits=model.forward(input_ids=torch.tensor([[prompt[-1]]],dtype=torch.long),params=p).float().cpu()
    snapshots.append(snap('after_prefill'))
    ids=[]
    for i in range(64):
        ids.append(int(logits.argmax()))
        p={'attn_mode':'flash_attn','cache':cache,'past_len':len(prompt)+i,'batch_shape':(1,1024),'recurrent_states':params.get('recurrent_states')}
        logits=model.forward(input_ids=torch.tensor([[prompt[i%8]]],dtype=torch.long),params=p).float().cpu()
        if i in (7,31,63): snapshots.append(snap(f'after_{i+1}_decode'))
Path(out).write_text(json.dumps({'snapshots':snapshots,'placement':placement,'embeddings':embeddings,'ids':ids}))
