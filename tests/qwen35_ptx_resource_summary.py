#!/usr/bin/env python3
"""Compare ptxas sm_120 resource reports for sm_80 vs sm_120 source PTX."""
from pathlib import Path
import re
import statistics
import sys
if len(sys.argv)!=2:raise SystemExit('usage: qwen35_ptx_resource_summary.py ARTIFACT_DIR')
root=Path(sys.argv[1])
def parse(path):
    raw=path.read_bytes()
    text=raw.decode('utf-16') if raw.startswith((b'\xff\xfe',b'\xfe\xff')) else raw.decode('utf-8-sig',errors='replace')
    sections=re.split(r"ptxas info\s*:\s*Compiling entry function '([^']+)'",text)
    results={}
    for i in range(1,len(sections),2):
        name,body=sections[i],sections[i+1]
        reg=re.search(r'Used (\d+) registers',body)
        spill=re.search(r'(\d+) bytes spill stores, (\d+) bytes spill loads',body)
        if not reg or not spill:raise ValueError(f'{path}: missing statistics for {name}')
        results[name]=(int(reg[1]),int(spill[1]),int(spill[2]))
    if not results:raise ValueError(f'{path}: no kernels')
    return results
for kind in ('f16','f32'):
    a,b=(parse(root/arch/(kind+'-on-sm120-ptxas.log')) for arch in ('sm_80','sm_120'))
    if a.keys()!=b.keys():raise ValueError('kernel entry sets differ')
    changes=[b[k][0]-a[k][0] for k in a]
    print(kind,'entries',len(a),'sm80_ptx_reg_range',min(x[0] for x in a.values()),max(x[0] for x in a.values()),
          'sm120_ptx_reg_range',min(x[0] for x in b.values()),max(x[0] for x in b.values()),
          'reg_delta_median',statistics.median(changes),'increased',sum(x>0 for x in changes),'decreased',sum(x<0 for x in changes),
          'sm80_entries_with_spills',sum(x[1]!=0 or x[2]!=0 for x in a.values()),
          'sm120_entries_with_spills',sum(x[1]!=0 or x[2]!=0 for x in b.values()))
    for arch,rows in [('sm80',a),('sm120',b)]:
        for name,value in rows.items():
            if value[1] or value[2]: print(' ',arch,'spill_entry',name,value)
    output_bit='0' if kind=='f16' else '1'
    for codebook in (1,2):
        for cfg in (0,1):
            prefix=f'_Z16exl3_gemv_kernelILi4ELb{output_bit}ELi{codebook}ELi0ELi{cfg}E'
            keys=[k for k in a if k.startswith(prefix)]
            if len(keys)!=1:raise ValueError(f'expected one 4bpw cb={codebook} cfg={cfg}, got {len(keys)}')
            k=keys[0]
            print('  4bpw','cb',codebook,'cfg',cfg,'sm80',a[k],'sm120',b[k])
