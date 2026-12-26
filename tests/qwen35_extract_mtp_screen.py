#!/usr/bin/env python3
"""Extract a mixed-checkpoint MTP interaction fixture, without requantizing.

This opt-in development tool fetches only the contiguous MTP tensor range from
one pinned public EXL3 safetensors file. The result is a draft shard, not a
complete model; combining it with a different target is strictly an interaction
screen and does not establish checkpoint provenance or MTP/non-MTP parity.

Usage: python tests/qwen35_extract_mtp_screen.py OUTPUT.safetensors
The output must not already exist. Provenance is printed as JSON to stdout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import urllib.request

REVISION='eb65bdf9b9db3a774b9a8a6ab45bcb80b9a233e2'
URL=f'https://huggingface.co/yeasah/Qwen3.5-2B-exl3/resolve/{REVISION}/model.safetensors'
# Published LFS oid for the whole source file; a range fetch does not verify it.
SOURCE_LFS_SHA256='3081101ece35f5e9128b064dfa98ae3613356b155cabf01499b15400ad1d538a'


def fetch_range(lo,hi):
    req=urllib.request.Request(URL,headers={'Range':f'bytes={lo}-{hi}'})
    with urllib.request.urlopen(req,timeout=120) as response:
        content_range=response.headers.get('Content-Range','')
        if response.status!=206 or not content_range.startswith(f'bytes {lo}-{hi}/'):
            raise RuntimeError(f'invalid range response: {response.status} {content_range}')
        data=response.read(hi-lo+1)
    if len(data)!=hi-lo+1:
        raise RuntimeError('short range response')
    return data


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    size=struct.unpack('<Q',fetch_range(0,7))[0]
    if size>8_000_000:
        raise ValueError('unexpected safetensors header size')
    header=json.loads(fetch_range(8,7+size))
    items=sorted(((key,value) for key,value in header.items() if key.startswith('mtp.')),
                 key=lambda item:item[1]['data_offsets'][0])
    if len(items)!=39:
        raise ValueError(f'unexpected MTP tensor count: {len(items)}')
    lo=items[0][1]['data_offsets'][0]
    hi=items[-1][1]['data_offsets'][1]
    cursor=lo
    for _,value in items:
        start,end=value['data_offsets']
        if start!=cursor or end<start:
            raise ValueError('MTP data is not one contiguous non-overlapping range')
        cursor=end
    if cursor!=hi or hi-lo>64*1024*1024:
        raise ValueError('unexpected MTP data size')
    data=fetch_range(8+size+lo,7+size+hi)
    subset={key:{'dtype':value['dtype'],'shape':value['shape'],
                 'data_offsets':[value['data_offsets'][0]-lo,value['data_offsets'][1]-lo]}
            for key,value in items}
    raw=json.dumps(subset,separators=(',',':')).encode()
    raw+=b' '*((-len(raw))%8)
    with args.output.open('xb') as out:
        out.write(struct.pack('<Q',len(raw)))
        out.write(raw)
        out.write(data)
    print(json.dumps({'source':URL,'source_lfs_sha256_unverified':SOURCE_LFS_SHA256,
                      'source_header_bytes':size,'tensor_count':len(items),
                      'source_data_range':[lo,hi],'payload_sha256':hashlib.sha256(data).hexdigest(),
                      'output_sha256':hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      'output_bytes':args.output.stat().st_size},indent=2))


if __name__ == '__main__':
    main()
