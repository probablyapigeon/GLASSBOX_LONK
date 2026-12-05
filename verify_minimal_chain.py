"""Verify exported matched replay records, not native live chronology.
Python 3.10+, standard library only. Do not run with -O.
Usage: python verify_minimal_chain.py
"""
import copy
import hashlib
import json
from pathlib import Path

HEAD = "a5b2a062360641d9f75066eb8ed2c15b991c6bdf0e57151b2c5bf16209e5d5f9"

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()

def verify(doc, anchor=HEAD):
    if doc['schema'] != 'lonk-minimal-replay-chain-v1' or len(doc['records']) != 2:
        raise ValueError('Invalid schema or count')
    prev = None
    for i, r in enumerate(doc['records']):
        if r['index'] != i or r['previous_hash'] != prev or digest({k:v for k,v in r.items() if k != 'hash'}) != r['hash']:
            raise ValueError(f'Invalid record {i}')
        prev = r['hash']
    if prev != doc['head'] or prev != anchor:
        raise ValueError('Invalid head')
    return True

def main():
    doc = json.loads(Path(__file__).with_name('reviewer_minimal_chain.json').read_text(encoding='utf-8'))
    verify(doc)
    print('PASS: original chain, head:', HEAD)
    tests = [
        ('changed action', lambda d:d['records'][0]['actual'].__setitem__('action','WAIT')),
        ('broken link', lambda d:d['records'][1].__setitem__('previous_hash','0'*64)),
        ('reordered', lambda d:d['records'].reverse()),
        ('deleted', lambda d:d['records'].pop()),
        ('changed head', lambda d:d.__setitem__('head','0'*64)),
    ]
    def rewrite(d):
        d['records'][0]['actual']['action']='WAIT'
        prev=None
        for r in d['records']:
            r['previous_hash']=prev
            r['hash']=digest({k:v for k,v in r.items() if k!='hash'})
            prev=r['hash']
        d['head']=prev
    tests.append(('fully rehashed rewrite against original anchor', rewrite))
    for name, mutate in tests:
        altered=copy.deepcopy(doc)
        mutate(altered)
        try:
            verify(altered)
        except ValueError:
            print('PASS: rejected', name)
        else:
            raise RuntimeError('Unexpected acceptance: '+name)

if __name__=='__main__':
    main()
