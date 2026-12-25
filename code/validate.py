#!/usr/bin/env python3
"""Verify payload hashes, syntax, data formats, and figure data references."""
from pathlib import Path
import argparse, ast, csv, hashlib, json, re

BASE=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    manifest=json.loads((BASE/'manifest.json').read_text())
    expected={x['path'] for x in manifest['files']}|{'manifest.json'}
    actual={str(x.relative_to(BASE)) for x in BASE.rglob('*') if x.is_file()
            and x.relative_to(BASE).parts[0] not in {'.git','data','work','data.tar.zst'}}
    assert actual==expected, 'Unlisted or missing files'
    counts={'hashes':0,'python':0,'json':0,'jsonl':0,'csv':0}
    for item in manifest['files']:
        f=BASE/item['path'];raw=f.read_bytes()
        assert len(raw)==item['bytes']
        assert hashlib.sha256(raw).hexdigest()==item['sha256'],item['path']
        counts['hashes']+=1
        if f.suffix=='.py':ast.parse(raw.decode(),filename=item['path']);counts['python']+=1
        if f.suffix=='.json':json.loads(raw);counts['json']+=1
        if f.suffix=='.jsonl':
            for line in raw.decode().splitlines():
                if line.strip():json.loads(line)
            counts['jsonl']+=1
        if f.suffix=='.csv':
            list(csv.reader(raw.decode().splitlines()));counts['csv']+=1
        assert not any(x in f.parts for x in ['__pycache__','__MACOSX','.cache','.venv'])
        assert not re.search(r'(?:^|/)(?:rows|turn1|run_records|grade|toks|think_G\d)\.jsonl$',item['path'])
        assert f.suffix not in {'.log','.out','.err','.env','.pem'}
    refs=0
    for f in (BASE/'figures').glob('*.tex'):
        for ref in re.findall(r'(?:figs/)?data/[\w.\-]+\.csv',f.read_text()):
            assert (BASE/'figures'/ref.removeprefix('figs/')).is_file(),ref
            refs+=1
    for f in (BASE/'results/held_out_test/reb_s8/xfam').glob('prediction*.json'):
        assert hashlib.sha256(f.read_bytes()).hexdigest()==f.with_name(f.name+'.sha256').read_text().split()[0]
    counts['figure_data_references']=refs
    print(json.dumps(counts,sort_keys=True))

if __name__=='__main__':main()
