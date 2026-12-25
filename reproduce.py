#!/usr/bin/env python3
"""Re-run the archived derivations and compare every output with each published copy of it.

    python reproduce.py --list
    python reproduce.py extension-A                 # one derivation
    python reproduce.py --all --jobs 8              # all of them, summary in reproduce_report.json

Each derivation runs in a fresh directory under --work. Its inputs are copied from --data (the
unpacked data.tar.zst). Nothing in this folder or in --data is modified. After the comparison, the
directory keeps only the files the derivation wrote.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse, csv, json, math, os, re, shutil, subprocess, sys, time

HERE = Path(__file__).resolve().parent
ENTRIES = json.loads((HERE / 'code/derivations.json').read_text())
LAYOUT = json.loads((HERE / 'code/source_layout.json').read_text())
PUBLISHED = {}  # stage path -> every published copy (results/, figures/, data files under code/ and tasks/)
for x in LAYOUT:
    if not x['path'].endswith('.py'): PUBLISHED.setdefault(x['stage_path'], []).append(HERE / x['path'])
TOL = 1e-9
PROVENANCE_KEY = re.compile(r'(?i)(sha|hash|digest|path|file|source|version|python|numpy|scipy|pandas|sklearn|utc|time|date|host|log|receipt|spec|ledger|snapshot|stage2|segment|trigger|timing|instance_id|header|done_|/prov/|^/inputs/|^/integrity/)')
PROVENANCE_VAL = re.compile(r'^[0-9a-f]{12,64}$|/path/to/|^/|\.log$|^\d{4}-\d\d-\d\d[T ]\d\d:\d\d')


def stage(name, work, data):
    dest = work / name
    if dest.exists():
        for d in [dest, *dest.rglob('*')]:
            if d.is_dir() and not d.is_symlink(): d.chmod(0o755)  # some derivations lock their output folders
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    (dest / 'notes').mkdir()
    for x in LAYOUT:
        t = dest / x['stage_path']; t.parent.mkdir(parents=True, exist_ok=True)
        s = HERE / x['path']
        if s.suffix == '.py':
            t.write_text(s.read_text().replace('/path/to/repo', str(dest)).replace('/path/to/data', str(dest)))
        elif not t.exists():
            shutil.copyfile(s, t)
    item = ENTRIES[name]
    for rel in item.get('inputs', []):
        s = data / rel
        if not s.exists(): raise SystemExit(f'{name}: missing input {s} (unpack data.tar.zst into --data)')
        t = dest / rel; t.parent.mkdir(parents=True, exist_ok=True)
        if t.exists(): t.unlink()
        shutil.copyfile(s, t)
    for rel in item.get('outputs', []):
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
    if not (dest / 'figs').exists(): (dest / 'figs').symlink_to(dest / 'analysis/v48/figs', target_is_directory=True)
    t = dest / item['stage_path']; t.parent.mkdir(parents=True, exist_ok=True)
    t.write_text((HERE / item['source']).read_text().replace('/path/to/repo', str(dest)).replace('/path/to/data', str(dest)))
    return dest


def snapshot(root):
    return {p: (st.st_size, st.st_mtime_ns) for p in root.rglob('*') if p.is_file() and not p.is_symlink()
            for st in [p.stat()]}


def leaves(x, p=''):
    if isinstance(x, dict):
        for k, v in x.items(): yield from leaves(v, f'{p}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x): yield from leaves(v, f'{p}[{i}]')
    else:
        yield p, x


def load(f):
    if f.suffix == '.jsonl': return [json.loads(l) for l in f.open() if l.strip()]
    if f.suffix == '.json': return json.loads(f.read_text())
    if f.suffix in ('.csv', '.tsv'): return list(csv.reader(f.open(), delimiter='\t' if f.suffix == '.tsv' else ','))
    return None


def as_num(v):
    if isinstance(v, bool): return None
    try: return float(v)
    except (TypeError, ValueError): return None


def compare(new, old):
    """exact | numbers-match | numbers-match, provenance fields differ | MISMATCH | text-differs"""
    if new.read_bytes() == old.read_bytes(): return 'exact', []
    try: A, B = load(new), load(old)
    except Exception: A = B = None
    if A is None or B is None: return 'text-differs', []
    la, lb = dict(leaves(A)), dict(leaves(B))
    prov, bad = [], []
    for k in sorted(set(la) | set(lb)):
        u, v = la.get(k, '<absent>'), lb.get(k, '<absent>')
        if u == v or {u, v} <= {None, ''}: continue
        x, y = as_num(u), as_num(v)
        if x is not None and y is not None and (math.isclose(x, y, rel_tol=TOL, abs_tol=1e-12) or (math.isnan(x) and math.isnan(y))):
            continue
        if PROVENANCE_KEY.search(k) or any(isinstance(s, str) and PROVENANCE_VAL.search(s) for s in (u, v)):
            prov.append(k)
        else:
            bad.append((k, str(u)[:80], str(v)[:80]))
    if bad: return 'MISMATCH', bad[:20]
    return ('numbers-match, provenance fields differ' if prov else 'numbers-match'), prov[:20]


def run(name, work, data, timeout):
    item = ENTRIES[name]
    t0 = time.time()
    dest = stage(name, work, data)
    before = snapshot(dest)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', **item.get('env', {}))
    for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        env.setdefault(k, '1')  # one BLAS thread per derivation; --jobs runs them side by side
    dirs = {str(dest), str(dest / 'analysis')} | {str((dest / x['stage_path']).parent) for x in LAYOUT
            if x['path'].endswith('.py') and not ((dest / x['stage_path']).parent / 'select.py').exists()}
    env['PYTHONPATH'] = os.pathsep.join(sorted(dirs))
    args = [a.replace('{root}', str(dest)) for a in item.get('args', [])]
    with open(work / f'{name}.log', 'w') as log:
        try:
            rc = subprocess.run([sys.executable, str(dest / item['stage_path']), *args], cwd=dest / item.get('cwd', '.'),
                                env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    after = snapshot(dest)
    outputs = sorted(str(p.relative_to(dest)) for p, s in after.items() if before.get(p) != s)
    rep = {'derivation': name, 'rc': rc, 'seconds': round(time.time() - t0, 1), 'outputs': {}}
    known = item.get('known_differences', {})
    for rel in outputs:
        if rel not in PUBLISHED:
            rep['outputs'][rel] = {'verdict': 'not published'}
        for pub in PUBLISHED.get(rel, []):
            if rel in known:
                v, detail = 'known difference', known[rel]
            else:
                v, detail = compare(dest / rel, pub)
            rep['outputs'][str(pub.relative_to(HERE))] = {'verdict': v, 'detail': detail, 'written_as': rel}
    for p, s in after.items():
        if before.get(p) == s and os.access(p.parent, os.W_OK | os.X_OK): p.unlink()  # staged copies the derivation did not write
    ok = rc == 0 and not any(o['verdict'] in ('MISMATCH', 'text-differs') for o in rep['outputs'].values())
    compared = any(o['verdict'] != 'not published' for o in rep['outputs'].values())
    rep['status'] = 'CHECK' if not ok else 'REPRODUCES' if compared else 'NO PUBLISHED OUTPUT'
    n = {}
    for o in rep['outputs'].values(): n[o['verdict']] = n.get(o['verdict'], 0) + 1
    print(f"{name:40s} {rep['status']:10s} rc={rc} {rep['seconds']:7.1f}s {n}", flush=True)
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('names', nargs='*', choices=[[]] + sorted(ENTRIES), metavar='derivation')
    p.add_argument('--all', action='store_true')
    p.add_argument('--list', action='store_true')
    p.add_argument('--data', type=Path, default=HERE / 'data')
    p.add_argument('--work', type=Path, default=HERE / 'work')
    p.add_argument('--jobs', type=int, default=1)
    p.add_argument('--timeout', type=int, default=7200)
    a = p.parse_args()
    if a.list:
        for k, v in ENTRIES.items(): print(f"{k:40s} {v['source']}")
        return
    names = sorted(ENTRIES) if a.all else a.names
    if not names: p.error('name a derivation, or use --all or --list')
    a.work.mkdir(parents=True, exist_ok=True)
    data, work = a.data.resolve(), a.work.resolve()
    with ThreadPoolExecutor(a.jobs) as ex:
        reps = list(ex.map(lambda n: run(n, work, data, a.timeout), names))
    out = {'tolerance': TOL, 'derivations': reps,
           'reproduces': sum(r['status'] == 'REPRODUCES' for r in reps),
           'no_published_output': sorted(r['derivation'] for r in reps if r['status'] == 'NO PUBLISHED OUTPUT'), 'total': len(reps)}
    if a.all:
        made = {k for r in reps for k, o in r['outputs'].items() if o['verdict'] != 'not published'}
        frozen = json.loads((HERE / 'code/frozen_results.json').read_text())
        rest = sorted(x['path'] for x in LAYOUT if x['path'].startswith('results/') and x['path'] not in made)
        out['frozen_records'] = [x for x in rest if x in frozen]
        out['published_files_not_rederived'] = [x for x in rest if x not in frozen]
    (work / 'reproduce_report.json').write_text(json.dumps(out, indent=1))
    print(f"{out['reproduces']}/{out['total']} derivations reproduce; {len(out['no_published_output'])} have no published output "
          f"to compare ({', '.join(out['no_published_output'])}); report: {work / 'reproduce_report.json'}")


if __name__ == '__main__':
    main()
