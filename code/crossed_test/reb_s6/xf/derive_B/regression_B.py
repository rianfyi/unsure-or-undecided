"""Independent Route-B reproduction of the six pinned P3 Table-17 entries."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def records(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

def paired_t(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    assert n > 1 and np.isfinite(v).all()
    mean = float(v.mean())
    half = float(t.ppf(.975, n - 1) * v.std(ddof=1) / math.sqrt(n))
    return mean, mean-half, mean+half

def main():
    sources = {'anchor': ['out_anchor_a_s4200', 'out_anchor_a_s4300'], '20b': ['out_20b_a']}
    expected = {
        'anchor': [(0.80, .69, .91), (1.55, 1.45, 1.65), (1.27, 1.19, 1.35)],
        '20b': [(.75, .69, .81), (3.28, 2.99, 3.60), (1.11, 1.03, 1.19)],
    }
    pairs = [('declarative decision / permission', 'A0a', 'P'),
             ('claim alone / declarative decision', 'A1a', 'A0a'),
             ('command with claim / command', 'I1a', 'I0a')]
    result = {'status': 'PASS', 'method': 'log arithmetic rep means, paired article t, df=n-1',
              'models': {}, 'source_hashes': {}}
    for model, units in sources.items():
        task_path = ROOT / f'analysis/p3/tasks/p3_{model}_a.jsonl'
        tasks = {r['key']: r for r in records(task_path)}
        result['source_hashes'][str(task_path.relative_to(ROOT))] = sha(task_path)
        costs = defaultdict(list)
        cap_counts = defaultdict(int)
        seen = set()
        for unit in units:
            path = ROOT / f'analysis/p3/out/{unit}/rows.jsonl'
            result['source_hashes'][str(path.relative_to(ROOT))] = sha(path)
            done = json.loads((path.parent / 'DONE').read_text())
            header = json.loads((path.parent / 'header.json').read_text())
            rows = records(path)
            assert len(rows) == 1880
            assert done['sha256'] == sha(path)
            for row in rows:
                task = tasks[row['key']]
                rep_key = (unit, row['key'], row['rep'])
                assert rep_key not in seen
                seen.add(rep_key)
                c = row.get('completion_tokens')
                if isinstance(c, int) and not isinstance(c, bool):
                    group = (str(task['doc']), task['meta']['arm'])
                    costs[group].append(max(1, c))
                    cap_counts[group] += row.get('finish_reason') == 'length' or c >= header['max_tokens']
        articles = sorted({a for a, arm in costs if all((a, x) in costs for x in ('A0a','A1a','I0a','I1a','P'))}, key=int)
        assert len(articles) == 47
        assert all(len(v)==8*len(units) for v in costs.values())
        r = []
        for i, (name, numerator, denominator) in enumerate(pairs):
            values = [math.log(np.mean(costs[a,numerator])) - math.log(np.mean(costs[a,denominator])) for a in articles]
            log_stats = paired_t(values)
            stats = tuple(math.exp(x) for x in log_stats)
            rounded = tuple(float(f'{x:.2f}') for x in stats)
            passed = rounded == expected[model][i]
            if not passed:
                result['status'] = 'FAIL'
            item = {'id': name, 'numerator': numerator, 'denominator': denominator,
                    'n_articles': len(articles), 'n_rows': sum(len(costs[a,c]) for a in articles for c in (numerator,denominator)),
                    'n_capped': sum(cap_counts[a,c] for a in articles for c in (numerator,denominator)),
                    'point': stats[0], 'lo': stats[1], 'hi': stats[2], 'rounded': rounded,
                    'expected': expected[model][i], 'pass': passed}
            r.append(item)
            print(f'{model}: {name}: {stats[0]:.2f} [{stats[1]:.2f},{stats[2]:.2f}] {"PASS" if passed else "FAIL"}')
        result['models'][model] = r
    (HERE / 'regression_gate_B.json').write_text(json.dumps(result, indent=2) + '\n')
    assert result['status'] == 'PASS', 'REGRESSION GATE FAILED: STOP'
    return result

if __name__ == '__main__':
    main()
