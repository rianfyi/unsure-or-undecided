#!/usr/bin/env python3
"""Print the two headline ranges of the abstract from results/.

2.0-57 times: unresolved / agreeing completion-token multipliers of the initial comparison
(results/arms.csv, primary run, capped lower bounds left out).
81-99%: share of the log premium that the directive removes on the 47 extension articles,
1 - theta_D / theta_V0 for four models and two wordings (D, Db), with theta from
N.all.prim.C.theta in results/study3_derived/keys_A_<model>.json.
"""
import csv, json
from pathlib import Path

R = Path(__file__).resolve().parents[2] / 'results'
m = [float(r['multiplier']) for r in csv.DictReader((R / 'arms.csv').open())
     if r['instruction'] == 'unresolved' and r['source_run'] == 'primary' and r['lower_bound_flag'] == 'false']
print(f'initial comparison, unresolved / agreeing: {min(m):.1f} to {max(m):.0f} times ({len(m)} model-corpus estimates)')
s = []
for model in ('qwen', 'gptoss20b', 'olmo7t', 'gptoss120b'):
    t = json.loads((R / f'study3_derived/keys_A_{model}.json').read_text())['N.all.prim.C.theta']
    s += [1 - t[arm]['mean'] / t['V0']['mean'] for arm in ('D', 'Db')]
print(f'extension, log premium removed by the directive: {100 * min(s):.0f}% to {100 * max(s):.0f}% ({len(s)} model-wording estimates)')
