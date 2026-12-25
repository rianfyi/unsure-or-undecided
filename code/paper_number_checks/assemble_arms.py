"""Assemble analysis/v17/arms.csv, the multipliers behind Figures 1-3, from the reconciled key files.

Every row copies theta, ci95_lo, ci95_hi, multiplier and n_units from the leaf that its source_leaf
column names; nothing is estimated here. The original table came from a one-off command in W253
(76 rows, Nemotron Wikipedia leaf names then corrected to two.all.theta) and four Olmo permission-run
rows appended in W253b. This script writes the same rows in the same order and format.
"""
import csv
import json
import os
import re

ROOT = '/path/to/repo'
OUT = os.path.join(ROOT, 'analysis/v17/arms.csv')
HEADER = ['model', 'corpus', 'instruction', 'theta', 'ci95_lo', 'ci95_hi', 'multiplier',
          'lower_bound_flag', 'n_units', 'source_note', 'source_leaf', 'source_run']
K2 = 'K2-Horizon-7B'

CONSTRUCTED = [
    ('Qwen3.8-27B INT4', 'analysis/w192/reconcile/keys_A_r.json', 'W192c_ARBC_RECONCILE_2026-09-20.md'),
    ('Qwen3.8-27B bf16', 'analysis/w214/qwen_bf16/keys_A.json', 'W214_ARBC_RECONCILE_qwen_bf16_2026-09-21.md'),
    ('gpt-oss-20b', 'analysis/w213/gptoss20b/B/keys_B.json', 'W214_ARBC_RECONCILE_gptoss20b_2026-09-21.md'),
    ('Nemotron-3-Nano-30B', 'analysis/w214/nemo30b/keys_A_r.json', 'W214_ARBC_RECONCILE_nemo30b_2026-09-21.md'),
    ('Olmo-3-32B-Think', 'analysis/w214/olmo32t/keys_A.json', 'W214_ARBC_RECONCILE_olmo32t_2026-09-21.md'),
    (K2, 'analysis/w214/k2h7b/keys_A.json', 'W214_ARBC_RECONCILE_k2h7b_2026-09-21.md'),
]
FAMILIES = [('C0V0', 'unresolved'), ('C1V0', 'clause'), ('C0V1', 'rule'), ('C1V1', 'rule+clause'),
            ('D', 'directive'), ('L', 'licence')]
WIKIPEDIA = [
    ('Qwen3.8-27B INT4', 'analysis/w220/qwen/keys_A_r.json', 'W220_ARBN_RECONCILE_qwen_2026-09-21.md', 'two.theta'),
    ('Qwen3.8-27B bf16', 'analysis/w220/qwen_bf16/keys_A.json', 'W220_ARBN_RECONCILE_qwen_bf16_2026-09-21.md', 'two.theta'),
    ('gpt-oss-20b', 'analysis/w220/gptoss20b/keys_A_r.json', 'W220_ARBN_RECONCILE_gptoss20b_2026-09-21.md+W220b_PASS2', 'two.theta'),
    ('Nemotron-3-Nano-30B', 'analysis/w219/nemo30b/A/keys_A.json', 'W220_ARBN_RECONCILE_nemo30b_2026-09-21.md', 'two.all.theta'),
    (K2, 'analysis/w220/k2h7b/keys_A_r.json', 'W220_ARBN_RECONCILE_k2h7b_2026-09-21.md', 'two.theta'),
    ('Olmo-3-32B-Think', 'analysis/w220/olmo32t/keys_A_r.json', 'W220_ARBN_RECONCILE_olmo32t_2026-09-21.md', 'two.theta'),
]
ARMS = [('V0', 'unresolved'), ('V1', 'rule'), ('D', 'directive'), ('L', 'licence')]
PERMISSION = [
    ('Qwen3.8-27B INT4', 'analysis/w229/qwen/keys_A.json', 'W229_P1_RECONCILE_qwen_2026-09-21.md', ''),
    ('gpt-oss-20b', 'analysis/w229/gptoss20b/keys_A_r.json', 'W229_P1_RECONCILE_gptoss20b_2026-09-21.md', ''),
    ('Nemotron-3-Nano-30B', 'analysis/w229/nemo30b/keys_A_r.json', 'W229_P1_RECONCILE_nemo30b_2026-09-21.md', ''),
    (K2, 'analysis/w229/k2h7b/keys_A.json', 'W229_P1_RECONCILE_k2h7b_2026-09-21.md', 'res.all.'),
    ('Olmo-3-32B-Think', 'analysis/w229/olmo32t/keys_A.json', 'W229_P1_RECONCILE_olmo32t_2026-09-21.md', ''),
]
P1_ARMS = [('P', 'permission'), ('D', 'directive_p1run')]

# (model, corpus, instruction, lower_bound_flag, source_note, source_leaf, source_run)
ROWS = []
for m, f, note in CONSTRUCTED:
    for fam, instr in FAMILIES:
        ROWS.append((m, 'constructed', instr, m == K2 and fam == 'C0V0', note,
                     'theta.%s.{mean,ci95_lo,ci95_hi,mult} in %s' % (fam, f), 'primary'))
for m, f, note, pre in WIKIPEDIA:
    for arm, instr in ARMS:
        ROWS.append((m, 'wikipedia', instr, False, note,
                     '%s.%s.{mean,ci95_lo,ci95_hi,relcost} in %s' % (pre, arm, f), 'primary'))
for m, f, note, res in PERMISSION:
    for corpus, part in (('constructed', 'arbc'), ('wikipedia', 'arbn_two')):
        for arm, instr in P1_ARMS:
            ROWS.append((m, corpus, instr, m == K2 and corpus == 'constructed', note,
                         '%s.%stheta.%s in %s' % (part, res, arm, f), 'p1'))


def get(node, keys):
    """Follow dotted keys; a key in the file may itself contain dots (flat key files)."""
    if not keys:
        return node
    for i in range(len(keys), 0, -1):
        k = '.'.join(keys[:i])
        if isinstance(node, dict) and k in node:
            return get(node[k], keys[i:])
    raise KeyError('.'.join(keys))


cache = {}
out = []
for m, corpus, instr, lb, note, leaf, run in ROWS:
    path, f = leaf.split(' in ')
    g = re.match(r'^(.*)\.\{(.*)\}$', path)
    path, fields = (g.group(1), g.group(2).split(',')) if g else (path, ['mean', 'ci95_lo', 'ci95_hi', 'relcost'])
    if f not in cache:
        cache[f] = json.load(open(os.path.join(ROOT, f)))
    keys = path.split('.')
    vals = [repr(get(cache[f], keys + [x])) for x in fields]
    out.append([m, corpus, instr] + vals + [str(lb).lower(), str(get(cache[f], keys + ['n'])), note, leaf, run])

with open(OUT, 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(HEADER)
    w.writerows(out)
print('wrote %d rows to %s' % (len(out), OUT))
