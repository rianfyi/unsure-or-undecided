#!/usr/bin/env python3
"""Render the S514 report directly from implementation B's derived artifacts."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REPORT = ROOT / 'notes/S514_ANALYSIS_B_2026-11-10.md'
DATA = json.loads((HERE / 's5_B.json').read_text())
CHECKS = json.loads((HERE / 'verification.json').read_text())
ITEMS = {e['id']: e for e in DATA['estimates']}
with (HERE / 's5_B.csv').open() as stream:
    LINES = {r['id']: i for i, r in enumerate(csv.DictReader(stream), 2)}
NAMES = {'anchor': 'Qwen3.8-27B', '20b': 'gpt-oss-20b', '120b': 'gpt-oss-120b', 'olmo': 'Olmo-3-7B-Think'}
TEXT = []
JSON_TEXT = (HERE / 's5_B.json').read_text()


def put(text=''):
    TEXT.append(text)


def link(path, line=None, label=None):
    full = ROOT / path
    return f'[{label or path}]({full}{":" + str(line) if line else ""})'


def source(*ids):
    return ', '.join(link('analysis/reb_s5/impl_B/s5_B.csv', LINES[i], f'L{LINES[i]}') for i in ids)


def json_source(*path):
    start = 0
    for depth, key in enumerate(path, 1):
        needle = '\n' + '  ' * depth + json.dumps(key) + ':'
        start = JSON_TEXT.index(needle, start) + 1
    line = JSON_TEXT.count('\n', 0, start) + 1
    return link('analysis/reb_s5/impl_B/s5_B.json', line, f'JSON L{line}')


def interval(e, pct=False, precision=3):
    scale = 100 if pct else 1
    if e['lo'] is None:
        return f'{e["point"] * scale:.{precision}f}'
    return f'{e["point"] * scale:.{precision}f} [{e["lo"] * scale:.{precision}f}, {e["hi"] * scale:.{precision}f}]'


def table(headers, rows):
    put('| ' + ' | '.join(headers) + ' |')
    put('|' + '|'.join('---' for _ in headers) + '|')
    for row in rows:
        put('| ' + ' | '.join(map(str, row)) + ' |')
    put()


put('# S514: re-analyses of existing rows, implementation B')
put()
put('Status: complete. The numerical regression gate passes. All requested re-analyses use stored rows; no model inference ran. Implementation B does not read S513 or `analysis/reb_s5/impl_A/`. The code imports no existing deriver.')
put()
put('The answer analysis supports majority selection among non-CONFLICT answers under the stopping rule. The TI answer-conditioned ratios differ sharply between K and O on Qwen and 20b, but remain descriptive. ST supports every requested interval. The Qwen S3D printed-table formula and paired estimate differ because their article sets differ.')
put()
put('## Artifacts and execution')
put()
put('Run from the repository root:')
put('```sh\nrtk proxy python3 analysis/reb_s5/impl_B/q5.py\nrtk proxy python3 analysis/reb_s5/impl_B/run_analysis.py --gate-only\nrtk proxy python3 analysis/reb_s5/impl_B/run_analysis.py\nrtk proxy python3 -B analysis/reb_s5/impl_B/verify_analysis.py\nrtk proxy python3 analysis/reb_s5/impl_B/write_report.py\n```')
put()
put(f'The primary outputs are {link("analysis/reb_s5/impl_B/s5_B.json")} and {link("analysis/reb_s5/impl_B/s5_B.csv")}. They contain {len(DATA["estimates"])} estimands. The CSV has exactly the requested columns. `n_rows` is the sum of contributing rows in all cells for an estimand, not the number of paired repetitions. The JSON also records per-cell counts and article identities. Arithmetic on printed ratios has zero row count and records its component article counts separately.')
put()
put('Each result-table source column links to the exact CSV line for the estimate and interval. Counts in that row use the same source. The JSON input manifest records the source paths, record counts, and SHA-256 hashes. Q5 records its own input hashes under `details.Q5.sources`.')
put()
put('## Inclusion, grading, and uncertainty')
put()
put('R1: retain the first occurrence of each `(key, rep)`, join its task by key, and parse completion cost as `max(1, int(completion_tokens))`. A row is valid only if that cost is present and `think_closed is True`. A token cell needs at least six valid reps. Capped valid rows remain in token means. Answer shares exclude a cap (`finish_reason == "length"` or completion cost at least the frozen cap) and also need six eligible reps before any answer conditioning. The frozen cap is 126,976 tokens. Rule sources: ' + link('analysis/reb_r1/derive_r1.py', 172) + ', ' + link('analysis/reb_r1/derive_r1.py', 193) + ', ' + link('analysis/reb_r1/derive_r1.py', 230) + ', and ' + link('analysis/arbn3/deriv_A/tx.py', 76) + '.')
put()
put('R1 grading: clean trailing control tokens, keep the last final channel for gpt-oss when present, or text after the first closing think tag for Qwen. Apply the frozen last-ANSWER-line markdown normalization. Use the last ANSWER line, falling back to the last nonempty line. Normalize accents, case, number words, commas, and leading zeros; remove the frozen stopwords. Compare distinct value-token sets, preferring distinct numeric tokens when both sides have them. A first normalized token `conflict` takes priority. A1-only and a2-only hits give their value class; both hits and neither hits become `other`. Runner `follows`, `answer_raw`, and the stored runner class are unused. Rule sources: ' + link('analysis/arbn3/deriv_A/tx.py', 55) + ', ' + link('analysis/arbn3/arbn_match_frozen.py', 22) + ', and ' + link('analysis/arbq2/x3_normalize.py', 12) + '.')
put()
put('TI: follow H5, joining every existing row to its task and joining `orig_key` to the original Study 3 task. There is no finish, correctness, cap, six-rep, or parse-success filter. Duplicate row keys are rejected. Passage k is `value_p{target_k}` in the original task; `a1` is not assumed to be passage 1. TI extraction requires the final-channel marker for gpt-oss or closing think tag for Qwen, followed by H5 trailing-token cleanup and the same normalized answer classification. K is a hit only on passage k; O is a hit only on the other passage; X includes both, CONFLICT, neither, and unparseable answers. Rule source: ' + link('analysis/reb_ti/derive_ti_h5.py', 86) + ' and ' + link('analysis/reb_ti/derive_ti_h5.py', 137) + '.')
put()
put('Token ratios use the log of each article-arm arithmetic mean, the mean paired log difference, and a two-sided t interval with article degrees of freedom. Q1 uses a mean of article shares and an article bootstrap with replacement. The bootstrap uses 2,000 draws and seed 5199, with Python MT19937 and sorted order-statistic percentiles as in R1. Q2 pooled robustness uses 2,000 paired article draws and seed 6300, with NumPy PCG64 and linear percentiles. These are ordinary 95% intervals, without multiplicity adjustment. Q4 uses paired article resampling with the R1 bootstrap convention. No interval is clipped for Q4.')
put()
put('### Regression gate')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    ids = [f'gate.S3.premium.{m}', f'gate.S3.stopping.{m}', f'gate.TI.DEC_NONE.{m}', f'gate.TI.DEC_NEU.{m}']
    es = [ITEMS[i] for i in ids]
    rows.append([NAMES[m], *[f'{e["point"]:.2f}' for e in es], f'{es[0]["n_articles"]} / {es[2]["n_articles"]}', source(*ids)])
table(['Model', 'S3 premium', 'S3 ET/V0', 'TI C1 DEC/NONE', 'TI C1 DEC/NEU', 'Articles S3 / TI', 'CSV source lines'], rows)
put('All twelve rounded values equal the brief. S3 cost means and both TI ratios were calculated from rows before proceeding. The full gate record is ' + link('analysis/reb_s5/impl_B/gate.json', 1) + '.')
put()
put('## Q1. Answers when three sources split 2:1')
put()
put('Majority is the value named by task metadata `s3_majority`, interpreted through that task’s `a1` and `a2` strings. It is not passage 1 or the frozen target by default. The frozen seed-5102 allocation gives a1-majority on 24 articles and a2-majority on 23. The arm metadata agree within every article. These counts are in `details.Q1.*.majority_article_counts`; the task construction is at ' + link('analysis/reb_r1/build_r1.py', 182) + '.')
put()
put('AG is an agreeing control: all its passages state a1. Its `s3_majority` field names the majority of the matched conflicting article. The AG columns below therefore describe which matched-conflict value it answers, not an actual 2:1 split in the AG prompt. That explains its near-half majority share. This distinction is visible in the flipped AG task at ' + link('analysis/reb_r1/tasks/r1_anchor_S3_v2.jsonl', 10) + '.')
put()
put('Qwen V0 alone drops article 2017185 because it has five eligible reps. Every other model-arm cell contributes every article. There are no valid capped rows in this Q1 analysis. The valid-count audit is in `details.Q1.*.answer_eligibility`; the following tables give the resulting n for every estimate.')
put()
put('### Five printed article checks')
put()
put('Each passage value below is literally present in its printed passage. The script asserts that check. Full prompts and metadata for all five articles are printed in ' + link('analysis/reb_s5/impl_B/majority_proof.txt', 1) + '. They are also stored under `details.Q1.anchor.majority_proof`.')
put()
rows = []
for p in DATA['details']['Q1']['anchor']['majority_proof']:
    rows.append([p['article'], *p['passage_values'], p['s3_majority'] + ': ' + p['majority_value'], link(p['task_file'], p['task_line'], 'task line ' + str(p['task_line']))])
table(['Article', 'Passage 1', 'Passage 2', 'Passage 3', 'Majority', 'Task source'], rows)
put('### Answer distribution')
put()
put('Entries are percentage points: point [95% article-bootstrap interval]. Each article contributes equal weight. All four categories share the denominator within a row.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    for arm in ('AG', 'V0', 'D', 'P', 'A0', 'A1', 'ET'):
        ids = [f'Q1.{arm}.{c}.{m}' for c in ('majority', 'minority', 'CONFLICT', 'other')]
        es = [ITEMS[i] for i in ids]
        rows.append([NAMES[m], arm, es[0]['n_articles'], es[0]['n_rows'], *[interval(e, True, 1) for e in es], source(*ids)])
table(['Model', 'Arm', 'Articles', 'Reps', 'Majority %', 'Minority %', 'CONFLICT %', 'Other %', 'CSV source lines'], rows)
put('### ET majority among non-CONFLICT answers')
put()
put('First retain eligible ET article cells. Within each article, remove CONFLICT answers and calculate the majority share over what remains. Drop only articles with no remaining answer; do not impose a new six-rep threshold after conditioning. The reported rep count is the non-CONFLICT denominator.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    id_ = f'Q1.ET.majority_nonCONFLICT.{m}'
    e = ITEMS[id_]
    rows.append([NAMES[m], e['n_articles'], e['n_rows'], interval(e, True, 2), ', '.join(map(str, e['dropped_all_CONFLICT'])) or 'none', source(id_)])
table(['Model', 'Articles', 'Non-CONFLICT reps', 'Majority % [95% CI]', 'All-CONFLICT articles dropped', 'CSV source'], rows)
put('### Passage-k compliance by majority status')
put()
put('The target value comes from `value_p{r1_frozen_k}`. The response must be exactly its single-value class under the frozen grader. Entries are percentage points with article-bootstrap intervals. The strata are fixed by task metadata, independently of the answer.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    for arm in ('D', 'A0', 'A1', 'P'):
        ids = [f'Q1.{arm}.k_is_{s}.{m}' for s in ('majority', 'minority')]
        a, b = [ITEMS[i] for i in ids]
        rows.append([NAMES[m], arm, f'{a["n_articles"]} / {a["n_rows"]}', interval(a, True, 2), f'{b["n_articles"]} / {b["n_rows"]}', interval(b, True, 2), source(*ids)])
table(['Model', 'Arm', 'k-majority articles / reps', 'Answer k % [95% CI]', 'k-minority articles / reps', 'Answer k % [95% CI]', 'CSV source lines'], rows)
put('The directive follows k even when k is the minority value. Permission instead strongly favors the majority. The tables give the declarative decision and claim-alone results without dropping either arm.')
put()
put('## Q2. Descriptive answer-conditioned continuation costs')
put()
put('Every number in this section is descriptive. K and O condition on the continuation’s graded answer, and the arm can change that answer. These are not effects within a pre-treatment group or a mediation estimate.')
put()
put('For each descriptive arm/group cell, y is the log of its article mean remaining completion tokens. A descriptive comparison retains articles having both cells. Its interval uses the paired article log differences. The descriptive pooled robustness uses exactly that same paired article set, with ratio of pooled arithmetic means. It resamples whole articles and keeps all within-article continuations in the two cells. The two descriptive methods share the displayed article and continuation counts. All contributing completion-token counts are positive.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    detail = DATA['details']['Q2'][m]
    for arm in ('NONE', 'NEU', 'CLM', 'DEC'):
        raw = detail['C1_counts_all_cells'][arm]
        refs = [json_source('details', 'Q2', m, 'C1_articles')]
        refs.extend(json_source('details', 'Q2', m, 'C1_counts_all_cells', arm, g) for g in ('K', 'O', 'X'))
        rows.append([NAMES[m], arm, detail['C1_articles'], *[raw[g] for g in ('K', 'O', 'X')], ', '.join(refs)])
table(['Model', 'Arm', 'Descriptive C1 articles', 'Descriptive K count', 'Descriptive O count', 'Descriptive X count', 'JSON source lines'], rows)
put('Source for the descriptive raw counts: `s5_B.json`, `details.Q2.*.C1_counts_all_cells`. The C1 frames are the raw-file joins named in the input manifest. Their answer counts exactly match the H5 published counts: ' + link('notes/H5_TI_SHAREK_FIX_2026-11-08.md', 14) + '. Unparseable answers are retained in X. The descriptive parse-failure counts are in `details.Q2.*.C1_unparseable`.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    for g in ('K', 'O'):
        for A, B in (('DEC', 'NONE'), ('DEC', 'NEU'), ('CLM', 'DEC')):
            ids = [f'Q2.{g}.{A}_{B}.{method}.{m}' for method in ('paired_log', 'pooled')]
            a, b = [ITEMS[i] for i in ids]
            rows.append([NAMES[m], g, A + '/' + B, a['n_articles'], f'{a["n_rows_by_cell"][A]} / {a["n_rows_by_cell"][B]}', interval(a), interval(b), source(*ids)])
table(['Model', 'Answer group', 'Descriptive ratio', 'Descriptive paired articles', 'Descriptive continuations numerator / denominator', 'Descriptive paired-log ratio [95% t CI]', 'Descriptive pooled ratio [95% bootstrap CI]', 'CSV source lines'], rows)
put('Descriptively, DEC is shorter than both controls in the K group for Qwen and 20b. In their O groups the paired-log point ratios reverse direction. On 120b, the K DEC/NONE interval includes one. Its K DEC/NEU paired-log upper limit is just below one at full precision, which the CSV preserves. These differences cannot establish that answer uptake causes shortening.')
put()
put('## Q3. Two-turn intervals')
put()
put('The premise that every ST interval is absent is false for the supplied Table 21. It already prints premium, claim-alone/decision, and stopping-rule intervals. Only directive/agreeing is point-only, and the caption explicitly labels that exception. Sources: ' + link('analysis/v21/sec/v20_app_reb.tex', 68) + ' and ' + link('analysis/v21/sec/v20_app_reb.tex', 92) + '.')
put()
put('There is no row or derivation limitation preventing its interval. `derive_r1.py` applies the same ratio loop and interval routine to D/AG as to the other ratios. Every ST pair has all articles eligible, and there are no capped ST rows. The observed exception is a reporting omission; the inspected sources do not explain its editorial cause. The audit is ' + link('analysis/reb_s5/impl_B/q3_audit.md', 1) + '.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    for code, label in (('premium', 'unresolved/agreeing'), ('directive', 'directive/agreeing'), ('claim_decision', 'claim alone/decision'), ('stopping', 'stopping rule/unresolved')):
        id_ = f'Q3.ST.{code}.{m}'
        e = ITEMS[id_]
        rows.append([NAMES[m], label, e['n_articles'], ' / '.join(str(v) for v in e['n_rows_by_cell'].values()), interval(e, precision=4), source(id_)])
table(['Model', 'ST ratio', 'Articles', 'Valid reps numerator / denominator', 'Ratio [95% t CI]', 'CSV source'], rows)
put('The missing directive intervals include one for Qwen and exclude one for both gpt-oss models. The ratios use rederived completion costs, so the runner’s grading provenance does not affect this result. Raw article-arm valid-count evidence is in `details.Q3.*.article_arm_valid_counts`.')
put()
put('## Q4. Directive’s share of the three-value premium')
put()
put('The reader-reproducible printed-table form is `1 - ln(printed D/AG) / ln(printed V0/AG)`. It uses the pair-specific article sets of those two printed component ratios. The paired form first restricts to articles with AG, D, and V0 eligible, and computes `1 - mean(yD-yAG) / mean(yV0-yAG)` with paired article-bootstrap uncertainty. A mean of article-specific fractions is not used.')
put()
rows = []
for m in ('anchor', '20b', '120b'):
    ids = [f'Q4.S3D.premium.{m}', f'Q4.S3D.directive.{m}', f'Q4.table_printed_share.{m}', f'Q4.paired_share.{m}']
    premium, directive, printed, paired = [ITEMS[i] for i in ids]
    rows.append([NAMES[m], premium['n_articles'], directive['n_articles'], f'{printed["point"]:.6f}', paired['n_articles'], interval(paired, precision=6), source(*ids)])
table(['Model', 'Premium articles', 'D/AG articles', 'Share from printed ratios', 'Paired articles', 'Paired share [95% bootstrap CI]', 'CSV source lines'], rows)
put('For Qwen, article 2017185 has only five valid V0 reps, so it is excluded from the premium and paired share. Its AG cell has seven valid reps; its D cell has eight. It therefore stays in the separately printed D/AG ratio. The three invalid V0 reps have `think_closed == false`. Their raw row lines are ' + link('analysis/reb_r1/out/out_anchor_S3D/rows.jsonl', 666) + ', ' + link('analysis/reb_r1/out/out_anchor_S3D/rows.jsonl', 671) + ', and ' + link('analysis/reb_r1/out/out_anchor_S3D/rows.jsonl', 672) + '. The invalid AG rep is ' + link('analysis/reb_r1/out/out_anchor_S3D/rows.jsonl', 637) + '.')
put()
put('This same article is responsible for Qwen’s S3 exclusion. It is distinct from article 43778639, which the S3D design excludes before generation because the item’s dates rule out a third value. That design amendment is in ' + link('notes/REB_R1D_DISTINCT_VALUES_SPEC_2026-11-09.md', 25) + '.')
put()
put('The Qwen premium and paired share use 45 articles; D/AG uses 46. The ledger’s blanket description of the three-value analysis as 46 articles is the task cohort, not the eligible n of every estimand. The table caption correctly gives the lower premium n. This is not a missing model call or a bootstrap discrepancy. See ' + link('analysis/v21/sec/v20_app_reb.tex', 68) + ', ' + link('notes/REB_CLAIMS_LEDGER_2026-11-07.md', 191) + ', and `details.Q4.anchor.excluded_by_any_component`.')
put()
paired_components = DATA['details']['Q4']['anchor']['paired_component_ratios']
put(f'On the common Qwen article set, D/AG becomes {paired_components["D_AG"]:.6f}, while V0/AG remains {paired_components["V0_AG"]:.6f}. These components give the paired share {ITEMS["Q4.paired_share.anchor"]["point"]:.6f}. Source: ' + json_source('details', 'Q4', 'anchor', 'paired_component_ratios') + ' and ' + source('Q4.paired_share.anchor') + '. By contrast, the separately eligible printed components give ' + f'{ITEMS["Q4.table_printed_share.anchor"]["point"]:.6f}' + '. The printed table therefore supports about 96% by direct arithmetic, not the ledger’s paired 93%. The other two models share one article set across the components; their small printed-versus-paired difference is rounding.')
put()
put('The paired interval cannot be reconstructed from the two marginal table intervals because their joint article-level variation is needed. The ledger’s Qwen interval extends above one; that result is retained without clipping. The exact unrounded separate-set calculation is also exported as `Q4.separate_sets_unrounded_share.*`.')
put()
put('## Q5. Settling point with no switch')
put()
put('Ledger section B uses the Study 3 unresolved/directive contrast and the factorial contrasts. This audit covers every model-arm group in `tr_A2.json`, including both factorial wordings, pooled wordings, the claim-attachment run, and the agreeing controls. Keep every stored repetition in each defined group, without a finish, answer, or length filter. The denominator is trace count. Match the exact two value strings and their nonempty digit-only forms, ignoring case and requiring word boundaries. Resolve overlapping matches in earliest-start order, preferring the longest form at a tie. A switch is a change of side between adjacent retained mentions. Zero switches includes zero recognized mentions. The settling-point definition assigns these traces one.')
put()
put('Definition source: ' + link('analysis/v21/sec/v20_app_reb.tex', 3) + '. Ledger contrasts: ' + link('notes/REB_CLAIMS_LEDGER_2026-11-07.md', 20) + ' and ' + link('notes/REB_CLAIMS_LEDGER_2026-11-07.md', 27) + '. The independent implementation is ' + link('analysis/reb_s5/impl_B/q5.py', 49) + '. Its counts are computed from raw traces, not read from `tr_A2.json`; that file is used to check the selected groups. No uncertainty interval was requested for these counts or shares.')
put()
put('### Study 3 unresolved and directive arms')
put()
rows = []
for s in DATA['details']['Q5']['arm_summaries']:
    if s.get('dataset', 'Study3') != 'Study3' or s['source_arm'] not in ('V0', 'D'):
        continue
    model = next(k for k, name in NAMES.items() if name == s['model'])
    ids = [s['estimand_ids'][q] for q in ('count', 'share')] if 'estimand_ids' in s else [f'S514-Q5-{model}-{s["source_arm"]}-no_switch_trace_{q}' for q in ('count', 'share')]
    rows.append([s['model'], s.get('arm', {'V0': 'unresolved', 'D': 'directive'}[s['source_arm']]), s['n_articles'], s['n_rows'], s['n_no_switch'], f'{100*s["share_no_switch"]:.2f}%', source(*ids)])
table(['Model', 'Arm', 'Articles', 'Traces', 'No-switch traces', 'No-switch share', 'CSV source lines'], rows)
put('The large directive no-switch mass on Qwen and both gpt-oss models is part of the settling-point statistic by definition. Olmo’s directive arm has a similar no-switch share to its unresolved arm. Zero-mention cases are included as the definition requires.')
put()
put('### Every model and arm in the trace analysis')
put()
put('The complete group tally follows. `Study3` includes every recorded Study 3 arm. `P3_a` and `P3_b` keep the corresponding wording, and `P3_pooled` combines them. `P3b` is the claim-attachment analysis. Agreeing Study 3 AG includes both agreeing edits; the other Study 3 arms require `contra`. Pooling creates overlapping summaries, so these denominators must not be added across dataset labels. Equal-value agreeing traces have no competing value labels under the original detector and therefore count as no-switch.')
put()
rows = []
for s in DATA['details']['Q5']['arm_summaries']:
    dataset = s.get('dataset', 'Study3')
    model = next(k for k, name in NAMES.items() if name == s['model'])
    if 'estimand_ids' in s:
        ids = [s['estimand_ids'][q] for q in ('count', 'share')]
    else:
        ids = [f'S514-Q5-{model}-{s["source_arm"]}-no_switch_trace_{q}' for q in ('count', 'share')]
    rows.append([dataset, s['model'], s['source_arm'], s['n_articles'], s['n_rows'], s['n_no_switch'], f'{100*s["share_no_switch"]:.2f}%', source(*ids)])
table(['Dataset / wording', 'Model', 'Arm', 'Articles', 'Traces', 'No-switch traces', 'No-switch share', 'CSV source lines'], rows)
put('All no-switch shares above use raw trace counts. Every group’s article count, article-weighted mean switch count, and mean settling point matches `tr_A2.json` at its stored eight-decimal precision. The source paths, hashes, selection rules, zero-mention counts, and group audits are recorded in `details.Q5`. The full group audit is reproduced by `q5.py`.')
put()
put('## Verification and process record')
put()
put(f'All {CHECKS["n_checks"]} integrity checks pass: ' + link('analysis/reb_s5/impl_B/verification.json', 1) + '. Verification reruns both scripts and requires byte-identical numerical and proof artifacts. It checks the regression gate, CSV/JSON agreement, category partitions, n by component, TI grading against H5 published counts, answer-extraction edge cases, positive token counts, five literal prompt proofs, unchanged input hashes, and absence of existing-deriver imports.')
put()
put('Implementation B was written from the specifications. Existing derivers were read for inclusion and grading rules. The analysis ran locally on CPU, using only files already on disk. Q3 and Q5 had bounded Luna audit assistance. No PDF was built because this task changes no paper or scientific manuscript artifact; it delivers analysis code, machine-readable results, and this report.')
put()
put('Process disclosures: the initial common-rules read used an unprefixed shell command before RTK.md was loaded; subsequent local shell commands use `rtk`. An ST audit search incidentally displayed legacy R1 estimate-CSV matches, which were not used in its findings or this implementation. It did not access S513 or the new implementation-A directory. The first full run hit a dictionary-iteration error while finding sparse TI cell pairs; that was fixed before any final output. The initial Q5 tally was too narrow; the final tally covers every group in the trace analysis. No estimand or required arm was removed.')
put()
put('No blocker remains. New numbers require Owner reconciliation before use in prose, per S511. No ledger or paper source was edited.')
put()
put('### Output SHA-256')
put()
put('The table hashes the delivered code, numeric artifacts, proofs, and audit note. The report’s own hash is in ' + link('analysis/reb_s5/impl_B/SHA256SUMS') + ', generated after this report. That manifest omits its own self-hash.')
put()
files = ['run_analysis.py', 'q5.py', 'verify_analysis.py', 'write_report.py', 'gate.json', 'majority_proof.txt',
         'q5_result.json', 'q3_audit.md', 'verification.json', 's5_B.json', 's5_B.csv']
table(['Output file', 'SHA-256'], [[link('analysis/reb_s5/impl_B/' + name), '`' + hashlib.sha256((HERE / name).read_bytes()).hexdigest() + '`'] for name in files])
REPORT.write_text('\n'.join(TEXT) + '\n')
manifest = []
for path in [*(HERE / name for name in files), REPORT]:
    manifest.append(hashlib.sha256(path.read_bytes()).hexdigest() + '  ' + str(path.relative_to(ROOT)))
(HERE / 'SHA256SUMS').write_text('\n'.join(manifest) + '\n')
print(f'Wrote {REPORT.relative_to(ROOT)}; {len(TEXT)} lines; SHA256SUMS includes report')
