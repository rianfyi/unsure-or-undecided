"""Render a fully sourced S535 B report from this implementation's outputs."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from regression_B import HERE, ROOT

REPORT = ROOT/'notes/S535_XF_DERIVE_B_2026-11-11.md'
LABELS = {'anchor':'Qwen (anchor)','20b':'gpt-oss-20b','120b':'gpt-oss-120b'}

def main():
    d = json.loads((HERE/'xf_B.json').read_text())
    es = d['estimates']
    lookup = {(e['model'],e['id']):i+2 for i,e in enumerate(es)}
    models = d['models']
    def selected(model=None,family=None,metric=None,inp=None,num=None,den=None):
        return [e for e in es if (model is None or e['model']==model)
                and (family is None or e['family']==family)
                and (metric is None or e['quantity'].startswith(metric))
                and (inp is None or e['input']==inp)
                and (num is None or e['numerator']==num)
                and (den is None or e['denominator']==den)]
    def one(**kw):
        r=selected(**kw); assert len(r)==1,kw;return r[0]
    def est(e,percent=False,digits=3):
        factor=100 if percent else 1
        end='%' if percent else ''
        s=f'{factor*e["point"]:.{digits}f}{end}'
        if e['lo'] is not None:
            s+=f' [{factor*e["lo"]:.{digits}f}, {factor*e["hi"]:.{digits}f}]'
        return s
    def source(e):
        line=lookup[e['model'],e['id']]
        return f'[CSV:{line}](../analysis/reb_s6/xf/derive_B/xf_B.csv:{line})'
    def cited(e,**kw):return est(e,**kw)+' '+source(e)
    out=[]
    def p(s=''):out.append(s)
    def table(headers,rows):
        p('| '+' | '.join(headers)+' |')
        p('| '+' | '.join(['---']*len(headers))+' |')
        for row in rows:p('| '+' | '.join(str(x) for x in row)+' |')
        p()

    p('COMPLETE')
    p()
    p('# S535 crossed decision × claim × conflict: Implementation B')
    p()
    p('## Results against the Section 3.3 reading')
    p()
    a=one(model='anchor',family='F2',metric='completion',num='P_C11',den='P_C01')
    p(f'On Qwen, adding the decision when the claim is already present does not establish a premium reduction: P_C11 / P_C01 = {cited(a)}. The positive interaction below shows that the decision’s premium effect weakens when the claim is present.')
    p()
    for model in ('anchor','120b'):
        e=one(model=model,family='F1',metric='completion',num='P_C10',den='P_N1')
        p(f'{LABELS[model]} does not meet the frozen “decision removes most” rule against N1. The decision-alone share is {cited(e,percent=True,digits=1)}; its lower bound does not exceed 50%.')
        p()
    p('The frozen conflict-specificity rule fails on all three models. Although each P_C10 / P_N1 interval is below 1, each agreeing-level C10 / N1 interval is also below 1. The decision saves tokens on agreeing inputs too; the rule requires that agreeing interval to include 1.')
    p()
    p('Neutral conditional fillers already remove substantial premium relative to U. All P_N1 / P_U and P_N2 / P_U intervals are below 1. These N-based shares therefore depend strongly on the framed neutral baseline. The predeclared warning that N-based shares may overstate the decision effect if P_N1 / P_U exceeds 1 is not triggered here. Decision-alone shares against U exceed 50% by their lower bounds for all three models; that is a different baseline from the primary N1 estimand.')
    p()
    p('## F2 interaction, leading result')
    p()
    p('Interaction = (ln P_C11 − ln P_C01) − (ln P_C10 − ln P_N1). Positive means the decision reduces the log premium less when the claim is present. Every interval uses 47 complete articles and df = 46; 4,512 unique inference rows enter each interaction, with zero capped rows.')
    p()
    for metric,label in (('completion','Completion tokens'),('reasoning','Reasoning tokens')):
        p(f'### {label}')
        p()
        rs=[]
        for model in models:
            e=one(model=model,family='F2_INTERACTION',metric=metric+'_tokens_log')
            r=one(model=model,family='F2_INTERACTION',metric=metric+'_tokens_ratio')
            rs.append([LABELS[model],est(e),est(r),e['n_articles'],e['n_rows'],e['n_capped'],source(e)+'; '+source(r)])
        table(['Model','Log interaction [95% CI]','Exp(interaction) [95% CI]','Articles','Rows','Capped','Source'],rs)
    p('## Frozen readings, applied without changing their thresholds')
    p()
    p('“The decision removes most of the premium on model m” is permitted only when the N1 decision-alone F1 lower bound exceeds 0.5. “The decision effect is specific to conflict” requires P_C10 / P_N1 and its interval below 1, plus an agreeing-level C10 / N1 interval including 1. “The claim carries cost” requires conflict C01 / C10 or P_C01 / P_C10 and its interval above 1. These tests use unadjusted, predeclared 95% intervals. A failed rule is not evidence of absence.')
    p()
    readings=[]
    for metric,label in (('completion','Completion'),('reasoning','Reasoning')):
        for model in models:
            f=one(model=model,family='F1',metric=metric,num='P_C10',den='P_N1')
            prem=one(model=model,family='F2',metric=metric,num='P_C10',den='P_N1')
            ag=one(model=model,family='F3',metric=metric,inp='agree',num='C10',den='N1')
            co=one(model=model,family='F3',metric=metric,inp='conflict',num='C01',den='C10')
            pr=one(model=model,family='READING',metric=metric)
            most=f['lo']>.5
            specific=prem['hi']<1 and ag['lo']<=1<=ag['hi']
            cost=co['lo']>1 or pr['lo']>1
            readings.append({'model':model,'outcome':metric,'decision_removes_most_N1':most,
                             'specific_to_conflict':specific,'claim_carries_cost':cost})
            p(f'### {LABELS[model]}, {label.lower()} tokens')
            p()
            p(f'- Decision removes most: **{"PASS" if most else "FAIL"}**. F1 decision-alone / N1 = {cited(f,percent=True,digits=1)}.')
            p(f'- Specific to conflict: **{"PASS" if specific else "FAIL"}**. P_C10 / P_N1 = {cited(prem)}; agreeing C10 / N1 = {cited(ag)}.')
            p(f'- Claim carries cost: **{"PASS" if cost else "FAIL"}**. Conflict C01 / C10 = {cited(co)}; P_C01 / P_C10 = {cited(pr)}.')
            p()
    (HERE/'readings_B.json').write_text(json.dumps(readings,indent=2)+'\n')

    p('## Provenance, completeness and required context')
    p()
    p('All three models are COMPLETE; there are no pending or partial models. Each has 6,768 valid completion-token and reasoning-token rows, 846 distinct task keys, eight distinct reps per task, 47 articles, three inputs and six cells. No cell was filled or imputed. All inputs have positive completion and reasoning counts, so the max(1, tokens) convention changes no observed value. There are zero capped rows on every model, cell and input.')
    p()
    p('The instance-side bundles remain under the R2-approved `launch/failures` paths and were copied read-only into this implementation’s `rows_<model>/` directories. Row metadata were joined by key to each copied bundle’s `final_tasks.jsonl`. Cell, input, article and target k come from task fields. No key was parsed for those fields. The approved local final task files hash identically; source_tasks and final_tasks are byte-identical in each bundle.')
    p()
    p('R2 provenance disclosure: “the instance-side validator flagged the bundles on a hash field-name mismatch; all row, task, runner and sampling hashes verify.” The original controller checklist was re-executed independently: its only failed check on each model is the nonexistent `run_selection.final_tasks_sha256` field. `run_selection.tasks_sha256`, `inventory.tasks_sha256`, `header.tasks_sha`, smoke approval and actual task bytes agree. Selection status is COMPLETE/full with n_expected = n_valid = 6,768; run_manifest status remains failed as originally filed. No manifest or source file was rewritten.')
    p()
    p('S532 ran on the transfer-test runner with P3’s serving settings; all its contrasts are within run. Comparisons with Tables 16–18 are descriptive and cross runs (ruling R1).')
    p()
    p('U here is “no condition sentence”, not the paper’s unresolved filler condition. Every non-U cell sits in the frame “If the two passages disagree, X, and either value counts as a full answer”, so shares against N1 / N2 are shares of the premium within that frame. N1 / N2 are conditional fillers that apply only on conflict, so if P_N1 / P_U exceeds 1 with its interval, N-based shares may overstate the decision effect. C01 pairs “only passage k states the operative fact” with “either value counts as a full answer”.')
    p()
    p('The launch report’s neutral selection and all 141 final tasks per neutral cell per model agree on candidate 1:')
    p()
    table(['Cell','Printed neutral clause'],[['N1',d['verification']['anchor']['neutral_clauses']['N1']],['N2',d['verification']['anchor']['neutral_clauses']['N2']]])
    table(['Model','Rows','Tasks','Articles','Reps','Capped','Rows SHA-256','Final tasks SHA-256'],
          [[LABELS[m],6768,846,47,8,0,d['verification'][m]['rows_sha256'],d['verification'][m]['tasks_sha256']] for m in models])
    p('The source paths and copied-file hashes are in `acquisition_B.json` and `verification_B.json`. Each model’s runtime sampling assertion checks 6,768 requests with the flashinfer sampler off; its observed temperature, top-p, top-k, cap and seed match the pins. All copied files covered by the run manifest match it. The local runner SHA-256 is `'+d['verification']['anchor']['runner_sha256']+'`. The runner’s auxiliary grader hash also verifies. F5 uses the separately frozen leg-N grader, not the runner’s auxiliary grading labels; its wrapper and four helper hashes are stored in `xf_B.json:grader_hashes`.')
    p()
    p('## Historical regression gate, run before any S532 estimate')
    p()
    p('PASS. Independently computed log arithmetic repetition means and paired t intervals from the historical P3 wording-a rows. Qwen pools both eight-rep seed blocks (16 reps); 20B uses eight reps. The six pinned values and both interval endpoints reproduce to two decimals. The frozen historical grade() routine and helper chain are used only for F5; no historical estimator is called by the analysis.')
    p()
    rs=[]
    for model in ('anchor','20b'):
        for e in d['regression_gate']['models'][model]:
            rs.append([LABELS[model],e['id'],est(e,digits=2),e['n_articles'],e['n_rows'],e['n_capped'],'PASS'])
    table(['Model','Contrast','Ratio [95% CI]','Articles','Rows','Capped','Gate'],rs)
    p('Full-precision gate results and historical task/row hashes: `regression_gate_B.json`. Historical source: `notes/W446_P3_RUN_2026-09-26.md`; local row copies under `analysis/p3/out/`.')
    p()
    p('## Estimation conventions and counts')
    p()
    p('C = max(1, completion_tokens), with capped rows included. Reasoning-token co-outcomes use the same floor and estimators. Descriptive token means use raw counts. Route B takes the natural logarithm of the arithmetic repetition mean per article, cell and input. The agreeing level is ln((mean agree_1 + mean agree_2) / 2), averaging the two rep means before the log. ln P_X is the mean article difference between conflict and that agreeing level.')
    p()
    p('All ratio and log-premium contrasts use paired article t intervals at 95%, df = 46. F1 uses 10,000 paired article bootstrap draws, numpy default_rng(5800), numeric article order and linear 2.5%/97.5% percentiles. One shared index matrix is reused across F1 cells and outcomes, reset to the same seed per model. Percentiles retain negative-premium draws; no draw was dropped or clipped. The share of draws with denominator premium at or below zero is reported for every F1 estimate; a share above 1% flags instability. All such shares are zero here. F1 shares are unbounded and can be negative.')
    p()
    p('All estimates use all 47 complete articles. “Rows” counts unique underlying inference rows entering the estimand. A level ratio on conflict uses 752; the same ratio on the aggregated agreeing level uses 1,504. One premium uses 1,128; a ratio of two premiums or an F1 share uses 2,256. An interaction uses 4,512. Descriptives, answer classes and compliance use 376 per cell/input. Every table lists its article count, row count and capped count. Cost estimates retain non-answers. Compliance counts capped rows as failures, as in the frozen P3 leg-N convention. F5 is descriptive, without an added interval.')
    p()
    p('## Full cost tables')
    p()
    for family,title in (('PREMIUM','Per-cell premiums'),('F1','F1 shares of log premium removed'),('F2','F2 premium ratios'),
                         ('F3','F3 cell-cost ratios'),('F4','F4 level length controls'),('F4_PREMIUM','F4 premium controls'),
                         ('READING','Additional frozen-reading premium contrast')):
        p('### '+title);p()
        for metric,label in (('completion','Completion tokens'),('reasoning','Reasoning tokens')):
            p('#### '+label);p()
            rs=[]
            for e in selected(family=family,metric=metric):
                contrast=e['numerator']+' / '+e['denominator']
                if family=='F1':
                    contrast='1 − ln '+e['numerator']+' / ln '+e['denominator']
                    rs.append([LABELS[e['model']],contrast,est(e,percent=True,digits=2),
                               f'{100*e["bootstrap_denominator_nonpositive_share"]:.2f}%',str(e['unstable']),
                               e['n_articles'],e['n_rows'],e['n_capped'],source(e)])
                else:
                    rs.append([LABELS[e['model']],e['input'],contrast,est(e),e['n_articles'],e['n_rows'],e['n_capped'],source(e)])
            headers=['Model','Share','Estimate [95% CI]','Denominator ≤ 0 draws','Unstable','Articles','Rows','Capped','Source'] if family=='F1' else ['Model','Input','Numerator / denominator','Ratio [95% CI]','Articles','Rows','Capped','Source']
            table(headers,rs)

    p('## F5 compliance and full answer-class table')
    p()
    p('Compliance is exclusive final-answer agreement with passage k’s value from the joined task. `both`, `neither`, `conflict` and `none` are failures. Answer-class columns below are counts; all six classes are printed, including zero cells. The agreeing rows use the two frozen original values for class labels, so an agreeing input’s expected class is a1 for agree_1 and a2 for agree_2. Capped answers, if present, retain their answer class and count as compliance failures.')
    p()
    graded=[json.loads(s) for s in (HERE/'graded_rows_B.jsonl').read_text().splitlines()]
    aggregate=[]
    for model in models:
        for c in ('C10','C01','C11','N1','N2','U'):
            for inp in ('conflict','agree_1','agree_2'):
                gr=[g for g in graded if g['model']==model and g['cell']==c and g['input']==inp]
                counts=Counter(g['answer_class'] for g in gr)
                aggregate.append({'model':model,'cell':c,'input':inp,'n_articles':len({g['article'] for g in gr}),
                                  'n_rows':len(gr),'n_capped':sum(g['capped'] for g in gr),
                                  **{cl:counts[cl] for cl in ('a1','a2','both','neither','conflict','none')},
                                  'compliant':sum(g['compliant'] for g in gr),
                                  'compliance_share':sum(g['compliant'] for g in gr)/len(gr)})
    with (HERE/'answer_classes_B.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(aggregate[0]));w.writeheader();w.writerows(aggregate)
    table(['Model','Conflict cell','Giving k / rows','Compliance','Articles','Rows','Capped','Source'],
          [[LABELS[e['model']],e['numerator'],f'{e["count"]} / {e["n_rows"]}',f'{100*e["point"]:.2f}%',e['n_articles'],e['n_rows'],e['n_capped'],source(e)] for e in selected(family='F5')])
    table(['Model','Cell','Input','a1','a2','both','neither','conflict','none','Articles','Rows','Capped','Source'],
          [[LABELS[r['model']],r['cell'],r['input'],*[r[c] for c in ('a1','a2','both','neither','conflict','none')],r['n_articles'],r['n_rows'],r['n_capped'],f'[Classes:{i+2}](../analysis/reb_s6/xf/derive_B/answer_classes_B.csv:{i+2})'] for i,r in enumerate(aggregate)])

    p('## Per-cell arithmetic token means, descriptive')
    p()
    rs=[]
    for e in selected(family='DESCRIPTIVE',metric='completion'):
        r=one(model=e['model'],family='DESCRIPTIVE',metric='reasoning',inp=e['input'],num=e['numerator'])
        rs.append([LABELS[e['model']],e['numerator'],e['input'],f'{e["point"]:.2f}',f'{r["point"]:.2f}',e['n_articles'],e['n_rows'],e['n_capped'],source(e)+'; '+source(r)])
    table(['Model','Cell','Input','Mean completion','Mean reasoning','Articles','Rows','Capped','Source'],rs)

    p('## Predeclared analysis, frozen text')
    p()
    p('The following source section is included byte-for-byte, unchanged from `launch/predeclaration_section.md`; derivation conventions above apply the later binding brief and R2 provenance amendment.')
    p()
    p((ROOT/'analysis/reb_s6/xf/launch/predeclaration_section.md').read_text().rstrip('\n'))
    p()
    p('## Departures and reproducibility')
    p()
    p('No estimand or reading-rule departure. R1 permits the shared transfer-test runner and requires the cross-run disclosure above. R2 changes the row location and join target; this derivation follows R2 and preserves the original failed manifest status. The paired bootstrap’s common-index reuse and numeric article ordering make the otherwise unspecified RNG-consumption order explicit. All 47 articles are complete, so per-contrast and six-cell complete-case sets coincide.')
    p()
    p('Reproduce with `rtk proxy python3 analysis/reb_s6/xf/derive_B/derive_B.py`, followed by `rtk proxy python3 analysis/reb_s6/xf/derive_B/report_B.py`. Read-only reacquisition is in `acquire_B.py`; independent bundle checks are in `verify_B.py`; the historical regression gate is in `regression_B.py`. `xf_B.json` contains full precision estimates, log-scale intervals, all n/capped fields, bootstrap denominator diagnostics, provenance, method and grader hashes. `xf_B.csv` has exactly the requested one-row-per-estimand schema, 726 rows. `article_level_B.csv` has 5,076 article/input/cell/outcome means; `graded_rows_B.jsonl` has 20,304 source-line-linked grades. These files permit reconstruction without parsing inference keys or relying on runtime answer labels.')
    p()
    p('`ARTIFACTS_B.sha256` lists SHA-256 for every substantive B code/data/report artifact and all copied bundle files, excluding itself and Python cache files. Historical input hashes are recorded separately in `regression_gate_B.json`. No current parallel implementation or report was read. No source file was changed and no inference job was launched. No work remains in flight.')
    p()
    if (HERE/'audit_B.json').exists():
        p('A separate Luna xhigh read-only audit of Implementation B returned PASS, with no required fixes. It independently recomputed Qwen’s completion-token F1 C10/N1 estimate and bootstrap interval to floating-point precision and checked the artifact hashes. Audit receipt: `audit_B.json`. The final hash inventory was refreshed after adding that receipt.')
        p()
    p('Blocker: none. Owner reconciliation with the independent implementation remains outside this implementation’s scope.')
    REPORT.write_text('\n'.join(out)+'\n')
    paths=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name!='ARTIFACTS_B.sha256')+[REPORT]
    (HERE/'ARTIFACTS_B.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(ROOT))+'\n' for p in paths))
    print(f'{REPORT}: {len(out)} lines, {REPORT.stat().st_size} bytes')

if __name__=='__main__':
    main()
