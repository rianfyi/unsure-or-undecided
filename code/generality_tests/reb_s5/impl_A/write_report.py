#!/usr/bin/env python3
"""Render the S513 report from implementation A's own derived output."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
REPORT=ROOT/"notes/S513_ANALYSIS_A_2026-11-10.md"
DATA=json.loads((HERE/"s5_A.json").read_text())
E=DATA["estimands"]
BY_ID={e["id"]:e for e in E}
NAMES={"anchor":"Qwen3.8-27B","20b":"gpt-oss-20b","120b":"gpt-oss-120b","olmo":"Olmo-3-7B-Think"}
LINES=[]


def add(s=""):
    LINES.append(s)


def cell(e,digits=3):
    s=f"{e['point']:.{digits}f}"
    if e["lo"] is not None:
        s+=f" [{e['lo']:.{digits}f}, {e['hi']:.{digits}f}]"
    return s


def ref(e):
    return f"L{e['csv_line']}"


def json_source_line(path):
    """Locate an audit field by JSON indentation, retaining physical line refs."""
    stack=[]
    import re
    for lineno,line in enumerate((HERE/"s5_A.json").read_text().splitlines(),1):
        m=re.match(r'^(\s*)"([^"\\]+)":',line)
        if m is None:
            continue
        depth=len(m.group(1))//2-1
        stack=stack[:depth]+[m.group(2)]
        if stack==path:
            return lineno
    raise ValueError(path)


def table(headers,rows):
    add("| "+" | ".join(headers)+" |")
    add("|"+"|".join("---" for _ in headers)+"|")
    for row in rows:
        add("| "+" | ".join(str(x).replace("|","/") for x in row)+" |")
    add()


add("# S513 re-analyses, implementation A (2026-11-10)")
add()
add("Status: complete. The regression gate passes. Existing rows support all requested estimands. No new inference ran. Implementation B was not read. The Owner must reconcile these new numbers before using them in prose, under `notes/S511_COMMON_2026-11-10.md`.")
add()
add("Primary outputs: `analysis/reb_s5/impl_A/s5_A.json` and `analysis/reb_s5/impl_A/s5_A.csv`. Each estimand table below gives exact CSV line references; the gate, task examples and count audit give their own file-line references. In this report, `CSV Lk` means that file's 1-based physical line k; point, limits, article count and row count are on that line. The JSON adds article IDs, per-cell counts, source paths, row-line provenance and input SHA256 fingerprints. All intervals below are 95% intervals. Shares are fractions, not percentages.")
add()
add("## What ran and the inclusion rules")
add()
add("Local CPU analysis only. The scripts are `derive_s5_A.py`, `q3_module.py`, `q5_module.py` and `write_report.py`, all under `analysis/reb_s5/impl_A/`. Commands, in order after inspection:")
add()
add("```sh\nrtk proxy python3 analysis/reb_s5/impl_A/q3_module.py\nrtk proxy python3 analysis/reb_s5/impl_A/q5_module.py\nrtk proxy python3 analysis/reb_s5/impl_A/derive_s5_A.py\nrtk proxy python3 analysis/reb_s5/impl_A/validate_s5_A.py\nrtk proxy python3 analysis/reb_s5/impl_A/write_report.py\n```")
add()
add("R1: import `analysis/reb_r1/derive_r1.py:172-205` and the frozen helper `analysis/arbn3/deriv_A/tx.py:40-97`. Keep the first row for each (task key, rep). A valid row has a completion-token count parsed by `tx.costs` and `think_closed is True`. `tx.costs` floors completion cost at one token. Token cells require at least six valid positive-cost reps; capped rows remain in token means. Answers use `tx.legn_class` on raw text, with a1/a2/CONFLICT retained and both/neither/none mapped to other. Ignore runner `follows`. Answer cells require at least six valid, uncapped reps; cap means finish_reason length or completion cost at least 126976. Use the eligible article set separately for each arm or paired ratio. Source: `derive_r1.py:130-151,172-197,208-255`. S3D uses the identical validity and cost rule from `derive_r1d.py:178-201`.")
add()
add("TI: use `analysis/reb_ti/derive_ti_h5.py:79-163`. All full-file rows match tasks and keys are unique. As in H5, keep every matched continuation, with no added cap, parse, think_closed or repetition-count exclusion. Regrade raw text with the frozen final-answer extractor. Join `orig_key` to the original Study 3 task and use `value_p{target_k}` for K; the other passage value is O. Both, CONFLICT and other classes are X. H5 explicitly corrects the invalid shortcut a1 = passage 1. Cost is remaining completion tokens after the cut. Q2 uses only C1 and pairs articles with nonempty cells in the two compared arms and the requested group.")
add()
add("Q1 averages the answer share within each eligible article, then averages articles. Its bootstrap resamples articles with all their reps, using the frozen R1 `random.Random(5199)` convention, 2,000 draws, and the deriver's sorted percentile indices. Q2's primary interval uses paired article log means, Student t with df = n_articles − 1, then exponentiation. Its robustness check pools tokens and continuation counts over the same paired article set, resamples those article clusters together in both arms, and uses NumPy default_rng(6300), 2,000 draws and percentile interpolation. Q4 imports the paired `derive_r1d.boot_share` convention with seed 5199 and 2,000 draws. Q5 counts every selected trace, without adding an inference interval.")
add()
add("## Regression gate")
add()
add("The gate executes before Q1–Q5 aggregation in the main script and asserts rounded equality for every requested value. Sources are the specified S3_v2 and TI full rows, fingerprinted in `s5_A.json.inputs`. Exact gate values are in `gate.json` and `s5_A.json.gate`.")
add()
rows=[]
gate_text=(HERE/"gate.json").read_text().splitlines()
for m in ("anchor","20b","120b"):
    g=DATA["gate"][m]
    rows.append([NAMES[m],f"{g['premium']['point']:.2f} ({g['premium']['n']})",
        f"{g['stopping']['point']:.2f} ({g['stopping']['n']})",
        f"{g['DEC/NONE']['point']:.2f} ({g['DEC/NONE']['n']})",
        f"{g['DEC/NEU']['point']:.2f} ({g['DEC/NEU']['n']})","PASS"])
table(["Model","S3 premium (articles)","S3 ET/V0 (articles)","TI C1 DEC/NONE (articles)","TI C1 DEC/NEU (articles)","Gate"],rows)
for m in ("anchor","20b","120b"):
    start=next(i+1 for i,s in enumerate(gate_text) if s.strip()==f'"{m}": {{')
    add(f"Gate source for {NAMES[m]}: `analysis/reb_s5/impl_A/gate.json:{start}` (model block, including each source path).")
add()
add("## Q1. Which value is reported when three sources split 2:1?")
add()
add("Majority means the value in `meta[meta.s3_majority]`, not a passage position or a fixed a1 label. `s3_flipped` selects a2 on the first 23 articles of the sorted-article seed-5102 shuffle and a1 on the remaining 24. The script reproduces that assignment and checks the 2:1 split for every article. Source: `analysis/reb_r1/build_r1.py:182-186,228-242,269-272,339-348` and `s5_A.json.audit.Q1`.")
add()
proof=DATA["audit"]["Q1"]["anchor"]["majority_proof"]
proof_lines=["# Five printed S3 articles", "", "These are full V0 user prompts from the anchor S3_v2 task file. All model task files use the same articles and majority assignment.", ""]
proof_table=[]
for p in proof:
    proof_lines.extend([f"## Article {p['article']}", "",
        f"Source: `analysis/reb_r1/tasks/r1_anchor_S3_v2.jsonl:{p['task_line']}`. s3_flipped={p['flipped']}; s3_majority={p['majority_label']}; majority value={p['majority_value']}.",
        "", p["user"], ""])
    proof_table.append([p["article"],str(p["flipped"]),p["p1"],p["p2"],p["p3"],
                        p["majority_value"],f"task L{p['task_line']}"])
(HERE/"majority_proof.md").write_text("\n".join(proof_lines)+"\n")
add("Five printed examples show both assignments and both a1/passage-position mappings. The full passage text for each is preserved in `analysis/reb_s5/impl_A/majority_proof.md` and in the JSON proof records. The source column refers to `analysis/reb_r1/tasks/r1_anchor_S3_v2.jsonl`.")
add()
table(["Article","Flipped","Passage 1 value","Passage 2 value","Passage 3 value","Majority","Source"],proof_table)
add("The following table gives article-weighted shares and bootstrap intervals. n_rows is the number of uncapped valid answers used. Each arm is eligible on its own article set. Qwen V0 drops article 2017185; every other model-arm cell keeps every article in its task shard. AG is the frozen agree_1 control, so its repeated control value can be the minority value relative to that article's S3 conflict task.")
add()
rows=[]
for m in ("anchor","20b","120b"):
    for arm in ("AG","V0","D","P","A0","A1","ET"):
        ee=[BY_ID[f"Q1.{arm}.{c}.{m}"] for c in ("majority","minority","CONFLICT","other")]
        rows.append([NAMES[m],arm,ee[0]["n_articles"],ee[0]["n_rows"],*[cell(e) for e in ee],", ".join(ref(e) for e in ee)])
table(["Model","Arm","Articles","Rows","Majority [CI]","Minority [CI]","CONFLICT [CI]","Other [CI]","CSV"],rows)
add("ET, restricted to non-CONFLICT answers, retains the original eligible ET article cells, removes CONFLICT continuations within them, and drops only articles whose denominator becomes zero. No new six-rep threshold is imposed after that restriction.")
add()
rows=[]
for m in ("anchor","20b","120b"):
    e=BY_ID[f"Q1.ET.majority_nonCONFLICT.{m}"]
    rows.append([NAMES[m],e["n_articles"],e["n_rows"],cell(e),str(e["dropped_no_nonCONFLICT"]),ref(e)])
table(["Model","Articles","Non-CONFLICT rows","Majority share [CI]","Articles dropped after restriction","CSV"],rows)
add("For the named-passage analysis, passage k's value comes from the frozen `r1_frozen_k` and `value_p1/value_p2`, independently of a1/a2. Each row below is the share answering that value, split by whether it is the majority or minority value. The group is defined before observing answers.")
add()
rows=[]
for m in ("anchor","20b","120b"):
    for arm in ("D","A0","A1","P"):
        for g in ("majority","minority"):
            e=BY_ID[f"Q1.{arm}.k_is_{g}.{m}"]
            rows.append([NAMES[m],arm,g,e["n_articles"],e["n_rows"],cell(e),ref(e)])
table(["Model","Arm","Passage k value is","Articles","Rows","Share answering k [CI]","CSV"],rows)
add("## Q2. Descriptive answer-conditioned TI ratios")
add()
add("Every number in this section is descriptive. The groups condition on the graded answer, which the inserted arm can change. K means passage k's value; O means the other passage's value; X includes both, CONFLICT and other. These groups do not define a causal subgroup effect. Ratios use only articles with both requested cells. Continuation counts below refer to those paired articles, not all articles with a K or O continuation. X is classified and audited but is outside the requested K/O ratios.")
add()
add("Descriptive C1 continuation counts before pair-specific article restriction:")
add()
rows=[]
for m in ("anchor","20b","120b"):
    a=DATA["audit"]["Q2"][m]
    for arm,c in a["group_counts"].items():
        lineno=json_source_line(["audit","Q2",m,"group_counts",arm])
        rows.append(["Descriptive "+NAMES[m],arm,c["K"],c["O"],c["X"],f"s5_A.json:L{lineno}"])
table(["Descriptive model","Arm","Descriptive K count","Descriptive O count","Descriptive X count","Source"],rows)
add("Descriptive paired geometric ratios and pooled-mean robustness use the same pair-specific article set. The numerator/denominator count column follows the displayed ratio order. Each interval is descriptive; paired t degrees of freedom equal the listed descriptive article count minus one.")
add()
rows=[]
for e in E:
    if e["quantity"]!="descriptive_ratio_paired_geometric":
        continue
    b=BY_ID[e["id"].replace("paired_t","pooled_boot")]
    A,B=e["arms"]
    rows.append(["Descriptive "+NAMES[e["model"]],e["group"],f"{A}/{B}",
        e["n_articles"],f"{e['continuations'][A]}/{e['continuations'][B]}",cell(e),cell(b),f"{ref(e)}, {ref(b)}"])
table(["Descriptive model","Answer group","Ratio","Descriptive articles","Descriptive continuations (num/den)","Descriptive paired t ratio [CI]","Descriptive pooled ratio [cluster CI]","CSV"],rows)
add("The descriptive conditional pattern is mixed. For Qwen and 20b, the K-group DEC/NONE and DEC/NEU point estimates are below one, while the O-group point estimates are above one. Those O-group comparisons use much smaller paired article sets. For 120b, the K and O intervals mostly include one. All descriptive estimates and both robustness methods are printed above; no group result is omitted.")
add()
add("## Q3. Two-turn intervals")
add()
add("The premise that every ST ratio was point-only is false in the current files. Table 21 already prints intervals for premium, claim-alone/decision and stopping-rule/unresolved at `analysis/v21/sec/v20_app_reb.tex:92,94,95`. Ledger section E does so at `notes/REB_CLAIMS_LEDGER_2026-11-07.md:89`. Only directive/agreeing is point-only (`v20_app_reb.tex:93`); the caption explicitly names that exception (`v20_app_reb.tex:68`). `derive_r1.py:218-229` computes intervals for D/AG using the same code path as the other ratios. There is no source-stated methodological reason for the printing exception.")
add()
add("The rows support the same paired t interval for all printed ST ratios. Every pair retains all 47 articles. The exact number of valid token rows in each pair is printed below; it need not equal eight times articles times arms because a few rows are invalid. No capped rows contribute. Full per-article row-line evidence is in `q3_evidence.json` and copied into `s5_A.json`.")
add()
rows=[]
for e in E:
    if e.get("setting")!="ST":
        continue
    rows.append([NAMES[e["model"]],e["quantity"],e["n_articles"],e["n_rows"],
        "/".join(str(e["n_rows_by_arm"][a]) for a in (e["numerator_arm"],e["denominator_arm"])),cell(e,4),ref(e)])
table(["Model","Ratio","Articles","Rows","Rows (num/den)","Ratio [paired t CI]","CSV"],rows)
add("## Q4. Directive share of the three-value premium")
add()
add("The paired estimator is `1 − mean(y_D − y_AG) / mean(y_V0 − y_AG)` on articles complete in all three cells. Its bootstrap resamples those same articles jointly. The printed-table form instead inserts Table 21's displayed marginal D/AG and V0/AG ratios into `1 − ln(D/AG) / ln(V0/AG)`. A reader can reproduce the printed-table form directly. Reproducing the paired estimator and its interval requires rows or paired article summaries.")
add()
rows=[]
for m in ("anchor","20b","120b"):
    a=BY_ID[f"Q4.printed_formula.{m}"]; b=BY_ID[f"Q4.paired_share.{m}"]
    rows.append([NAMES[m],a["printed_ratios"]["premium"],a["printed_ratios"]["directive"],cell(a,6),
        len(a["article_sets"]["V0/AG"]),len(a["article_sets"]["D/AG"]),b["n_articles"],cell(b,6),f"{ref(a)}, {ref(b)}"])
table(["Model","Printed V0/AG","Printed D/AG","Printed-table formula","V0/AG articles","D/AG articles","Paired articles","Paired share [CI]","CSV"],rows)
add("The Qwen discrepancy is an article-set mismatch, not ordinary rounding. Table 21's Qwen premium uses 45 articles and D/AG uses 46. Article 2017185 is present in S3D tasks but its V0 cell has only five valid reps. Raw V0 lines 666, 671 and 672 have think_closed=False, finish_reason=stop, and no answer tokens. The other five V0 reps are valid. All eight D and AG reps are valid. Source: `analysis/reb_r1/out/out_anchor_S3D/rows.jsonl:665-672`; exact per-rep status is in `s5_A.json.audit.Q4.anchor.incomplete_cells`. Thus the paired estimator drops that article, as does the printed premium, while the printed directive ratio retains it. The ledger's “46 articles” describes the S3D design, not the Qwen paired-share analysis set. The S3D design itself excludes article 43778639 for lack of a plausible third value (`analysis/v21/sec/v20_app_reb.tex:179`).")
add()
q=DATA["audit"]["Q4"]["anchor"]
line_p=json_source_line(["audit","Q4","anchor","paired_D_AG"])
line_m=json_source_line(["audit","Q4","anchor","ratios_on_printed_sets","D/AG"])
add(f"On the common Qwen article set, D/AG is {q['paired_D_AG']:.9f}; the exact marginal D/AG retained in the table is {q['ratios_on_printed_sets']['D/AG']:.9f}. Sources: `analysis/reb_s5/impl_A/s5_A.json:{line_p}` and `analysis/reb_s5/impl_A/s5_A.json:{line_m}`. The paired interval is allowed to extend above one; it is not clipped. This reports the uncertainty that the requested bootstrap yields.")
add()
add("## Q5. Settling point when no switch occurs")
add()
qa=DATA["audit"]["Q5"]["audit"]
add("Use the exact trace-feature derivation behind `analysis/reb_tr/tr_A2.json`, including the factorial groups in ledger section B. No-switch means n_switches=0 under the existing value-mention detector. That includes traces with no value mentions. The existing settling-point rule assigns post_share=1 for all such traces (`analysis/reb_tr/trace_features.py:126-149`). It therefore does not mean that every no-switch trace explicitly selected a value. All nonblank selected trace rows are retained, with no added cap or think-closure filter. Article and arm selection is the deriver's `sel_rows` (`trace_features.py:280-310`). AG pools the two agreeing controls. P3_pooled pools wordings a and b, so it overlaps those two groups and must not be summed with them.")
add()
add("The following table prints every model-arm group in tr_A2. Number is the no-switch numerator; total is the selected trace denominator; share is their ratio. It is a trace-level share. The CSV contains separate count and share estimands, while this table displays them together. Every group's existing post_share mean was also checked against tr_A2 to confirm reconstruction of the original analysis.")
add()
counts=[e for e in E if e["quantity"]=="no_switch_count"]
shares=[e for e in E if e["quantity"]=="no_switch_share"]
rows=[]
for c in counts:
    s=next(e for e in shares if (e["study"],e["model"],e["arm"])==(c["study"],c["model"],c["arm"]))
    rows.append([c["study"],NAMES.get(c["model"],c["model"]),c["arm"],c["n_articles"],
                 c["point"],c["n_rows"],cell(s,4),f"{ref(c)}, {ref(s)}"])
table(["Study/group","Model","Arm","Articles","No-switch number","Total traces","No-switch share","CSV"],rows)
add("## Checks, scope and departures")
add()
add("The regression gate passed before requested aggregation. The ST module reproduced every printed ST point to two decimals and verified cell completeness. The Q5 module reconstructed all group keys and checked the corresponding settling-point means against the existing result file. The final consistency check verified unique estimand IDs, finite estimates and limits, valid interval order, share sums, subgroup denominator partitions and JSON/CSV numeric agreement. Input files remain read-only. Results are under implementation A only. No generation jobs or other work remain in flight.")
add()
add("Departures from the brief: the ST premise was corrected using the current table and ledger; the requested intervals were computed anyway. Q5 covers the factorial groups as well as Study 3 because both feed ledger section B and tr_A2. The first protocol read used plain cat to discover the shell rule; subsequent shell commands used the required rtk prefix. No analysis scope was otherwise changed. No new model calls ran.")
add()
add("## Output SHA256")
add()
add("Hashes below cover the derived results and reproducibility files. `analysis/reb_s5/impl_A/SHA256SUMS` additionally hashes this report after it is written. The manifest excludes its own self-referential checksum. Intermediate parent-evidence files are removed after incorporation; Python bytecode caches are not deliverables.")
add()
files=["s5_A.json","s5_A.csv","gate.json","q3_evidence.json","q5_evidence.json",
       "derive_s5_A.py","q3_module.py","q5_module.py","write_report.py","validate_s5_A.py","majority_proof.md","validation.json"]
table(["File under analysis/reb_s5/impl_A/","SHA256"],
      [[p,hashlib.sha256((HERE/p).read_bytes()).hexdigest()] for p in files])
REPORT.write_text("\n".join(LINES)+"\n")
manifest_paths=[HERE/p for p in files]+[REPORT]
(HERE/"SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n" for p in manifest_paths))
print(f"wrote {REPORT.relative_to(ROOT)}; {len(E)} estimands; {len(counts)} Q5 groups")
