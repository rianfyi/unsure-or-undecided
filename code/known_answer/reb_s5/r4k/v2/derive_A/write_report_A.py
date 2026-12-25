#!/usr/bin/env python3
"""Render the S522 report from implementation A outputs only."""
import json
from pathlib import Path

from derive_r4k_A import HERE, ROOT, MODELS, REPS, sha, dump

REPORT = ROOT / "notes/S522_R4K_DERIVE_A_2026-11-10.md"
DATA = json.loads((HERE / "r4k_A.json").read_text())
EST = {r["id"]: (r, n) for n, r in enumerate(DATA["estimands"], 2)}
LINES = []


def out(s=""):
    LINES.append(s)


def table(headers, rows):
    out("| " + " | ".join(headers) + " |")
    out("| " + " | ".join("---" for _ in headers) + " |")
    for row in rows:
        out("| " + " | ".join(map(str, row)) + " |")
    out()


def get(m, s, a, d, q, g="ALL"):
    return EST[f"{m}.{g}.{s}.{a}.{d}.{q}"][0]


def ref(m, s, a, d, q, g="ALL"):
    return "C" + str(EST[f"{m}.{g}.{s}.{a}.{d}.{q}"][1])


def fmt(r, percent=False, digits=3):
    mult = 100 if percent else 1
    p = f"{mult*r['point']:.{digits}f}"
    if r["lo"] is not None:
        return p + f" [{mult*r['lo']:.{digits}f}, {mult*r['hi']:.{digits}f}]"
    return p


def local(path, label=None, line=None):
    return f"[{label or Path(path).name}]({path}{':' + str(line) if line else ''})"


def scoped_json_line(path, model, key, indent=4):
    lines = Path(path).read_text().splitlines()
    start = next(i for i, s in enumerate(lines) if s.startswith(" " * indent + json.dumps(model) + ": {"))
    for i in range(start + 1, len(lines)):
        if lines[i].startswith(" " * (indent + 2) + json.dumps(key) + ":"):
            return i + 1
        if lines[i].startswith(" " * indent + "}"):
            break
    raise KeyError((path, model, key))


def source_link(path, line):
    return local(path, f"{Path(path).name}:{line}", line)


def main():
    out("# S522 R4K derive A")
    out()
    out("Owner: Opus 5.5. Implementation A: Sol. Date: 2026-11-10.")
    out()
    out("**Adverse result: the added copied claim raises ET completion cost on both E and N for every model.** The pooled ET three/two ratios are above one with intervals above one. This experiment does not support a claim that ET cost is unchanged when a copied answer claim is added.")
    out()
    table(["Model", "ET pooled cost ratio, 95% CI", "Source"],
          [(m, fmt(get(m, "E+N", "ET", "3/2", "completion_cost_ratio")),
            ref(m, "E+N", "ET", "3/2", "completion_cost_ratio")) for m in MODELS])
    out("ET settleable failure increases on both gpt-oss models. Both paired-change intervals include zero. On gpt-oss-20b, ET also has more settleable failure than U at each count. These results must accompany any cost claim; the failure tables below retain both arms.")
    out()
    out("Operational provenance omitted from anonymous release.")
    out()
    out("## Files and source convention")
    out()
    out(f"Primary outputs: {local(HERE/'r4k_A.json')} and {local(HERE/'r4k_A.csv')}. Each CSV row is one estimand with the requested columns. `Ck` below means line k of that CSV, including its header as line one. Thus every table points to the exact derived-file line. Shares are stored as fractions; changes are percentage points; costs are dimensionless ratios. Table display rounds the full-precision outputs.")
    out()
    out(f"The raw input bundles are read-only local copies under `derive_A/rows_<model>/`. {local(HERE/'row_integrity.json')} records every copied file hash. {local(HERE/'outputs.sha256')} inventories every output file, all copied bundle files, the report, and its separate checksum receipt. The inventory excludes itself to avoid a self-hash cycle.")
    out()
    out("## Receipt and completeness")
    out()
    table(["Model", "Rows / expected", "Reps", "rows.jsonl SHA-256", "DONE source"], [
        (m, f"{DATA['integrity'][m]['n_rows']} / {DATA['integrity'][m]['expected_rows']}", REPS[m],
         f"`{DATA['integrity'][m]['rows_sha256']}`", local(HERE/f"rows_{m}/DONE", f"rows_{m}/DONE", 1)) for m in MODELS])
    table(["Model", "Missing", "Extra", "Capped", "Unclosed", "Audit source"], [
        (m, DATA["audits"][m]["missing_n"], DATA["audits"][m]["extra_n"],
         DATA["audits"][m]["n_capped"], DATA["audits"][m]["n_unclosed"],
         source_link(HERE/"r4k_A.json", scoped_json_line(HERE/"r4k_A.json", m, "missing_n"))) for m in MODELS])
    out("For each model, each arm/count cell has the full original frame. The generator cells have equal sizes. E and N remain different sampling units even when their base world IDs agree.")
    out()
    table(["Model", "Stratum", "Units per arm/count", "Rows per arm/count", "Units per generator", "Rows per generator", "Source"], [
        (m, s, 300 if s == "E" else 150, (600 if s == "E" else 150)*REPS[m],
         100 if s == "E" else 50, (200 if s == "E" else 50)*REPS[m],
         ref(m, s, "U", 2, "world_failure_share" if s == "E" else "share_CONFLICT"))
        for m in MODELS for s in ("E", "N")])
    out("The audit's `cells` map also records each generator/stratum/arm/count cell separately, with raw and effective class counts. The pooled cost frame has 450 stratum-specific worlds; each generator contributes 100 E and 50 N units. The ratio uses equal world weights. Arithmetic token means use equal response weights, so their pooled E:N response weights are 4:1.")
    out()
    out("## Regression gate, before any R4K estimate")
    out()
    out("PASS on every required printed value. The gate calls the exact R2 `grade_xrun` path on the frozen W431 rows, then applies implementation A's OR-of-twins failure aggregation. Runner `follows` is ignored. No transfer row fails the historical validity check.")
    out()
    gate = DATA["regression_gate"]["models"]
    table(["Model", "ET E failure %", "U E failure %", "ET N CONFLICT share", "E units / rows per arm", "N units / rows per arm", "Source"], [
        (m, *gate[m]["printed_ET_U_CONFLICT"], f"{gate[m]['n_E_units']} / {gate[m]['n_E_rows_per_arm']}",
         f"{gate[m]['n_N_units']} / {gate[m]['n_N_rows_per_arm']}",
         source_link(HERE/"regression_gate.json", scoped_json_line(HERE/"regression_gate.json", m, "printed_ET_U_CONFLICT"))) for m in MODELS])
    out("The exact gate shares and all transfer input hashes are in `regression_gate.json`. The ledger targets are section G Part B and section H of `notes/REB_CLAIMS_LEDGER_2026-11-07.md`.")
    out()
    out("## Frozen analysis and row inclusion")
    out()
    out("S516's predeclared analysis and the revised S521 v2 build bind this derivation. Text grading is HF1 `clean_text`, followed by HF2 `clean_hf2_text` on gpt-oss, then `grade_r2`. I verified that each row accepted by `grade_xrun` has exactly the same raw class and cap status here. The legacy `valid_row` filter would drop unclosed completions. The R4K full-frame rule instead retains all completions and applies the same text grader. It does not turn an otherwise correct uncapped answer into a failure merely because `think_closed=false`. Capped rows are incorrect on E and are neither CONFLICT nor a value on N. Their raw classes remain available.")
    out()
    out("A world fails on E if either twin is incorrect within a replicate. The replicate indicators are averaged before the world average. On N, the repeated class is taken from the three-claim metadata and validated as identical at both counts. The repeated class is wrong on every E twin. Raw a/b and the effective repeated/other-value labels are retained separately.")
    out()
    out("Cost is `max(1, completion_tokens)`, including caps. Each E world's cost statistic averages `ln(C3/C2)` across twins and then replicates. N averages it across replicates. The estimate exponentiates the average world log ratio, with equal generator weights. The pooled estimate gives each stratum-specific E or N world equal weight. It is not the ratio of arithmetic token means.")
    out()
    out("The paired world bootstrap uses 10,000 draws and seed 3500, with generators drawn in G1, G2, G3 order. World IDs are sorted within generator/stratum. Twins, replicates, arms and count conditions stay together. E and N each restart Python `random.Random(3500)`. The pooled family restarts it and samples E then N separately inside each generator. All estimands in a family share draws. Shares use percentile bounds; changes and log ratios use basic bounds, with log-ratio bounds exponentiated. Sorted bootstrap indices are 250 and 9749, zero-based, matching the transfer implementation. This run estimates completion cost only; optional reasoning-token analogues are omitted.")
    out()
    out("In every table, `n units` counts unique stratum-specific worlds. Replicates are not extra units. `n rows` counts every response supporting the estimand, including both counts for a contrast and both arms for the interaction.")
    out()
    out("## E world failure")
    out()
    table(["Model", "Arm", "Claims", "Failure %, 95% CI", "n units", "n rows", "Source"], [
        (m, a, d, fmt(get(m,"E",a,d,"world_failure_share"), True, 2),
         get(m,"E",a,d,"world_failure_share")["n_units"], get(m,"E",a,d,"world_failure_share")["n_rows"],
         ref(m,"E",a,d,"world_failure_share")) for m in MODELS for a in ("U","ET") for d in (2,3)])
    table(["Model", "Arm / contrast", "Three minus two, pp, 95% CI", "n units", "n rows", "Source"], [
        (m, a, fmt(get(m,"E",a,"3-2",q), False, 2), get(m,"E",a,"3-2",q)["n_units"],
         get(m,"E",a,"3-2",q)["n_rows"], ref(m,"E",a,"3-2",q))
        for m in MODELS for a,q in (("U","world_failure_change_pp"),("ET","world_failure_change_pp"),("ET-U","world_failure_interaction_pp"))])
    out("The interaction is descriptive. No accept/reject threshold or equivalence margin was declared. Intervals crossing zero do not establish that the effect is absent.")
    out()
    out("## N effective shares and counts")
    out()
    out("Effective categories are exhaustive and disjoint. CAPPED overrides the raw class in this table. A share uses all observed responses, with replicate values averaged within world. Every cell is complete, so this equals the response fraction.")
    out()
    table(["Model", "Arm", "Claims", "Class", "Share, 95% CI", "Count", "n units", "n rows", "Sources"], [
        (m,a,d,c,fmt(get(m,"N",a,d,f"share_{c}")),get(m,"N",a,d,f"count_{c}")["point"],
         get(m,"N",a,d,f"share_{c}")["n_units"],get(m,"N",a,d,f"share_{c}")["n_rows"],
         ref(m,"N",a,d,f"share_{c}")+", "+ref(m,"N",a,d,f"count_{c}"))
        for m in MODELS for a in ("U","ET") for d in (2,3)
        for c in ("CONFLICT","REPEATED","OTHER_VALUE","UNSURE","BOTH","OTHER","NONE","CAPPED")])
    out("The added claim increases U's repeated-value share for every model. ET retains high CONFLICT shares. The gpt-oss-20b ET share is slightly lower at three claims; both counts' full intervals and all alternative outcomes appear above. No row was removed to improve that share.")
    out()
    out("## N raw class counts, including capped rows")
    out()
    out("Raw classes below include every cap. The anchor cap is raw OTHER; effective OTHER excludes it. Exact raw-class shares and their percentile intervals are also exported as `raw_share_*` estimands in the CSV and JSON.")
    out()
    table(["Model","Arm","Claims","a","b","CONFLICT","UNSURE","BOTH","OTHER","NONE","Capped","n units","n rows","Count-source CSV lines"], [
        (m,a,d,*[get(m,"N",a,d,f"raw_count_{c}")["point"] for c in ("a","b","CONFLICT","UNSURE","BOTH","OTHER","NONE")],
         get(m,"N",a,d,"count_CAPPED")["point"],150,150*REPS[m],
         ", ".join(ref(m,"N",a,d,f"raw_count_{c}") for c in ("a","b","CONFLICT","UNSURE","BOTH","OTHER","NONE"))+", "+ref(m,"N",a,d,"count_CAPPED"))
        for m in MODELS for a in ("U","ET") for d in (2,3)])
    out("## Completion cost: every generator, stratum and pooled frame")
    out()
    out("Ratios compare three claims with two within the same run. Mean columns are arithmetic completion tokens per response, including capped rows. `n rows pair` supports the ratio; each mean uses `n rows per count`. E+N ratio weights are 2:1 over worlds; arithmetic means use the actual response counts. No inference compares the two arithmetic means.")
    out()
    table(["Model","Arm","Stratum","Generator","Ratio, 95% CI","Mean 2","Mean 3","n units","n rows pair","n rows per count","Sources: ratio, mean 2, mean 3"], [
        (m,a,s,g,fmt(get(m,s,a,"3/2","completion_cost_ratio",g)),
         f"{get(m,s,a,2,'mean_completion_tokens',g)['point']:.2f}", f"{get(m,s,a,3,'mean_completion_tokens',g)['point']:.2f}",
         get(m,s,a,"3/2","completion_cost_ratio",g)["n_units"], get(m,s,a,"3/2","completion_cost_ratio",g)["n_rows"],
         get(m,s,a,2,"mean_completion_tokens",g)["n_rows"],
         ", ".join((ref(m,s,a,"3/2","completion_cost_ratio",g),ref(m,s,a,2,"mean_completion_tokens",g),ref(m,s,a,3,"mean_completion_tokens",g))))
        for m in MODELS for a in ("U","ET") for s in ("E","N","E+N") for g in ("ALL","G1","G2","G3")])
    out("U cost rises on E for every model and falls on N for every model. The pooled U cost ratios are below one; the gpt-oss-20b interval includes one. ET cost rises on both strata for every model. These are within-run three/two comparisons and do not directly estimate ET/U savings.")
    out()
    out("## Descriptive within-run replication versus W431")
    out()
    out("The two-claim R4K controls use the original transfer items. This is a new run with different request seeds and the accepted archived runner. Agreement or disagreement with W431 is descriptive. The two runs are not pooled.")
    out()
    table(["Model","Measure","R4K two claims","W431 gate","n units / rows (each run)","Sources"], [
        (m,label,f"{100*get(m,s,a,2,q)['point']:.2f}%",f"{100*gate[m][gk]:.2f}%",
         f"{get(m,s,a,2,q)['n_units']} / {get(m,s,a,2,q)['n_rows']}",
         ref(m,s,a,2,q)+"; "+source_link(HERE/"regression_gate.json",scoped_json_line(HERE/"regression_gate.json",m,gk)))
        for m in MODELS for s,a,q,gk,label in (("E","U","world_failure_share","U_failure","U E world failure"),
          ("E","ET","world_failure_share","ET_failure","ET E world failure"),
          ("N","ET","share_CONFLICT","ET_N_CONFLICT","ET N CONFLICT"))])
    out("## Descriptive repeated wrong answers on E")
    out()
    out("These are shares of E responses, with the repeated value defined by the copied three-claim item at both counts. They are not world-failure shares. Caps count as no repeated-value answer. Every E twin's repeated value was checked to be wrong.")
    out()
    table(["Model","Arm","Claims","Wrong repeated answer %, 95% CI","n units","n rows","Source"], [
        (m,a,d,fmt(get(m,"E",a,d,"repeated_wrong_answer_share"),True,2),300,600*REPS[m],
         ref(m,"E",a,d,"repeated_wrong_answer_share")) for m in MODELS for a in ("U","ET") for d in (2,3)])
    out("## Every capped and unclosed row")
    out()
    out("The following list is exhaustive. The cap is included once in the union below. There are no missing rows to list. NONE, OTHER and correct value answers retain their frozen text-grader meanings.")
    out()
    table(["Model","Key","Rep","Stratum / twin","Cap","Raw class","Effective class","Tokens","Correct E","Raw source"], [
        (m,f"`{r['key']}`",r["rep"],f"{r['stratum']} / {r['twin']}",r["capped"],r["raw_class"],r["effective_class"],
         r["completion_tokens"],r["correct_E"],local(HERE/f"rows_{m}/rows.jsonl",f"rows_{m}:{r['source_line']}",r["source_line"]))
        for m in MODELS for r in DATA["audits"][m]["unclosed_rows"]])
    out("All listed rows have `think_closed=false`. The cap's completion token count reaches the configured cap; its raw OTHER class remains in the raw-count table. Full line-by-line grades are in `graded_anchor.jsonl`, `graded_20b.jsonl`, and `graded_120b.jsonl`, each in original source-row order.")
    out()
    out("## Validation, departures and reproducibility")
    out()
    out(f"{local(HERE/'validation_A.json')} is PASS. All failure points and N counts/shares were reaggregated directly from the copied source rows. Every generator and pooled cost point was independently checked as a weighted sum of source-row log costs, without constructing the main estimator's world ratios. All arithmetic token means were checked. Both arms' E failure-change intervals, the ET three-claim N CONFLICT interval, and the ET E cost-ratio interval were checked against the frozen transfer bootstrap for every model. CSV and JSON values agree for every estimand.")
    out()
    out("Departures and clarifications:")
    out()
    out("- The revised v2 build uses `s521_d2_` / `s521_d3_` and `meta.s521`, while the task brief names the original S516 prefixes. The revised tasks and their staged hashes determine the count. No task was rewritten.")
    out("- All unclosed completions are retained to honor the S516 full-frame rule. Only the historical row-validity filter differs from `grade_xrun`; the cleaning, answer grading and cap logic are unchanged. The regression gate itself runs `grade_xrun` exactly.")
    out("- The first S511/RTK file reads used plain `cat` before the RTK rule was loaded. Subsequent local shell commands use `rtk`. This does not affect the scientific files.")
    out("Operational provenance omitted from anonymous release.")
    out()
    out("Reproduce locally from the sealed copies:")
    out()
    out("```sh")
    out("rtk proxy python3 analysis/reb_s5/r4k/v2/derive_A/derive_r4k_A.py")
    out("rtk proxy python3 analysis/reb_s5/r4k/v2/derive_A/check_r4k_A.py")
    out("rtk proxy python3 analysis/reb_s5/r4k/v2/derive_A/write_report_A.py")
    out("```")
    out()
    out("## Primary output hashes")
    out()
    table(["Output", "SHA-256"], [(p.name, f"`{sha(p)}`") for p in [
        HERE/"r4k_A.json", HERE/"r4k_A.csv", HERE/"regression_gate.json", HERE/"row_integrity.json",
        HERE/"graded_anchor.jsonl", HERE/"graded_20b.jsonl", HERE/"graded_120b.jsonl", HERE/"validation_A.json",
        HERE/"derive_r4k_A.py", HERE/"check_r4k_A.py", HERE/"write_report_A.py"]])
    out("The report checksum is stored beside this report as `.md.sha256`. Every copied or generated file is covered by `outputs.sha256`, including the report and its checksum receipt. No unfinished work or pending model remains in this task.")
    REPORT.write_text("\n".join(LINES) + "\n")
    sidecar = Path(str(REPORT) + ".sha256")
    sidecar.write_text(f"{sha(REPORT)}  {REPORT.relative_to(ROOT)}\n")
    paths = sorted(p for p in HERE.rglob("*") if p.is_file()
                   and p.name != "outputs.sha256") + [REPORT, sidecar]
    (HERE/"outputs.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(ROOT)}\n" for p in paths))
    print(f"wrote {REPORT.relative_to(ROOT)} ({len(LINES)} lines)")
    print(f"report SHA256 {sha(REPORT)}")


if __name__ == "__main__":
    main()
