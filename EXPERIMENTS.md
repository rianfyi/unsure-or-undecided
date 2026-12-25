# Full file map and commands

This file is the detailed companion to `README.md`. It maps every experiment to its files and lists the commands that recompute each estimate.

The model responses and the other inputs the derivations read are in the release asset `data.tar.zst`. `reproduce.py` re-runs each derivation from them and compares its outputs with `results/`.

## Experiment map

Paths in the next three columns are relative to `tasks/`, `code/`, and `results/`, respectively. Experiment names follow main-text Table 1; the final three rows identify ancillary analyses named in the appendix. The initial comparison's derivations are in `code/initial_comparison/` and its key files in `results/initial_comparison/`.

| Experiment | Tasks | Code | Results | Paper tables / figures (E numbers: `extended_results.pdf`) |
|---|---|---|---|---|
| initial comparison | inherited prompts and shared renderers; see original task directories | paper_number_checks/; shared/ | arms.csv; w417_summary.json | Figures 1–3; Table 5; Tables E5–E8, E15; Figures E1–E2 |
| extension | study3_tasks/ | study3_derivation_impl_A/ and _B/ | study3_derived/ | Figure 4; Table 6; Tables E11–E12 |
| factorial | factorial_tasks/; factorial_followup_tasks/ | factorial_derivation_impl_A/ and _B/; derive_p3b.py | p3_A.json; p3_A_simple.json; p3b.json | Table 6; Tables E16–E18; Figure E4 |
| crossed test | crossed_test/ | crossed_test/ | crossed_test/ | Figure 5; Table 7; Table E19 |
| trace analysis, intervention | trace_analysis/; trace_intervention/; study3_tasks/ | trace_analysis/; trace_intervention/ | trace_analysis/; trace_intervention/ | Figure 5; Table 7; Tables E20–E22 |
| known-answer test | study3_tasks/; known_answer/ | study3_derivation_impl_A/ and _B/; known_answer/; rescoring/ | desc_*.json; known_answer/; rescoring/ | Figure 6; Table 8; Tables E9–E10, E13, E23 |
| transfer test | study3_tasks/ | study3_derivation_impl_A/ and _B/; rescoring/ | study3_derived/; rescoring/ | Table 2; Figure 7; Table 9; Table E14; Figure E3 |
| two more models | held_out_test/ (includes splits.json) | held_out_test/ | held_out_test/ (includes both predictions and checksum files) | Table 9; Table E27; Figure E3 |
| repeated-value tests | known_answer/; repeated_value_tests/ | known_answer/; repeated_value_tests/ | known_answer/; repeated_value_tests/ | Table 10; Tables E23–E24 |
| generality tests | generality_tests/ (including own-first-reply prompts) | generality_tests/ | generality_tests/ | Table 13; Tables E31–E32 |
| baseline tests | baseline_tests/ (prompt baselines, published protocol, and vote) | baseline_tests/ | baseline_tests/ | Tables 11–12; Appendix C.4; Tables E28–E30 |
| closed-model tests | closed_model_tests/ | closed_model_tests/ | closed_model_tests/ | Table 14; Tables E33–E34 |
| check step | check_step/; baseline_tests/ | check_step/; baseline_tests/ | check_step/; baseline_tests/ | Table 9; Table E26 |
| re-scoring | original tasks above | rescoring/ | rescoring/ | Appendix B; Table E35 |
| label-free analysis | transfer-test tasks above | label_free/ | label_free/ | Appendix C.3; Table E25 |

## Checks and aggregate-supported calculations

Run from the repository root with Python 3.12 and the packages in `requirements.txt`. Inference runners and tokenizer-based builders import model libraries that no derivation needs. No derivation calls a model.

```sh
python code/validate.py
python code/rebuild_from_derived.py --all --out /path/to/repo/derived-replay
python reproduce.py --list
```

`validate.py` checks every payload hash, data-file syntax, Python syntax, figure CSV reference and frozen prediction hash. `rebuild_from_derived.py` recomputes 36 crossed-test premiums and paired-article intervals from included article summaries (and checks the independent article summaries), transforms the re-scored transfer estimates into Table 2 units, recomputes both held-out prediction rules and verifies their recorded outcomes, and recomputes nine label-free mixture points. It does not reconstruct response-level bootstrap draws; the published derived intervals are retained.

## Row-based derivations

Unpack `data.tar.zst` into `data/`, then run `python reproduce.py <derivation>` or `python reproduce.py --all`. Each derivation runs in a fresh folder under `work/`. Its inputs are listed under `inputs` in `code/derivations.json`, with its arguments, working folder and environment.

| Derivation | Archived source | Command |
|---|---|---|
| `baseline-A` | `code/baseline_tests/reb_r2/derive_r2_final.py` | `python reproduce.py baseline-A` |
| `baseline-B` | `code/baseline_tests/reb_r1r2_B/derive_B_final.py` | `python reproduce.py baseline-B` |
| `check-step-A` | `code/check_step/reb_r2/derive_r2_final.py` | `python reproduce.py check-step-A` |
| `check-step-B` | `code/check_step/reb_r1r2_B/derive_B_final.py` | `python reproduce.py check-step-B` |
| `closed-compliant` | `code/closed_model_tests/reb_r3_compliant/compliant_only.py` | `python reproduce.py closed-compliant` |
| `closed-context-A` | `code/closed_model_tests/reb_s5/closed_A/derive_closed_A.py` | `python reproduce.py closed-context-A` |
| `closed-context-B` | `code/closed_model_tests/reb_s5/closed_B/derive_closed_b.py` | `python reproduce.py closed-context-B` |
| `closed-effort` | `code/closed_model_tests/reb_r3_effort_tools/effort_table.py` | `python reproduce.py closed-effort` |
| `closed-high-A` | `code/closed_model_tests/reb_r3/derive_r3.py` | `python reproduce.py closed-high-A` |
| `closed-high-B` | `code/closed_model_tests/reb_r3_B/analyze_r3_B.py` | `python reproduce.py closed-high-B` |
| `closed-r3-haiku-medium` | `code/closed_model_tests/reb_r3_effort_tools/derive.py` | `python reproduce.py closed-r3-haiku-medium` |
| `closed-r3-haiku-xhigh` | `code/closed_model_tests/reb_r3_effort_tools/derive.py` | `python reproduce.py closed-r3-haiku-xhigh` |
| `closed-r3-opus-high` | `code/closed_model_tests/reb_r3_opus/derive_full.py` | `python reproduce.py closed-r3-opus-high` |
| `closed-r3-opus-medium` | `code/closed_model_tests/reb_r3_effort_tools/derive.py` | `python reproduce.py closed-r3-opus-medium` |
| `closed-r3-opus-xhigh` | `code/closed_model_tests/reb_r3_effort_tools/derive.py` | `python reproduce.py closed-r3-opus-xhigh` |
| `closed-r3-sonnet-high` | `code/closed_model_tests/reb_r3_sonnet/derive_full.py` | `python reproduce.py closed-r3-sonnet-high` |
| `closed-r3-sonnet-xhigh` | `code/closed_model_tests/reb_r3_effort_tools/derive.py` | `python reproduce.py closed-r3-sonnet-xhigh` |
| `crossed-A` | `code/crossed_test/reb_s6/xf/derive_A/derive_A.py` | `python reproduce.py crossed-A` |
| `crossed-B` | `code/crossed_test/reb_s6/xf/derive_B/derive_B.py` | `python reproduce.py crossed-B` |
| `crossed-report-B` | `code/crossed_test/reb_s6/xf/derive_B/report_B.py` | `python reproduce.py crossed-report-B` |
| `extension-A` | `code/study3_derivation_impl_A/derive.py` | `python reproduce.py extension-A` |
| `extension-B` | `code/study3_derivation_impl_B/derive.py` | `python reproduce.py extension-B` |
| `extension-contrasts` | `code/paper_number_checks/study3_contrasts.py` | `python reproduce.py extension-contrasts` |
| `factorial-A` | `code/factorial_derivation_impl_A/derive_p3_A.py` | `python reproduce.py factorial-A` |
| `factorial-B` | `code/factorial_derivation_impl_B/derive_p3_B.py` | `python reproduce.py factorial-B` |
| `factorial-followup` | `code/derive_p3b.py` | `python reproduce.py factorial-followup` |
| `factorial-reconciliation` | `code/factorial_derivation_impl_A/reconcile_p3.py` | `python reproduce.py factorial-reconciliation` |
| `factorial-simple-effects` | `code/factorial_simple_effects_check/simple_effects.py` | `python reproduce.py factorial-simple-effects` |
| `generality-A` | `code/generality_tests/reb_r1/derive_r1.py` | `python reproduce.py generality-A` |
| `generality-A-v2-120b` | `code/generality_tests/reb_r1/derive_r1.py` | `python reproduce.py generality-A-v2-120b` |
| `generality-A-v2-20b120b` | `code/generality_tests/reb_r1/derive_r1.py` | `python reproduce.py generality-A-v2-20b120b` |
| `generality-A-v2-all` | `code/generality_tests/reb_r1/derive_r1.py` | `python reproduce.py generality-A-v2-all` |
| `generality-B` | `code/generality_tests/reb_r1r2_B/derive_B_final.py` | `python reproduce.py generality-B` |
| `generality-B-initial` | `code/generality_tests/reb_r1r2_B/derive_B.py` | `python reproduce.py generality-B-initial` |
| `generality-refinement-A` | `code/generality_tests/reb_s5/impl_A/derive_s5_A.py` | `python reproduce.py generality-refinement-A` |
| `generality-refinement-B` | `code/generality_tests/reb_s5/impl_B/run_analysis.py` | `python reproduce.py generality-refinement-B` |
| `generality-st-intervals-A` | `code/generality_tests/reb_s5/impl_A/q3_module.py` | `python reproduce.py generality-st-intervals-A` |
| `generality-three-values-120B-A` | `code/generality_tests/reb_r1/derive_r1d.py` | `python reproduce.py generality-three-values-120B-A` |
| `generality-three-values-120B-B` | `code/generality_tests/reb_r1r2_B/derive_B_r1d_120b.py` | `python reproduce.py generality-three-values-120B-B` |
| `generality-three-values-A` | `code/generality_tests/reb_r1/derive_r1d.py` | `python reproduce.py generality-three-values-A` |
| `generality-three-values-B` | `code/generality_tests/reb_r1r2_B/derive_B_r1d.py` | `python reproduce.py generality-three-values-B` |
| `held-out-nemo-A` | `code/held_out_test/reb_s8/xfam/derive_partB_A/derive_partB_A.py` | `python reproduce.py held-out-nemo-A` |
| `held-out-nemo-B` | `code/held_out_test/reb_s8/xfam/derive_partB_B/derive_B.py` | `python reproduce.py held-out-nemo-B` |
| `held-out-olmo-A` | `code/held_out_test/reb_s8/xfam/derive_partB_A/derive_partB_A.py` | `python reproduce.py held-out-olmo-A` |
| `held-out-olmo-B` | `code/held_out_test/reb_s8/xfam/derive_partB_B/derive_B.py` | `python reproduce.py held-out-olmo-B` |
| `held-out-prediction-check-nemo` | `code/held_out_test/reb_s8/xfam/predict_xfam.py` | `python reproduce.py held-out-prediction-check-nemo` |
| `held-out-prediction-check-olmo` | `code/held_out_test/reb_s8/xfam/predict_xfam.py` | `python reproduce.py held-out-prediction-check-olmo` |
| `initial-arms-assembly` | `code/paper_number_checks/assemble_arms.py` | `python reproduce.py initial-arms-assembly` |
| `initial-constructed-gptoss20b-B` | `code/initial_comparison/w213/gptoss20b/B/derive.py` | `python reproduce.py initial-constructed-gptoss20b-B` |
| `initial-constructed-k2h7b-A` | `code/initial_comparison/w213/k2h7b/A/derive.py` | `python reproduce.py initial-constructed-k2h7b-A` |
| `initial-constructed-nemo30b-reconcile-A` | `code/initial_comparison/w214/nemo30b/derive_A_r.py` | `python reproduce.py initial-constructed-nemo30b-reconcile-A` |
| `initial-constructed-olmo32t-A` | `code/initial_comparison/w214/olmo32t/derive_A.py` | `python reproduce.py initial-constructed-olmo32t-A` |
| `initial-constructed-qwen-bf16-A` | `code/initial_comparison/w214/qwen_bf16/derive_A.py` | `python reproduce.py initial-constructed-qwen-bf16-A` |
| `initial-constructed-qwen-int4-reconcile-A` | `code/initial_comparison/w192/reconcile/derive_A_r.py` | `python reproduce.py initial-constructed-qwen-int4-reconcile-A` |
| `initial-figure-data` | `code/paper_number_checks/make_figs_v19i.py` | `python reproduce.py initial-figure-data` |
| `initial-p1-gptoss20b-reconcile-A` | `code/initial_comparison/w229/gptoss20b/derive_A_r.py` | `python reproduce.py initial-p1-gptoss20b-reconcile-A` |
| `initial-p1-k2h7b-A` | `code/initial_comparison/w229/k2h7b/derive_A.py` | `python reproduce.py initial-p1-k2h7b-A` |
| `initial-p1-nemo30b-reconcile-A` | `code/initial_comparison/w229/nemo30b/derive_A_r.py` | `python reproduce.py initial-p1-nemo30b-reconcile-A` |
| `initial-p1-olmo32t-A` | `code/initial_comparison/w229/olmo32t/derive_A.py` | `python reproduce.py initial-p1-olmo32t-A` |
| `initial-p1-qwen-int4-A` | `code/initial_comparison/w229/qwen/derive_A.py` | `python reproduce.py initial-p1-qwen-int4-A` |
| `initial-table-numbers` | `code/paper_number_checks/make_tables_v19i.py` | `python reproduce.py initial-table-numbers` |
| `initial-wiki-gptoss20b-reconcile-A` | `code/initial_comparison/w220/gptoss20b/derive_A_r.py` | `python reproduce.py initial-wiki-gptoss20b-reconcile-A` |
| `initial-wiki-k2h7b-reconcile-A` | `code/initial_comparison/w220/k2h7b/derive_A_r.py` | `python reproduce.py initial-wiki-k2h7b-reconcile-A` |
| `initial-wiki-nemo30b-A` | `code/initial_comparison/w219/nemo30b/A/derive.py` | `python reproduce.py initial-wiki-nemo30b-A` |
| `initial-wiki-olmo32t-reconcile-A` | `code/initial_comparison/w220/olmo32t/derive_A_r.py` | `python reproduce.py initial-wiki-olmo32t-reconcile-A` |
| `initial-wiki-qwen-bf16-A` | `code/initial_comparison/w220/qwen_bf16/derive_A.py` | `python reproduce.py initial-wiki-qwen-bf16-A` |
| `initial-wiki-qwen-int4-reconcile-A` | `code/initial_comparison/w220/qwen/derive_A_r.py` | `python reproduce.py initial-wiki-qwen-int4-reconcile-A` |
| `known-answer-addition-A` | `code/known_answer/reb_s5/r4k/v2/derive_A/derive_r4k_A.py` | `python reproduce.py known-answer-addition-A` |
| `known-answer-addition-B` | `code/known_answer/reb_s5/r4k/v2/derive_B/derive_r4k_B.py` | `python reproduce.py known-answer-addition-B` |
| `known-answer-desc-gptoss20b-hf1` | `code/shared/arbq/test/desc_table.py` | `python reproduce.py known-answer-desc-gptoss20b-hf1` |
| `known-answer-desc-gptoss20b-hf2` | `code/shared/arbq/test/desc_table.py` | `python reproduce.py known-answer-desc-gptoss20b-hf2` |
| `known-answer-desc-olmo7t` | `code/shared/arbq/test/desc_table.py` | `python reproduce.py known-answer-desc-olmo7t` |
| `known-answer-desc-qwen` | `code/shared/arbq/test/desc_table.py` | `python reproduce.py known-answer-desc-qwen` |
| `label-free` | `code/label_free/reb_label_free/threshold.py` | `python reproduce.py label-free` |
| `madam-A` | `code/baseline_tests/reb_s6/pb/derive_A/a03_derive.py` | `python reproduce.py madam-A` |
| `madam-B` | `code/baseline_tests/reb_s6/pb/derive_B/code/b_derive.py` | `python reproduce.py madam-B` |
| `own-first-reply-A` | `code/generality_tests/reb_s8/open/deriv_A/derive_A.py` | `python reproduce.py own-first-reply-A` |
| `own-first-reply-B` | `code/generality_tests/reb_s8/open/deriv_B/derive_B.py` | `python reproduce.py own-first-reply-B` |
| `reasoning-shares` | `code/paper_number_checks/reasoning_shares.py` | `python reproduce.py reasoning-shares` |
| `repeated-value-A` | `code/repeated_value_tests/reb_s6/kb/derive_A/derive_kb_A.py` | `python reproduce.py repeated-value-A` |
| `repeated-value-B` | `code/repeated_value_tests/reb_s6/kb/derive_B/derive_kb_B.py` | `python reproduce.py repeated-value-B` |
| `rescoring-A` | `code/rescoring/reb_s7/regrade_A/regrade_A.py` | `python reproduce.py rescoring-A` |
| `rescoring-A2` | `code/rescoring/reb_s7/regrade_A/regrade_A2.py` | `python reproduce.py rescoring-A2` |
| `rescoring-added-answer-B` | `code/rescoring/reb_s7/regrade_B/t_r4k.py` | `python reproduce.py rescoring-added-answer-B` |
| `rescoring-added-answer-B-x3` | `code/rescoring/reb_s7/regrade_B/t_r4k.py` | `python reproduce.py rescoring-added-answer-B-x3` |
| `rescoring-balanced-B` | `code/rescoring/reb_s7/regrade_B/t_s530.py` | `python reproduce.py rescoring-balanced-B` |
| `rescoring-balanced-B-x3` | `code/rescoring/reb_s7/regrade_B/t_s530.py` | `python reproduce.py rescoring-balanced-B-x3` |
| `rescoring-cells-B` | `code/rescoring/reb_s7/regrade_B/mk_cells.py` | `python reproduce.py rescoring-cells-B` |
| `rescoring-known-answer-B` | `code/rescoring/reb_s7/regrade_B/t_study2.py` | `python reproduce.py rescoring-known-answer-B` |
| `rescoring-known-answer-B-x3` | `code/rescoring/reb_s7/regrade_B/t_study2.py` | `python reproduce.py rescoring-known-answer-B-x3` |
| `rescoring-moves-stage1-B` | `code/rescoring/reb_s7/regrade_B/t_moves.py` | `python reproduce.py rescoring-moves-stage1-B` |
| `rescoring-moves-stage2-B` | `code/rescoring/reb_s7/regrade_B/t_moves2.py` | `python reproduce.py rescoring-moves-stage2-B` |
| `rescoring-printed-precision-moves` | `code/rescoring/reb_s7/owner_printed_precision_moves.py` | `python reproduce.py rescoring-printed-precision-moves` |
| `rescoring-r2-B` | `code/rescoring/reb_s7/regrade_B/t_r2b.py` | `python reproduce.py rescoring-r2-B` |
| `rescoring-r2-B-x3` | `code/rescoring/reb_s7/regrade_B/t_r2b.py` | `python reproduce.py rescoring-r2-B-x3` |
| `rescoring-transfer-B` | `code/rescoring/reb_s7/regrade_B/t_transfer.py` | `python reproduce.py rescoring-transfer-B` |
| `self-consistency-A` | `code/baseline_tests/reb_s8/xfam/derive_partA_A/derive_A.py` | `python reproduce.py self-consistency-A` |
| `self-consistency-B` | `code/baseline_tests/reb_s8/xfam/derive_partA_B/derive_partA_B.py` | `python reproduce.py self-consistency-B` |
| `surface-classifier` | `code/known_answer/arbq/test/surface_test.py` | `python reproduce.py surface-classifier` |
| `textual-switching-A` | `code/trace_analysis/reb_s8/probe/derive_A/m3.py` | `python reproduce.py textual-switching-A` |
| `textual-switching-B` | `code/trace_analysis/reb_s8/probe/derive_B/m3.py` | `python reproduce.py textual-switching-B` |
| `trace-A` | `code/trace_analysis/reb_tr/trace_features.py` | `python reproduce.py trace-A` |
| `trace-B` | `code/trace_analysis/reb_tr_B/trace_features.py` | `python reproduce.py trace-B` |
| `trace-intervention-A` | `code/trace_intervention/reb_ti/derive_ti_h5.py` | `python reproduce.py trace-intervention-A` |
| `trace-intervention-A-120b` | `code/trace_intervention/reb_ti/derive_ti_h5.py` | `python reproduce.py trace-intervention-A-120b` |
| `trace-intervention-A-anchor` | `code/trace_intervention/reb_ti/derive_ti_h5.py` | `python reproduce.py trace-intervention-A-anchor` |
| `trace-intervention-finalise-B` | `code/trace_intervention/reb_ti_B/finalize_ti_B.py` | `python reproduce.py trace-intervention-finalise-B` |
| `trace-refinement-A` | `code/generality_tests/reb_s5/impl_A/q5_module.py` | `python reproduce.py trace-refinement-A` |
| `trace-refinement-B` | `code/generality_tests/reb_s5/impl_B/q5.py` | `python reproduce.py trace-refinement-B` |

## Figures and scope

`code/paper_coverage.json` maps all main-text Tables 1–2 and Figures 1–7 to included files. The experiment map also identifies the appendix tables. Figure 5 and the rule-map figure contain inline plotted coordinates; their supporting estimates are included under `results/crossed_test/` and the held-out/transfer result folders. The other main figures have their current CSV sources in `figures/data/`. Preparing a work tree creates the `figs/` alias expected by the unchanged TeX sources.

The length-normalised switching release contains only M3 textual-switching code and M3 result tables. Linear-probe features, models and M1/M2 derivations are excluded. Operational scripts, caches and notebook metadata are excluded. Anthropic batch IDs in the stored responses are redacted.
