# Unsure or Undecided?

Code, prompts, model responses and results for **Unsure or Undecided?** (Rian Atri, Keiji AI, ICLR 2027). Paper: https://openreview.net/forum?id=unuABFX1QX

When two equally trusted passages in one context give different values, reasoning models spend 2.0–57 times the completion tokens of matched agreeing passages, almost all of it in reasoning. One sentence that names the passage to report removes 81–99% of that premium on the log scale. This repository recomputes the paper's estimates from the stored model responses.

## Contents

| Path | What it holds |
|---|---|
| `tasks/` | Prompt and task files, per experiment, including the reasoning prefixes of the trace intervention |
| `code/` | Task builders and the derivation scripts that compute every estimate, with two independent implementations (A and B) for most experiments |
| `results/` | The estimates the paper's tables and figures print (JSON and CSV) |
| `figures/` | LaTeX sources and data files for the paper's figures |
| `extended_results.pdf` | Every wording and interval, two complete inputs, per-article ratios, simultaneous intervals and the scores before re-scoring (Tables E1 to E35, Figures E1 to E4) |
| `reproduce.py` | Re-runs the derivations and compares each output with `results/` |
| `EXPERIMENTS.md` | Full file map and one command per derivation |
| Release asset `data.tar.zst` | The stored model responses and the other inputs the derivations read |

## Reproduce

Python 3.12 and `zstd`:

```sh
git clone https://github.com/rianfyi/unsure-or-undecided
cd unsure-or-undecided
pip install -r requirements.txt
curl -LO https://github.com/rianfyi/unsure-or-undecided/releases/download/v1.0/data.tar.zst
tar --zstd -xf data.tar.zst        # creates data/
python reproduce.py --all --jobs 8
```

`python code/paper_number_checks/headline_numbers.py` prints the abstract's two ranges (2.0 to 57 times, and 81% to 99%) from `results/`, without the data asset.

`reproduce.py` runs each derivation in a fresh folder under `work/` and compares every output with each published copy of it in `results/`, `figures/` or `code/`. An output matches when its bytes are identical or every number agrees within a relative tolerance of 1e-9. Fields that describe the inputs or the run (file hashes, paths, line counts, software versions, timestamps) are reported separately. The release replaces private machine paths with placeholders and patches a few scripts (listed below), so some of these differ. Some scripts also check operational receipts or internal planning notes that this release leaves out. Those checks record the files as absent, and every estimate reproduces without them. `work/reproduce_report.json` lists every output and its verdict.

With 32 CPUs and `--jobs 30`, all 106 derivations that write published files reproduce them, in 9 minutes of wall time and 68 CPU-minutes; the largest process peaked at 1.8 GB. They write 174 published files: 81 are byte-identical, 92 agree in every number, and 1 is a known difference (`code/factorial_derivation_impl_B/SHA.txt`, with the reason under `known_differences` in `code/derivations.json`). `code/frozen_results.json` lists the 7 results files that no derivation writes. A run keeps about 0.9 GB of outputs under `work/`, and each running derivation stages 0.4 to 1.3 GB.

Three derivations have no published output to compare. `reasoning-shares` prints the reasoning shares of the completion premium from the frozen `w417_summary.json`. `surface-classifier` prints the surface-feature AUCs of Section 2. The paper's 0.536, 0.528 and 0.506 come from a run on macOS (arm64). On Linux (x86-64), with the same items and library versions, the script prints 0.557, 0.497 and 0.512. `initial-figure-data` writes the figure sources of an earlier draft. The paper's figures use `figures/`.

The derivations start from the stored responses and make no model calls. Generating new responses needs the models and serving settings in Appendix B of the paper.

## Where each experiment lives

| Experiment | Folder | In the paper | In the extended results |
|---|---|---|---|
| Initial comparison | `initial_comparison/`, `paper_number_checks/`, `shared/` | Figures 1 to 3, Table 5 | Tables E5 to E8, E15, Figures E1, E2 |
| Extension | `study3_*` | Figure 4, Table 6 | Tables E11, E12 |
| Factorial | `factorial_*` | Table 6 | Tables E16 to E18, Figure E4 |
| Crossed test | `crossed_test/` | Figure 5, Table 7 | Table E19 |
| Trace analysis and intervention | `trace_analysis/`, `trace_intervention/` | Figure 5, Table 7 | Tables E20 to E22 |
| Known-answer test | `known_answer/` | Figure 6, Table 8 | Tables E9, E10, E13 |
| Transfer test | `study3_*`, `rescoring/` | Table 2, Figure 7, Table 9 | Table E14, Figure E3 |
| Two more models | `held_out_test/` | Table 9 | Table E27, Figure E3 |
| Repeated-value tests | `repeated_value_tests/` | Table 10 | Tables E23, E24 |
| Generality tests | `generality_tests/` | Table 13 | Tables E31, E32 |
| Baseline tests | `baseline_tests/` | Tables 11, 12, Appendix C.4 | Tables E28 to E30 |
| Closed-model tests | `closed_model_tests/` | Table 14 | Tables E33, E34 |
| Check step | `check_step/` | Table 9 | Table E26 |
| Label-free analysis | `label_free/` | Appendix C.3 | Table E25 |

## Changes from the review supplement

- I added the model responses and the other inputs the derivations read (`data.tar.zst`), `reproduce.py` and `code/paper_number_checks/headline_numbers.py`.
- The initial comparison is new. Seventeen entries rebuild its key files from the stored responses, `initial-arms-assembly` rebuilds `results/arms.csv` from them, and four entries rebuild the known-answer summaries `desc_*.json`. Its responses come from a backup made on 2026-10-08, and each file matches its recorded SHA-256. Three P1 task files were rebuilt, and each matches the SHA-256 that the original outputs record for it.
- The review supplement's path scrub had cut two format strings (in `trace_features.py` and `b_common.py`). I restored them.
- Two helper calls, in `code/shared/arbn3/deriv_B/legq_run.py` and `code/shared/arbn3/deriv_A/lq.py`, ran a bare `python3`. They now use the running interpreter.
- Eleven scripts hashed internal planning notes that this release leaves out. They now record each note as absent. The notes never enter an estimate. The data asset's `notes/` folder holds only the two extension run registries that the extension derivations read.
- Extension A checked whether one generated-rows file existed and never read it. The check now records the state of the original run.
- MADAM-RAG implementation A wrote its output file once per model. It now writes one file over all models, as published.
- `results/generality_tests/reb_r1/r1d_A_estimates.csv` no longer carries 51 comparison rows (setting `S3v2_46`) that no released script writes and no paper number uses.
- `code/derivations.json` gained the arguments, working folder, environment and inputs that reproduce each archived run. The x3 rescoring passes have their own entries. I removed two entries: `trace-intervention-B`, which `trace-intervention-finalise-B` supersedes, and `repeated-value-summary-B`, a module of `repeated-value-B`.
- 25 more entries are new. They cover published results that had no command: seven of the eight closed-model `r3.json` files, the version-2 generality runs, the rescoring move counts and x3 passes, the per-model trace-intervention files, the crossed-test B report, checks of the two pre-registered predictions and the surface-feature classifier, whose three scripts and test items are now in `code/known_answer/arbq/` and `tasks/known_answer/arbq/`. Two more scripts are new: `report_B.py`, which wrote the crossed-test B report and was left out of the supplement, and `owner_printed_precision_moves.py`, a verbatim copy of the one-off command that wrote `owner_printed_precision_moves.csv`.
- I removed two results files that unsaved one-off scripts wrote and no paper number uses: `generality_tests/reb_r1/r1d_A_v0fix.json` and `trace_analysis/reb_tr/reconcile_A2_B.csv`.
- `code/frozen_results.json` lists the seven results files that no derivation writes (API token counts, task-builder outputs, the freeze receipts of the two pre-registered predictions and the mechanism summary `w417_summary.json`), with the reason for each. `reproduce.py` reports them as frozen records.
- Machine paths, run IDs and hardware IDs are replaced with placeholders, and a few code comments are reworded to match. One script's API-key variable is renamed to the standard `ANTHROPIC_API_KEY`. Anthropic batch IDs are redacted. Recorded SHA-256 values are updated to match, and `scrub_map.json` lists both values for each changed file. Generic container paths such as `/root/hf_cache` are kept.

## Licenses

- Code: MIT (`LICENSE`).
- Tasks, results, figure data and the data asset: CC BY-SA 4.0 (`LICENSE-DATA`). Passages come from Wikipedia (CC BY-SA 4.0) and from WikiContradict (MIT, per its [dataset card](https://huggingface.co/datasets/ibm-research/Wikipedia_contradict_benchmark)).

## Citation

```bibtex
@inproceedings{atri2027unsure,
  title     = {Unsure or Undecided?},
  author    = {Atri, Rian},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=unuABFX1QX}
}
```
