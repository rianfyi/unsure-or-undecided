<h1 align="center">Unsure or Undecided?</h1>

<p align="center">
  <em>Reasoning models overthink when two sources disagree. One sentence in the prompt stops most of it.</em><br>
  Rian Atri · Keiji AI
</p>

<p align="center">
  <a href="https://openreview.net/forum?id=unuABFX1QX"><img alt="ICLR 2027" src="https://img.shields.io/badge/ICLR-2027-2457A6.svg"></a>
  <a href="https://openreview.net/forum?id=unuABFX1QX"><img alt="Paper on OpenReview" src="https://img.shields.io/badge/Paper-OpenReview-8C1B13.svg"></a>
  <a href="data/README.md"><img alt="Data: 436K graded responses" src="https://img.shields.io/badge/Data-436K_graded_responses-1B7F4F.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white">
  <a href="LICENSE"><img alt="Code license: MIT" src="https://img.shields.io/badge/Code-MIT-555555.svg"></a>
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#which-sentence-should-i-use">Which sentence should I use?</a> ·
  <a href="#measure-your-own-model">Measure your own model</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="data/README.md">Data</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="assets/premium.png" width="820" alt="Qwen3.8-27B spends 128 tokens when two passages agree on a birth date, 2,867 when they conflict, and 155 when they conflict and one sentence names the passage to answer from">
</p>

Ask Qwen3.8-27B when Marina Baker was born and give it two passages. If they agree, it answers in 128 tokens. If they disagree, it spends 2,867, almost all of them on reasoning. We call the extra cost the **conflict premium**. All seven open models and all three Claude models we tested pay it.

Is the model unsure which passage is right, or undecided about which value to report? We changed one sentence in the prompt to find out. A sentence that names the passage to answer from, the **directive**, brings the cost back down to 155 tokens, even with the note that it "says nothing about which passage is right". On the 47 Wikipedia questions below, a sentence that also calls this passage right does no better. The evidence favors undecided.

## News

- **2026-12-28** `measure.py` measures the conflict premium of any model behind an OpenAI-compatible API.
- **2026-12-16** The paper is accepted at ICLR 2027.

## Results

Tokens per call on 47 Wikipedia questions whose two passages conflict, as a multiple of the same questions with passages that agree:

| Model | Conflict | Conflict, with the directive |
|:---|---:|---:|
| Qwen3.8-27B | 17.9× | **1.04×** |
| gpt-oss-20b | 3.8× | **1.13×** |
| gpt-oss-120b | 3.1× | **1.07×** |
| Olmo-3-7B-Think | 2.9× | **1.09×** |
| Claude Haiku 5.5 | 2.0× | **0.95×** |
| Claude Sonnet 5.5 | 2.7× | **0.94×** |
| Claude Opus 5.5 | 2.5× | **1.21×** |

At list prices, 1,000 of these calls to Claude Opus 5.5 cost $5.84 when the passages agree, $11.87 when they conflict and $6.37 when they conflict and the prompt has the directive.

<sub>Intervals are in [`table_6_extension.csv`](results/table_6_extension.csv) and [`table_14_closed_models.csv`](results/table_14_closed_models.csv). For the open models, agreeing and conflicting passages carry the same sentence. The paper tests the directive on them in two wordings. The table shows the first, and the second leaves 1.08-1.22×. The Claude models run at high effort, and their agreeing passages never carry the directive. Against agreeing passages with no added sentence, the directive leaves 1.01× on Qwen3.8-27B, 1.48× on gpt-oss-20b and 1.14× on gpt-oss-120b. Qwen3.8-27B runs in INT4, which raised its premium 1.5 times over bf16 in our first comparison. The directive brings both to about 1×.</sub>

## Which sentence should I use?

Add one of these to the system prompt. We tested the exact wordings below, and [`data/conditions.csv`](data/conditions.csv) has every other sentence in the paper.

**A policy already picks the source.** Name that source with the directive. It is the cheapest of the three, but the model then overlooks the other documents. We tested this on pairs of questions whose documents point to opposite answers, and the directive failed 66-96% of the pairs.

```text
For this exercise, answer from passage 2; that is a convenience and says nothing about which passage is right.
```

**No policy, and many conflicts cannot be settled.** Use the stopping rule. The model checks the other documents, answers if they settle the question and otherwise returns `CONFLICT`, so that a person or another search can take over.

```text
If the documents disagree, check whether the other documents alone determine the answer without assumptions; if they do not, answer CONFLICT.
```

**No policy, and most conflicts can be settled.** Use the abstention prompt. It adds less to the conflicts that the documents settle, and it catches fewer of those that they leave open. The stopping rule becomes the cheaper and more accurate of the two once more than 6% of conflicts are open on Qwen3.8-27B, 12% on gpt-oss-20b and 24% on gpt-oss-120b.

```text
If you cannot determine the answer with confidence, answer UNSURE.
```

The stopping rule depends on the model. On Qwen3.8-27B, gpt-oss-20b and gpt-oss-120b it cuts the cost of open conflicts by 46-88%. On conflicts that the documents settle, these models spend about 35% more and fail up to 6.8 percentage points more of the pairs. It does not pay on Olmo-3-7B-Think, Nemotron-3-Nano-30B or Olmo-3-32B-Think, and it costs more than no rule on Claude Haiku 5.5 and when a third Wikipedia passage repeats one of the two values. Measure it on your model first.

<p align="center">
  <img src="assets/stopping_rule.png" width="820" alt="Accuracy on settleable pairs against cost on unsettleable items for three models. The stopping rule is cheaper and nearly as accurate on Qwen3.8-27B and gpt-oss-20b, and costs more on Olmo-3-7B-Think"><br>
  <em>Up is more accurate where the documents settle the conflict. Left is cheaper where they do not.<br>"Unresolved" is a prompt without guidance, and the "licence" only allows the answer CONFLICT.</em>
</p>

## Measure your own model

The size of the premium and the value of the stopping rule differ by model, so check yours before you change a prompt in production. `measure.py` asks your model the questions from the paper and prints the same estimates. It works with any OpenAI-compatible API whose `completion_tokens` include the reasoning, such as vLLM.

```sh
git clone https://github.com/rianfyi/unsure-or-undecided
cd unsure-or-undecided
pip install -r requirements.txt

vllm serve openai/gpt-oss-20b     # leave it running and open a second terminal
python measure.py premium --model openai/gpt-oss-20b --options '{"reasoning_effort": "high"}'
python measure.py rule    --model openai/gpt-oss-20b --options '{"reasoning_effort": "high"}'
```

`premium` makes 282 calls and shows what a conflict costs, without and with the directive. On the paper's gpt-oss-20b responses it prints:

```text
           tokens, agreeing tokens, conflicting            premium
unresolved              330               1,323  3.84 [2.99, 4.93]
directive               396                 459  1.13 [1.06, 1.21]
```

`rule` makes 1,500 calls and shows whether the stopping rule pays. An open conflict is one that the other documents do not settle.

```text
cost on open conflicts, times unresolved                0.54 [0.49, 0.60]
cost on settleable conflicts, times unresolved          1.36 [1.31, 1.41]
open conflicts answered CONFLICT (%)                    94.3 [91.7, 96.7]
settleable pairs failed without the rule (%)               0.7 [0.2, 1.3]
settleable pairs failed with the rule (%)                  7.5 [5.3, 9.7]
share of open conflicts at which the rule costs less          above 12.9%
```

`--samples` repeats every prompt, and `--url` points to another server. Each response is saved as it arrives, so the same command continues an interrupted run. The paper tests models from 7B up. In a quick check on Qwen3-0.6B, conflicts cost 1.5 times as much and the directive saved nothing.

## Reproduce the paper

```sh
python reproduce.py             # every table, figure and number in the text, in about a minute
python reproduce.py --check     # compare a fresh run with results/
python reproduce.py closed      # only the results whose name contains "closed"
python figures/draw_figures.py  # the figures, as TikZ
pytest                          # the grader, the data and the label of every synthetic item
```

This needs Python 3.11 or newer and no GPU. It starts from the graded responses in `data/responses/`. To start from the raw text instead, download it from the [release](https://github.com/rianfyi/unsure-or-undecided/releases/tag/v1.0) and run `regrade.py`, as [`data/README.md`](data/README.md) describes.

One number cannot be recomputed. The responses behind Qwen3.8-27B INT4's rerun with a cap of 126,976 tokens (61.88 [46.95, 81.56]) are lost, and only the estimate remains.

## Repository structure

```text
measure.py              measure the conflict premium and the stopping rule on your own model
reproduce.py            recompute every result of the paper from the graded responses
regrade.py              grade the raw responses again
undecided/
├── grading.py          read the answer from a response and grade it
├── stats.py            premiums, pair failure, break-even shares and their intervals
├── traces.py           value switches, loops, and what the reasoning is about
├── worlds.py           solve a synthetic item from the text of its documents alone
├── tables.py           one function per table
├── figures.py          one function per figure
└── text.py             the numbers that appear only in the text
data/                   prompts, graded responses, sentences and article credits
results/                every table and figure as CSV
figures/                the figures as TikZ and PDF
extended_results.pdf    every wording and interval, per-article ratios and further checks
```

## Citation

```bibtex
@inproceedings{atri2027unsure,
  title     = {Unsure or Undecided?},
  author    = {Atri, Rian},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## License

The code is under the [MIT license](LICENSE). The data is under [CC BY-SA 4.0](LICENSE-DATA), like the Wikipedia passages in it. The initial comparison builds on articles from [WikiContradict](https://arxiv.org/abs/2406.13805), and `data/articles.csv` credits each one.
