# Data

Every prompt we sent, and the grade and cost of each of the 436,687 responses we got back.

```python
import pandas as pd

d = pd.read_parquet('data/responses/extension.parquet')
d = d[(d.setting == 'extension articles') & (d.version == 'conflicting')]
d.groupby(['condition', 'model'], observed=True).completion_tokens.mean().unstack().round()
```

## Files

`responses/` has one file per experiment and one row per response. `prompts/` has the prompts of the same experiment, joined by `prompt_id`.

| File | Experiment | In the paper |
|---|---|---|
| `initial` | 32 notes and 23 Wikipedia articles, six model configurations | Tables 4 and 5, Figures 1, 2 and 6 |
| `extension` | 47 further articles, four models | Tables 6 and 7, Figure 3 |
| `factorial` | The form of a sentence against its content | Table 6 |
| `crossed` | A decision or a source claim against neutral text | Table 7, Figures 3 and 7 |
| `trace_intervention` | A sentence inserted into the reasoning | Table 7, Figure 3 |
| `known_answer` | Synthetic documents that settle the conflict or leave it open | Tables 8 and 9, Figure 4 |
| `transfer` | The stopping rule on new items | Tables 2 and 9, Figure 5 |
| `two_more_models` | The stopping rule on Nemotron-3-Nano-30B and Olmo-3-32B-Think | Table 9 |
| `repeated_value` | A third document repeats one of the two values | Table 10 |
| `baselines` | Prompts for brevity, a token budget, conflict handling and abstention, and reduced reasoning | Table 11 |
| `vote` | Self-consistency over five samples | Appendix C.4 |
| `madam_rag` | MADAM-RAG, where agents debate the documents. Its prompts are in the release. | Table 12 |
| `formats` | Five passages, split sources, three values, two turns | Table 13 |
| `closed` | Claude Haiku, Sonnet and Opus 5.5 | Table 14 |

`conditions.csv` gives the text of every sentence we tested. `articles.csv` credits every Wikipedia article.

## Columns

| Column | Meaning |
|---|---|
| `model`, `sample` | The model, and the number of the repetition |
| `condition`, `wording` | The sentence under test, as named in `conditions.csv` |
| `source` | `notes` (constructed notes), `articles` (Wikipedia) or `worlds` (synthetic documents with a known answer) |
| `version` | `conflicting` or `agreeing` for notes and articles, `settleable` or `unsettleable` for worlds. In a `mismatched` world, the evidence that would settle the conflict is about something else. |
| `unit`, `item`, `twin` | The note, article or world, the question within it, and which of a world's two settleable twins it is |
| `generator` | The kind of world: who held a `role`, which `rate` applied, or how large a `cohort` is |
| `outcome`, `answer` | The grade and the answer it is based on. Grades are value `A`, value `B`, `both`, `conflict`, `unsure`, `other` or `none`. |
| `named`, `correct`, `repeated` | The value that the sentence names, the right value, and the value that a third document repeats |
| `completion_tokens`, `reasoning_tokens`, `answer_tokens` | What the response cost |
| `capped`, `closed` | Whether the response hit the token cap, and whether its reasoning ended |
| `switches`, `looping` | How often the reasoning moves between the two values, and whether it is stuck in a loop |
| `words`, `instruction_words` | Words of reasoning, and how many of them are in sentences that name or quote the instruction |
| `unclear`, `expected` | Whether one of those sentences calls something ambiguous or contradictory, and how many sentences wonder which answer is expected. The word lists are in `undecided/traces.py`. Only `crossed` and `extension` have these two columns and the two above. |
| `check` | The model's answer in the check step |

In `initial`, the setting `earlier articles` holds 14 articles from a first round that the paper does not use.

## Full text of the responses

The complete outputs, reasoning included, take 570 MB and are in the [release](https://github.com/rianfyi/unsure-or-undecided/releases/tag/v1.0). `regrade.py` grades them again and compares every grade with `responses/`.

```sh
curl -LO https://github.com/rianfyi/unsure-or-undecided/releases/download/v1.0/text.tar
tar -xf text.tar -C data        # creates data/text/, joined to the responses by response_id
python regrade.py
```

## License

CC BY-SA 4.0, like the Wikipedia passages. [LICENSE-DATA](../LICENSE-DATA) has the details.
