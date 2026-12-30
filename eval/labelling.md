# How to label the 30 answers

Fill in two columns of `human_labels.csv`: `human_faithfulness` and `human_correctness`. Your labels show how far the LLM judge can be trusted.

**Before you finish, do not open** `results/judgements.jsonl` (the judge's scores) or `human_labels_key.csv` (which setup wrote each answer). Do not change a label later because of what the judge said.

## `human_faithfulness`: does the answer say only what the passages say?

Compare `answer` with `passages` only. Do not use `reference_answer`, `article` or what you know.

| Write | When |
| --- | --- |
| `supported` | Every fact in the answer is in the passages |
| `partly` | Some facts are in the passages and some are not |
| `not_supported` | No fact in the answer is in the passages |
| `none` | The column `passages` says `NO PASSAGES` |

- Numbers, times, conditions and the degree (bachelor, master, PhD) must match.
- A rule about another degree does not support the answer.
- Something true that is not in the passages is not supported.
- A good translation is not a difference.

## `human_correctness`: is the answer right?

Compare `answer` with `reference_answer` and `article`. Do not use `passages`.

| Write | When |
| --- | --- |
| `correct` | It has the essential facts of the reference answer, and nothing in it is wrong |
| `partly_correct` | The main point is right, but an essential fact is missing or a detail is wrong |
| `incorrect` | The main point is wrong or missing |

- An extra detail that is in the article is right, also when the reference answer leaves it out.
- An extra detail is wrong if it contradicts the article. If the article does not mention it, ignore it.

An answer can be `supported` and `incorrect`, for example when the passages are about the wrong rule.

## Using Excel

1. Open `eval/human_labels.csv`. Turn on **Wrap Text** for the long columns, or read a cell in the formula bar.
2. Write only in the two label columns. Do not change `label_id`.
3. Save as **CSV UTF-8 (Comma delimited)**. The other CSV format destroys Arabic text.

When all 30 lines have both labels, run this in a terminal:

```powershell
.venv\Scripts\python.exe scripts\verify_feature.py H4
```
