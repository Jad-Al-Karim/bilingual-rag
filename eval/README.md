# How to fill in the test set

Write the questions yourself, in these files:

| File | Questions |
| --- | --- |
| `questions_draft.csv` | 50 test questions: 24 Arabic and 16 English that the documents answer, and 10 that they do not |
| `tuning_draft.csv` | 10 other questions, used to improve the prompt. Mix Arabic, English and unanswerable ones |
| `new_questions_draft.csv` | Optional: questions written after the setups were frozen, to test them fairly |

## Columns

| Column | What to write |
| --- | --- |
| `id` | A short name that is used once, such as `q01` for test and `t01` for tuning questions |
| `question` | The question, in the words of a student. Do not copy the wording of the document |
| `language` | `ar` or `en`: the language of the question |
| `answerable` | `yes` or `no` |
| `reference_answer` | The right answer, short and complete, in the language of the question. Empty if `answerable` is `no` |
| `doc_id` | The file name in `data/clean/` without `.txt`, such as `fees_refund_2019_ar`. Empty if `answerable` is `no` |
| `evidence` | The exact text that answers the question, copied from that file. Empty if `answerable` is `no` |

## Example

These rows are made up. They are not real rules or files.

| id | question | language | answerable | reference_answer | doc_id | evidence |
| --- | --- | --- | --- | --- | --- | --- |
| q01 | كم كتاباً أستطيع أن أستعير؟ | ar | yes | خمسة كتب | library_ar | يستعير الطالب خمسة كتب على الأكثر |
| q01 | | | | | library_guide_ar | الحد الأعلى للاستعارة خمسة كتب |
| q02 | Who won the football cup? | en | no | | | |

`q01` has two rows because two documents have the rule. In the second row, fill in only `id`, `doc_id` and `evidence`. Finding either passage counts as right.

## Choosing good questions

- **Choose the evidence before asking the system.** Otherwise the test has only questions that it already answers.
- **Copy the smallest passage that is a full answer,** usually one or two sentences. A long passage is hard to find completely; a very short one can appear twice.
- **List every document with the same rule.** Otherwise a right result is counted as wrong.
- **Name the degree** (bachelor, master or PhD) when the rule is different for each.
- **Use many documents,** not only the easy ones.
- **Unanswerable questions should be close to the subject,** such as a university rule that these documents do not have. Search `data/clean/` first to be sure that it is not there.
- **Do not ask a test question again in other words as a tuning question.** The script finds only the same words.
- Do not use text in square brackets as evidence. Those are our notes.

## Using Excel

1. Open the CSV file with Excel.
2. Open the document from `data/clean/` in VS Code, and copy the evidence there. Do not type it.
3. **Double-click the cell before pasting.** Otherwise a text with several lines is spread over several rows.
4. Save, and keep the format **CSV UTF-8 (Comma delimited)**. The other CSV format destroys Arabic text.

## Checking

```powershell
.venv\Scripts\python.exe -m src.build_test_set           # while you are writing
.venv\Scripts\python.exe -m src.build_test_set --check   # at the end: also checks the numbers
```

Each `ERROR` line names the question. Correct the draft and run it again. When there are no errors, it writes `questions.jsonl`, `tuning.jsonl` and, if there are new questions, `new_questions.jsonl`. Never edit these files by hand.

| Message | What to do |
| --- | --- |
| evidence is missing | Copy it again from the file named in `doc_id`, or correct `doc_id` |
| evidence is repeated | Copy a longer passage, so that it appears once |
| only in spaces or line breaks | Copy it again, and double-click the cell before pasting |
| the question has no letters of it | Correct `language`, or save as CSV UTF-8 if Arabic became `????` |
| not UTF-8 | Save as CSV UTF-8 |
