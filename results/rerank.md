# Reranker: dense search, with and without bge-reranker-v2-m3

Written by `python -m src.compare_rerank`. Do not edit.

The settings and the rule were fixed in `docs/progress.md` before any run. The dense ranks of all questions were known then, so neither set is completely fair for the choice of 20 candidates.

## Decision

**Do not keep the reranker.** The rule needs all four to be true.

| Rule | Measured | True? |
| --- | --- | --- |
| Old questions: the whole interval of the MRR difference is above 0 | +0.081 (-0.013 to +0.181) | **no** |
| New questions: the mean MRR difference is above 0 | +0.099 (+0.014 to +0.204) | yes |
| No hit-rate is lower than with dense search, in either set | questions gained or lost: old hit@1,500 +0, old hit@5 +1, new hit@1,500 +1, new hit@5 +0 | yes |
| The median reranking time is at most 1.0 s | 0.271 s | yes |

## Time per question on this machine

Every question was timed 3 times, after a warm-up and without loading the models. Use only this table for time: the times in the tables below are from separate runs.

| Questions | Dense search, median | 95% within | Reranking (added), median | 95% within |
| --- | --- | --- | --- | --- |
| The 40 old questions | 0.025 s | 0.036 s | 0.270 s | 0.276 s |
| The 20 new questions | 0.024 s | 0.032 s | 0.271 s | 0.278 s |
| All 60 | 0.024 s | 0.035 s | 0.271 s | 0.276 s |

# The 40 old questions

## All questions (40)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.975 (0.925 to 1.000) | 0.950 (0.875 to 1.000) | 0.772 (0.666 to 0.871) | 0.030 s |
| Dense, reranked | 0.975 (0.925 to 1.000) | 0.975 (0.925 to 1.000) | 0.854 (0.767 to 0.931) | 0.302 s |

## Arabic question, Arabic text (24)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.823 (0.689 to 0.938) | 0.030 s |
| Dense, reranked | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.891 (0.783 to 0.979) | 0.302 s |

## English question, Arabic text (16)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.697 (0.520 to 0.869) | 0.030 s |
| Dense, reranked | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.797 (0.656 to 0.922) | 0.302 s |

Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.

## Dense, reranked, minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (40) | +0.000 (+0.000 to +0.000) | +0.025 (+0.000 to +0.075) | +0.081 (-0.013 to +0.181) |
| Arabic question, Arabic text (24) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.069 (-0.046 to +0.190) |
| English question, Arabic text (16) | +0.000 (+0.000 to +0.000) | +0.062 (+0.000 to +0.188) | +0.100 (-0.067 to +0.270) |

- ar_ar: 4 improved, 1 got worse, 19 stayed the same
- en_ar: 6 improved, 2 got worse, 8 stayed the same

### Improved (10)

| Question | Pair | Rank, dense | Rank, reranked | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q08 | ar_ar | 5 | 1 | same | same | كم نسبة علامة الامتحان النهائي في المادة النظرية غير الإلكترونية لمرحلة البكالوريوس؟ |
| q17 | ar_ar | 5 | 1 | same | same | هل أحتاج إلى موافقة لتوزيع منشورات أو ملصقات داخل الحرم الجامعي؟ |
| q27 | en_ar | 5 | 1 | same | same | Can a student admitted to the parallel program transfer to the regular program? |
| q38 | en_ar | 4 | 1 | same | same | May students enter unpublished research data into AI tools? |
| q07 | ar_ar | 2 | 1 | same | same | ما آخر موعد لانسحاب طالب البكالوريوس من مادة في الفصل العادي؟ |
| q09 | en_ar | 2 | 1 | same | same | If a bachelor's student misses classes because of illness, how soon must the medical certificate be submitted? |
| q32 | ar_ar | 5 | 2 | same | same | أين تكون إقامة الطالب في المستشفى ضمن التأمين الطبي؟ |
| q36 | en_ar | 5 | 2 | same | same | What average is required to pass the PhD knowledge proficiency exam? |
| q06 | en_ar | 3 | 2 | same | same | What is the maximum total period a bachelor's student can postpone their studies? |
| q29 | en_ar | 6 | 4 | same | gained | How many actual training hours count as one credit hour for bachelor's students? |

### Got worse (3)

| Question | Pair | Rank, dense | Rank, reranked | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q21 | ar_ar | 1 | 4 | same | same | ما الحد الأعلى لما يمكن تأجيله من الرسوم الدراسية؟ |
| q10 | en_ar | 1 | 2 | same | same | Can a bachelor's student repeat a course they already passed to raise their GPA? |
| q31 | en_ar | 1 | 2 | same | same | Does the student medical insurance cover braces or dental implants? |

# The 20 new questions

## All questions (20)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.950 (0.850 to 1.000) | 0.950 (0.850 to 1.000) | 0.801 (0.653 to 0.928) | 0.117 s |
| Dense, reranked | 1.000 (1.000 to 1.000) | 0.950 (0.850 to 1.000) | 0.900 (0.783 to 1.000) | 0.302 s |

## Arabic question, Arabic text (18)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.831 (0.692 to 0.944) | 0.117 s |
| Dense, reranked | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.935 (0.833 to 1.000) | 0.302 s |

## English question, Arabic text (2)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.500 (0.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.531 (0.062 to 1.000) | 0.117 s |
| Dense, reranked | 1.000 (1.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.583 (0.167 to 1.000) | 0.302 s |

Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.

## Dense, reranked, minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (20) | +0.050 (+0.000 to +0.150) | +0.000 (+0.000 to +0.000) | +0.099 (+0.014 to +0.204) |
| Arabic question, Arabic text (18) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.105 (+0.005 to +0.221) |
| English question, Arabic text (2) | +0.500 (+0.000 to +1.000) | +0.000 (+0.000 to +0.000) | +0.052 (+0.000 to +0.104) |

- ar_ar: 4 improved, 0 got worse, 14 stayed the same
- en_ar: 1 improved, 0 got worse, 1 stayed the same

### Improved (5)

| Question | Pair | Rank, dense | Rank, reranked | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| n02 | ar_ar | 5 | 1 | same | same | متى يُعتبر طالب البكالوريوس في مستوى السنة الثانية؟ |
| n01 | ar_ar | 2 | 1 | same | same | تغيبت عن امتحان منتصف الفصل بعذر، كم يوماً عندي لأقدم ما يثبته؟ |
| n07 | ar_ar | 2 | 1 | same | same | هل يمكن لطالب الماجستير أن يؤجل دراسته من أول فصل له؟ |
| n20 | en_ar | 16 | 6 | gained | same | Are grades of transferred courses from another university counted in a bachelor's cumulative GPA? |
| n14 | ar_ar | 4 | 3 | same | same | لم أسدد القسط المؤجل من الفصل الماضي، هل أستطيع التسجيل للفصل القادم؟ |

### Got worse (0)

None.
