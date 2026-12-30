# Hybrid search: dense, and dense with BM25 and RRF

Written by `python -m src.compare_hybrid`. Do not edit.

**The third setup was tuned after seeing the failures.** Its word rules were chosen because of what went wrong on these same questions, so its scores here are too good to trust. Only new questions can test it fairly.

Do not compare the times: the setups were not run close together.

The configs are `bge_m3_256`, `bge_m3_256_hybrid`, `bge_m3_256_hybrid_tuned`, in the order of the tables.

## All questions (40)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.975 (0.925 to 1.000) | 0.950 (0.875 to 1.000) | 0.772 (0.666 to 0.871) | 0.030 s |
| Hybrid, as first built | 0.950 (0.875 to 1.000) | 0.925 (0.825 to 1.000) | 0.643 (0.527 to 0.753) | 0.047 s |
| Hybrid with the fix (TUNED after seeing the failures) | 0.975 (0.925 to 1.000) | 0.950 (0.875 to 1.000) | 0.726 (0.616 to 0.830) | 0.117 s |

## Arabic question, Arabic text (24)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.823 (0.689 to 0.938) | 0.030 s |
| Hybrid, as first built | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.756 (0.621 to 0.883) | 0.047 s |
| Hybrid with the fix (TUNED after seeing the failures) | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.745 (0.603 to 0.879) | 0.117 s |

## English question, Arabic text (16)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.697 (0.520 to 0.869) | 0.030 s |
| Hybrid, as first built | 0.875 (0.688 to 1.000) | 0.812 (0.625 to 1.000) | 0.472 (0.302 to 0.663) | 0.047 s |
| Hybrid with the fix (TUNED after seeing the failures) | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.697 (0.520 to 0.869) | 0.117 s |

## How to read the comparisons

Gaps are taken per question, with a 95% interval. If the interval includes 0, the gap may be chance. A question improved if its evidence is found at a better rank, and got worse if the rank is worse. The biggest change in 1 / rank is first.

## Hybrid, as first built, minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (40) | -0.025 (-0.100 to +0.050) | -0.025 (-0.125 to +0.050) | -0.130 (-0.241 to -0.020) |
| Arabic question, Arabic text (24) | +0.042 (+0.000 to +0.125) | +0.042 (+0.000 to +0.125) | -0.066 (-0.216 to +0.079) |
| English question, Arabic text (16) | -0.125 (-0.312 to +0.000) | -0.125 (-0.312 to +0.000) | -0.225 (-0.383 to -0.081) |

- ar_ar: 4 improved, 5 got worse, 15 stayed the same
- en_ar: 0 improved, 8 got worse, 8 stayed the same

### Improved (4)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q05 | ar_ar | 7 | 1 | gained | gained | متى يوجَّه لطالب البكالوريوس إنذار أكاديمي؟ |
| q07 | ar_ar | 2 | 1 | same | same | ما آخر موعد لانسحاب طالب البكالوريوس من مادة في الفصل العادي؟ |
| q08 | ar_ar | 5 | 2 | same | same | كم نسبة علامة الامتحان النهائي في المادة النظرية غير الإلكترونية لمرحلة البكالوريوس؟ |
| q17 | ar_ar | 5 | 4 | same | same | هل أحتاج إلى موافقة لتوزيع منشورات أو ملصقات داخل الحرم الجامعي؟ |

### Got worse (13)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q39 | ar_ar | 1 | 5 | same | same | كم مدة تعيين رئيس الجامعة وهل يمكن تجديدها؟ |
| q02 | en_ar | 1 | 4 | same | same | What is the maximum study load for a bachelor's student in the summer semester? |
| q10 | en_ar | 1 | 4 | same | same | Can a bachelor's student repeat a course they already passed to raise their GPA? |
| q14 | en_ar | 1 | 4 | same | same | How many days does a student have to appeal a disciplinary decision of final dismissal? |
| q18 | en_ar | 1 | 4 | same | same | Is smoking allowed inside University of Jordan buildings? |
| q25 | ar_ar | 1 | 4 | same | same | كم فصلاً وساعة يجب أن يكون الطالب قد أنهى ليترشح لمنحة الطلبة المتميزين؟ |
| q33 | ar_ar | 1 | 4 | same | same | كم عدد الساعات المعتمدة المطلوبة للحصول على درجة الماجستير؟ |
| q21 | ar_ar | 1 | 2 | same | same | ما الحد الأعلى لما يمكن تأجيله من الرسوم الدراسية؟ |
| q35 | ar_ar | 1 | 2 | same | same | ما الحد الأعلى لمدة الحصول على درجة الدكتوراه؟ |
| q09 | en_ar | 2 | 5 | same | same | If a bachelor's student misses classes because of illness, how soon must the medical certificate be submitted? |
| q06 | en_ar | 3 | 6 | same | lost | What is the maximum total period a bachelor's student can postpone their studies? |
| q36 | en_ar | 5 | 8 | lost | lost | What average is required to pass the PhD knowledge proficiency exam? |
| q29 | en_ar | 6 | 9 | lost | same | How many actual training hours count as one credit hour for bachelor's students? |

## Hybrid with the fix (TUNED after seeing the failures), minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (40) | +0.000 (-0.075 to +0.075) | +0.000 (-0.075 to +0.075) | -0.046 (-0.144 to +0.045) |
| Arabic question, Arabic text (24) | +0.000 (-0.125 to +0.125) | +0.000 (-0.125 to +0.125) | -0.077 (-0.235 to +0.072) |
| English question, Arabic text (16) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

- ar_ar: 3 improved, 5 got worse, 16 stayed the same
- en_ar: 0 improved, 0 got worse, 16 stayed the same

### Improved (3)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q05 | ar_ar | 7 | 1 | gained | gained | متى يوجَّه لطالب البكالوريوس إنذار أكاديمي؟ |
| q07 | ar_ar | 2 | 1 | same | same | ما آخر موعد لانسحاب طالب البكالوريوس من مادة في الفصل العادي؟ |
| q08 | ar_ar | 5 | 2 | same | same | كم نسبة علامة الامتحان النهائي في المادة النظرية غير الإلكترونية لمرحلة البكالوريوس؟ |

### Got worse (5)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q25 | ar_ar | 1 | 25 | lost | lost | كم فصلاً وساعة يجب أن يكون الطالب قد أنهى ليترشح لمنحة الطلبة المتميزين؟ |
| q39 | ar_ar | 1 | 5 | same | same | كم مدة تعيين رئيس الجامعة وهل يمكن تجديدها؟ |
| q33 | ar_ar | 1 | 4 | same | same | كم عدد الساعات المعتمدة المطلوبة للحصول على درجة الماجستير؟ |
| q21 | ar_ar | 1 | 2 | same | same | ما الحد الأعلى لما يمكن تأجيله من الرسوم الدراسية؟ |
| q35 | ar_ar | 1 | 2 | same | same | ما الحد الأعلى لمدة الحصول على درجة الدكتوراه؟ |
