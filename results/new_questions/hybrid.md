# New questions: dense, and the frozen hybrid search

Written by `python -m src.compare_hybrid --questions new`. Do not edit.

These questions were added after the configs were frozen, so no choice was made with them. Do not compare these scores with those of the 40 old questions: the questions are different.

## All questions (20)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.950 (0.850 to 1.000) | 0.950 (0.850 to 1.000) | 0.801 (0.653 to 0.928) | 0.117 s |
| Hybrid with the fix (frozen) | 0.850 (0.700 to 1.000) | 0.850 (0.700 to 1.000) | 0.685 (0.523 to 0.840) | 0.031 s |

## Arabic question, Arabic text (18)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.831 (0.692 to 0.944) | 0.117 s |
| Hybrid with the fix (frozen) | 0.889 (0.722 to 1.000) | 0.889 (0.722 to 1.000) | 0.702 (0.538 to 0.857) | 0.031 s |

## English question, Arabic text (2)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| Dense | 0.500 (0.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.531 (0.062 to 1.000) | 0.117 s |
| Hybrid with the fix (frozen) | 0.500 (0.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.531 (0.062 to 1.000) | 0.031 s |

Gaps below are taken per question, with a 95% interval. If the interval includes 0, the gap may be chance.

## Hybrid with the fix (frozen), minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (20) | -0.100 (-0.250 to +0.000) | -0.100 (-0.250 to +0.000) | -0.115 (-0.234 to -0.011) |
| Arabic question, Arabic text (18) | -0.111 (-0.278 to +0.000) | -0.111 (-0.278 to +0.000) | -0.128 (-0.259 to -0.013) |
| English question, Arabic text (2) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) |

- ar_ar: 1 improved, 6 got worse, 11 stayed the same
- en_ar: 0 improved, 0 got worse, 2 stayed the same

### Improved (1)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| n02 | ar_ar | 5 | 2 | same | same | متى يُعتبر طالب البكالوريوس في مستوى السنة الثانية؟ |

### Got worse (6)

| Question | Pair | Rank, dense | Rank, hybrid | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| n13 | ar_ar | 1 | 4 | same | same | لدي رصيد رسوم مدوّر، متى يمكنني استرداده نقداً؟ |
| n08 | ar_ar | 1 | 3 | same | same | ما أقل مدة يمكن فيها الحصول على درجة الدكتوراه؟ |
| n10 | ar_ar | 1 | 2 | same | same | أنا محال إلى لجنة تحقيق وموعد تخرجي قريب، هل أتخرج قبل صدور القرار؟ |
| n18 | ar_ar | 2 | 10 | lost | lost | كم مدة تعيين عميد الكلية؟ |
| n07 | ar_ar | 2 | 3 | same | same | هل يمكن لطالب الماجستير أن يؤجل دراسته من أول فصل له؟ |
| n14 | ar_ar | 4 | 8 | lost | lost | لم أسدد القسط المؤجل من الفصل الماضي، هل أستطيع التسجيل للفصل القادم؟ |
