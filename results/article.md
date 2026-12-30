# Splitting by article, compared with splitting by sentence

Written by `python -m src.compare_articles`. Do not edit.

Both setups use dense search with BGE-M3 and at most 256 tokens. Where a table says "dense", it means the setup that splits by sentence. The settings and the rule were fixed in `docs/progress.md` before any run, but all questions had been used in earlier experiments, so neither set is completely fair.

## Decision

**Do not keep splitting by article.** The rule needs all three to be true.

| Rule | Measured | True? |
| --- | --- | --- |
| Old questions: the whole interval of the MRR difference is above 0 | +0.011 (-0.102 to +0.127) | **no** |
| New questions: the mean MRR difference is above 0 | +0.066 (-0.059 to +0.200) | yes |
| No hit-rate is lower than with splitting by sentence, in either set | questions gained or lost: old hit@1,500 -1, old hit@5 -1, new hit@1,500 +0, new hit@5 +0 | **no** |

## Is it only the smaller size?

Article chunks are smaller, so the setup with 128 tokens is shown beside them for the old questions. MRR by article minus MRR at 128 tokens: +0.014 (-0.099 to +0.128). This is not part of the rule.

Do not compare the times: the setups were not run close together.

# The 40 old questions

## All questions (40)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 0.975 (0.925 to 1.000) | 0.950 (0.875 to 1.000) | 0.772 (0.666 to 0.871) | 0.030 s |
| By article, 256 | 0.950 (0.875 to 1.000) | 0.925 (0.825 to 1.000) | 0.783 (0.672 to 0.883) | 0.034 s |
| By sentence, 128 | 1.000 (1.000 to 1.000) | 0.925 (0.825 to 1.000) | 0.769 (0.657 to 0.872) | 0.107 s |

## Arabic question, Arabic text (24)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.823 (0.689 to 0.938) | 0.030 s |
| By article, 256 | 0.917 (0.792 to 1.000) | 0.917 (0.792 to 1.000) | 0.816 (0.672 to 0.939) | 0.034 s |
| By sentence, 128 | 1.000 (1.000 to 1.000) | 0.958 (0.875 to 1.000) | 0.861 (0.740 to 0.965) | 0.107 s |

## English question, Arabic text (16)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.697 (0.520 to 0.869) | 0.030 s |
| By article, 256 | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.734 (0.557 to 0.904) | 0.034 s |
| By sentence, 128 | 1.000 (1.000 to 1.000) | 0.875 (0.688 to 1.000) | 0.631 (0.441 to 0.811) | 0.107 s |

Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.

## By article, minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (40) | -0.025 (-0.125 to +0.050) | -0.025 (-0.125 to +0.050) | +0.011 (-0.102 to +0.127) |
| Arabic question, Arabic text (24) | -0.042 (-0.167 to +0.083) | -0.042 (-0.167 to +0.083) | -0.007 (-0.155 to +0.142) |
| English question, Arabic text (16) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.037 (-0.135 to +0.212) |

- ar_ar: 4 improved, 5 got worse, 15 stayed the same
- en_ar: 5 improved, 4 got worse, 7 stayed the same

### Improved (9)

| Question | Pair | Rank, dense | Rank, by article | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q17 | ar_ar | 5 | 1 | same | same | هل أحتاج إلى موافقة لتوزيع منشورات أو ملصقات داخل الحرم الجامعي؟ |
| q27 | en_ar | 5 | 1 | same | same | Can a student admitted to the parallel program transfer to the regular program? |
| q32 | ar_ar | 5 | 1 | same | same | أين تكون إقامة الطالب في المستشفى ضمن التأمين الطبي؟ |
| q07 | ar_ar | 2 | 1 | same | same | ما آخر موعد لانسحاب طالب البكالوريوس من مادة في الفصل العادي؟ |
| q09 | en_ar | 2 | 1 | same | same | If a bachelor's student misses classes because of illness, how soon must the medical certificate be submitted? |
| q40 | en_ar | 2 | 1 | same | same | Who chairs the Higher Education Council? |
| q05 | ar_ar | 7 | 2 | gained | gained | متى يوجَّه لطالب البكالوريوس إنذار أكاديمي؟ |
| q06 | en_ar | 3 | 2 | same | same | What is the maximum total period a bachelor's student can postpone their studies? |
| q36 | en_ar | 5 | 4 | same | same | What average is required to pass the PhD knowledge proficiency exam? |

### Got worse (9)

| Question | Pair | Rank, dense | Rank, by article | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| q21 | ar_ar | 1 | 5 | same | same | ما الحد الأعلى لما يمكن تأجيله من الرسوم الدراسية؟ |
| q02 | en_ar | 1 | 3 | same | same | What is the maximum study load for a bachelor's student in the summer semester? |
| q10 | en_ar | 1 | 3 | same | same | Can a bachelor's student repeat a course they already passed to raise their GPA? |
| q19 | ar_ar | 1 | 3 | same | same | ما نسبة الرسوم الدراسية المستردة إذا انسحب الطالب قبل بدء التدريس؟ |
| q04 | ar_ar | 1 | 2 | same | same | كم يدفع طالب البكالوريوس لتقديم طلب مراجعة علامة؟ |
| q37 | ar_ar | 2 | 77 | lost | lost | متى يستطيع طالب الدكتوراه التقدم لامتحان الكفاءة المعرفية؟ |
| q08 | ar_ar | 5 | 34 | lost | lost | كم نسبة علامة الامتحان النهائي في المادة النظرية غير الإلكترونية لمرحلة البكالوريوس؟ |
| q38 | en_ar | 4 | 5 | same | same | May students enter unpublished research data into AI tools? |
| q29 | en_ar | 6 | 8 | same | same | How many actual training hours count as one credit hour for bachelor's students? |

# The 20 new questions

## All questions (20)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 0.950 (0.850 to 1.000) | 0.950 (0.850 to 1.000) | 0.801 (0.653 to 0.928) | 0.117 s |
| By article, 256 | 0.950 (0.850 to 1.000) | 0.950 (0.850 to 1.000) | 0.867 (0.734 to 0.975) | 0.034 s |

## Arabic question, Arabic text (18)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.831 (0.692 to 0.944) | 0.117 s |
| By article, 256 | 1.000 (1.000 to 1.000) | 1.000 (1.000 to 1.000) | 0.903 (0.792 to 1.000) | 0.034 s |

## English question, Arabic text (2)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| By sentence, 256 | 0.500 (0.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.531 (0.062 to 1.000) | 0.117 s |
| By article, 256 | 0.500 (0.000 to 1.000) | 0.500 (0.000 to 1.000) | 0.545 (0.091 to 1.000) | 0.034 s |

Gaps below are per question, with a 95% interval. If it includes 0, the gap may be chance.

## By article, minus dense

| Questions | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR |
| --- | --- | --- | --- |
| All questions (20) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.066 (-0.059 to +0.200) |
| Arabic question, Arabic text (18) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.072 (-0.067 to +0.222) |
| English question, Arabic text (2) | +0.000 (+0.000 to +0.000) | +0.000 (+0.000 to +0.000) | +0.014 (+0.000 to +0.028) |

- ar_ar: 5 improved, 2 got worse, 11 stayed the same
- en_ar: 1 improved, 0 got worse, 1 stayed the same

### Improved (6)

| Question | Pair | Rank, dense | Rank, by article | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| n14 | ar_ar | 4 | 1 | same | same | لم أسدد القسط المؤجل من الفصل الماضي، هل أستطيع التسجيل للفصل القادم؟ |
| n01 | ar_ar | 2 | 1 | same | same | تغيبت عن امتحان منتصف الفصل بعذر، كم يوماً عندي لأقدم ما يثبته؟ |
| n07 | ar_ar | 2 | 1 | same | same | هل يمكن لطالب الماجستير أن يؤجل دراسته من أول فصل له؟ |
| n18 | ar_ar | 2 | 1 | same | same | كم مدة تعيين عميد الكلية؟ |
| n02 | ar_ar | 5 | 4 | same | same | متى يُعتبر طالب البكالوريوس في مستوى السنة الثانية؟ |
| n20 | en_ar | 16 | 11 | same | same | Are grades of transferred courses from another university counted in a bachelor's cumulative GPA? |

### Got worse (2)

| Question | Pair | Rank, dense | Rank, by article | Hit at 1,500 tokens | Hit@5 | Text |
| --- | --- | --- | --- | --- | --- | --- |
| n06 | ar_ar | 1 | 2 | same | same | متى يجب أن أنهي المواد الاستدراكية في برنامج الماجستير؟ |
| n13 | ar_ar | 1 | 2 | same | same | لدي رصيد رسوم مدوّر، متى يمكنني استرداده نقداً؟ |
