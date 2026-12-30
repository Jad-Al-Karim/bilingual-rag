# Experiment A: 3 embedding models x 3 chunk sizes

Written by `python -m src.experiment_a`. Do not edit.

Do not rank the setups by time. The same setup (bge_m3_256) had a median of 0.097 s in one run and 0.030 s in the next, which is more than most of the gaps below.

## All questions (40)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| bge_m3_128 | 1.000 (1.000 to 1.000) | 0.925 (0.825 to 1.000) | 0.769 (0.657 to 0.872) | 0.107 s |
| bge_m3_256 | 0.975 (0.925 to 1.000) | 0.950 (0.875 to 1.000) | 0.772 (0.666 to 0.871) | 0.030 s |
| bge_m3_480 | 0.800 (0.675 to 0.925) | 0.850 (0.725 to 0.950) | 0.708 (0.589 to 0.822) | 0.024 s |
| e5_large_128 | 0.975 (0.925 to 1.000) | 0.900 (0.800 to 0.975) | 0.771 (0.662 to 0.871) | 0.140 s |
| e5_large_256 | 0.925 (0.825 to 1.000) | 0.900 (0.800 to 0.975) | 0.785 (0.673 to 0.890) | 0.102 s |
| e5_large_480 | 0.825 (0.700 to 0.925) | 0.850 (0.725 to 0.950) | 0.794 (0.682 to 0.898) | 0.087 s |
| qwen3_0_6b_128 | 0.950 (0.875 to 1.000) | 0.850 (0.725 to 0.950) | 0.641 (0.523 to 0.756) | 0.232 s |
| qwen3_0_6b_256 | 0.850 (0.725 to 0.950) | 0.800 (0.675 to 0.925) | 0.692 (0.574 to 0.805) | 0.186 s |
| qwen3_0_6b_480 | 0.750 (0.600 to 0.875) | 0.800 (0.675 to 0.925) | 0.682 (0.563 to 0.797) | 0.164 s |

## Arabic question, Arabic text (24)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| bge_m3_128 | 1.000 (1.000 to 1.000) | 0.958 (0.875 to 1.000) | 0.861 (0.740 to 0.965) | 0.107 s |
| bge_m3_256 | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.823 (0.689 to 0.938) | 0.030 s |
| bge_m3_480 | 0.875 (0.750 to 1.000) | 0.875 (0.750 to 1.000) | 0.793 (0.652 to 0.919) | 0.024 s |
| e5_large_128 | 1.000 (1.000 to 1.000) | 0.917 (0.792 to 1.000) | 0.831 (0.701 to 0.944) | 0.140 s |
| e5_large_256 | 0.958 (0.875 to 1.000) | 0.958 (0.875 to 1.000) | 0.814 (0.677 to 0.935) | 0.102 s |
| e5_large_480 | 0.875 (0.750 to 1.000) | 0.875 (0.750 to 1.000) | 0.841 (0.704 to 0.960) | 0.087 s |
| qwen3_0_6b_128 | 0.958 (0.875 to 1.000) | 0.875 (0.750 to 1.000) | 0.693 (0.542 to 0.838) | 0.232 s |
| qwen3_0_6b_256 | 0.875 (0.708 to 1.000) | 0.833 (0.667 to 0.958) | 0.782 (0.637 to 0.910) | 0.186 s |
| qwen3_0_6b_480 | 0.750 (0.583 to 0.917) | 0.792 (0.625 to 0.958) | 0.684 (0.525 to 0.833) | 0.164 s |

## English question, Arabic text (16)

| Setup | Hit-rate at 1,500 tokens | Hit-rate@5 | MRR | Median time (all questions) |
| --- | --- | --- | --- | --- |
| bge_m3_128 | 1.000 (1.000 to 1.000) | 0.875 (0.688 to 1.000) | 0.631 (0.441 to 0.811) | 0.107 s |
| bge_m3_256 | 1.000 (1.000 to 1.000) | 0.938 (0.812 to 1.000) | 0.697 (0.520 to 0.869) | 0.030 s |
| bge_m3_480 | 0.688 (0.438 to 0.875) | 0.812 (0.625 to 1.000) | 0.579 (0.385 to 0.766) | 0.024 s |
| e5_large_128 | 0.938 (0.812 to 1.000) | 0.875 (0.688 to 1.000) | 0.681 (0.497 to 0.860) | 0.140 s |
| e5_large_256 | 0.875 (0.688 to 1.000) | 0.812 (0.625 to 1.000) | 0.742 (0.542 to 0.911) | 0.102 s |
| e5_large_480 | 0.750 (0.500 to 0.938) | 0.812 (0.625 to 1.000) | 0.723 (0.535 to 0.896) | 0.087 s |
| qwen3_0_6b_128 | 0.938 (0.812 to 1.000) | 0.812 (0.625 to 1.000) | 0.562 (0.383 to 0.746) | 0.232 s |
| qwen3_0_6b_256 | 0.812 (0.625 to 1.000) | 0.750 (0.562 to 0.938) | 0.556 (0.378 to 0.740) | 0.186 s |
| qwen3_0_6b_480 | 0.750 (0.500 to 0.938) | 0.812 (0.625 to 1.000) | 0.679 (0.493 to 0.859) | 0.164 s |

## Is the best setup clearly better?

Each line is the score of the best setup minus the score of another, question by question, with a 95% interval. If the interval includes 0, the gap may be chance. With this many comparisons, a few intervals can miss 0 by chance alone.

### Hit-rate at 1,500 tokens

No winner. bge_m3_128 has the highest score (or shares it), but is not clearly better than: bge_m3_256, e5_large_128, e5_large_256, qwen3_0_6b_128.

| Compared with | bge_m3_128 is ahead by |
| --- | --- |
| bge_m3_256 | +0.025 (+0.000 to +0.075) |
| bge_m3_480 | +0.200 (+0.075 to +0.325) |
| e5_large_128 | +0.025 (+0.000 to +0.075) |
| e5_large_256 | +0.075 (+0.000 to +0.175) |
| e5_large_480 | +0.175 (+0.075 to +0.300) |
| qwen3_0_6b_128 | +0.050 (+0.000 to +0.125) |
| qwen3_0_6b_256 | +0.150 (+0.050 to +0.275) |
| qwen3_0_6b_480 | +0.250 (+0.125 to +0.400) |

### Hit-rate@5

No winner. bge_m3_256 has the highest score (or shares it), but is not clearly better than: bge_m3_128, bge_m3_480, e5_large_128, e5_large_256, e5_large_480, qwen3_0_6b_128.

| Compared with | bge_m3_256 is ahead by |
| --- | --- |
| bge_m3_128 | +0.025 (-0.075 to +0.125) |
| bge_m3_480 | +0.100 (-0.025 to +0.225) |
| e5_large_128 | +0.050 (-0.075 to +0.175) |
| e5_large_256 | +0.050 (-0.050 to +0.150) |
| e5_large_480 | +0.100 (-0.025 to +0.225) |
| qwen3_0_6b_128 | +0.100 (-0.025 to +0.225) |
| qwen3_0_6b_256 | +0.150 (+0.025 to +0.275) |
| qwen3_0_6b_480 | +0.150 (+0.025 to +0.275) |

### MRR

No winner. e5_large_480 has the highest score (or shares it), but is not clearly better than: bge_m3_128, bge_m3_256, e5_large_128, e5_large_256, qwen3_0_6b_256, qwen3_0_6b_480.

| Compared with | e5_large_480 is ahead by |
| --- | --- |
| bge_m3_128 | +0.025 (-0.099 to +0.146) |
| bge_m3_256 | +0.021 (-0.068 to +0.117) |
| bge_m3_480 | +0.086 (+0.021 to +0.164) |
| e5_large_128 | +0.023 (-0.105 to +0.145) |
| e5_large_256 | +0.008 (-0.088 to +0.102) |
| qwen3_0_6b_128 | +0.153 (+0.005 to +0.295) |
| qwen3_0_6b_256 | +0.102 (-0.029 to +0.233) |
| qwen3_0_6b_480 | +0.112 (-0.000 to +0.222) |
