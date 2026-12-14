# Tier B follow-up analyses (auto-generated)

## Long-CoT re-evaluation, 0.5B: 4,096 vs 12,288 generated tokens

GSM8K. 'loop' = share of truncated 12k generations whose tail repeats itself (heuristic).

| cond | seeds | acc 4k | trunc 4k | acc 12k | trunc 12k | loop (of trunc) | gen tok 12k | SVAMP 12k | MATH500 12k |
|---|---|---|---|---|---|---|---|---|---|
| short | 2 | 46.7 | 1.8 | 47.0 | 2.0 | 92.3 | 532 | 55.0 | 28.2 |
| long | 2 | 26.3 | 68.9 | 25.7 | 69.9 | 97.0 | 8960 | 32.8 | 14.5 |
| mix_long | 2 | 46.3 | 5.5 | 46.7 | 4.5 | 99.2 | 834 | 52.2 | 28.2 |
| key_prog | 2 | 16.5 | 87.9 | 16.1 | 87.8 | 98.1 | 10896 | 27.3 | 11.7 |
| key_rand | 2 | 23.4 | 73.1 | 22.5 | 72.1 | 98.3 | 9096 | 29.8 | 16.4 |
| key_anti | 2 | 24.9 | 65.7 | 24.1 | 65.2 | 98.4 | 8273 | 32.6 | 14.0 |
| long_pw | 2 | 19.8 | 86.3 | 18.5 | 87.6 | 97.4 | 10931 | 28.1 | 10.2 |

### gsm8k_test, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -21.3 | [-23.8, -19.0] | 0 | 0 |
| key_prog − key_rand |  | -6.4 | [-8.3, -4.5] | 0 | 0 |
| key_prog − long |  | -9.6 | [-11.5, -7.6] | 0 | 0 |
| key_anti − key_rand |  | +1.6 | [-0.4, +3.6] | 0.132 | 0.263 |
| long_pw − long |  | -7.2 | [-9.2, -5.1] | 0 | 0 |
| mix_long − short |  | -0.3 | [-2.4, +1.6] | 0.752 | 0.752 |

### svamp, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -22.2 | [-25.3, -19.1] | 0 | 0 |
| key_prog − key_rand |  | -2.5 | [-5.1, +0.1] | 0.0572 | 0.119 |
| key_prog − long |  | -5.5 | [-8.2, -3.0] | 0 | 0 |
| key_anti − key_rand |  | +2.8 | [+0.0, +5.4] | 0.0534 | 0.119 |
| long_pw − long |  | -4.7 | [-7.2, -2.1] | 0.0002 | 0.0008 |
| mix_long − short |  | -2.8 | [-5.5, -0.1] | 0.0396 | 0.119 |

### math500, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -13.7 | [-17.0, -10.4] | 0 | 0 |
| key_prog − key_rand |  | -4.7 | [-7.4, -2.1] | 0.001 | 0.004 |
| key_prog − long |  | -2.8 | [-5.5, -0.2] | 0.0384 | 0.115 |
| key_anti − key_rand |  | -2.4 | [-5.1, +0.3] | 0.0868 | 0.174 |
| long_pw − long |  | -4.3 | [-6.9, -1.8] | 0.0008 | 0.004 |
| mix_long − short |  | +0.0 | [-3.1, +3.1] | 1 | 1 |

## Long-CoT re-evaluation, 1.5B: 4,096 vs 12,288 generated tokens

GSM8K. 'loop' = share of truncated 12k generations whose tail repeats itself (heuristic).

| cond | seeds | acc 4k | trunc 4k | acc 12k | trunc 12k | loop (of trunc) | gen tok 12k | SVAMP 12k | MATH500 12k |
|---|---|---|---|---|---|---|---|---|---|
| short | 2 | 72.8 | 0.8 | 72.2 | 1.1 | 96.4 | 427 | 81.5 | 51.8 |
| long | 2 | 50.2 | 54.7 | 51.4 | 52.7 | 99.1 | 7117 | 63.1 | 37.3 |
| key_prog | 2 | 35.7 | 72.7 | 37.0 | 71.0 | 98.9 | 8991 | 48.3 | 34.7 |

### gsm8k_test, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -20.8 | [-23.1, -18.4] | 0 | 0 |
| key_prog − long |  | -14.4 | [-16.8, -12.1] | 0 | 0 |

### svamp, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -18.4 | [-21.1, -15.6] | 0 | 0 |
| key_prog − long |  | -14.9 | [-17.8, -12.0] | 0 | 0 |

### math500, 12k budget (paired bootstrap, Holm within dataset)

| A − B | | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| long − short |  | -14.5 | [-18.5, -10.6] | 0 | 0 |
| key_prog − long |  | -2.6 | [-6.5, +1.2] | 0.184 | 0.184 |

## Ablations and equal-token budget, 0.5B (main protocol: 4,096 / 2,048-token budget)

| cond | seeds | GSM8K | SVAMP | MATH500 | trunc | rec clean | rec error | wait-after-err | train tgt tok (M) |
|---|---|---|---|---|---|---|---|---|---|
| key_prog | 3 | 16.5 | 26.2 | 11.8 | 87.9 | 63.7 | 5.7 | 0.0 | 21.3 |
| key_prog_g30 | 2 | 15.0 | 28.1 | 9.7 | 91.1 | 64.3 | 5.8 | 0.0 | 15.8 |
| key_prog_g70 | 2 | 21.2 | 29.1 | 12.0 | 80.8 | 62.7 | 5.0 | 0.0 | 26.9 |
| key_prog_tb | 2 | 15.3 | 22.0 | 13.0 | 93.1 | 65.3 | 6.0 | 0.0 | 5.8 |
| key_rand | 3 | 23.4 | 30.6 | 15.1 | 73.1 | 64.9 | 5.1 | 0.0 | 21.0 |
| key_rand_g30 | 2 | 17.2 | 28.3 | 12.1 | 84.4 | 66.8 | 6.6 | 0.0 | 15.2 |
| key_rand_g70 | 2 | 28.1 | 33.2 | 15.2 | 65.7 | 64.1 | 5.0 | 0.0 | 26.8 |
| long | 3 | 26.3 | 32.2 | 13.9 | 68.9 | 65.1 | 5.2 | 0.0 | 35.8 |
| long_pw | 3 | 19.8 | 27.3 | 11.5 | 86.3 | 63.7 | 5.0 | 0.0 | 35.5 |
| long_pw_l0 | 2 | 17.6 | 24.9 | 10.5 | 91.4 | 64.0 | 4.8 | 0.0 | 21.3 |
| long_pw_l05 | 2 | 24.4 | 33.1 | 13.6 | 73.9 | 64.4 | 4.8 | 0.0 | 35.5 |
| long_tb | 2 | 18.5 | 27.4 | 13.6 | 90.3 | 65.7 | 4.6 | 0.0 | 5.8 |
| short | 3 | 46.7 | 54.9 | 28.6 | 1.8 | 69.5 | 3.3 | 0.0 | 5.8 |
| short_E | 3 | 45.2 | 53.6 | 29.0 | 1.9 | 68.0 | 54.8 | 80.6 | 6.1 |
| short_E_p30 | 2 | 47.5 | 55.8 | 28.9 | 1.7 | 68.9 | 39.7 | 55.7 | 5.9 |

### gsm8k_test (paired bootstrap, Holm within dataset)

| A − B | comparison | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| key_prog_g30 − key_rand_g30 | progress vs random selection, gamma 0.3 | -2.2 | [-4.1, -0.3] | 0.0294 | 0.107 |
| key_prog − key_rand | progress vs random selection, gamma 0.5 (main) | -6.8 | [-8.5, -5.1] | 0 | 0 |
| key_prog_g70 − key_rand_g70 | progress vs random selection, gamma 0.7 | -6.9 | [-9.0, -4.9] | 0 | 0 |
| long_pw_l0 − long | low-progress weight 0.0 vs full long | -8.8 | [-10.7, -6.9] | 0 | 0 |
| long_pw − long | low-progress weight 0.1 (main) vs full long | -6.5 | [-8.2, -4.8] | 0 | 0 |
| long_pw_l05 − long | low-progress weight 0.5 vs full long | -1.9 | [-3.8, -0.1] | 0.0448 | 0.107 |
| short_E_p30 − short | corrections in 30% of traces vs none | +0.8 | [-0.5, +2.1] | 0.224 | 0.224 |
| short_E − short | corrections in all eligible traces (main) vs none | -1.6 | [-2.9, -0.2] | 0.0268 | 0.107 |
| long_tb − short | long CoT at short's token budget vs short | -28.2 | [-30.7, -25.8] | 0 | 0 |
| key_prog_tb − short | key_prog at short's token budget vs short | -31.4 | [-33.9, -29.0] | 0 | 0 |
| long_tb − long | long CoT: token-matched subset vs all problems | -7.8 | [-9.8, -5.8] | 0 | 0 |

### svamp (paired bootstrap, Holm within dataset)

| A − B | comparison | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| key_prog_g30 − key_rand_g30 | progress vs random selection, gamma 0.3 | -0.1 | [-2.9, +2.5] | 0.936 | 0.936 |
| key_prog − key_rand | progress vs random selection, gamma 0.5 (main) | -4.4 | [-6.6, -2.2] | 0.0002 | 0.0014 |
| key_prog_g70 − key_rand_g70 | progress vs random selection, gamma 0.7 | -4.1 | [-6.9, -1.3] | 0.0042 | 0.021 |
| long_pw_l0 − long | low-progress weight 0.0 vs full long | -7.4 | [-9.8, -4.9] | 0 | 0 |
| long_pw − long | low-progress weight 0.1 (main) vs full long | -5.0 | [-7.1, -2.8] | 0 | 0 |
| long_pw_l05 − long | low-progress weight 0.5 vs full long | +0.9 | [-1.4, +3.3] | 0.449 | 0.898 |
| short_E_p30 − short | corrections in 30% of traces vs none | +0.9 | [-0.6, +2.4] | 0.225 | 0.676 |
| short_E − short | corrections in all eligible traces (main) vs none | -1.3 | [-3.0, +0.5] | 0.157 | 0.63 |
| long_tb − short | long CoT at short's token budget vs short | -27.5 | [-30.3, -24.5] | 0 | 0 |
| key_prog_tb − short | key_prog at short's token budget vs short | -32.9 | [-35.9, -29.8] | 0 | 0 |
| long_tb − long | long CoT: token-matched subset vs all problems | -4.8 | [-7.5, -2.2] | 0.0006 | 0.0036 |

### math500 (paired bootstrap, Holm within dataset)

| A − B | comparison | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| key_prog_g30 − key_rand_g30 | progress vs random selection, gamma 0.3 | -2.4 | [-4.9, +0.0] | 0.056 | 0.28 |
| key_prog − key_rand | progress vs random selection, gamma 0.5 (main) | -3.3 | [-5.5, -1.1] | 0.004 | 0.036 |
| key_prog_g70 − key_rand_g70 | progress vs random selection, gamma 0.7 | -3.2 | [-5.7, -0.8] | 0.0096 | 0.0672 |
| long_pw_l0 − long | low-progress weight 0.0 vs full long | -3.4 | [-5.8, -1.0] | 0.006 | 0.048 |
| long_pw − long | low-progress weight 0.1 (main) vs full long | -2.5 | [-4.7, -0.2] | 0.0298 | 0.179 |
| long_pw_l05 − long | low-progress weight 0.5 vs full long | -0.3 | [-2.9, +2.2] | 0.791 | 1 |
| short_E_p30 − short | corrections in 30% of traces vs none | +0.3 | [-2.0, +2.6] | 0.773 | 1 |
| short_E − short | corrections in all eligible traces (main) vs none | +0.4 | [-1.7, +2.5] | 0.712 | 1 |
| long_tb − short | long CoT at short's token budget vs short | -15.0 | [-18.5, -11.6] | 0 | 0 |
| key_prog_tb − short | key_prog at short's token budget vs short | -15.6 | [-18.9, -12.3] | 0 | 0 |
| long_tb − long | long CoT: token-matched subset vs all problems | -0.3 | [-3.1, +2.4] | 0.81 | 1 |
