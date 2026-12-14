# Tier B results — student Qwen2.5-0.5B

Accuracies in %, greedy decoding. 'rec' = GSM8K recovery test (teacher prefix up to first equation, result kept vs corrupted). 'drop' = clean − error.

## Content axis

| cond | seeds | GSM8K | SVAMP | MATH500 | gen tok (GSM8K) | trunc | proc-valid | acc given valid | mul +1 | rec clean | rec error | drop | wait-after-err | train tgt tok (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O | 3 | 10.5 | 25.5 | 8.3 | 10 | 0.0 | 100.0 | 0.0 | 0.0 | 63.8 | 3.6 | 60.1 | 0.0 | 0.2 |
| short | 3 | 46.7 | 54.9 | 28.6 | 328 | 1.8 | 95.1 | 49.1 | 0.4 | 69.5 | 3.3 | 66.2 | 0.0 | 5.8 |
| long | 3 | 26.3 | 32.2 | 13.9 | 3209 | 68.9 | 88.0 | 31.1 | 0.9 | 65.1 | 5.2 | 59.9 | 0.0 | 35.8 |
| mix_long | 3 | 46.3 | 53.3 | 28.3 | 513 | 5.5 | 95.3 | 47.8 | 0.1 | 67.1 | 3.2 | 63.9 | 0.0 | 12.0 |
| key_prog | 3 | 16.5 | 26.2 | 11.8 | 3710 | 87.9 | 89.9 | 19.0 | 1.0 | 63.7 | 5.7 | 58.1 | 0.0 | 21.3 |
| key_rand | 3 | 23.4 | 30.6 | 15.1 | 3223 | 73.1 | 90.1 | 27.5 | 0.4 | 64.9 | 5.1 | 59.8 | 0.0 | 21.0 |
| key_anti | 3 | 24.9 | 32.1 | 14.8 | 2946 | 65.7 | 91.7 | 30.1 | 0.2 | 65.8 | 4.7 | 61.2 | 0.0 | 20.7 |
| long_pw | 3 | 19.8 | 27.3 | 11.5 | 3710 | 86.3 | 87.1 | 23.1 | 0.8 | 63.7 | 5.0 | 58.7 | 0.0 | 35.5 |
| short_E | 3 | 45.2 | 53.6 | 29.0 | 334 | 1.9 | 90.6 | 49.6 | 0.4 | 68.0 | 54.8 | 13.2 | 80.6 | 6.1 |
| short_E_mask | 3 | 46.6 | 56.1 | 28.4 | 330 | 1.7 | 94.1 | 49.9 | 0.2 | 69.2 | 56.1 | 13.1 | 81.6 | 6.1 |

## Verification axis

| cond | seeds | GSM8K | SVAMP | MATH500 | gen tok (GSM8K) | trunc | proc-valid | acc given valid | mul +1 | rec clean | rec error | drop | wait-after-err | train tgt tok (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vout | 3 | 46.5 | 56.6 | 27.2 | 334 | 2.1 | 94.7 | 48.8 | 0.2 | 69.1 | 3.1 | 66.0 | 0.0 | 6.3 |
| vproc | 3 | 45.6 | 56.1 | 29.6 | 337 | 2.3 | 94.7 | 48.2 | 1.6 | 68.8 | 2.9 | 65.9 | 0.0 | 6.3 |
| rand_r1 | 3 | 42.2 | 53.0 | 26.9 | 336 | 2.3 | 92.6 | 44.1 | 0.2 | 62.8 | 31.8 | 31.0 | 0.0 | 6.3 |
| sys_r05 | 3 | 42.3 | 53.9 | 28.9 | 336 | 2.3 | 80.2 | 45.1 | 16.6 | 65.2 | 5.0 | 60.3 | 0.0 | 6.3 |
| sys_r1 | 3 | 39.9 | 53.1 | 26.9 | 340 | 2.4 | 55.7 | 45.6 | 53.7 | 57.7 | 5.0 | 52.6 | 0.0 | 6.3 |
| wrong | 3 | 43.2 | 58.7 | 28.2 | 399 | 4.7 | 94.7 | 46.0 | 1.1 | 66.4 | 3.6 | 62.8 | 0.0 | 0.5 |
| wrong_ctrl | 3 | 43.3 | 58.3 | 28.6 | 383 | 3.8 | 94.8 | 45.2 | 0.8 | 66.2 | 3.5 | 62.7 | 0.0 | 0.4 |

## Paired contrasts (paired bootstrap over problems, Holm-corrected within dataset)

### gsm8k_test

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +36.2 | [+33.4, +39.1] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -20.4 | [-22.6, -18.2] | 0 | 0 |
| key_prog − key_rand | H2 progress-selected > random compression | -6.8 | [-8.5, -5.1] | 0 | 0 |
| key_prog − long | H2 compressed vs full long | -9.8 | [-11.6, -8.0] | 0 | 0 |
| key_anti − key_rand | H2 anti-progress control | +1.5 | [-0.2, +3.2] | 0.0874 | 0.262 |
| long_pw − long | H5 progress-weighted loss | -6.5 | [-8.2, -4.8] | 0 | 0 |
| short_E − short | H3 error+correction traces | -1.6 | [-2.9, -0.2] | 0.0268 | 0.129 |
| short_E_mask − short_E | H3 masking the wrong value | +1.4 | [+0.2, +2.6] | 0.0258 | 0.129 |
| vproc − vout | H4 process verification > outcome verification | -0.9 | [-2.2, +0.5] | 0.22 | 0.441 |
| rand_r1 − vproc | H4 random local arithmetic errors (variance) | -3.4 | [-5.1, -1.8] | 0 | 0 |
| sys_r1 − vproc | H4 systematic errors rho=1 (bias) | -5.7 | [-7.4, -4.0] | 0 | 0 |
| sys_r05 − vproc | H4 systematic errors rho=0.5 (threshold) | -3.3 | [-4.8, -1.9] | 0 | 0 |
| wrong − wrong_ctrl | H4 answer-wrong traces | -0.1 | [-1.8, +1.5] | 0.889 | 0.889 |

### svamp

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +29.4 | [+26.1, +32.8] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -22.6 | [-25.5, -19.7] | 0 | 0 |
| key_prog − key_rand | H2 progress-selected > random compression | -4.4 | [-6.6, -2.2] | 0.0002 | 0.0018 |
| key_prog − long | H2 compressed vs full long | -6.0 | [-8.3, -3.7] | 0 | 0 |
| key_anti − key_rand | H2 anti-progress control | +1.5 | [-1.1, +3.9] | 0.243 | 0.728 |
| long_pw − long | H5 progress-weighted loss | -5.0 | [-7.1, -2.8] | 0 | 0 |
| short_E − short | H3 error+correction traces | -1.3 | [-3.0, +0.5] | 0.157 | 0.63 |
| short_E_mask − short_E | H3 masking the wrong value | +2.5 | [+0.9, +4.1] | 0.002 | 0.014 |
| vproc − vout | H4 process verification > outcome verification | -0.5 | [-2.2, +1.2] | 0.539 | 1 |
| rand_r1 − vproc | H4 random local arithmetic errors (variance) | -3.1 | [-5.0, -1.1] | 0.004 | 0.0204 |
| sys_r1 − vproc | H4 systematic errors rho=1 (bias) | -3.0 | [-4.6, -1.3] | 0.0004 | 0.0032 |
| sys_r05 − vproc | H4 systematic errors rho=0.5 (threshold) | -2.1 | [-3.7, -0.7] | 0.0034 | 0.0204 |
| wrong − wrong_ctrl | H4 answer-wrong traces | +0.4 | [-1.6, +2.3] | 0.723 | 1 |

### math500

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +20.3 | [+16.4, +24.2] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -14.7 | [-17.9, -11.5] | 0 | 0 |
| key_prog − key_rand | H2 progress-selected > random compression | -3.3 | [-5.5, -1.1] | 0.004 | 0.044 |
| key_prog − long | H2 compressed vs full long | -2.1 | [-4.3, +0.1] | 0.0568 | 0.341 |
| key_anti − key_rand | H2 anti-progress control | -0.3 | [-2.7, +1.9] | 0.764 | 1 |
| long_pw − long | H5 progress-weighted loss | -2.5 | [-4.7, -0.2] | 0.0298 | 0.265 |
| short_E − short | H3 error+correction traces | +0.4 | [-1.7, +2.5] | 0.712 | 1 |
| short_E_mask − short_E | H3 masking the wrong value | -0.6 | [-2.5, +1.3] | 0.55 | 1 |
| vproc − vout | H4 process verification > outcome verification | +2.4 | [+0.1, +4.6] | 0.039 | 0.273 |
| rand_r1 − vproc | H4 random local arithmetic errors (variance) | -2.7 | [-5.3, -0.3] | 0.0294 | 0.265 |
| sys_r1 − vproc | H4 systematic errors rho=1 (bias) | -2.7 | [-5.0, -0.4] | 0.0214 | 0.214 |
| sys_r05 − vproc | H4 systematic errors rho=0.5 (threshold) | -0.7 | [-2.7, +1.3] | 0.483 | 1 |
| wrong − wrong_ctrl | H4 answer-wrong traces | -0.4 | [-2.6, +1.8] | 0.729 | 1 |
