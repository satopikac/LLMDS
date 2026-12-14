# Tier B results — student Qwen2.5-1.5B

Accuracies in %, greedy decoding. 'rec' = GSM8K recovery test (teacher prefix up to first equation, result kept vs corrupted). 'drop' = clean − error.

## Content axis

| cond | seeds | GSM8K | SVAMP | MATH500 | gen tok (GSM8K) | trunc | proc-valid | acc given valid | mul +1 | rec clean | rec error | drop | wait-after-err | train tgt tok (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| O | 3 | 13.2 | 46.8 | 14.2 | 10 | 0.0 | 100.0 | 0.0 | 0.0 | 82.4 | 4.5 | 77.9 | 0.0 | 0.2 |
| short | 3 | 72.8 | 81.8 | 51.5 | 313 | 0.8 | 98.1 | 73.3 | 0.7 | 86.8 | 4.7 | 82.1 | 0.0 | 5.8 |
| long | 3 | 50.2 | 61.7 | 38.9 | 2854 | 54.7 | 93.6 | 55.4 | 0.3 | 85.6 | 34.2 | 51.4 | 0.0 | 35.8 |
| key_prog | 3 | 35.7 | 46.2 | 37.0 | 3235 | 72.7 | 95.0 | 38.8 | 0.7 | 85.2 | 57.8 | 27.4 | 0.1 | 21.3 |
| short_E | 3 | 72.6 | 79.0 | 51.0 | 316 | 1.0 | 97.3 | 72.8 | 0.2 | 87.7 | 81.1 | 6.5 | 92.4 | 6.1 |

## Verification axis

| cond | seeds | GSM8K | SVAMP | MATH500 | gen tok (GSM8K) | trunc | proc-valid | acc given valid | mul +1 | rec clean | rec error | drop | wait-after-err | train tgt tok (M) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vout | 3 | 72.8 | 82.0 | 52.4 | 317 | 1.0 | 98.3 | 74.0 | 0.2 | 87.1 | 4.5 | 82.7 | 0.0 | 6.3 |
| sys_r1 | 3 | 69.2 | 80.8 | 52.0 | 325 | 1.5 | 60.0 | 70.5 | 50.1 | 85.3 | 27.6 | 57.7 | 0.0 | 6.3 |

## Paired contrasts (paired bootstrap over problems, Holm-corrected within dataset)

### gsm8k_test

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +59.6 | [+56.9, +62.4] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -22.6 | [-24.8, -20.4] | 0 | 0 |
| key_prog − long | H2 compressed vs full long | -14.5 | [-16.6, -12.3] | 0 | 0 |
| short_E − short | H3 error+correction traces | -0.2 | [-1.5, +1.1] | 0.749 | 0.749 |

### svamp

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +35.0 | [+31.8, +38.3] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -20.1 | [-22.6, -17.6] | 0 | 0 |
| key_prog − long | H2 compressed vs full long | -15.5 | [-18.1, -12.8] | 0 | 0 |
| short_E − short | H3 error+correction traces | -2.8 | [-4.2, -1.4] | 0 | 0 |

### math500

| A − B | hypothesis | Δacc | 95% CI | p | p_holm |
|---|---|---|---|---|---|
| short − O | H1 process content > outcome only | +37.3 | [+32.8, +41.8] | 0 | 0 |
| long − short | H2 long vs short CoT (capacity) | -12.6 | [-16.3, -8.9] | 0 | 0 |
| key_prog − long | H2 compressed vs full long | -1.9 | [-5.5, +1.6] | 0.285 | 0.57 |
| short_E − short | H3 error+correction traces | -0.5 | [-2.9, +1.7] | 0.653 | 0.653 |
