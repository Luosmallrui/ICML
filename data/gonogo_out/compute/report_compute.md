# Compute-accuracy check (exploratory, offline)

443 natural sets, 164 problems, Qwen3-8B non-thinking candidates (mean 1154 generated tokens per candidate); problem prompt ~112 tokens. Cost = P + w*G (tokens, per set).


## all 443 sets

| pipeline | acc. % | P (k tok) | G (k tok) | cost w=1 (k) | cost w=4 (k) | cost w=10 (k) |
|---|---:|---:|---:|---:|---:|---:|
| candidates + majority vote | 74.1 | 1.4 | 11.9 | 13.4 | 49.1 | 120.6 |
| candidates + one call | 63.4 | 13.6 | 11.9 | 25.5 | 61.2 | 132.7 |
| candidates + 3-order vote | 68.2 | 37.9 | 11.9 | 49.8 | 85.5 | 157.0 |
| candidates + listwise posterior | 74.5 | 37.9 | 11.9 | 49.8 | 85.5 | 157.0 |
| candidates + duel posterior | 80.1 | 26.1 | 11.9 | 38.0 | 73.8 | 145.3 |
| candidates + think one call | 88.6 | 18.7 | 17.0 | 35.7 | 86.7 | 188.7 |

## 375 sets whose problem has a solo thinking run

| pipeline | acc. % | P (k tok) | G (k tok) | cost w=1 (k) | cost w=4 (k) | cost w=10 (k) |
|---|---:|---:|---:|---:|---:|---:|
| candidates + majority vote | 74.8 | 1.4 | 11.6 | 13.0 | 48.0 | 117.8 |
| candidates + one call | 63.4 | 13.3 | 11.6 | 24.9 | 59.8 | 129.7 |
| candidates + 3-order vote | 67.7 | 37.0 | 11.6 | 48.6 | 83.6 | 153.5 |
| candidates + listwise posterior | 74.9 | 37.0 | 11.6 | 48.6 | 83.6 | 153.5 |
| candidates + duel posterior | 80.3 | 25.8 | 11.7 | 37.5 | 72.4 | 142.3 |
| candidates + think one call | 88.3 | 18.3 | 16.7 | 34.9 | 84.9 | 184.9 |
| think solo, no candidates | 90.1 | 0.1 | 6.8 | 6.9 | 27.4 | 68.2 |

## Voting with more samples (same sets, extra samples from the problem's pool)

| total samples | sets | acc. % | G (k tok) |
|---|---:|---:|---:|
| 1×N | 443 | 74.1 | 11.9 |
| 1.5×N | 443 | 75.2 | 18.6 |
| 2×N | 443 | 75.3 | 25.4 |
| 3×N | 363 | 74.7 | 33.9 |
| 4×N | 363 | 75.1 | 45.6 |

## Matched budget: selector minus voting over N + e samples, e = selector cost / (w * mean sample tokens)

| selector | w | mean e | sets capped | selector % | vote@budget % | diff [95%] |
|---|---:|---:|---:|---:|---:|---|
| listwise posterior | 1 | 25.7 | 104 | 74.5 | 75.8 | -1.3 [-3.8, +1.1] |
| listwise posterior | 4 | 9.1 | 0 | 74.5 | 75.2 | -0.7 [-2.9, +1.4] |
| listwise posterior | 10 | 3.6 | 0 | 74.5 | 74.9 | -0.4 [-2.5, +1.6] |
| duel posterior | 1 | 13.0 | 42 | 80.1 | 76.2 | +3.9 [-0.1, +8.2] |
| duel posterior | 4 | 4.2 | 4 | 80.1 | 75.5 | +4.7 [+0.9, +8.7] |
| duel posterior | 10 | 1.6 | 0 | 80.1 | 74.4 | +5.7 [+1.9, +9.7] |
| think one call | 1 | 20.2 | 77 | 88.6 | 75.5 | +13.1 [+8.3, +18.3] |
| think one call | 4 | 9.2 | 2 | 88.6 | 75.4 | +13.2 [+8.5, +18.2] |
| think one call | 10 | 6.7 | 0 | 88.6 | 75.4 | +13.2 [+8.6, +18.1] |

## Think solo (no candidates) minus each pipeline, 375 sets

| pipeline | diff [95%] | cost ratio pipeline / solo at w=1, 4, 10 |
|---|---|---|
| majority vote | +15.4 [+8.1, +22.7] | 1.88, 1.75, 1.73 |
| one call | +26.8 [+20.5, +32.7] | 3.59, 2.19, 1.90 |
| 3-order vote | +22.4 [+15.6, +29.0] | 7.00, 3.05, 2.25 |
| listwise posterior | +15.2 [+7.7, +23.0] | 7.00, 3.05, 2.25 |
| duel posterior | +9.9 [+3.3, +16.8] | 5.40, 2.65, 2.09 |
| think one call | +1.9 [-3.0, +6.8] | 5.03, 3.10, 2.71 |

## By N (375 sets): duel posterior vs think solo

| N | sets | duel % | solo % | duel cost / solo cost at w=4 |
|---|---:|---:|---:|---:|
| 4 | 106 | 79.2 | 88.7 | 1.31 |
| 8 | 130 | 78.5 | 88.5 | 2.57 |
| 16 | 77 | 79.2 | 89.6 | 3.62 |
| 32 | 62 | 87.1 | 96.8 | 4.69 |
