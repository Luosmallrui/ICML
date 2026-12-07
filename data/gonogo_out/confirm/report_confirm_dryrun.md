# Queue 31: confirmation of the fused posterior (DRY RUN on the queue-26 pools: in-sample, not evidence)

Plan `out/confirm/confirm_plan.md`; frozen parameters sha256 `b32d8094900a02ebd4ddd407c092bd16e70c2b61b346e4fc8c414ba73d031997`. 480 sets scored by all 5 judges (qwen3-8b, qwen3-32b, gemma-3-12b, glm-4-9b, llama-3.1-8b; 328 problems; {'aime_old': 240, 'math_train': 240}). Differences in pp, mean over the five judges and the sets; 95% problem-bootstrap intervals (5,000 draws, seed 0, stratified by source); one-sided bootstrap p; Holm over H1-H5 at one-sided 0.025.

## Primary family

| | fused A − | null | estimate [95% CI] | p (one-sided) | Holm |
|---|---|---:|---|---:|---|
| H1 | majority voting | +0.0 | +3.84 [+1.40, +6.25] | 0.0006 | reject null |
| H2 | duel posterior | +0.0 | +2.63 [+0.82, +4.48] | 0.0010 | reject null |
| H3 | listwise posterior | +0.0 | +2.12 [-0.04, +4.32] | 0.0292 | not rejected |
| H4 | pointwise weighted vote (same judge) | +0.0 | +2.27 [+0.44, +4.12] | 0.0062 | reject null |
| H5 | PRM weighted vote (product) | -2.0 | +1.21 [-1.14, +3.58] | 0.0048 | reject null |

Secondary (outside the family): fused A − PRM weighted vote > 0: +1.21 [-1.14, +3.58], p = 0.1532.

## Gain over majority voting (mean over judges)

| rule | gain [95% CI] |
|---|---|
| majority voting | +0.00 [+0.00, +0.00] |
| duel posterior | +1.21 [-1.08, +3.50] |
| listwise posterior | +1.71 [+0.46, +3.01] |
| pointwise weighted vote (same judge) | +1.57 [-0.40, +3.57] |
| PRM weighted vote (product) | +2.63 [-0.48, +5.70] |
| PRM weighted vote (minimum step) | +3.88 [+1.71, +6.21] |
| ORM weighted vote | +3.26 [+1.51, +5.06] |
| fused A (n, D, Q, PRM) | +3.84 [+1.40, +6.25] |
| fused without the PRM (n, D, Q) | +2.05 [+0.34, +3.80] |

## Per judge: fused A − comparator (pooled over sources)

| judge | majority voting | duel posterior | listwise posterior | pointwise weighted vote (same judge) | PRM weighted vote (product) | PRM weighted vote (minimum step) | ORM weighted vote | fused without the PRM (n, D, Q) |
|---|---|---|---|---|---|---|---|---|
| qwen3-8b | +4.09 [+0.77, +7.30] | +1.46 [-0.83, +3.84] | +1.46 [-1.93, +4.84] | +0.73 [-2.25, +3.76] | +1.46 [-1.68, +4.57] | +0.21 [-3.46, +3.81] | +0.83 [-2.46, +4.02] | +0.62 [-1.29, +2.70] |
| qwen3-32b | +6.59 [+3.30, +9.84] | +2.92 [+0.40, +5.65] | +3.96 [+0.84, +7.06] | +1.04 [-1.67, +3.74] | +3.96 [+0.83, +7.22] | +2.71 [-0.84, +6.25] | +3.33 [+0.21, +6.41] | +1.67 [-0.41, +3.82] |
| gemma-3-12b | +2.84 [+0.12, +5.57] | +2.81 [+0.21, +5.29] | +4.79 [+1.87, +7.88] | +7.71 [+3.75, +11.78] | +0.21 [-2.46, +2.74] | -1.04 [-3.97, +1.72] | -0.42 [-3.30, +2.50] | +3.75 [+1.26, +6.29] |
| glm-4-9b | +2.63 [-0.04, +5.28] | +3.44 [+0.93, +6.03] | +2.08 [-0.62, +4.98] | +1.25 [-1.47, +4.06] | +0.00 [-2.72, +2.74] | -1.25 [-4.26, +1.70] | -0.62 [-3.26, +1.94] | +1.67 [-0.42, +3.83] |
| llama-3.1-8b | +3.05 [+0.17, +5.96] | +2.50 [-0.42, +5.58] | -1.67 [-4.91, +1.68] | +0.62 [-2.10, +3.38] | +0.42 [-2.32, +3.19] | -0.83 [-3.79, +2.07] | -0.21 [-3.09, +2.66] | +1.25 [-1.24, +3.81] |

Safety failures (fused A below voting, interval excludes 0): none.

## Judge × source cells: gain over voting (point); fused A best in 4 of 10

| cell | sets | majority voting | duel posterior | listwise posterior | pointwise weighted vote (same judge) | PRM weighted vote (product) | PRM weighted vote (minimum step) | ORM weighted vote | fused A (n, D, Q, PRM) | fused without the PRM (n, D, Q) | fused A best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen3-8b/aime_old | 240 | +0.0 | +3.8 | +2.1 | +6.0 | +3.3 | +5.4 | +5.2 | +7.5 | +4.6 | yes |
| qwen3-8b/math_train | 240 | +0.0 | +1.5 | +3.2 | +0.7 | +1.9 | +2.3 | +1.3 | +0.7 | +2.3 | no |
| qwen3-32b/aime_old | 240 | +0.0 | +5.4 | +4.6 | +9.2 | +3.3 | +5.4 | +5.2 | +10.4 | +7.1 | yes |
| qwen3-32b/math_train | 240 | +0.0 | +1.9 | +0.7 | +1.9 | +1.9 | +2.3 | +1.3 | +2.8 | +2.8 | yes |
| gemma-3-12b/aime_old | 240 | +0.0 | -2.7 | -3.8 | -2.9 | +3.3 | +5.4 | +5.2 | +2.9 | -2.9 | no |
| gemma-3-12b/math_train | 240 | +0.0 | +2.8 | -0.2 | -6.8 | +1.9 | +2.3 | +1.3 | +2.8 | +1.1 | yes |
| glm-4-9b/aime_old | 240 | +0.0 | -1.7 | +0.4 | +0.8 | +3.3 | +5.4 | +5.2 | +3.8 | +0.8 | no |
| glm-4-9b/math_train | 240 | +0.0 | +0.1 | +0.7 | +1.9 | +1.9 | +2.3 | +1.3 | +1.5 | +1.1 | no |
| llama-3.1-8b/aime_old | 240 | +0.0 | -0.4 | +6.2 | +2.9 | +3.3 | +5.4 | +5.2 | +4.2 | +1.7 | no |
| llama-3.1-8b/math_train | 240 | +0.0 | +1.5 | +3.2 | +1.9 | +1.9 | +2.3 | +1.3 | +1.9 | +1.9 | no |
