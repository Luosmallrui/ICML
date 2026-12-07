# Queue 31: confirmation of the fused posterior

Plan `out/confirm/confirm_plan.md`; frozen parameters sha256 `b32d8094900a02ebd4ddd407c092bd16e70c2b61b346e4fc8c414ba73d031997`. 1585 sets scored by all 5 judges (qwen3-8b, qwen3-32b, gemma-3-12b, glm-4-9b, llama-3.1-8b; 819 problems; {'aime_old': 492, 'math_train': 1093}). Differences in pp, mean over the five judges and the sets; 95% problem-bootstrap intervals (5,000 draws, seed 0, stratified by source); one-sided bootstrap p; Holm over H1-H5 at one-sided 0.025.

## Primary family

| | fused A − | null | estimate [95% CI] | p (one-sided) | Holm |
|---|---|---:|---|---:|---|
| H1 | majority voting | +0.0 | +5.43 [+3.90, +7.05] | 0.0002 | reject null |
| H2 | duel posterior | +0.0 | +4.43 [+3.41, +5.52] | 0.0002 | reject null |
| H3 | listwise posterior | +0.0 | +3.92 [+2.59, +5.36] | 0.0002 | reject null |
| H4 | pointwise weighted vote (same judge) | +0.0 | +3.34 [+2.23, +4.49] | 0.0002 | reject null |
| H5 | PRM weighted vote (product) | -2.0 | +0.13 [-1.08, +1.34] | 0.0004 | reject null |

Secondary (outside the family): fused A − PRM weighted vote > 0: +0.13 [-1.08, +1.34], p = 0.4037.

## Gain over majority voting (mean over judges)

| rule | gain [95% CI] |
|---|---|
| majority voting | +0.00 [+0.00, +0.00] |
| duel posterior | +1.00 [-0.30, +2.30] |
| listwise posterior | +1.51 [+0.77, +2.23] |
| pointwise weighted vote (same judge) | +2.10 [+0.96, +3.28] |
| PRM weighted vote (product) | +5.31 [+3.48, +7.09] |
| PRM weighted vote (minimum step) | +4.42 [+2.92, +5.93] |
| ORM weighted vote | +3.25 [+2.21, +4.33] |
| fused A (n, D, Q, PRM) | +5.43 [+3.90, +7.05] |
| fused without the PRM (n, D, Q) | +3.00 [+1.97, +4.04] |

## Per judge: fused A − comparator (pooled over sources)

| judge | majority voting | duel posterior | listwise posterior | pointwise weighted vote (same judge) | PRM weighted vote (product) | PRM weighted vote (minimum step) | ORM weighted vote | fused without the PRM (n, D, Q) |
|---|---|---|---|---|---|---|---|---|
| qwen3-8b | +5.88 [+3.84, +7.94] | +3.09 [+1.50, +4.68] | +3.41 [+1.51, +5.37] | +2.20 [+0.54, +3.90] | +0.57 [-1.13, +2.28] | +1.45 [-0.50, +3.40] | +2.63 [+0.66, +4.61] | +1.77 [+0.50, +3.02] |
| qwen3-32b | +7.45 [+5.41, +9.60] | +3.72 [+2.34, +5.11] | +3.41 [+1.57, +5.27] | +2.15 [+0.69, +3.69] | +2.15 [+0.44, +3.95] | +3.03 [+1.14, +5.01] | +4.20 [+2.22, +6.26] | +1.26 [+0.19, +2.33] |
| gemma-3-12b | +3.54 [+1.94, +5.24] | +4.86 [+3.39, +6.40] | +4.35 [+2.53, +6.17] | +5.36 [+3.03, +7.63] | -1.77 [-3.25, -0.25] | -0.88 [-2.41, +0.69] | +0.29 [-1.42, +2.10] | +3.22 [+1.76, +4.75] |
| glm-4-9b | +4.74 [+3.09, +6.43] | +5.84 [+4.26, +7.50] | +3.79 [+2.02, +5.56] | +3.47 [+1.77, +5.25] | -0.57 [-1.84, +0.76] | +0.32 [-1.12, +1.77] | +1.49 [-0.21, +3.17] | +3.03 [+1.57, +4.57] |
| llama-3.1-8b | +5.56 [+3.86, +7.33] | +4.64 [+3.10, +6.20] | +4.67 [+2.90, +6.52] | +3.50 [+1.82, +5.24] | +0.25 [-1.26, +1.81] | +1.14 [-0.44, +2.75] | +2.31 [+0.61, +4.09] | +2.90 [+1.45, +4.43] |

Safety failures (fused A below voting, interval excludes 0): none.

## Judge × source cells: gain over voting (point); fused A best in 5 of 10

| cell | sets | majority voting | duel posterior | listwise posterior | pointwise weighted vote (same judge) | PRM weighted vote (product) | PRM weighted vote (minimum step) | ORM weighted vote | fused A (n, D, Q, PRM) | fused without the PRM (n, D, Q) | fused A best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| qwen3-8b/aime_old | 492 | +0.0 | +3.3 | +2.4 | +4.9 | +4.1 | +3.7 | +5.1 | +5.3 | +4.7 | yes |
| qwen3-8b/math_train | 1093 | +0.0 | +2.6 | +2.5 | +3.1 | +5.9 | +4.8 | +2.4 | +6.1 | +3.9 | yes |
| qwen3-32b/aime_old | 492 | +0.0 | +4.5 | +6.5 | +6.3 | +4.1 | +3.7 | +5.1 | +6.9 | +5.9 | yes |
| qwen3-32b/math_train | 1093 | +0.0 | +3.4 | +2.9 | +4.9 | +5.9 | +4.8 | +2.4 | +7.7 | +6.3 | yes |
| gemma-3-12b/aime_old | 492 | +0.0 | -2.4 | -2.4 | -4.1 | +4.1 | +3.7 | +5.1 | +0.8 | -1.0 | no |
| gemma-3-12b/math_train | 1093 | +0.0 | -0.8 | -0.1 | -0.8 | +5.9 | +4.8 | +2.4 | +4.8 | +0.9 | no |
| glm-4-9b/aime_old | 492 | +0.0 | -2.2 | +0.4 | +2.7 | +4.1 | +3.7 | +5.1 | +4.3 | +1.6 | no |
| glm-4-9b/math_train | 1093 | +0.0 | -0.6 | +1.2 | +0.6 | +5.9 | +4.8 | +2.4 | +4.9 | +1.7 | no |
| llama-3.1-8b/aime_old | 492 | +0.0 | +0.6 | +0.6 | +1.4 | +4.1 | +3.7 | +5.1 | +3.9 | +2.4 | no |
| llama-3.1-8b/math_train | 1093 | +0.0 | +1.1 | +1.0 | +2.3 | +5.9 | +4.8 | +2.4 | +6.3 | +2.8 | yes |
