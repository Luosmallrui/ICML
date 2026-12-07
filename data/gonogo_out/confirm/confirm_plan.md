# Queue 31: confirmation of the fused posterior on fresh problems — plan, fixed before any fresh problem is generated

Written 2026-12-06 (CST, about 17:00). The rule under test was designed after the component results of the review
baselines had been seen (`out/baselines/baselines_plan.md`, addenda 2 and 3); its numbers on the calibration sets
and on the queue-26 pools are exploratory. This queue is its registered test on problems that no analysis has
touched. Everything below — problems, generation, sets, judge calls, the frozen parameters, the hypotheses, the
tests and what the paper says for each outcome — is fixed now. Code: `oos_data.py fresh`, `confirm_analyze.py`
(freeze / check / analyze), `run_queue31a.sh` (problems, candidates, sets; no judge call), `run_queue31b.sh` (judge
calls, reward models, the analysis). No GitHub push (standing instruction since 12-05): the record is this file, the
sha256 manifest `out/confirm/frozen.sha256` written by the first start of queue 31a, and the server logs.

## What is already known (exploratory, stated so that the outcome can be judged against it)

- Addendum 3 chose feature set A (counts, duels, pointwise, PRM) over B (A + listwise): mean calibration gain over
  voting of the seven judges +5.8 pp against +4.6 (fused without the PRM: +4.0).
- On the calibration sets (cross-fitted, small folds) fused A is **below** the PRM weighted vote alone for every judge
  on the Qwen3-8B sets (fused A +3.5 to +7.7 pp; PRM weighted vote +9.25).
- On the queue-26 pools, with weights fitted on the calibration sets (no pool labels), fused A gained +4.3 (Qwen3-8B),
  +6.0 (Qwen3-32B), +2.0 (Gemma), +2.6 (GLM), +2.8 (Llama) over voting; PRM weighted vote +2.6, PRM minimum-step vote
  +3.9. Mean over the five judges of fused A minus: voting +3.6, duel posterior +2.8, listwise posterior +2.3,
  pointwise weighted vote +2.0, PRM weighted vote +0.9, PRM minimum-step vote −0.3.
- Dry run of this plan's analysis on the queue-26 pools with the frozen parameters (in-sample, a code check):
  `out/confirm/report_confirm_dryrun.md`; fused A best in 4 of the 10 judge × source cells.

"Best in every scenario" is therefore not the expected outcome; the family below tests what the data so far support.

## Fresh problems

`python oos_data.py fresh` → `data/confirm_problems.json` (sha256 `8b9d8da1beed4df516afa4ff5999bda3ac7d20dadcc85afb87b39dbef5f4be99`):
the problems that follow queue 26's in the same order (duplicates of evaluation problems dropped with
`setsel_data.contaminated`, sort by pid, `random.Random(0)` shuffle; queue 26 kept the first 600 MATH-train and
400 AIME), minus any duplicate of a queue-26 problem under the same rule (114 MATH-train, 54 AIME). Every remaining
problem is taken: **2,249 MATH-train (levels 3–5) and 431 AIME (1983–2023)**.

## Candidates and sets (queue 31a, no judge call)

Exactly as queue 26: Qwen3-8B, reasoning off, `gen_candidates.py --n_comp 32` (8 screening samples, up to 32 for a
problem not all correct), max tokens 2,048 (MATH-train) / 4,096 (AIME), temperature 0.7, top-p 0.8, top-k 20;
`grade_candidates.py`; `e1_sets.py --K 3 --cyc_sets 0 --plan
math_train:4:2000:1,math_train:8:2000:1,aime_old:4:2000:1,aime_old:8:2000:1` (one set per problem and N, containing a
correct and a wrong final answer; the caps do not bind). Expected from queue 26's yield (28% and 55% of problems with
mixed answers): about 620 MATH-train and 240 AIME problems, about 1,700 sets.

## Judge calls and scores (queue 31b)

Five local judges, the ones of queue 29: Qwen3-8B, Qwen3-32B, Gemma-3-12B, GLM-4-9B, Llama-3.1-8B. For each, on
every set, with the settings each judge used on the queue-26 pools: three random-order listwise calls (`e1_run.py
--mode direct --orders r`, pre-fill `A` as in queue 29, Qwen3-8B as in queue 26), order-balanced
answer duels (`e6_run.py`), and pointwise scoring of every candidate (`baselines_run.py pointwise`, amendment 1 of
the baselines plan: no pre-fill, the `**` path). Per candidate: Qwen2.5-Math-PRM-7B (product, minimum, last step)
and Skywork-Reward-V2-Llama-3.1-8B. Smoke gates as in queues 29/30 (listwise and duels: all read, mass ≥ 0.9;
pointwise: mean mass ≥ 0.95 on 16 calls). A judge that fails a gate is dropped and reported; the estimands are then
over the remaining judges. DeepSeek (paid API; its pointwise vote is far below voting) and Qwen3-4B (another
generator) are not run.

## The rule under test and the comparators (all parameters frozen now)

**Fused A**: for each answer a of a set, score(a) = t1 n_a + t2 Σ_b d_ab + t3 Q_a + t4 Π_a, the answer with the
highest score is selected (ties: expected accuracy). n_a = candidates with answer a; d_ab = ½(logit p_ab − logit p_ba)
from the order-balanced duel; Q_a = Σ over the answer's candidates of q_i = P(Yes) / (P(Yes) + P(No)) of the judge's
pointwise call; Π_a = Σ over the answer's candidates of the PRM product. t is fitted per judge and N ∈ {4, 8} by the
conditional logit of addendum 2 (ridge 1e-2) on **every labelled set of that judge with Qwen3-8B candidates**: the
registered usable calibration sets (MATH500, competition) and the queue-26 pools (MATH-train, AIME), sources pooled
(373 sets for N = 4, 370 for N = 8). Fitted comparators use the same sets: the duel posterior (γ, δ, σ² as
registered) and the listwise posterior (γ, α, β per N, three calls). Parameter-free comparators: majority voting,
the pointwise weighted vote of the same judge, the PRM weighted vote (product). Descriptive only: PRM minimum-step
vote, ORM weighted vote, fused without the PRM.

`python confirm_analyze.py freeze` wrote `out/confirm/frozen_params.json`, sha256
`b32d8094900a02ebd4ddd407c092bd16e70c2b61b346e4fc8c414ba73d031997` (it refuses to overwrite). Queue 31a records this
plan's and that file's sha256 in `out/confirm/frozen.sha256` before generating, and both queues refuse to run if
either differs.

## Estimand and tests

A set enters if every judge scored it (duels, three listwise calls, all pointwise, PRM and ORM scores). For each set
and rule the accuracy is averaged over the five judges (judge-free rules are the same for every judge); the estimand
of a comparison is the mean over sets of fused A minus the comparator, in pp. 95% intervals and one-sided p-values from
a problem bootstrap (5,000 draws, seed 0, stratified by source; p = (1 + #draws ≤ null) / 5,001), as
`paper_review_checks.boot`.

Primary family, Holm step-down at one-sided α = 0.025:

| | claim | null |
|---|---|---|
| H1 | fused A beats majority voting | ≤ 0 |
| H2 | fused A beats the duel posterior | ≤ 0 |
| H3 | fused A beats the listwise posterior | ≤ 0 |
| H4 | fused A beats the pointwise weighted vote of the same judge | ≤ 0 |
| H5 | fused A is not worse than the PRM weighted vote by more than 2 pp (non-inferiority) | ≤ −2 |

Secondary, outside the family: fused A beats the PRM weighted vote (null ≤ 0), reported with its interval.
Descriptive: gain over voting of every rule; per judge (sources pooled) fused A minus each comparator with intervals;
per judge × source cell (10 cells) every rule's gain and whether fused A's point estimate is at least every other
rule's; safety: a judge whose fused A minus voting interval lies below 0.

**Power** (effects and standard errors of the queue-26 pools, transferred fit, scaled to 1,700 sets; the effects are
likely optimistic because the rule was designed after those pools' component results): H1, H2 > 0.99; H3 ≈ 0.9;
H4 ≈ 0.85; H5 ≈ 0.98; secondary superiority over the PRM vote ≈ 0.25 (expected +0.9 pp, standard error ≈ 0.66).

## What the paper says (fixed now)

- H1–H4 rejected: the paper presents fused A as the recommended selector when a math PRM is available (with its cost:
  duels, N pointwise calls, N PRM passes), and the duel posterior as the training-free part; it states that fused A is
  no longer training-free.
- H5 rejected and the secondary test not: "within 2 pp of the PRM vote alone", never "beats the PRM".
- The secondary test rejected: "beats the PRM vote" (pooled over judges), with the per-judge intervals.
- H5 not rejected: the paper says that the PRM alone selects as well as or better than every judge-based rule on these
  problems, and frames the duel and fused posteriors as the judge-based options.
- Any of H2–H4 not rejected: no claim that fused A improves on that comparator.
- "Best in every scenario" is written only if fused A's point estimate is at least every other rule's in all 10
  cells and no per-judge interval against a primary comparator lies below 0; otherwise the paper reports the count.
- Every number is reported, whatever it is (main text if H1–H4 hold, appendix otherwise).

## Cost and schedule (one GPU, after queue 30)

Generation and grading ≈ 8 h (queue 26: 68 min per 600 MATH-train, 3.4 h per 400 AIME problems); listwise calls and
duels ≈ 14–18 h for the five judges (queue 29: 4.9 h per 480 sets, about a third AIME); pointwise ≈ 3 h; PRM and ORM
≈ 1 h. About 26–30 h in total. No API cost.
