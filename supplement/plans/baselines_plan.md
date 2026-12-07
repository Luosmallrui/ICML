# Baselines requested in review (M1): plan, fixed before any baseline call

Written 2026-12-06 (CST), after every registered test of queues 26 and 29 had been run and reported. These runs are
post hoc additions requested by a reviewer-style check of the method paper; they change no registered result and
carry no verdict. The design below is fixed before any baseline score is computed; the readout checks (label mass)
may be looked at before the full runs, accuracies may not. Code: `baselines_run.py` (GPU), `baselines_api.py`
(DeepSeek), `baselines_analyze.py` (analysis), `run_queue30.sh`.

## Sets and units

The same sets as the registered analyses: the calibration sets (natural sets with N in {4, 8}: 263 sets of Qwen3-8B
candidates, 262 of Qwen3-4B candidates) and the 480 sets of the two new pools (queue 26). Every candidate is a unit
(not every answer), scored once per scorer; a set's cost is the sum over its N candidates. The analyses use exactly
the sets that the registered duel analysis scores (`judges_analyze.per_set`), with its 5-fold problem folds.

## Evidence per candidate

1. **Pointwise scoring by the same judge** (all seven judges; Qwen3-4B on its own sets, DeepSeek-V4.1-Flash on the
   calibration sets only, as for its duels). User turn, with the problem and the candidate as in the listwise prompt:

       Problem:
       {problem}

       Below is a candidate solution to this problem. It may be incorrect.

       Solution:
       {candidate}

       Is this solution correct? Reply with only Yes or No.

   The assistant turn is pre-filled with `Answer:` (after the template's reply separator, as in queue 29), reasoning
   off. The first generated token is read: P(Yes) and P(No) are the summed probabilities of the top-20 tokens whose
   stripped, lower-cased text is `yes` or `no`; the score is x = logit(P(Yes) / (P(Yes) + P(No))) (clipped at 1e-6).
   Readout gate: mean P(Yes) + P(No) >= 0.95 on a 16-call smoke run. The single permitted fix, if a judge fails the
   gate, is the pre-fill `Answer: ` with a trailing blank; a judge failing both is reported as unreadable.
2. **Trained reward models** (no judge): Qwen2.5-Math-PRM-7B, with the model card's recipe (system prompt
   "Please reason step by step, and put your final answer within \boxed{}.", steps split at blank lines and joined
   with `<extra_0>`, the positive-class probability at every step mark); the candidate's score is the product of its
   step probabilities (primary, as in the Qwen PRM paper), the minimum and the last step are descriptive.
   Skywork-Reward-V2-Llama-3.1-8B, scalar reward of (problem + the generation instruction, candidate) with its chat
   template. x = logit(product) for the PRM, x = reward for the ORM.
3. **Generator confidence** (no judge): under the candidate's own generator (Qwen3-8B or Qwen3-4B, the generation
   prompt re-built exactly, reasoning off), the mean token log-probability of the candidate and its self-certainty
   (Kang et al. 2025: the mean over tokens of KL(uniform || next-token distribution), over the full vocabulary).

## Selection rules per evidence

- **top-1**: the candidate with the highest x (ties at random, expected accuracy).
- **weighted vote**: answer score = sum of w over its candidates; w = P(Yes) (judge), the product (PRM),
  sigmoid(reward) (ORM), exp(mean log-probability), and for self-certainty the Borda weight (N - rank + 1)^0.5.
- **posterior** (the duel posterior's recipe with pointwise evidence): x_i = h + delta z_i + e_i, e_i ~ N(0, sigma^2),
  z_i = 1 if candidate i's answer is correct. gamma is fitted under the count prior alone (as registered for the duel
  posterior), h, delta, sigma^2 by least squares of x on z on the training folds, and
  score(a) = gamma n_a + (delta / sigma^2) sum_{i in a} (x_i - h - delta / 2). Cross-fitted with the folds of the
  registered analysis, per source and N.

Offline, from existing data (no new calls): random pick; shortest candidate (characters); a knockout tournament over
answers from the existing order-balanced duels (random bracket, the winner of each match is the sign of d_ab,
averaged over 200 brackets per set).

## Reported (descriptive, post hoc)

Accuracy and gain over voting with 95% problem-bootstrap intervals (5,000 draws, seed 0; stratified by pool on the
new pools); r, d, r/d on the calibration sets; the paired difference duel posterior minus pointwise posterior for
every judge, and duel posterior minus each reward-model rule; prompt tokens per set; and, for the new pools, the gain
predicted from each new rule's calibration r and d with the registered M of each pool, against the observed gain.

## Amendment 1 (2026-12-06, about 14:10 CST, before any baseline accuracy was computed)

The 16-call smoke of the first judge failed the readout gate: after the pre-fill `Answer:` Qwen3-8B began to state
the problem's answer (`$\boxed…`) in 3 of 16 calls, Yes/No mass 0.63, and 0.60 with `Answer: `. The queue was stopped.
A readout-only probe (Yes/No mass and greedy first tokens of four pre-fills on the first 16 candidates of each local
judge; no correctness was printed; log `logs/probe30.log`) gave mass 0.99–1.00 without a pre-fill for Qwen3-8B,
Qwen3-32B, Llama-3.1-8B and Gemma-3-12B. GLM-4-9B's first token was the newline that its template puts before a reply,
and Qwen3-4B opened 2 of 16 replies with the markdown bold marker `**` (mass 0.85). The readout is therefore, for every
judge: **no pre-fill**; the reply starts after the template's reply separator (as for the queue-29 pre-fills); P(Yes)
and P(No) at the first token, plus the path through a leading `**`, P(`**`) × P(Yes | `**`) from a second pass on the
prompt followed by `**` (likewise for No). DeepSeek is read the same way from its first two tokens at temperature 0.
The gate (mean mass ≥ 0.95 on 16 calls) is unchanged; a judge that fails it is reported as unreadable. Nothing else
changes.

What would change the paper (fixed now): if a judge's pointwise posterior is not below its duel posterior, the paper
says that duels add nothing over pointwise scoring for that judge; if a reward-model rule beats the duel posterior,
the paper says so in the main table and frames the duel posterior as the training-free option.

## Addendum 2 (2026-12-06, about 15:35 CST): fused posterior — exploratory, designed after seeing component results

Written after the pointwise results of five judges had been seen (Qwen3-8B, DeepSeek, Llama, GLM, Gemma; Qwen3-4B and
Qwen3-32B not yet analysed) and before any fused rule was computed. It is exploratory: its numbers on the calibration
sets and on the queue-26 pools are not evidence until confirmed on fresh problems.

Every order-free evidence of one judge enters one posterior over answers, each with a weight fitted on the training
folds (the registered folds, per source and N), so that an uninformative evidence gets a weight near zero:

- **fused, generative** (the registered recipe extended): score(a) = gamma n_a + (delta_d / sigma_d^2) sum_b d_ab
  + (delta_p / sigma_p^2) sum_{i in a} (x_i - h_p - delta_p / 2), each term fitted exactly as in its own posterior
  (duel and pointwise noise taken as independent).
- **fused, discriminative**: score(a) = t1 n_a + t2 sum_b d_ab + t3 sum_{i in a} q_i with q_i = P(Yes) / (P(Yes) + P(No)),
  (t1, t2, t3) by maximum likelihood of the correct answer under softmax_a(score) (ridge 1e-2), as the listwise
  channel is fitted.

Both are reported on the calibration sets and the new pools (cross-fitted as registered) and, for the new pools,
also transferred from the calibration sets (parameters per N, no new-pool labels). One of the two is chosen on the
calibration sets alone (higher mean gain over the seven judges) and is the only rule taken to a confirmation on fresh
problems, which needs its own registered plan.

Outcome (about 15:40 CST): fused, discriminative had the higher mean calibration gain over the seven judges (+4.0 pp
against +1.8 for the generative version), so the generative version is dropped.

## Addendum 3 (2026-12-06, about 16:15 CST): the PRM enters the fused posterior (user's request) — exploratory

Written after the PRM results had been seen and before any fused rule with the PRM was computed. The discriminative
fused posterior gets the PRM as a fourth evidence, in the same form as the pointwise one: Pi_a = sum over the answer's
candidates of the PRM score (product of step probabilities, its registered aggregation). Two feature sets are compared
on the calibration sets only (cross-fitted, registered folds):

- **A**: n_a, sum_b d_ab, Q_a (pointwise judge), Pi_a (PRM);
- **B**: A plus the listwise evidence L_a = sum over the three listwise calls of the call's closed-form evidence for
  the answer (eq. listwise, alpha and beta fitted on the training folds), which costs three more calls per set.

B is chosen only if its mean calibration gain over the seven judges exceeds A's by at least 1.0 pp; otherwise A. The
chosen rule is the one registered for the confirmation on fresh problems (`out/confirm/confirm_plan.md`).
