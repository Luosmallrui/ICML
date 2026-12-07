# Supplementary material

Anonymized for review. Absolute paths are replaced by `<repo>/`, `<snapshot>/` and `<server-home>/`;
no other content was changed.

* `plans/` - the registered plans, in the language in which they were written (Chinese):
  `run_designs_2026-11-27.md` (duel posterior on Qwen3-8B/4B, DeepSeek replication, Llama confirmation),
  `oos_plan.md` (first out-of-sample test), `judges_plan.md` (second test and the judges added later),
  `carrier_plan.md` (order-free word labels), `anchor_plan.md` (anchor masks),
  `headroom_plan.md` and `gated_plan.md` (selection with reasoning among thinking-mode candidates);
  `baselines_plan.md` (English) fixes the post hoc baselines of the appendix before any baseline score; its
  addenda 2 and 3 (fused posteriors) are exploratory. `confirm_plan.md` (English) is the registered confirmation of
  the fused posterior on fresh problems. Its header gives its time of writing as "about 17:00 CST"; that is a slip:
  the plan was fixed by 16:23 CST, and its digest was recorded in `frozen/confirm/frozen.sha256` before the first
  fresh candidate was generated (16:29 CST, same day).
* `reports/report_baselines.md` - every baseline cell with its 95% interval, including the columns that the
  appendix tables give without intervals. `reports/report_confirm.md` - the registered output of the confirmation
  (`confirm_analyze.py analyze`).
* `frozen/` - inputs frozen before the selectors ran on the new pools: the calibration rates and predictions of
  both tests, and `judges/frozen_phase1.sha256`, the SHA-256 manifest of the second test's calibration and
  predictions (5 files; the digests were verified against these files when the package was built);
  `confirm/frozen_params.json`, every parameter of the confirmation, and `confirm/frozen.sha256`, the digests of the
  plan, these parameters, the fresh problems and the code (14 files), recorded before generation; the
  digests of the plan and the parameters were verified when the package was built, and the code digests refer to the
  files before anonymization.
* `code/` - experiment and analysis scripts. Answer grading uses Math-Verify 0.8.0; judges run in vLLM.
  `paper_judges_numbers.py` and `paper_judges_tex.py` produce the main table, `oos_analyze.py` and
  `judges_analyze.py` the two prediction tests, `e6_analyze.py`, `e6_checks.py` and `e6_em.py` the duel posterior
  and its ablations, `selection_map.py` the fix/break accounting, `compute_pareto.py` the compute comparison, and
  `paper_review_checks.py` the post hoc checks of the appendix (transfer, EM on the new pools, duel minus listwise,
  prediction fit, latency); `baselines_run.py`, `baselines_api.py` and `baselines_analyze.py` the post hoc
  baselines, and `paper_baselines_tex.py` their appendix tables; `confirm_analyze.py` the confirmation (freeze,
  checks, registered analysis), `paper_confirm_numbers.py` its post hoc intervals and token counts, and
  `paper_confirm_tex.py` its tables.
* `MANIFEST.sha256` - SHA-256 of every file above.
