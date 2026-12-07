"""Offline checks added after a reviewer-style read of the method paper (exploratory, designed after every registered
test; existing files only; no registered result is changed). Writes out/review/report_review.md and review.json.

1. Duel minus listwise posterior, paired per set, with a 95% problem-bootstrap interval (5,000 draws, seed 0):
   on the calibration sets (E1 natural sets, N in {4, 8}) for the seven judges of paper_judges_numbers.py, and on the
   two new pools, pooled with a bootstrap stratified by pool, for the five judges that read them. The per-set
   accuracies are those of judges_analyze.per_set (cross-fitted within each source x N), so the gains reproduce
   paper_numbers.json; this is asserted.
2. Transfer without target labels: the duel posterior (tau2 = 0, as registered) and the listwise posterior on the new
   pools with every parameter (gamma, delta, sigma2; alpha, beta) fitted once on the judge's calibration sets and
   applied unchanged. Main rule: parameters per N, calibration sources pooled. Variant: per source x N, MATH-train
   taking the math500 parameters and AIME the comp ones.
3. Label-free EM on the new pools: e6_em.em with (delta, tau2, s2e) shared and gamma per pool x N, fitted on the new
   pools themselves without correctness labels (transductive), and scored with the closed-form posterior.
4. Fit of the registered predictions: Pearson r and mean absolute error of observed against predicted gain over the
   18 registered cells (ten of the first test, eight of the second) and over the ten duel-posterior cells.
5. Sequential decoding per set, a hardware-free latency proxy, on the 375 natural sets of compute_pareto.py: the
   candidates are sampled in parallel, so the pipeline waits for its longest candidate; every duel and listwise call
   decodes one token and the calls are independent; solving alone decodes its whole reasoning.

  python paper_review_checks.py --e1-data <snapshot>/gonogo/results
"""
import argparse
import collections
import json
from pathlib import Path

import numpy as np

import bayes_select as B
import e6_analyze as E6
import e6_em as EM
import judges_analyze as J
import paper_judges_numbers as P

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "review"
SNAP = Path(r"<snapshot>/gonogo")
DRAWS = 5000
POOL_OF = {"math_train": "math500", "aime_old": "comp"}       # source-matched variant of the transfer


# ---------------------------------------------------------------- data

def e1_data_of(tag, e1_data):
    """(sets, calls, duels) of one judge on the calibration sets, resolved as paper_judges_numbers.e1_block."""
    label, cand, files = P.E1_JUDGES[tag]
    sets = {s["set_id"]: s for s in B.load(e1_data / f"e1_sets_{cand}.jsonl")}
    sets = {k: s for k, s in sets.items() if s["N"] in J.E1_NS}
    if files is None:
        fd, fu = J.e1_files(tag, e1_data)
    else:
        fd = (e1_data / files[0]) if (e1_data / files[0]).exists() else HERE / "out" / files[0]
        fu = HERE / "out" / files[1]
    return sets, B.load_calls(fd), E6.load_duels(fu)


def pool_data_of(tag):
    sets = {s["set_id"]: s for s in B.load(J.OOS / f"sets_{J.MODEL}.jsonl")}
    fd, fu = J.oos_files(tag)
    return sets, B.load_calls(fd), E6.load_duels(fu)


def usable(sets, d, calls):
    """Sets that the registered analysis scores: duels present and three random-order calls."""
    return [s for s in sets.values() if s["set_id"] in d
            and sum(r["order_name"].startswith("r") for r in calls[s["set_id"]]) == 3]


# ---------------------------------------------------------------- bootstrap

def boot(recs, f, strata="pool", draws=DRAWS, seed=0):
    """Mean over sets of f(rec) and its 95% interval, resampling problems within each stratum."""
    v = np.array([f(r) for r in recs], float)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, r in enumerate(recs):
        groups[r[strata] if strata else "*"][r["pid"]].append(i)
    tabs = []
    for g in sorted(groups):
        pids = sorted(groups[g])
        tabs.append((np.array([v[groups[g][p]].sum() for p in pids]), np.array([len(groups[g][p]) for p in pids], float)))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        tot = cnt = 0.0
        for s, c in tabs:
            ix = rng.integers(0, len(s), len(s))
            tot += s[ix].sum()
            cnt += c[ix].sum()
        out.append(tot / cnt)
    lo, hi = np.percentile(out, [2.5, 97.5])
    return 100 * float(v.mean()), (100 * float(lo), 100 * float(hi))


# ---------------------------------------------------------------- 1. duel minus listwise

def paired(e1_data, num):
    res = {"calibration": {}, "pools": {}}
    for tag in P.E1_JUDGES:
        sets, calls, duels = e1_data_of(tag, e1_data)
        recs, _ = J.per_set(sets, calls, duels)
        R = list(recs.values())
        g, _ = boot(R, lambda r: r["duel posterior"] - r["m"], strata=None)
        assert abs(g - num["e1"][tag]["selectors"]["duel posterior"]["gain"]) < 1e-9, (tag, g)
        res["calibration"][tag] = boot(R, lambda r: r["duel posterior"] - r["listwise posterior"], strata=None)
    for tag in P.POOL_JUDGES:
        sets, calls, duels = pool_data_of(tag)
        recs, _ = J.per_set(sets, calls, duels)
        R = list(recs.values())
        g = 100 * np.mean([r["duel posterior"] - r["m"] for r in R])
        assert abs(g - num["pools"][tag]["pooled"]["selectors"]["duel posterior"]["gain"]) < 1e-9, (tag, g)
        res["pools"][tag] = boot(R, lambda r: r["duel posterior"] - r["listwise posterior"])
    return res


# ---------------------------------------------------------------- 2. transfer and 3. EM

def fit_params(train, d, calls, N):
    cor = lambda s, a: a in B.correct_keys(s)
    xs = np.array([cor(s, a) - cor(s, b) for s in train for (a, b) in d[s["set_id"]]], float)
    ys = np.array([v for s in train for v in d[s["set_id"]].values()], float)
    delta = float((xs * ys).sum() / max((xs ** 2).sum(), E6.EPS))
    sigma2 = float(np.mean((ys - delta * xs) ** 2))
    gamma = B.fit_prior(train, "linear")[0]
    tc = [(r, [s["cor"][str(k)] for k in r["order"]]) for s in train for r in calls[s["set_id"]]
          if r["order_name"].startswith("r")]
    alpha, beta = B.fit_channel(tc, N)
    return dict(delta=delta, sigma2=sigma2, gamma=gamma, alpha=alpha, beta=beta)


def score_set(s, d, calls, p):
    sid = s["set_id"]
    keys = list(B.counts(s))
    borda = {a: sum(v for (x, _), v in d[sid].items() if x == a) for a in keys}
    lin = B.prior_linear(s, p["gamma"])
    ev = [B.call_evidence(r, s, p["alpha"], p["beta"]) for r in calls[sid] if r["order_name"].startswith("r")]
    return (B.accuracy({a: lin[a] + p["delta"] / p["sigma2"] * borda[a] for a in keys}, s),
            B.accuracy(B.fused(lin, ev), s))


def transfer(e1_data):
    res = {}
    for tag in P.POOL_JUDGES:
        cs, cc, cdu = e1_data_of(tag, e1_data)
        _, cd, _, _ = E6.duel_table(cdu)
        ns, nc, ndu = pool_data_of(tag)
        _, nd, _, _ = E6.duel_table(ndu)
        cal = usable(cs, cd, cc)
        new = usable(ns, nd, nc)
        per_n = {N: fit_params([s for s in cal if s["N"] == N], cd, cc, N) for N in J.E1_NS}
        per_g = {(g, N): fit_params([s for s in cal if s["N"] == N and B.group(s) == g], cd, cc, N)
                 for g in ("math500", "comp") for N in J.E1_NS}
        recs = []
        for s in new:
            pool = B.group(s)
            m = B.accuracy(dict(B.counts(s)), s)
            duel, lst = score_set(s, nd, nc, per_n[s["N"]])
            duel_g, lst_g = score_set(s, nd, nc, per_g[POOL_OF[pool], s["N"]])
            recs.append(dict(pid=s["pid"], pool=pool, N=s["N"], m=m, duel=duel, lst=lst, duel_g=duel_g, lst_g=lst_g))
        # label-free EM on the new pools (shared duel parameters, gamma per pool x N)
        st = {}
        for s in new:
            st.setdefault((B.group(s), s["N"]), []).append((s, EM.stats(s, nd[s["set_id"]])))
        gam, th, ll = EM.em({g: [x[1] for x in v] for g, v in st.items()}, shared=True)
        delta, tau2, s2e = th["*"]
        em_acc = {}
        for g, v in st.items():
            for s, sv in v:
                sc = gam[g] * sv["n"] + delta * sv["b"] / (s2e + sv["K"] * tau2)
                em_acc[s["set_id"]] = B.accuracy(dict(zip(sv["keys"], sc)), s)
        for r, s in zip(recs, new):
            r["em"] = em_acc[s["set_id"]]
        out = {}
        for key in ("duel", "lst", "duel_g", "lst_g", "em"):
            out[key] = {"pooled": boot(recs, lambda r, k=key: r[k] - r["m"])}
            for pool in POOL_OF:
                sub = [r for r in recs if r["pool"] == pool]
                out[key][pool] = boot(sub, lambda r, k=key: r[k] - r["m"])
        out["n_sets"] = len(recs)
        out["em_params"] = dict(delta=float(delta), tau2=float(tau2), s2e=float(s2e),
                                gamma={f"{g[0]}-{g[1]}": float(v) for g, v in gam.items()})
        out["params_per_N"] = {N: dict(delta=p["delta"], sigma2=p["sigma2"], gamma=float(p["gamma"]))
                               for N, p in per_n.items()}
        res[tag] = out
    return res


# ---------------------------------------------------------------- 4. prediction fit, 5. sequential decoding

def prediction_fit():
    q = json.loads((J.OOS / "oos_results.json").read_text(encoding="utf-8"))["cells"]
    j = json.loads((J.OUT / "judges_results.json").read_text(encoding="utf-8"))["cells"]
    allc = q + [c for c in j if c["selector"] == "duel posterior"]
    duel = [c for c in allc if c["selector"] == "duel posterior"]
    out = {}
    for name, cs in (("all 18 cells", allc), ("10 duel-posterior cells", duel)):
        x = np.array([c["gain_hat"] for c in cs])
        y = np.array([c["gain"] for c in cs])
        out[name] = dict(n=len(cs), pearson=float(np.corrcoef(x, y)[0, 1]), mae=float(np.mean(np.abs(y - x))),
                         mean_D=float(np.mean(y - x)))
    return out


def sequential():
    rows = [r for r in json.loads((HERE / "out" / "compute" / "compute_rows.json").read_text(encoding="utf-8"))
            if r["solo"] is not None]
    sets = {s["set_id"]: s for s in B.load(SNAP / "results" / "e1_sets_qwen3-8b.jsonl")}
    ntok = {}
    for r in B.load(SNAP / "out" / "graded_qwen3-8b.jsonl"):
        ntok[r["pid"], r["k"]] = r["n_tokens"]
    longest = [max(ntok[sets[r["sid"]]["pid"], k] for k in sets[r["sid"]]["ks"]) for r in rows]
    solo = [r["solo"]["G"] for r in rows]
    return dict(n_sets=len(rows), longest_candidate_mean=float(np.mean(longest)),
                longest_candidate_median=float(np.median(longest)), solo_mean=float(np.mean(solo)),
                solo_median=float(np.median(solo)),
                ratio_mean=float(np.mean(solo) / np.mean(longest)))


# ---------------------------------------------------------------- report

def fmt(t):
    g, (lo, hi) = t
    return f"{g:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-data", type=Path, required=True)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    num = json.loads((J.OUT / "paper_numbers.json").read_text(encoding="utf-8"))
    pr = paired(args.e1_data, num)
    tr = transfer(args.e1_data)
    pf = prediction_fit()
    sq = sequential()
    lab = {t: v[0] for t, v in P.E1_JUDGES.items()}
    L = ["# Reviewer-style offline checks (exploratory)", "",
         "Generated by `paper_review_checks.py`. Designed after every registered test; existing files only. Intervals: "
         "95% problem bootstrap, 5,000 draws, seed 0 (stratified by pool on the new pools).", "",
         "## 1. Duel posterior minus listwise posterior (pp)", "",
         "| judge | calibration sets | new pools, pooled |", "|---|---|---|"]
    for t in P.E1_JUDGES:
        L.append(f"| {lab[t]} | {fmt(pr['calibration'][t])} | {fmt(pr['pools'][t]) if t in pr['pools'] else '—'} |")
    L += ["", "## 2–3. New pools without target labels: gain over majority voting (pp)", "",
          "Cross-fitted in-pool rows are the registered analysis (paper_numbers.json). Transfer: parameters fitted once on "
          "the judge's calibration sets. EM: shared duel parameters, γ per pool × N, no labels, fitted on the new pools.", "",
          "| judge | rule | pooled | MATH-train | AIME |", "|---|---|---|---|---|"]
    names = {"duel": "duel posterior, transferred (per N)", "duel_g": "duel posterior, transferred (source-matched)",
             "lst": "listwise posterior, transferred (per N)", "lst_g": "listwise posterior, transferred (source-matched)",
             "em": "duel posterior, label-free EM on the pool"}
    for t in P.POOL_JUDGES:
        po = num["pools"][t]
        L.append(f"| {lab[t]} | duel posterior, cross-fitted in pool (registered) | "
                 f"{po['pooled']['selectors']['duel posterior']['gain']:+.1f} | "
                 f"{po['math_train']['selectors']['duel posterior']['gain']:+.1f} | "
                 f"{po['aime_old']['selectors']['duel posterior']['gain']:+.1f} |")
        for k in ("duel", "duel_g", "em", "lst", "lst_g"):
            v = tr[t][k]
            L.append(f"| | {names[k]} | {fmt(v['pooled'])} | {fmt(v['math_train'])} | {fmt(v['aime_old'])} |")
    L += ["", "Transferred duel parameters per N (calibration sets): "
          + "; ".join(f"{lab[t]}: " + ", ".join(f"N={N} δ {p['delta']:.2f} σ² {p['sigma2']:.2f} γ {p['gamma']:.2f}"
                                                for N, p in tr[t]["params_per_N"].items()) for t in P.POOL_JUDGES), "",
          "## 4. Fit of the registered predictions", "", "| cells | n | Pearson r | MAE (pp) | mean D (pp) |",
          "|---|---:|---:|---:|---:|"]
    for k, v in pf.items():
        L.append(f"| {k} | {v['n']} | {v['pearson']:.2f} | {v['mae']:.1f} | {v['mean_D']:+.1f} |")
    L += ["", "## 5. Sequential decoding per set (latency proxy, 375 natural sets with a solo run)", "",
          f"Longest of the N candidates: mean {sq['longest_candidate_mean']:.0f}, median {sq['longest_candidate_median']:.0f} "
          f"tokens. Solving alone with reasoning: mean {sq['solo_mean']:.0f}, median {sq['solo_median']:.0f} tokens "
          f"({sq['ratio_mean']:.1f}× the longest candidate on average). Duel and listwise calls add one decoded token each, "
          "and the calls of a set are independent.", ""]
    text = "\n".join(L) + "\n"
    (OUT / "report_review.md").write_text(text, encoding="utf-8")
    (OUT / "review.json").write_text(json.dumps(dict(paired=pr, transfer=tr, prediction_fit=pf, sequential=sq),
                                                indent=1, default=float), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
