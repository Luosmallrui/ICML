"""Analysis of the review baselines (out/baselines/baselines_plan.md; post hoc, descriptive, no verdict).

Per-candidate scores come from baselines_run.py / baselines_api.py. On exactly the sets that the registered duel
analysis scores (judges_analyze.per_set, with its 5-fold problem folds per source x N), every evidence gets three rules:
top-1 candidate, weighted vote, and the posterior gamma n_a + delta / sigma^2 sum_{i in a} (x_i - h - delta / 2) with
gamma fitted under the count prior alone and (h, delta, sigma^2) by least squares of x on correctness, both on the
training folds. Offline rules: random pick, shortest candidate, knockout tournament over answers from the existing
duels (count-free, 200 random brackets per set, seed 0). Intervals: 95% problem bootstrap, 5,000 draws, seed 0
(stratified by pool on the new pools), as paper_review_checks.boot.

  PYTHONUTF8=1 python baselines_analyze.py --e1-data <snapshot>/gonogo/results
writes out/baselines/report_baselines.md and baselines.json.
"""
import argparse
import collections
import json
import math
from pathlib import Path

import numpy as np

import bayes_select as B
import e6_analyze as E6
import judges_analyze as J
import oos_analyze as O
import paper_judges_numbers as P
import paper_review_checks as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "baselines"
DUEL = "duel posterior"
PRM, ORM = "qwen2.5-math-prm-7b", "skywork-reward-v2-llama-3.1-8b"


def clip_logit(q):
    q = min(max(q, 1e-6), 1 - 1e-6)
    return math.log(q / (1 - q))


# evidence name -> (label, file stem given (judge tag, candidate generator), x, w); w None = Borda weights on x
EVIDENCE = {
    "pw": ("pointwise, same judge", lambda j, g: f"pw_{j}", lambda r: r["x"],
           lambda r: r["p_yes"] / max(r["p_yes"] + r["p_no"], 1e-12)),
    "prm": ("Qwen2.5-Math-PRM-7B (product)", lambda j, g: f"prm_{PRM}", lambda r: r["x"], lambda r: r["prod"]),
    "prm-min": ("PRM (minimum step)", lambda j, g: f"prm_{PRM}", lambda r: clip_logit(r["min"]), lambda r: r["min"]),
    "prm-last": ("PRM (last step)", lambda j, g: f"prm_{PRM}", lambda r: clip_logit(r["last"]), lambda r: r["last"]),
    "orm": ("Skywork-Reward-V2-Llama-3.1-8B", lambda j, g: f"orm_{ORM}", lambda r: r["x"],
            lambda r: 1 / (1 + math.exp(-r["x"]))),
    "conf": ("generator mean log-probability", lambda j, g: f"conf_{g}", lambda r: r["mean_logprob"],
             lambda r: math.exp(r["mean_logprob"])),
    "sc": ("generator self-certainty", lambda j, g: f"conf_{g}", lambda r: r["self_certainty"], None),
}
RULES = {"pw": ("top1", "wvote", "post"), "prm": ("top1", "wvote", "post"), "prm-min": ("top1", "wvote"),
         "prm-last": ("top1", "wvote"), "orm": ("top1", "wvote", "post"), "conf": ("top1", "wvote", "post"),
         "sc": ("top1", "wvote", "post")}
RULE_NAME = {"top1": "top-1", "wvote": "weighted vote", "post": "posterior"}
OFFLINE = ("random", "shortest", "knockout")


def load_evidence(judge, gen, pool, out=OUT):
    """name -> {(pid, k): (x, w, n_prompt, n_tokens)} for every evidence whose file exists; and the missing files."""
    ev, missing = {}, []
    for name, (_, stem, xf, wf) in EVIDENCE.items():
        f = out / f"{stem(judge, gen)}_{pool}.jsonl"
        if not f.exists():
            missing.append(f.name)
            continue
        rows = {}
        for r in B.load(f):
            if "error" in r:
                continue
            rows[r["pid"], r["k"]] = (float(xf(r)), None if wf is None else float(wf(r)), r.get("n_prompt", 0),
                                      r.get("n_tokens"))
        ev[name] = rows
    return ev, sorted(set(missing))


def ks_of(s):
    return sorted(int(k) for k in s["key"])


def fit_post(train, e):
    X = np.array([e[s["pid"], k][0] for s in train for k in ks_of(s)], float)
    Z = np.array([float(s["cor"][str(k)]) for s in train for k in ks_of(s)])
    h = float(X[Z == 0].mean())
    delta = float(X[Z == 1].mean()) - h
    s2 = float(np.mean((X - h - delta * Z) ** 2))
    return h, delta, max(s2, 1e-9)


def rule_acc(s, e, rule, gamma=None, prm=None):
    ks = ks_of(s)
    xs = {k: e[s["pid"], k][0] for k in ks}
    if rule == "top1":
        top = max(xs.values())
        return float(np.mean([s["cor"][str(k)] for k in ks if xs[k] >= top - 1e-12]))
    score = collections.defaultdict(float)
    if rule == "wvote":
        ws = {k: e[s["pid"], k][1] for k in ks}
        if ws[ks[0]] is None:   # Borda weights (N - rank + 1)^0.5, rank 1 = highest x; ties share the mean weight
            N = len(ks)
            order = sorted(ks, key=lambda k: -xs[k])
            wt = {}
            for v in sorted(set(xs.values()), reverse=True):
                tied = [i for i, k in enumerate(order) if xs[k] == v]
                w = float(np.mean([(N - i) ** 0.5 for i in tied]))
                for i in tied:
                    wt[order[i]] = w
            ws = wt
        for k in ks:
            score[s["key"][str(k)]] += ws[k]
        for a in B.counts(s):
            score[a] += 0.0
        return B.accuracy(dict(score), s)
    h, delta, s2 = prm
    for a, n in B.counts(s).items():
        score[a] = gamma * n
    for k in ks:
        score[s["key"][str(k)]] += delta / s2 * (xs[k] - h - delta / 2)
    return B.accuracy(dict(score), s)


def knockout(s, dd, rng, reps=200):
    keys = sorted({str(v) for v in s["key"].values()})
    back = {str(v): v for v in s["key"].values()}
    cor = B.correct_keys(s)
    wins = 0
    for _ in range(reps):
        alive = [keys[i] for i in rng.permutation(len(keys))]
        while len(alive) > 1:
            nxt = [alive.pop()] if len(alive) % 2 else []
            for a, b in zip(alive[::2], alive[1::2]):
                v = dd.get((back[a], back[b]))
                nxt.append((a if rng.random() < 0.5 else b) if not v else (a if v > 0 else b))
            alive = nxt
        wins += back[alive[0]] in cor
    return wins / reps


# discriminative fused posteriors: feature columns of each (addendum 2: disc; addendum 3: A, B)
FEATS = {"disc": ("n", "D", "Q"), "A": ("n", "D", "Q", "P"), "B": ("n", "D", "Q", "P", "L")}
T0 = {"n": 1.0, "D": 0.5, "Q": 0.5, "P": 0.5, "L": 0.5}   # L-BFGS-B start (the objective is convex)


def list_calls(calls, s):
    return [r for r in calls[s["set_id"]] if r["order_name"].startswith("r")]


def fit_chan(train, calls):
    """Listwise channel (alpha, beta) on the training sets of one N, as bayes_select.listwise_per_set fits it."""
    tc = [(r, [s["cor"][str(k)] for k in r["order"]]) for s in train for r in list_calls(calls, s)]
    return B.fit_channel(tc, train[0]["N"])


def answer_feats(s, dd, ev, chan=None, calls=None):
    """Per answer: n_a; D = sum_b d_ab; Q = sum of pointwise q; P = sum of PRM products; L = sum over the three
    listwise calls of the closed-form call evidence (channel chan); x = list of pointwise x (generative rule)."""
    F = {a: dict(n=float(n), D=0.0, Q=0.0, P=0.0, L=0.0, x=[]) for a, n in B.counts(s).items()}
    for (a, _), v in dd.items():
        F[a]["D"] += v
    for k in ks_of(s):
        a = s["key"][str(k)]
        if "pw" in ev:
            x, q = ev["pw"][s["pid"], k][:2]
            F[a]["Q"] += q
            F[a]["x"].append(x)
        if "prm" in ev:
            F[a]["P"] += ev["prm"][s["pid"], k][1]
    if chan is not None:
        for r in list_calls(calls, s):
            for a, v in B.call_evidence(r, s, *chan).items():
                F[a]["L"] += v
    return F


def fit_disc(feats, sets, cols, ridge=1e-2):
    """Conditional logit of the correct answer(s) under softmax_a(t . f_a), ridge on t."""
    data = []
    for s in sets:
        F = feats[s["set_id"]]
        keys = list(F)
        data.append((np.array([[F[a][c] for c in cols] for a in keys], float),
                     np.array([a in B.correct_keys(s) for a in keys])))

    def nll(t):
        tot, g = ridge * (t ** 2).sum(), 2 * ridge * t
        for X, m in data:
            u = X @ t
            p = np.exp(u - u.max())
            p /= p.sum()
            pc = p * m
            tot -= np.log(pc.sum())
            g = g - (pc / pc.sum() - p) @ X
        return tot, g

    from scipy.optimize import minimize
    return minimize(nll, np.array([T0[c] for c in cols]), jac=True, method="L-BFGS-B").x


def fit_fused(train, d, ev, gamma, calls=None):
    """Addendum 2: generative weights (duel OLS + pointwise OLS, gamma from the count prior); discriminative weights
    for every feature set of FEATS whose evidence is present (addendum 3: P needs the PRM, L the listwise calls)."""
    e = ev["pw"]
    cor = lambda s, a: a in B.correct_keys(s)
    xs = np.array([cor(s, a) - cor(s, b) for s in train for (a, b) in d[s["set_id"]]], float)
    ys = np.array([v for s in train for v in d[s["set_id"]].values()], float)
    dd_ = float((xs * ys).sum() / max((xs ** 2).sum(), E6.EPS))
    s2d = float(np.mean((ys - dd_ * xs) ** 2))
    h, dp, s2p = fit_post(train, e)
    chan = fit_chan(train, calls) if calls is not None else None
    feats = {s["set_id"]: answer_feats(s, d[s["set_id"]], ev, chan, calls) for s in train}
    t = {name: fit_disc(feats, train, cols) for name, cols in FEATS.items() if usable_cols(cols, ev, chan)}
    return dict(gamma=gamma, wd=dd_ / s2d, h=h, dp=dp, s2p=s2p, t=t, chan=chan)


def usable_cols(cols, ev, chan):
    return ("P" not in cols or "prm" in ev) and ("L" not in cols or chan is not None)


def fused_acc(s, dd, ev, p, calls=None):
    """name -> accuracy: 'gen' and every fitted discriminative feature set."""
    F = answer_feats(s, dd, ev, p["chan"], calls)
    out = {"gen": B.accuracy({a: p["gamma"] * f["n"] + p["wd"] * f["D"] + p["dp"] / p["s2p"]
                              * sum(x - p["h"] - p["dp"] / 2 for x in f["x"]) for a, f in F.items()}, s)}
    for name, t in p["t"].items():
        out[name] = B.accuracy({a: float(np.dot(t, [f[c] for c in FEATS[name]])) for a, f in F.items()}, s)
    return out


def transfer_params(sets, calls, duels, ev):
    """Fused parameters per N fitted on all usable calibration sets of a judge (sources pooled), for the new pools."""
    _, d, _, _ = E6.duel_table(duels)
    usable = R.usable(sets, d, calls)
    out = {}
    for N in sorted({s["N"] for s in usable}):
        S = [s for s in usable if s["N"] == N]
        out[N] = fit_fused(S, d, ev, B.fit_prior(S, "linear")[0], calls)
    return out


def judge_recs(sets, calls, duels, ev, transfer=None, weights=None):
    """judges_analyze.per_set records plus every baseline column, cross-fitted with the registered folds.
    weights, if a list, receives (source, N, fold, {feature set: t}) of every fold's discriminative fit."""
    recs, _ = J.per_set(sets, calls, duels)
    _, d, _, tokens = E6.duel_table(duels)
    usable = R.usable(sets, d, calls)
    rng = np.random.default_rng(0)
    covered = set()
    for g, N in sorted({(B.group(s), s["N"]) for s in usable}):
        S = [s for s in usable if B.group(s) == g and s["N"] == N]
        if len({s["pid"] for s in S}) < 5:
            continue
        fold = B.fold_of(S)
        for f in range(5):
            train = [s for s in S if fold[s["pid"]] != f]
            test = [s for s in S if fold[s["pid"]] == f]
            gamma = B.fit_prior(train, "linear")[0]
            prm = {n: fit_post(train, e) for n, e in ev.items() if "post" in RULES[n]}
            fz = fit_fused(train, d, ev, gamma, calls) if "pw" in ev else None
            if fz and weights is not None:
                weights.append((g, N, f, {k: [float(x) for x in v] for k, v in fz["t"].items()}))
            for s in test:
                rec = recs[s["set_id"]]
                covered.add(s["set_id"])
                for n, e in ev.items():
                    for rule in RULES[n]:
                        rec[f"{n}:{rule}"] = rule_acc(s, e, rule, gamma, prm.get(n))
                if fz:
                    for k, v in fused_acc(s, d[s["set_id"]], ev, fz, calls).items():
                        rec[f"fused:{k}"] = v
                    if transfer and s["N"] in transfer:
                        for k, v in fused_acc(s, d[s["set_id"]], ev, transfer[s["N"]], calls).items():
                            rec[f"fused:{k}-xfer"] = v
                rec["random"] = float(np.mean([s["cor"][str(k)] for k in ks_of(s)]))
                if "conf" in ev:
                    rec["shortest"] = rule_acc(s, {key: (-v[3], None) for key, v in ev["conf"].items()}, "top1")
                rec["knockout"] = knockout(s, d[s["set_id"]], rng)
                rec["tok:duels"] = tokens[s["set_id"]]
                rec["tok:list3"] = sum(r["n_prompt"] for r in calls[s["set_id"]] if r["order_name"].startswith("r"))
                if "pw" in ev:
                    rec["tok:pw"] = sum(ev["pw"][s["pid"], k][2] for k in ks_of(s))
    assert covered == set(recs), (len(covered), len(recs))
    return recs


def selectors(recs):
    first = next(iter(recs.values()))
    return [k for k in first if ":" in k and not k.startswith("tok:")] + [k for k in OFFLINE if k in first]


def rates(recs, names, draws=True):
    """r, d, r/d (point and 95% interval) of each name over a single pool of records (oos_analyze accounting)."""
    pool = J.Pool(list(recs.values()), names=names)
    pt = O.stats(*pool.sums())
    out = {k: dict(r=pt[k]["r"], d=pt[k]["d"], ratio=O.ratio(pt[k]["r"], pt[k]["d"])) for k in names}
    if draws:
        dr = {k: ([], []) for k in names}
        for (idx,) in O.boot_indices([len(pool.pids)]):
            st = O.stats(*pool.sums(idx))
            for k in names:
                dr[k][0].append(st[k]["r"])
                dr[k][1].append(st[k]["d"])
        for k in names:
            out[k]["ratio_ci"] = O.ci([O.ratio(a, b) for a, b in zip(*dr[k])])
    return out, 100 * pt["M"]


def block(recs, strata):
    R_ = list(recs.values())
    names = selectors(recs) + [DUEL, "listwise posterior"]
    out = {"n_sets": len(R_), "majority": 100 * float(np.mean([r["m"] for r in R_])), "gain": {}, "minus_duel": {}}
    for k in names:
        out["gain"][k] = R.boot(R_, lambda r, k=k: r[k] - r["m"], strata=strata)
        if k != DUEL:
            out["minus_duel"][k] = R.boot(R_, lambda r, k=k: r[DUEL] - r[k], strata=strata)
    for t in ("tok:duels", "tok:list3", "tok:pw"):
        if t in R_[0]:
            out[t] = float(np.mean([r[t] for r in R_]))
    return out


def neg(v):
    g, (lo, hi) = v
    return -g, (-hi, -lo)


def fmt(v, digits=1):
    g, (lo, hi) = v
    dag = "†" if lo > 0 or hi < 0 else ""
    return f"{g:+.{digits}f}{dag} [{lo:+.{digits}f}, {hi:+.{digits}f}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1-data", type=Path, required=True)
    ap.add_argument("--no-rates", action="store_true", help="skip the bootstrap of r/d (faster)")
    ap.add_argument("--choose", action="store_true",
                    help="addendum 3 choice only: calibration point gains of the fused rules, no bootstrap, no pools")
    args = ap.parse_args()
    lab = {t: v[0] for t, v in P.E1_JUDGES.items()}
    res = {"calibration": {}, "pools": {}, "missing": {}, "rates": {}, "pred": {}, "weights": {}}
    pool_recs, xfer = {}, {}
    choose = {}
    for tag in P.E1_JUDGES:
        gen = P.E1_JUDGES[tag][1]
        pool = "e1q4" if gen == "qwen3-4b" else "e1"
        ev, miss = load_evidence(tag, gen, pool)
        res["missing"][f"{tag}/calibration"] = miss
        sets, calls, duels = R.e1_data_of(tag, args.e1_data)
        res["weights"][tag] = []
        recs = judge_recs(sets, calls, duels, ev, weights=res["weights"][tag])
        if args.choose:
            R_ = list(recs.values())
            choose[tag] = {k: 100 * float(np.mean([r[k] - r["m"] for r in R_]))
                           for k in (DUEL, "listwise posterior", "pw:wvote", "prm:wvote", "fused:disc", "fused:A",
                                     "fused:B") if k in R_[0]}
            print(tag, len(R_), {k: round(v, 2) for k, v in choose[tag].items()}, flush=True)
            continue
        if tag in P.POOL_JUDGES and "pw" in ev:
            xfer[tag] = transfer_params(sets, calls, duels, ev)
        res["calibration"][tag] = block(recs, None)
        if not args.no_rates:
            res["rates"][tag], _ = rates(recs, selectors(recs) + [DUEL])
        print(f"calibration {tag}: {len(recs)} sets; evidence {sorted(ev)}", flush=True)
    if args.choose:
        mean = {k: float(np.mean([c[k] for c in choose.values()])) for k in ("fused:disc", "fused:A", "fused:B")}
        pick = "B" if mean["fused:B"] - mean["fused:A"] >= 1.0 else "A"
        out = dict(per_judge=choose, mean=mean, chosen=pick, weights=res["weights"],
                   rule="B only if its mean calibration gain over the seven judges exceeds A's by >= 1.0 pp")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "addendum3_choice.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("mean gain over voting, 7 judges:", {k: round(v, 2) for k, v in mean.items()}, "-> chosen", pick)
        return
    M, _ = J.registered_m(J.OOS)
    for tag in P.POOL_JUDGES:
        ev, miss = load_evidence(tag, "qwen3-8b", "oos")
        res["missing"][f"{tag}/pools"] = miss
        sets, calls, duels = R.pool_data_of(tag)
        recs = judge_recs(sets, calls, duels, ev, xfer.get(tag))
        pool_recs[tag] = recs
        res["pools"][tag] = {"pooled": block(recs, "pool")}
        for p, _ in J.POOLS:
            sub = {k: v for k, v in recs.items() if v["pool"] == p}
            res["pools"][tag][p] = block(sub, None)
        # post hoc check of the criterion on the new rules: calibration r, d with each pool's registered M
        if tag in res["rates"]:
            res["pred"][tag] = {}
            for k, v in res["rates"][tag].items():
                if k in res["pools"][tag]["pooled"]["gain"]:
                    res["pred"][tag][k] = {p: dict(hat=O.gain_hat(M[p], v["r"], v["d"]),
                                                   obs=res["pools"][tag][p]["gain"][k][0]) for p, _ in J.POOLS}
        print(f"pools {tag}: {len(recs)} sets; evidence {sorted(ev)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_report(res, lab)


def write_report(res, lab):
    L = ["# Review baselines (M1): pointwise judges, reward models, generator confidence (post hoc)", "",
         "Generated by `baselines_analyze.py`; plan `baselines_plan.md` (amendment 1: no pre-fill). Gains over majority "
         "voting in pp with 95% problem-bootstrap intervals († excludes 0); same sets and folds as the registered "
         "analysis. 'duel − X': duel posterior minus X, paired by set.", ""]
    miss = {k: v for k, v in res["missing"].items() if v}
    if miss:
        L += ["Missing score files (rules left out): " + "; ".join(f"{k}: {', '.join(v)}" for k, v in miss.items()), ""]
    L += ["## Calibration sets: pointwise scoring by the same judge", "",
          "| judge | sets | voting | duel posterior | pw top-1 | pw weighted vote | pw posterior | duel − pw w. vote | "
          "duel − pw posterior | r/d pw w. vote | r/d pw post. | r/d duel | tokens/set pw / duels / 3 lists |",
          "|---|---:|---:|---|---|---|---|---|---|---|---|---|---|"]
    for t, b in res["calibration"].items():
        g = b["gain"]
        if "pw:post" not in g:
            continue
        rt = res["rates"].get(t, {})
        rd = (lambda k: f"{rt[k]['ratio']:.2f} [{rt[k]['ratio_ci'][0]:.2f}, {rt[k]['ratio_ci'][1]:.2f}]" if k in rt and
              "ratio_ci" in rt[k] else "")
        L.append(f"| {lab[t]} | {b['n_sets']} | {b['majority']:.1f} | {fmt(g[DUEL])} | {fmt(g['pw:top1'])} | "
                 f"{fmt(g['pw:wvote'])} | {fmt(g['pw:post'])} | {fmt(b['minus_duel']['pw:wvote'])} | "
                 f"{fmt(b['minus_duel']['pw:post'])} | {rd('pw:wvote')} | {rd('pw:post')} | "
                 f"{rd(DUEL)} | {b.get('tok:pw', 0):,.0f} / {b.get('tok:duels', 0):,.0f} / {b.get('tok:list3', 0):,.0f} |")
    L += ["", "## Calibration sets: judge-free scorers (gain over voting; duel − X for Qwen3-8B's duel posterior)", "",
          "| scorer | rule | Qwen3-8B sets | duel (Qwen3-8B) − X | Qwen3-4B sets | duel (Qwen3-4B) − X |",
          "|---|---|---|---|---|---|"]
    b8, b4 = res["calibration"]["qwen3-8b"], res["calibration"]["qwen3-4b"]
    for n, rules in RULES.items():
        if n == "pw":
            continue
        for rule in rules:
            k = f"{n}:{rule}"
            if k in b8["gain"]:
                L.append(f"| {EVIDENCE[n][0]} | {RULE_NAME[rule]} | {fmt(b8['gain'][k])} | {fmt(b8['minus_duel'][k])} | "
                         f"{fmt(b4['gain'][k]) if k in b4['gain'] else ''} | "
                         f"{fmt(b4['minus_duel'][k]) if k in b4['minus_duel'] else ''} |")
    for k in OFFLINE:
        if k in b8["gain"]:
            L.append(f"| {k} | | {fmt(b8['gain'][k])} | {fmt(b8['minus_duel'][k])} | {fmt(b4['gain'][k])} | "
                     f"{fmt(b4['minus_duel'][k])} |")
    L += ["", "## New pools (480 sets): gain over voting, pooled (MATH-train / AIME point estimates)", "",
          "| judge | rule | pooled | MATH-train | AIME | duel − X pooled | predicted from calibration r, d (MATH / AIME) |",
          "|---|---|---|---:|---:|---|---|"]
    for t, b in res["pools"].items():
        pb = b["pooled"]
        for k in [DUEL, "pw:top1", "pw:wvote", "pw:post"] + [k for k in pb["gain"] if not k.startswith("pw:")
                                                               and k not in (DUEL, "listwise posterior")] \
                + ["listwise posterior"]:
            if k not in pb["gain"] or (t != "qwen3-8b" and not (k.startswith("pw:") or k == DUEL)):
                continue
            pr = res["pred"].get(t, {}).get(k)
            ptxt = f"{pr['math_train']['hat']:+.1f} / {pr['aime_old']['hat']:+.1f}" if pr else ""
            L.append(f"| {lab[t] if k == DUEL else ''} | {k} | {fmt(pb['gain'][k])} | "
                     f"{b['math_train']['gain'][k][0]:+.1f} | {b['aime_old']['gain'][k][0]:+.1f} | "
                     f"{fmt(pb['minus_duel'][k]) if k in pb['minus_duel'] else ''} | {ptxt} |")
    L += ["", "Judge-free rows are listed once, under Qwen3-8B (same sets for every judge).", "",
          "## Addenda 2 and 3 (exploratory): fused posteriors, weights fitted per judge", "",
          "disc = counts + duels + pointwise; A = disc + PRM; B = A + listwise evidence (three calls). Gain over voting; "
          "'X − duel' paired by set.", "",
          "| judge | where | listwise posterior | duel posterior | pw w. vote | PRM w. vote | fused, generative | "
          "fused disc | fused A | fused B | disc − duel | A − duel | B − duel |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    cellk = lambda g, k: fmt(g[k]) if k in g else ""
    dk = lambda b, k: fmt(neg(b["minus_duel"][k])) if k in b["minus_duel"] else ""
    for t in res["calibration"]:
        for where, b in [("calibration", res["calibration"][t])] + \
                ([("new pools", res["pools"][t]["pooled"])] if t in res["pools"] else []):
            g = b["gain"]
            if "fused:gen" not in g:
                continue
            L.append(f"| {lab[t]} | {where} | {fmt(g['listwise posterior'])} | {fmt(g[DUEL])} | {cellk(g, 'pw:wvote')} | "
                     f"{cellk(g, 'prm:wvote')} | {cellk(g, 'fused:gen')} | {cellk(g, 'fused:disc')} | "
                     f"{cellk(g, 'fused:A')} | {cellk(g, 'fused:B')} | {dk(b, 'fused:disc')} | {dk(b, 'fused:A')} | "
                     f"{dk(b, 'fused:B')} |")
            if "fused:gen-xfer" in g:
                L.append(f"| | new pools, transferred | | | | | {cellk(g, 'fused:gen-xfer')} | {cellk(g, 'fused:disc-xfer')} | "
                         f"{cellk(g, 'fused:A-xfer')} | {cellk(g, 'fused:B-xfer')} | {dk(b, 'fused:disc-xfer')} | "
                         f"{dk(b, 'fused:A-xfer')} | {dk(b, 'fused:B-xfer')} |")
    L.append("")
    text = "\n".join(L) + "\n"
    (OUT / "report_baselines.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
