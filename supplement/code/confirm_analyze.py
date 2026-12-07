"""Queue 31: registered confirmation of the fused posterior on fresh problems (out/confirm/confirm_plan.md).

  python confirm_analyze.py freeze --e1-data <dir with e1_sets_*.jsonl>
        every parameter of the rule under test and of the fitted comparators, per judge and N, from labelled sets
        that exist before queue 31 (calibration sets + queue-26 pools) -> out/confirm/frozen_params.json
  python confirm_analyze.py check --kind direct|duels --judge J --inp FILE [--smoke K]
        completeness and label mass of one judge's fresh listwise calls or duels
  python confirm_analyze.py check --kind sets --inp out/confirm/sets_qwen3-8b.jsonl     the set design
  python confirm_analyze.py analyze [--dry-run]
        the registered analysis -> out/confirm/report_confirm.md, confirm_results.json, last line CONFIRM ...
        --dry-run: the same code on the queue-26 pools (in-sample for the frozen parameters: a code check, no evidence)
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np

import baselines_analyze as A
import bayes_select as B
import e6_analyze as E6
import paper_judges_numbers as P
import paper_review_checks as R

HERE = Path(__file__).resolve().parent
OUT = HERE / "out" / "confirm"
JUDGES = ("qwen3-8b", "qwen3-32b", "gemma-3-12b", "glm-4-9b", "llama-3.1-8b")
GEN = "qwen3-8b"
POOL = "fresh"
SETS = OUT / f"sets_{GEN}.jsonl"
PROBS = HERE / "data" / "confirm_problems.json"
GRADED = OUT / f"graded_{GEN}.jsonl"
FROZEN = OUT / "frozen_params.json"
NS = (4, 8)
DRAWS = 5000
ALPHA = 0.025          # family-wise, one-sided (Holm over H1-H5)
MARGIN = 2.0           # pp, non-inferiority margin of H5
FUSED = "fused A"
# primary family: name -> (comparator, null value of fused A - comparator in pp)
HYP = {"H1": ("majority", 0.0), "H2": ("duel posterior", 0.0), "H3": ("listwise posterior", 0.0),
       "H4": ("pw:wvote", 0.0), "H5": ("prm:wvote", -MARGIN)}
SECONDARY = ("prm:wvote", 0.0)     # superiority over the PRM vote: reported with its interval, outside the family
DESCRIPTIVE = ("prm-min:wvote", "orm:wvote", "fused, no PRM")
LABEL = {"majority": "majority voting", "duel posterior": "duel posterior", "listwise posterior": "listwise posterior",
         "pw:wvote": "pointwise weighted vote (same judge)", "prm:wvote": "PRM weighted vote (product)",
         "prm-min:wvote": "PRM weighted vote (minimum step)", "orm:wvote": "ORM weighted vote",
         "fused, no PRM": "fused without the PRM (n, D, Q)", FUSED: "fused A (n, D, Q, PRM)"}


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- freeze

def training(j, e1_data):
    """Every usable labelled set of judge j with Qwen3-8B candidates (calibration + queue-26 pools), merged."""
    assert P.E1_JUDGES[j][1] == GEN, j
    sets, calls, duels, ev = {}, {}, {}, {"pw": {}, "prm": {}}
    for (S, C, D), pool in ((R.e1_data_of(j, e1_data), "e1"), (R.pool_data_of(j), "oos")):
        _, d, _, _ = E6.duel_table(D)
        U = R.usable(S, d, C)
        assert not {s["set_id"] for s in U} & set(sets), (j, pool)
        for s in U:
            sets[s["set_id"]] = s
            calls[s["set_id"]] = C[s["set_id"]]
            duels[s["set_id"]] = d[s["set_id"]]
        e, miss = A.load_evidence(j, GEN, pool)
        for name in ev:
            assert name in e, (j, pool, miss)
            assert not set(ev[name]) & set(e[name]), (j, pool, name)
            ev[name].update(e[name])
    return sets, calls, duels, ev


def fit_all(S, calls, duels, ev):
    """Parameters of the fused rules and of the fitted comparators on the sets S (one N)."""
    cor = lambda s, a: a in B.correct_keys(s)
    xs = np.array([cor(s, a) - cor(s, b) for s in S for (a, b) in duels[s["set_id"]]], float)
    ys = np.array([v for s in S for v in duels[s["set_id"]].values()], float)
    delta = float((xs * ys).sum() / max((xs ** 2).sum(), E6.EPS))
    sigma2 = float(np.mean((ys - delta * xs) ** 2))
    alpha, beta = A.fit_chan(S, calls)
    feats = {s["set_id"]: A.answer_feats(s, duels[s["set_id"]], ev) for s in S}
    return dict(n_sets=len(S), sources=dict(collections.Counter(B.group(s) for s in S)),
                gamma=float(B.fit_prior(S, "linear")[0]), delta=delta, sigma2=sigma2,
                alpha=[float(x) for x in alpha], beta=[float(x) for x in beta],
                t_A=[float(x) for x in A.fit_disc(feats, S, A.FEATS["A"])],
                t_noprm=[float(x) for x in A.fit_disc(feats, S, A.FEATS["disc"])])


def freeze(args):
    assert not FROZEN.exists(), f"{FROZEN} exists: frozen parameters are never refitted"
    out = {"judges": {}, "features_A": list(A.FEATS["A"]), "features_noprm": list(A.FEATS["disc"]),
           "training": "calibration sets (registered usable sets) + queue-26 pools, every source pooled, per N"}
    for j in JUDGES:
        sets, calls, duels, ev = training(j, args.e1_data)
        out["judges"][j] = {}
        for N in NS:
            S = [s for s in sets.values() if s["N"] == N]
            out["judges"][j][str(N)] = p = fit_all(S, calls, duels, ev)
            print(f"{j} N={N}: {p['n_sets']} sets {p['sources']}; t_A {np.round(p['t_A'], 3).tolist()}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    FROZEN.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {FROZEN} sha256 {sha256(FROZEN)}")


# ---------------------------------------------------------------- per-set rules

def rules(s, calls_s, dd, ev, p):
    """Accuracy of every rule on one set with the frozen parameters p (one judge, this N)."""
    keys = list(B.counts(s))
    lin = B.prior_linear(s, p["gamma"])
    borda = {a: 0.0 for a in keys}
    for (a, _), v in dd.items():
        borda[a] += v
    out = {"majority": B.accuracy(dict(B.counts(s)), s),
           "duel posterior": B.accuracy({a: lin[a] + p["delta"] / p["sigma2"] * borda[a] for a in keys}, s)}
    al, be = np.array(p["alpha"]), np.array(p["beta"])
    evl = [B.call_evidence(r, s, al, be) for r in calls_s if r["order_name"].startswith("r")]
    out["listwise posterior"] = B.accuracy(B.fused(lin, evl), s)
    for n in ("pw", "prm", "prm-min", "orm"):
        if n in ev:
            out[f"{n}:wvote"] = A.rule_acc(s, ev[n], "wvote")
    F = A.answer_feats(s, dd, ev)
    for name, t, cols in ((FUSED, p["t_A"], A.FEATS["A"]), ("fused, no PRM", p["t_noprm"], A.FEATS["disc"])):
        out[name] = B.accuracy({a: float(np.dot(t, [f[c] for c in cols])) for a, f in F.items()}, s)
    return out


def judge_data(j, dry):
    if dry:
        sets, calls, duels = R.pool_data_of(j)
        ev, miss = A.load_evidence(j, GEN, "oos")
    else:
        sets = {s["set_id"]: s for s in B.load(SETS)}
        calls = B.load_calls(OUT / f"direct_{j}.jsonl")
        duels = E6.load_duels(OUT / f"duels_{j}.jsonl")
        ev, miss = A.load_evidence(j, GEN, POOL, out=OUT)
    _, d, _, _ = E6.duel_table(duels)
    return sets, calls, d, ev, miss


def scored(s, calls, d, ev):
    """A set enters the analysis of a judge if its duels, three listwise calls and every candidate's scores exist."""
    if s["set_id"] not in d or sum(r["order_name"].startswith("r") for r in calls[s["set_id"]]) != 3:
        return False
    return all((s["pid"], k) in ev[n] for n in ("pw", "prm", "prm-min", "orm") if n in ev for k in A.ks_of(s))


# ---------------------------------------------------------------- bootstrap with draws (as paper_review_checks.boot)

def boot_draws(recs, f, strata="source", draws=DRAWS, seed=0):
    v = np.array([f(r) for r in recs], float)
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, r in enumerate(recs):
        groups[r[strata] if strata else "*"][r["pid"]].append(i)
    tabs = []
    for g in sorted(groups):
        pids = sorted(groups[g])
        tabs.append((np.array([v[groups[g][p]].sum() for p in pids]), np.array([len(groups[g][p]) for p in pids], float)))
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        tot = cnt = 0.0
        for s_, c in tabs:
            ix = rng.integers(0, len(s_), len(s_))
            tot += s_[ix].sum()
            cnt += c[ix].sum()
        out[i] = tot / cnt
    return 100 * float(v.mean()), 100 * out


def summary(point, dr, null=None):
    lo, hi = np.percentile(dr, [2.5, 97.5])
    out = dict(est=point, ci=[float(lo), float(hi)])
    if null is not None:
        out["p_one_sided"] = float((1 + np.sum(dr <= null)) / (len(dr) + 1))
    return out


def holm(ps, alpha):
    """name -> reject (step-down)."""
    order = sorted(ps, key=ps.get)
    rej, m = {}, len(order)
    go = True
    for i, h in enumerate(order):
        go = go and ps[h] <= alpha / (m - i)
        rej[h] = go
    return rej


# ---------------------------------------------------------------- analyze

def judges_kept():
    """The five judges minus any that failed a smoke gate in queue 31b (out/confirm/dropped_<judge>.txt)."""
    return tuple(j for j in JUDGES if not (OUT / f"dropped_{j}.txt").exists())


def analyze(args):
    global JUDGES
    JUDGES = judges_kept() if not args.dry_run else JUDGES
    frozen = json.loads(FROZEN.read_text(encoding="utf-8"))
    per = {}          # judge -> set_id -> rule -> accuracy
    info = {}
    for j in JUDGES:
        sets, calls, d, ev, miss = judge_data(j, args.dry_run)
        for n in ("pw", "prm"):
            assert n in ev, (j, n, miss)
        ok = [s for s in sets.values() if s["N"] in NS and scored(s, calls, d, ev)]
        per[j] = {s["set_id"]: rules(s, calls[s["set_id"]], d[s["set_id"]], ev, frozen["judges"][j][str(s["N"])])
                  for s in ok}
        info[j] = dict(sets=len(sets), scored=len(ok), missing_files=miss)
        print(f"{j}: {len(ok)} of {len(sets)} sets scored; missing {miss}", flush=True)
    sets = {s["set_id"]: s for s in (B.load(J_OOS_SETS) if args.dry_run else B.load(SETS))}
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    rule_names = [k for k in next(iter(per[JUDGES[0]].values()))]
    recs = []
    for sid in common:
        s = sets[sid]
        r = dict(pid=s["pid"], source=B.group(s), N=s["N"])
        for k in rule_names:
            r[k] = float(np.mean([per[j][sid][k] for j in JUDGES]))
        recs.append(r)
    res = {"dry_run": bool(args.dry_run), "frozen_sha256": sha256(FROZEN), "judges": list(JUDGES), "info": info,
           "n_common": len(common),
           "n_problems": len({r["pid"] for r in recs}), "sources": dict(collections.Counter(r["source"] for r in recs)),
           "primary": {}, "secondary": {}, "gains": {}, "per_judge": {}, "cells": {}}
    # primary family (pooled over judges and sources), Holm
    for h, (comp, null) in HYP.items():
        pt, dr = boot_draws(recs, lambda r, c=comp: r[FUSED] - r[c])
        res["primary"][h] = dict(comparator=comp, null=null, **summary(pt, dr, null))
    rej = holm({h: v["p_one_sided"] for h, v in res["primary"].items()}, ALPHA)
    for h in HYP:
        res["primary"][h]["holm_reject"] = rej[h]
    comp, null = SECONDARY
    pt, dr = boot_draws(recs, lambda r: r[FUSED] - r[comp])
    res["secondary"]["fused A - PRM vote > 0"] = summary(pt, dr, null)
    for k in rule_names:
        pt, dr = boot_draws(recs, lambda r, k=k: r[k] - r["majority"])
        res["gains"][k] = summary(pt, dr)
    # per judge (pooled over sources) and per judge x source cells: descriptive
    comps = [c for c in rule_names if c != FUSED]
    for j in JUDGES:
        rj = [dict(pid=sets[sid]["pid"], source=B.group(sets[sid]), **per[j][sid]) for sid in common]
        res["per_judge"][j] = {}
        for c in comps:
            pt, dr = boot_draws(rj, lambda r, c=c: r[FUSED] - r[c])
            res["per_judge"][j][c] = summary(pt, dr)
        for src in sorted({r["source"] for r in rj}):
            sub = [r for r in rj if r["source"] == src]
            m = {k: 100 * float(np.mean([r[k] - r["majority"] for r in sub])) for k in rule_names}
            res["cells"][f"{j}/{src}"] = dict(n=len(sub), gain=m, best=all(m[FUSED] >= m[c] - 1e-9 for c in comps))
    res["cells_best"] = sum(v["best"] for v in res["cells"].values())
    res["safety_fail"] = [j for j in JUDGES if res["per_judge"][j]["majority"]["ci"][1] < 0]
    name = "confirm_results_dryrun.json" if args.dry_run else "confirm_results.json"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(res, indent=1), encoding="utf-8")
    write_report(res, rule_names)
    verdict = ", ".join(f"{h} {'pass' if res['primary'][h]['holm_reject'] else 'fail'}" for h in HYP)
    print(f"{'DRY RUN (in-sample, not evidence) ' if args.dry_run else ''}CONFIRM: {verdict}; "
          f"cells best {res['cells_best']}/{len(res['cells'])}; safety failures {res['safety_fail'] or 'none'}")


J_OOS_SETS = HERE / "out" / "oos" / f"sets_{GEN}.jsonl"


def fmt(v):
    lo, hi = v["ci"]
    return f"{v['est']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def write_report(res, rule_names):
    dry = res["dry_run"]
    L = [f"# Queue 31: confirmation of the fused posterior{' (DRY RUN on the queue-26 pools: in-sample, not evidence)' if dry else ''}",
         "", f"Plan `out/confirm/confirm_plan.md`; frozen parameters sha256 `{res['frozen_sha256']}`. "
         f"{res['n_common']} sets scored by all {len(res['judges'])} judges ({', '.join(res['judges'])}; "
         f"{res['n_problems']} problems; {res['sources']}). "
         "Differences in pp, mean over the five judges and the sets; 95% problem-bootstrap intervals (5,000 draws, "
         "seed 0, stratified by source); one-sided bootstrap p; Holm over H1-H5 at one-sided 0.025.", "",
         "## Primary family", "", "| | fused A − | null | estimate [95% CI] | p (one-sided) | Holm |", "|---|---|---:|---|---:|---|"]
    for h, v in res["primary"].items():
        L.append(f"| {h} | {LABEL[v['comparator']]} | {v['null']:+.1f} | {fmt(v)} | {v['p_one_sided']:.4f} | "
                 f"{'reject null' if v['holm_reject'] else 'not rejected'} |")
    s = res["secondary"]["fused A - PRM vote > 0"]
    L += ["", f"Secondary (outside the family): fused A − PRM weighted vote > 0: {fmt(s)}, p = {s['p_one_sided']:.4f}.",
          "", "## Gain over majority voting (mean over judges)", "", "| rule | gain [95% CI] |", "|---|---|"]
    for k in rule_names:
        L.append(f"| {LABEL.get(k, k)} | {fmt(res['gains'][k])} |")
    L += ["", "## Per judge: fused A − comparator (pooled over sources)", "",
          "| judge | " + " | ".join(LABEL.get(c, c) for c in res["per_judge"][JUDGES[0]]) + " |",
          "|---|" + "---|" * len(res["per_judge"][JUDGES[0]])]
    for j, v in res["per_judge"].items():
        L.append(f"| {j} | " + " | ".join(fmt(x) for x in v.values()) + " |")
    L += ["", f"Safety failures (fused A below voting, interval excludes 0): {res['safety_fail'] or 'none'}.", "",
          f"## Judge × source cells: gain over voting (point); fused A best in {res['cells_best']} of {len(res['cells'])}",
          "", "| cell | sets | " + " | ".join(LABEL.get(k, k) for k in rule_names) + " | fused A best |",
          "|---|---:|" + "---:|" * len(rule_names) + "---|"]
    for c, v in res["cells"].items():
        L.append(f"| {c} | {v['n']} | " + " | ".join(f"{v['gain'][k]:+.1f}" for k in rule_names) +
                 f" | {'yes' if v['best'] else 'no'} |")
    text = "\n".join(L) + "\n"
    (OUT / ("report_confirm_dryrun.md" if dry else "report_confirm.md")).write_text(text, encoding="utf-8")
    print(text)


# ---------------------------------------------------------------- check

def check_sets(args):
    """The fresh sets: contested, N in {4, 8}, source of their problem, no evaluation or queue-26 problem."""
    import oos_analyze as O
    sets = B.load(args.inp)
    probs = {p["pid"]: p for p in json.loads(PROBS.read_text(encoding="utf-8"))}
    banned = {p["pid"] for name in ("problems.json", "oos_problems.json")
              for p in json.loads((HERE / "data" / name).read_text(encoding="utf-8"))}
    ids = [s["set_id"] for s in sets]
    for s in sets:
        assert O.contested(s), s["set_id"]
        assert s["N"] in NS and len(s["ks"]) == s["N"], s["set_id"]
        assert probs.get(s["pid"], {}).get("source") == s["source"] == B.group(s), s["set_id"]
        assert s["pid"] not in banned, s["set_id"]
    assert len(ids) == len(set(ids))
    c = collections.Counter((s["source"], s["N"]) for s in sets)
    print(f"sets: {len(sets)} sets, {len({s['pid'] for s in sets})} problems, {dict(sorted(c.items()))}")


def check(args):
    if args.kind == "sets":
        return check_sets(args)
    rows = B.load(args.inp)
    read = [r for r in rows if r.get("p") is not None]
    mass = float(np.mean([r.get("p_mass", 1.0) for r in read])) if read else float("nan")
    if args.smoke:
        ok = len(rows) >= args.smoke and len(read) == len(rows) and mass >= 0.9
        print(f"{args.kind} smoke {args.judge}: {len(rows)} calls, {len(read)} read, mean label mass {mass:.3f}")
        if not ok:
            raise SystemExit(f"check failed: {args.kind} smoke {args.inp}")
        return
    sets = B.load(SETS)
    if args.kind == "duels":
        from e6_run import duel_calls
        problems = {p["pid"]: p["problem"] for p in json.loads(PROBS.read_text(encoding="utf-8"))}
        cands = {(r["pid"], r["k"]): "" for r in B.load(GRADED)}
        want = {c["request_id"] for c in duel_calls(sets, problems, cands)}
        got = [r["request_id"] for r in rows]
        ok = len(got) == len(set(got)) and set(got) == want and len(read) == len(rows) and mass >= 0.9
        print(f"duels {args.judge}: {len(set(got) & want)} of {len(want)} duels, {len(rows)} rows, {len(read)} read, "
              f"mean label mass {mass:.3f}")
    else:
        want = {(s["set_id"], o) for s in sets for o in ("r0", "r1", "r2")}
        got = collections.Counter((r["set_id"], r["order_name"]) for r in read)
        cover = len(set(got) & want) / len(want)
        full = np.mean([all((s["set_id"], o) in got for o in ("r0", "r1", "r2")) for s in sets])
        ok = (not got or max(got.values()) == 1) and set(got) <= want and cover >= 0.95 and full >= 0.98 and mass >= 0.9
        print(f"direct {args.judge}: {len(set(got) & want)} of {len(want)} calls read ({100 * cover:.1f}%), "
              f"{100 * full:.1f}% of sets with all three orders, mean label mass {mass:.3f}")
    if not ok:
        raise SystemExit(f"check failed: {args.kind} {args.inp}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--e1-data", type=Path, required=True)
    c = sub.add_parser("check")
    c.add_argument("--kind", choices=("direct", "duels", "sets"), required=True)
    c.add_argument("--judge", default="")
    c.add_argument("--inp", type=Path, required=True)
    c.add_argument("--smoke", type=int, default=0)
    a = sub.add_parser("analyze")
    a.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    {"freeze": freeze, "check": check, "analyze": analyze}[args.cmd](args)


if __name__ == "__main__":
    main()
