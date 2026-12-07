"""Compute-accuracy check (moved from the scratchpad pareto_offline.py, 2026-12-06; used by paper/figures make_figures.fig_pareto) for the duel posterior (exploratory, offline, existing files only).

Population: E1 natural sets of Qwen3-8B non-thinking candidates (443 sets, 164 problems), the same sets as tab:map.
Cost of a pipeline per set = prefill tokens P + w * generated tokens G, for several w (decode is dearer than prefill).
  candidates      G = sum of the N candidates' n_tokens; P = one problem prompt per candidate (approximated)
  one call        + mean n_prompt of the 3 r-order calls (1 generated token)
  3-order vote    + sum of the 3 r-order n_prompt
  listwise post.  same calls as the 3-order vote
  duel posterior  + sum of the duel prompts' n_prompt (both orders; 1 generated token each)
  think one call  + mean over r-orders of (n_prompt, n_out)
  think solo      no candidates at all: the E3 v2 'solo_answer' run (greedy, 12,288 max), 130 problems / 375 sets
Matched budget: per set, spend the selector's extra cost on e extra samples of the same problem (drawn without
replacement from the problem's remaining pool of 64 (MATH500) or 32 (competition) samples) and vote over N + e.
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"<repo>/gonogo")
SNAP = Path(r"<snapshot>/gonogo")
sys.path.insert(0, str(REPO))
import bayes_select as B  # noqa: E402
import e6_analyze as E6  # noqa: E402

DRAWS_VOTE = 400
BOOT = 5000
WS = (1, 4, 10)


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


sets = {s["set_id"]: s for s in load(SNAP / "results/e1_sets_qwen3-8b.jsonl")}
calls = B.load_calls(SNAP / "results/e1_direct_qwen3-8b.jsonl")
think = B.load_calls(SNAP / "results/e1_think_qwen3-8b.jsonl")
duels = E6.load_duels(REPO / "out/e6_duels/e6_qwen3-8b.jsonl")
ps_duel, _, _ = E6.duel_per_set(sets, calls, duels)
ps_think, _, _ = B.listwise_per_set(sets, think)
assert len(ps_duel) == 443 and len(ps_think) == 443, (len(ps_duel), len(ps_think))
n_duel_calls = collections.Counter(r["set_id"] for r in duels)

pool = collections.defaultdict(dict)
for r in load(SNAP / "out/graded_qwen3-8b.jsonl"):
    if r["pid"] in {s["pid"] for s in sets.values()}:
        pool[r["pid"]][r["k"]] = (r["key"], bool(r["correct"]), r["n_tokens"])

solo = {r["pid"]: r for r in load(REPO / "out/e3v2_readout/e3_think_qwen3-8b.jsonl") if r["readout"] == "solo_answer"}
PROMPT = float(np.median([r["n_prompt"] for r in solo.values()]))   # problem prompt, used for candidate prefill


def vote_acc(keys_cor):
    """Expected accuracy of plurality voting with uniform tie-breaks; samples without an answer abstain."""
    votes = collections.Counter(k for k, _ in keys_cor if k not in (None, ""))
    if not votes:
        return 0.0
    good = {k for k, c in keys_cor if c and k not in (None, "")}
    top = max(votes.values())
    lead = [k for k, v in votes.items() if v == top]
    return sum(k in good for k in lead) / len(lead)


rng = np.random.default_rng(0)
rows = []
for sid, s in sets.items():
    d, t = ps_duel[sid], ps_think[sid]
    P = pool[s["pid"]]
    own = [(P[k][0], P[k][1]) for k in s["ks"]]
    cand_G = sum(P[k][2] for k in s["ks"])
    cand_P = PROMPT * s["N"]
    R = [r for r in calls[sid] if r["order_name"].startswith("r")]
    T = [r for r in think[sid] if r["order_name"].startswith("r")]
    rest = [k for k in P if k not in s["ks"]]
    mean_sample_G = float(np.mean([P[k][2] for k in P]))
    # vote over N + e samples, e = 0 .. len(rest), expected over random extra draws
    curve = [vote_acc(own)]
    for e in range(1, len(rest) + 1):
        accs = []
        for _ in range(DRAWS_VOTE if e < len(rest) else 1):
            extra = rng.choice(len(rest), e, replace=False)
            accs.append(vote_acc(own + [(P[rest[i]][0], P[rest[i]][1]) for i in extra]))
        curve.append(float(np.mean(accs)))
    so = solo.get(s["pid"])
    rows.append(dict(
        sid=sid, pid=s["pid"], N=s["N"], src=s["source"], cand_G=cand_G, cand_P=cand_P, mean_sample_G=mean_sample_G,
        n_rest=len(rest), curve=curve,
        acc={"majority vote": d["majority"], "one call": d["list-raw1"], "3-order vote": d["list-vote3"],
             "listwise posterior": d["list-ours3"], "duel posterior": d["duel-ours"], "think one call": t["raw1"]},
        selP={"majority vote": 0.0, "one call": d["list3-tokens"] / 3, "3-order vote": d["list3-tokens"],
              "listwise posterior": d["list3-tokens"], "duel posterior": d["duel-tokens"],
              "think one call": float(np.mean([r["n_prompt"] for r in T]))},
        selG={"majority vote": 0.0, "one call": 1.0, "3-order vote": 3.0, "listwise posterior": 3.0,
              "duel posterior": float(n_duel_calls[sid]), "think one call": float(np.mean([r["n_out"] for r in T]))},
        solo=None if so is None else dict(acc=float(so["correct"]), P=so["n_prompt"], G=so["n_out"]),
    ))

SEL = ["majority vote", "one call", "3-order vote", "listwise posterior", "duel posterior", "think one call"]
pids = sorted({r["pid"] for r in rows})
pix = {p: i for i, p in enumerate(pids)}


def boot_mean_diff(vals_by_row, subset):
    """Problem-cluster bootstrap of a per-set quantity's mean (sets weigh equally)."""
    idx = [i for i, r in enumerate(rows) if subset(r)]
    by_p = collections.defaultdict(list)
    for i in idx:
        by_p[pix[rows[i]["pid"]]].append(vals_by_row[i])
    ps = list(by_p)
    sums = np.array([sum(by_p[p]) for p in ps])
    cnts = np.array([len(by_p[p]) for p in ps])
    b = np.random.default_rng(1)
    draws = []
    for _ in range(BOOT):
        j = b.integers(0, len(ps), len(ps))
        draws.append(sums[j].sum() / cnts[j].sum())
    return 100 * sums.sum() / cnts.sum(), tuple(100 * np.percentile(draws, [2.5, 97.5]))


out = []
pr = out.append
pr("# Compute-accuracy check (exploratory, offline)\n")
pr(f"443 natural sets, 164 problems, Qwen3-8B non-thinking candidates (mean {np.mean([r['cand_G'] / r['N'] for r in rows]):.0f} "
   f"generated tokens per candidate); problem prompt ~{PROMPT:.0f} tokens. Cost = P + w*G (tokens, per set).\n")
for subset_name, subset in (("all 443 sets", lambda r: True), ("375 sets whose problem has a solo thinking run",
                                                                 lambda r: r["solo"] is not None)):
    sub = [r for r in rows if subset(r)]
    pr(f"\n## {subset_name}\n")
    hdr = "| pipeline | acc. % | P (k tok) | G (k tok) | " + " | ".join(f"cost w={w} (k)" for w in WS) + " |"
    pr(hdr)
    pr("|---|---:|---:|---:|" + "---:|" * len(WS))
    for name in SEL:
        acc = 100 * np.mean([r["acc"][name] for r in sub])
        P = np.mean([r["cand_P"] + r["selP"][name] for r in sub])
        G = np.mean([r["cand_G"] + r["selG"][name] for r in sub])
        pr(f"| candidates + {name} | {acc:.1f} | {P / 1e3:.1f} | {G / 1e3:.1f} | "
           + " | ".join(f"{(P + w * G) / 1e3:.1f}" for w in WS) + " |")
    if subset_name.startswith("375"):
        acc = 100 * np.mean([r["solo"]["acc"] for r in sub])
        P = np.mean([r["solo"]["P"] for r in sub])
        G = np.mean([r["solo"]["G"] for r in sub])
        pr(f"| think solo, no candidates | {acc:.1f} | {P / 1e3:.1f} | {G / 1e3:.1f} | "
           + " | ".join(f"{(P + w * G) / 1e3:.1f}" for w in WS) + " |")

# vote with more samples (MATH500, extension in units of N)
pr("\n## Voting with more samples (same sets, extra samples from the problem's pool)\n")
pr("| total samples | sets | acc. % | G (k tok) |")
pr("|---|---:|---:|---:|")
for m in (1, 1.5, 2, 3, 4):
    sub = [r for r in rows if int(round((m - 1) * r["N"])) <= r["n_rest"]]
    accs = [r["curve"][int(round((m - 1) * r["N"]))] for r in sub]
    G = [r["cand_G"] + int(round((m - 1) * r["N"])) * r["mean_sample_G"] for r in sub]
    pr(f"| {m}×N | {len(sub)} | {100 * np.mean(accs):.1f} | {np.mean(G) / 1e3:.1f} |")

# matched budget: selector vs voting with the selector's extra cost spent on samples
pr("\n## Matched budget: selector minus voting over N + e samples, e = selector cost / (w * mean sample tokens)\n")
pr("| selector | w | mean e | sets capped | selector % | vote@budget % | diff [95%] |")
pr("|---|---:|---:|---:|---:|---:|---|")
for name in ("listwise posterior", "duel posterior", "think one call"):
    for w in WS:
        vals, xs, vs, es, capped = [], [], [], [], 0
        for r in rows:
            extra = r["selP"][name] + w * r["selG"][name]
            e = int(round(extra / (w * r["mean_sample_G"])))
            if e > r["n_rest"]:
                capped += 1
                e = r["n_rest"]
            es.append(e)
            v = r["curve"][e]
            xs.append(r["acc"][name])
            vs.append(v)
            vals.append(r["acc"][name] - v)
        m, ci = boot_mean_diff(vals, lambda r: True)
        pr(f"| {name} | {w} | {np.mean(es):.1f} | {capped} | {100 * np.mean(xs):.1f} | {100 * np.mean(vs):.1f} | "
           f"{m:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] |")

# solo thinking against the pipelines, same 375 sets
pr("\n## Think solo (no candidates) minus each pipeline, 375 sets\n")
pr("| pipeline | diff [95%] | cost ratio pipeline / solo at w=1, 4, 10 |")
pr("|---|---|---|")
idx = [i for i, r in enumerate(rows) if r["solo"] is not None]
for name in SEL:
    vals = [rows[i]["solo"]["acc"] - rows[i]["acc"][name] if rows[i]["solo"] else 0.0 for i in range(len(rows))]
    m, ci = boot_mean_diff(vals, lambda r: r["solo"] is not None)
    ratios = []
    for w in WS:
        cp = np.mean([rows[i]["cand_P"] + rows[i]["selP"][name] + w * (rows[i]["cand_G"] + rows[i]["selG"][name]) for i in idx])
        cs = np.mean([rows[i]["solo"]["P"] + w * rows[i]["solo"]["G"] for i in idx])
        ratios.append(cp / cs)
    pr(f"| {name} | {m:+.1f} [{ci[0]:+.1f}, {ci[1]:+.1f}] | " + ", ".join(f"{x:.2f}" for x in ratios) + " |")

# by N, duel posterior vs solo, cost
pr("\n## By N (375 sets): duel posterior vs think solo\n")
pr("| N | sets | duel % | solo % | duel cost / solo cost at w=4 |")
pr("|---|---:|---:|---:|---:|")
for N in sorted({r["N"] for r in rows}):
    sub = [r for r in rows if r["N"] == N and r["solo"] is not None]
    if not sub:
        continue
    cd = np.mean([r["cand_P"] + r["selP"]["duel posterior"] + 4 * (r["cand_G"] + r["selG"]["duel posterior"]) for r in sub])
    cs = np.mean([r["solo"]["P"] + 4 * r["solo"]["G"] for r in sub])
    pr(f"| {N} | {len(sub)} | {100 * np.mean([r['acc']['duel posterior'] for r in sub]):.1f} | "
       f"{100 * np.mean([r['solo']['acc'] for r in sub]):.1f} | {cd / cs:.2f} |")

txt = "\n".join(out) + "\n"
(REPO / "out/compute/report_compute.md").write_text(txt, encoding="utf-8")
json.dump([{k: v for k, v in r.items()} for r in rows], open(REPO / "out/compute/compute_rows.json", "w"))
print(txt)
