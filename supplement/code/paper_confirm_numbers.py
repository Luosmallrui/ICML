"""Numbers for the paper's account of queue 31 (registered confirmation of the fused posterior, out/confirm/).

Re-scores every set with confirm_analyze's own code and frozen parameters, checks that the registered estimates of
confirm_results.json are reproduced, and adds post hoc descriptives that the registered report gives only as point
estimates: every rule minus majority voting per judge (sources pooled) and per judge x source cell, the paired
difference pointwise vote minus duel posterior (mean over judges and per judge), with 95% problem-bootstrap intervals
(5,000 draws, seed 0, stratified by source, as the registered analysis), and the prompt tokens per set of each kind of
call. Writes out/confirm/paper_confirm.json.
"""
import collections
import json
import sys

import numpy as np

import bayes_select as B
import confirm_analyze as C

OUT = C.OUT / "paper_confirm.json"


def per_set():
    """judge -> set_id -> rule -> accuracy, exactly as confirm_analyze.analyze."""
    frozen = json.loads(C.FROZEN.read_text(encoding="utf-8"))
    per, data = {}, {}
    for j in C.JUDGES:
        sets, calls, d, ev, miss = C.judge_data(j, False)
        ok = [s for s in sets.values() if s["N"] in C.NS and C.scored(s, calls, d, ev)]
        per[j] = {s["set_id"]: C.rules(s, calls[s["set_id"]], d[s["set_id"]], ev, frozen["judges"][j][str(s["N"])])
                  for s in ok}
        data[j] = (sets, calls, d, ev)
    return per, data


def tokens(common, sets):
    """Mean prompt tokens per set: listwise (three calls), duels, pointwise (N calls) per judge; PRM and ORM."""
    out = collections.defaultdict(dict)
    for j in C.JUDGES:
        lw = collections.Counter()
        for r in B.load(C.OUT / f"direct_{j}.jsonl"):
            if r["order_name"].startswith("r"):
                lw[r["set_id"]] += r["n_prompt"]
        du = collections.Counter()
        for r in B.load(C.OUT / f"duels_{j}.jsonl"):
            du[r["set_id"]] += r["n_prompt"]
        pw = {(r["pid"], str(r["k"])): r["n_prompt"] for r in B.load(C.OUT / f"pw_{j}_fresh.jsonl")}
        out[j]["listwise"] = float(np.mean([lw[s] for s in common]))
        out[j]["duels"] = float(np.mean([du[s] for s in common]))
        out[j]["pointwise"] = float(np.mean([sum(pw[(sets[s]["pid"], str(k))] for k in sets[s]["ks"]) for s in common]))
    for name, f in (("prm", "prm_qwen2.5-math-prm-7b_fresh.jsonl"), ("orm", "orm_skywork-reward-v2-llama-3.1-8b_fresh.jsonl")):
        tok = {(r["pid"], str(r["k"])): r["n_prompt"] for r in B.load(C.OUT / f)}
        out["*"][name] = float(np.mean([sum(tok[(sets[s]["pid"], str(k))] for k in sets[s]["ks"]) for s in common]))
    return dict(out)


def main():
    reg = json.loads((C.OUT / "confirm_results.json").read_text(encoding="utf-8"))
    per, data = per_set()
    sets = {s["set_id"]: s for s in B.load(C.SETS)}
    common = sorted(set.intersection(*(set(v) for v in per.values())))
    assert len(common) == reg["n_common"], (len(common), reg["n_common"])
    rules = list(next(iter(per[C.JUDGES[0]].values())))
    recs = []
    for sid in common:
        s = sets[sid]
        r = dict(pid=s["pid"], source=B.group(s), N=s["N"])
        for k in rules:
            r[k] = float(np.mean([per[j][sid][k] for j in C.JUDGES]))
        recs.append(r)
    # the registered estimates must be reproduced exactly
    for h, v in reg["primary"].items():
        pt, dr = C.boot_draws(recs, lambda r, c=v["comparator"]: r[C.FUSED] - r[c])
        got = C.summary(pt, dr, v["null"])
        assert abs(got["est"] - v["est"]) < 1e-9 and np.allclose(got["ci"], v["ci"]), (h, got, v)
    res = {"registered": reg, "rules": rules, "n_common": len(common), "gain": {}, "cells": {}, "below": {}, "above": {},
           "fused_minus": {}}
    # fused A minus every rule, mean over judges (registered for H1-H5; post hoc for the descriptive rules)
    for k in rules:
        if k != C.FUSED:
            res["fused_minus"][k] = C.summary(*C.boot_draws(recs, lambda r, k=k: r[C.FUSED] - r[k]))
    # pointwise vote minus duel posterior, paired (post hoc, added for the paper on 2026-12-07): mean over judges ("*")
    # and per judge
    res["pw_minus_duel"] = {"*": C.summary(*C.boot_draws(recs, lambda r: r["pw:wvote"] - r["duel posterior"]))}
    # every rule minus voting, per judge (sources pooled) and per judge x source (post hoc intervals)
    for j in C.JUDGES:
        rj = [dict(pid=sets[sid]["pid"], source=B.group(sets[sid]), **per[j][sid]) for sid in common]
        res["pw_minus_duel"][j] = C.summary(*C.boot_draws(rj, lambda r: r["pw:wvote"] - r["duel posterior"]))
        res["gain"][j] = {k: C.summary(*C.boot_draws(rj, lambda r, k=k: r[k] - r["majority"])) for k in rules}
        for src in sorted({r["source"] for r in rj}):
            sub = [r for r in rj if r["source"] == src]
            res["cells"][f"{j}/{src}"] = {k: C.summary(*C.boot_draws(sub, lambda r, k=k: r[k] - r["majority"]))
                                          for k in rules}
            print(f"{j}/{src}: " + ", ".join(f"{k} {v['est']:+.1f} [{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]"
                                             for k, v in res["cells"][f"{j}/{src}"].items()), flush=True)
    for k in rules:
        res["below"][k] = [c for c, v in res["cells"].items() if v[k]["ci"][1] < 0]
        res["above"][k] = [c for c, v in res["cells"].items() if v[k]["ci"][0] > 0]
    # majority voting accuracy per source (judge-free)
    res["majority"] = {src: 100 * float(np.mean([r["majority"] for r in recs if r["source"] == src]))
                       for src in sorted({r["source"] for r in recs})}
    res["majority"]["all"] = 100 * float(np.mean([r["majority"] for r in recs]))
    res["tokens"] = tokens(common, sets)
    res["sets_by"] = dict(collections.Counter(f"{B.group(sets[s])}/N{sets[s]['N']}" for s in common))
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k in rules:
        print(f"{k}: significantly below voting in {len(res['below'][k])} of {len(res['cells'])} cells {res['below'][k]}; "
              f"above in {len(res['above'][k])}")
    print("pointwise vote - duel posterior", {k: f"{v['est']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]"
                                              for k, v in res["pw_minus_duel"].items()})
    print("majority", {k: round(v, 1) for k, v in res["majority"].items()})
    print("tokens", json.dumps(res["tokens"]))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
