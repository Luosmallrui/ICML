"""LaTeX rows for the appendix tables of the review baselines (app:baselines), from out/baselines/baselines.json
(baselines_analyze.py) and the score files of baselines_run.py / baselines_api.py (readout mass and AUROC only).
Prints to stdout; accuracies are not recomputed here.

  % ---- tab:bl-judges rows   pointwise scoring by the same judge, per judge (calibration sets and new pools)
  % ---- tab:bl-free rows     judge-free scorers (reward models, generator confidence, offline rules)
  % ---- bl-text              numbers quoted in the text of app:baselines (as LaTeX comments)
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
O = HERE / "out" / "baselines"
res = json.loads((O / "baselines.json").read_text(encoding="utf-8"))
num = json.loads((HERE / "out" / "judges" / "paper_numbers.json").read_text(encoding="utf-8"))
ORDER = sorted(num["e1"], key=lambda j: -num["e1"][j]["selectors"]["duel posterior"]["ratio"])
LAB = {j: num["e1"][j]["label"] for j in num["e1"]}
PRM, ORM = "qwen2.5-math-prm-7b", "skywork-reward-v2-llama-3.1-8b"


def cell(v, ci=True):
    g, (lo, hi) = v
    dag = "^\\dagger" if (lo > 0 or hi < 0) else ""
    return f"${g:+.1f}{dag}$" + (f"\\ci{{{lo:.1f}}}{{{hi:.1f}}}" if ci else "")


def neg(v):
    g, (lo, hi) = v
    return -g, (-hi, -lo)


def ratio(j, k):
    v = res["rates"].get(j, {}).get(k)
    return f"{v['ratio']:.2f}" if v else "---"


def rows_of(name):
    return [json.loads(l) for l in open(O / name, encoding="utf-8") if l.strip() and '"error"' not in l]


def auroc(rows, key):
    x = np.array([key(r) for r in rows], float)
    y = np.array([bool(r["correct"]) for r in rows])
    rk = rankdata(x)
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def tok(x):
    return f"{x:,.0f}".replace(",", "{,}")


# ---------------------------------------------------------------- pointwise judges
print("% ---- tab:bl-judges rows")
for j in ORDER:
    c = res["calibration"][j]
    if "pw:post" not in c["gain"]:
        continue
    p = res["pools"].get(j, {}).get("pooled")
    # one header row per judge (name and readout), then one row per rule
    f = f"pw_{j}_{'e1q4' if j == 'qwen3-4b' else 'e1'}.jsonl"
    rw = rows_of(f)
    mass = np.mean([r["p_yes"] + r["p_no"] for r in rw])
    q = np.mean([r["p_yes"] / max(r["p_yes"] + r["p_no"], 1e-12) for r in rw])
    print(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{LAB[j]}}}\\quad\\textit{{label mass {mass:.3f}, mean $q$ {q:.2f}, AUROC "
          f"{auroc(rw, lambda r: r['x']):.2f}; tokens per set {tok(c['tok:pw'])} (duels {tok(c['tok:duels'])})}}}} \\\\")
    for k, name in (("pw:top1", "top-1"), ("pw:wvote", "weighted vote"), ("pw:post", "posterior")):
        cal = f"{cell(c['gain'][k])} & {cell(neg(c['minus_duel'][k]))} & {ratio(j, k)}"
        new = f"{cell(p['gain'][k])} & {cell(neg(p['minus_duel'][k]))}" if p and k in p["gain"] else "--- & ---"
        print(f"\\quad {name} & {cal} & {new} \\\\")
    print("\\midrule")

# ---------------------------------------------------------------- judge-free scorers
print("\n% ---- tab:bl-free rows")
c8, c4 = res["calibration"]["qwen3-8b"], res["calibration"]["qwen3-4b"]
p8 = res["pools"]["qwen3-8b"]["pooled"]
prm, orm, conf = rows_of(f"prm_{PRM}_e1.jsonl"), rows_of(f"orm_{ORM}_e1.jsonl"), rows_of("conf_qwen3-8b_e1.jsonl")
SCORERS = {"prm": ("PRM (Qwen2.5-Math-PRM-7B), product of steps", auroc(prm, lambda r: r["prod"])),
           "prm-min": ("PRM, minimum step", auroc(prm, lambda r: r["min"])),
           "prm-last": ("PRM, last step", auroc(prm, lambda r: r["last"])),
           "orm": ("ORM (Skywork-Reward-V2-Llama-3.1-8B)", auroc(orm, lambda r: r["x"])),
           "conf": ("generator mean log-probability", auroc(conf, lambda r: r["mean_logprob"])),
           "sc": ("generator self-certainty", auroc(conf, lambda r: r["self_certainty"]))}
RULES = {"top1": "top-1", "wvote": "weighted vote", "post": "posterior"}
def free_row(lab, k):
    return (f"\\quad {lab} & {cell(c8['gain'][k])} & {cell(neg(c8['minus_duel'][k]), False)} & "
            f"{cell(c4['gain'][k], False) if k in c4['gain'] else '---'} & {cell(p8['gain'][k])} & "
            f"{cell(neg(p8['minus_duel'][k]), False)} \\\\")


# one header row per scorer (name and AUROC), then one row per rule; the rules without a new call last
for n, (name, a) in SCORERS.items():
    print(f"\\multicolumn{{6}}{{l}}{{\\textbf{{{name}}}\\quad\\textit{{AUROC {a:.2f}}}}} \\\\")
    for r, rn in RULES.items():
        if f"{n}:{r}" in c8["gain"]:
            print(free_row(rn, f"{n}:{r}"))
    print("\\midrule")
print("\\multicolumn{6}{l}{\\textbf{no new call}} \\\\")
for k, name in (("random", "random candidate"), ("shortest", "shortest candidate"), ("knockout", "knockout over answers")):
    print(free_row(name, k))

# ---------------------------------------------------------------- numbers for the text
print("\n% ---- bl-text")
for k in ("pw:wvote", "prm:wvote", "orm:wvote", "duel posterior"):
    err, sign = [], []
    for j, d in res["pred"].items():
        if k not in d or (k in ("prm:wvote", "orm:wvote") and j != "qwen3-8b"):
            continue
        for pool, v in d[k].items():
            err.append(v["obs"] - v["hat"])
            sign.append((v["obs"] > 0) == (v["hat"] > 0))
            print(f"% pred {k} {j} {pool}: predicted {v['hat']:+.1f}, observed {v['obs']:+.1f}")
    print(f"% pred {k}: {len(err)} cells, mean |D| {np.mean(np.abs(err)):.1f}, mean D {np.mean(err):+.1f}, "
          f"signs {sum(sign)}/{len(sign)}")
