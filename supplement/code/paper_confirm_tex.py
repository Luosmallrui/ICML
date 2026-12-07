"""LaTeX rows for the paper's account of queue 31 (registered confirmation of the fused posterior), from
out/confirm/confirm_results.json (confirm_analyze.py, registered) and out/confirm/paper_confirm.json
(paper_confirm_numbers.py: the same per-set scores, plus post hoc intervals). Prints to stdout.

  % ---- tab:fused rows           body table: every rule's gain over voting and fused A minus the rule (mean over judges)
  % ---- tab:confirm-judges rows  per judge, sources pooled: fused A minus each comparator (registered, descriptive)
  % ---- tab:confirm-cells rows   per judge x source: every rule's gain over voting (post hoc intervals for the marks)
  % ---- confirm-text             numbers quoted in the text (as LaTeX comments)
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
O = HERE / "out" / "confirm"
reg = json.loads((O / "confirm_results.json").read_text(encoding="utf-8"))
pc = json.loads((O / "paper_confirm.json").read_text(encoding="utf-8"))
JUDGES = reg["judges"]
JL = {"qwen3-8b": "Qwen3-8B", "qwen3-32b": "Qwen3-32B", "gemma-3-12b": "Gemma-3-12B", "glm-4-9b": "GLM-4-9B",
      "llama-3.1-8b": "Llama-3.1-8B"}
SRC = {"math_train": "MATH train", "aime_old": "AIME"}
F = "fused A"
LAB = {"majority": "majority voting", "duel posterior": "duel posterior", "listwise posterior": "listwise posterior",
       "pw:wvote": "pointwise vote (same judge)", "prm:wvote": "PRM vote (step product)",
       "prm-min:wvote": "PRM vote (minimum step)", "orm:wvote": "ORM vote", "fused, no PRM": "fused without the PRM",
       F: "fused posterior"}
BODY = {"majority": "majority vote", "duel posterior": "duel posterior", "listwise posterior": "listwise posterior",
        "pw:wvote": "pointwise vote", "prm:wvote": "PRM vote", "prm-min:wvote": "PRM vote, min.~step",
        "orm:wvote": "ORM vote", "fused, no PRM": "fused, no PRM", F: "fused posterior"}
SHORT = {"majority": "vote", "duel posterior": "duel", "listwise posterior": "listw.", "pw:wvote": "pointw.",
         "prm:wvote": "PRM", "prm-min:wvote": "PRM min", "orm:wvote": "ORM", "fused, no PRM": "no PRM", F: "fused"}
HYP = {v["comparator"]: h for h, v in reg["primary"].items()}
DESC = ("prm-min:wvote", "orm:wvote", "fused, no PRM")
ORDER = ["majority", "duel posterior", "listwise posterior", "pw:wvote", "prm:wvote", "prm-min:wvote", "orm:wvote",
         "fused, no PRM"]


def cell(v, dag=True, dec=1):
    g, (lo, hi) = v["est"], v["ci"]
    d = "^\\dagger" if dag and (lo > 0 or hi < 0) else ""
    return f"${g:+.{dec}f}{d}$\\ci{{{lo:.{dec}f}}}{{{hi:.{dec}f}}}"


# ---------------------------------------------------------------- body table
print("% ---- tab:fused rows")
print(f"{BODY[F]} & & {cell(reg['gains'][F], False)} & --- \\\\")
print("\\midrule")
for k in ORDER:
    if k in HYP:
        h = HYP[k]
        v = reg["primary"][h]
        test = f"{h}{'$^\\ast$' if v['holm_reject'] else ''}"
        diff = cell(v, False)
    else:
        test = "---"
        diff = cell(pc["fused_minus"][k], False) + "$^\\circ$"
    gain = "---" if k == "majority" else cell(reg["gains"][k], False)
    print(f"{BODY[k]} & {test} & {gain} & {diff} \\\\")

# ---------------------------------------------------------------- per judge
print("\n% ---- tab:confirm-judges rows")
for k in ORDER:
    print(f"{LAB[k]} & " + " & ".join(cell(reg["per_judge"][j][k]) for j in JUDGES) + " \\\\")

# ---------------------------------------------------------------- cells
print("\n% ---- tab:confirm-cells rows")
rules = ["duel posterior", "listwise posterior", "pw:wvote", "prm:wvote", "prm-min:wvote", "orm:wvote", "fused, no PRM", F]
prev = None
for name, v in reg["cells"].items():
    j, src = name.split("/")
    if prev and prev != j:
        print("\\addlinespace[2pt]")
    prev = j
    post = pc["cells"][name]
    best = max(v["gain"][k] for k in rules)
    out = []
    for k in rules:
        lo, hi = post[k]["ci"]
        s = f"{v['gain'][k]:+.1f}" + ("^\\dagger" if lo > 0 or hi < 0 else "")
        out.append(f"$\\mathbf{{{s}}}$" if abs(v["gain"][k] - best) < 1e-9 else f"${s}$")
    print(f"{JL[j] if src == 'aime_old' or prev is None else ''} & {SRC[src]} & {v['n']} & " + " & ".join(out) +
          f" & {'yes' if v['best'] else 'no'} \\\\")

# ---------------------------------------------------------------- text
print("\n% ---- confirm-text")
print(f"% sets {reg['n_common']}, problems {reg['n_problems']}, by source {reg['sources']}, by source/N {pc['sets_by']}")
print(f"% majority voting accuracy: {pc['majority']}")
for h, v in reg["primary"].items():
    print(f"% {h} fused - {v['comparator']}: {v['est']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] p {v['p_one_sided']:.4f} "
          f"reject {v['holm_reject']}")
s = reg["secondary"]["fused A - PRM vote > 0"]
print(f"% secondary fused - PRM vote: {s['est']:+.2f} [{s['ci'][0]:+.2f}, {s['ci'][1]:+.2f}] p {s['p_one_sided']:.4f}")
print(f"% cells best {reg['cells_best']}/10; safety failures {reg['safety_fail']}")
for k in pc["rules"]:
    print(f"% post hoc cells: {k} significantly below voting in {len(pc['below'][k])} {pc['below'][k]}, above in "
          f"{len(pc['above'][k])}")
print("% post hoc pointwise vote - duel posterior (paired): " +
      ", ".join(f"{k} {v['est']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]" for k, v in pc["pw_minus_duel"].items()))
for j in JUDGES:
    print(f"% {j}: fused - PRM vote {reg['per_judge'][j]['prm:wvote']['est']:+.2f} {reg['per_judge'][j]['prm:wvote']['ci']}; "
          "gains over voting " + ", ".join(f"{SHORT[k]} {pc['gain'][j][k]['est']:+.1f}" for k in pc["rules"]))
t = pc["tokens"]
for j in JUDGES:
    tot = t[j]["duels"] + t[j]["pointwise"] + t["*"]["prm"]
    print(f"% tokens {j}: listwise {t[j]['listwise']:.0f}, duels {t[j]['duels']:.0f}, pointwise {t[j]['pointwise']:.0f}, "
          f"PRM {t['*']['prm']:.0f}, fused A total {tot:.0f} = {tot / t['*']['prm']:.2f} x PRM vote, "
          f"{tot / t[j]['listwise']:.2f} x listwise")
