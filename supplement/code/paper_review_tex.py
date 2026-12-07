"""LaTeX rows for the appendix table of post hoc checks (tab:posthoc), from out/review/review.json
(paper_review_checks.py) and out/judges/paper_numbers.json (paper_judges_numbers.py). Prints to stdout; nothing is
recomputed here."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
rev = json.loads((HERE / "out" / "review" / "review.json").read_text(encoding="utf-8"))
num = json.loads((HERE / "out" / "judges" / "paper_numbers.json").read_text(encoding="utf-8"))
ORDER = sorted(num["e1"], key=lambda j: -num["e1"][j]["selectors"]["duel posterior"]["ratio"])
POOLS = ("pooled", "math_train", "aime_old")


def cell(g, ci):
    dag = "^\\dagger" if (ci[0] > 0 or ci[1] < 0) else ""
    return f"${g:+.1f}{dag}$\\ci{{{ci[0]:.1f}}}{{{ci[1]:.1f}}}"


print("% ---- tab:posthoc rows (new pools)")
rows = (("duel posterior, cross-fitted in pool (registered)", "reg", "duel posterior"),
        ("\\quad transferred from the calibration sets", "duel", None),
        ("\\quad transferred, source-matched", "duel_g", None),
        ("\\quad general weight, EM on the pool, no labels", "em", None),
        ("listwise posterior, cross-fitted in pool (registered)", "reg", "listwise posterior"),
        ("\\quad transferred from the calibration sets", "lst", None))
for j in [x for x in ORDER if x in rev["transfer"]]:
    for i, (name, key, sel) in enumerate(rows):
        if key == "reg":
            cs = [cell(num["pools"][j][p]["selectors"][sel]["gain"], num["pools"][j][p]["selectors"][sel]["gain_ci"])
                  for p in POOLS]
        else:
            cs = [cell(*rev["transfer"][j][key][p]) for p in POOLS]
        lab = num["e1"][j]["label"] if i == 0 else ""
        print(f"{lab} & {name} & " + " & ".join(cs) + " \\\\")
    print("\\midrule")

print("\n% ---- tab:posthoc-pairs rows (duel minus listwise posterior)")
for j in ORDER:
    cal = cell(*rev["paired"]["calibration"][j])
    new = cell(*rev["paired"]["pools"][j]) if j in rev["paired"]["pools"] else "---"
    print(f"{num['e1'][j]['label']} & {cal} & {new} \\\\")
