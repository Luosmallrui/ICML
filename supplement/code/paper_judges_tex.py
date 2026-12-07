"""LaTeX rows for the method paper's judge tables, from out/judges/paper_numbers.json and judges_results.json
(both written by paper_judges_numbers.py / judges_analyze.py). Prints to stdout; nothing is recomputed here."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
J = HERE / "out" / "judges"
num = json.loads((J / "paper_numbers.json").read_text(encoding="utf-8"))
res = json.loads((J / "judges_results.json").read_text(encoding="utf-8"))
q26 = json.loads((HERE / "out" / "oos" / "oos_results.json").read_text(encoding="utf-8"))
SEL = ("one call", "3-order vote", "listwise posterior", "duel posterior")
ORDER = sorted(num["e1"], key=lambda j: -num["e1"][j]["selectors"]["duel posterior"]["ratio"])
POOLS = (("math_train", "MATH-train"), ("aime_old", "AIME"))


def f(x, nd=1):
    return f"{x:+.{nd}f}".replace("-", "$-$") if False else f"{x:+.{nd}f}"


def cell(g, ci, best=False):
    s = f"{g:+.1f}"
    dag = "^\\dagger" if (ci[0] > 0 or ci[1] < 0) else ""
    core = f"\\mathbf{{{s}}}" if best else s
    return f"${core}{dag}$"


def ci_txt(ci):
    return f"\\ci{{{ci[0]:.1f}}}{{{ci[1]:.1f}}}"


# post hoc baselines (out/baselines/baselines.json, baselines_analyze.py): the pointwise weighted vote of the same judge
# enters tab:main as a fifth selector (before the duel posterior), and the PRM weighted vote as a judge-free row
BL = json.loads((HERE / "out" / "baselines" / "baselines.json").read_text(encoding="utf-8"))
MAIN = ("one call", "3-order vote", "listwise posterior", "pointwise vote", "duel posterior")


def main_cells(sel, bl):
    g = {k: (sel[k]["gain"], sel[k]["gain_ci"]) for k in SEL}
    if bl and "pw:wvote" in bl["gain"]:
        g["pointwise vote"] = tuple(bl["gain"]["pw:wvote"])
        assert abs(bl["gain"]["duel posterior"][0] - sel["duel posterior"]["gain"]) < 0.05
    best = max(g, key=lambda k: g[k][0])
    return [cell(*g[k], k == best) if k in g else "---" for k in MAIN]


print("% ---- tab:main rows")
for j in ORDER:
    e = num["e1"][j]
    row = [e["label"], f"{100 * e['readout']['first_slot']:.0f}\\%", f"{e['readout']['duel_p_correct']:.2f}"]
    row += main_cells(e["selectors"], BL["calibration"].get(j))
    if j in num["pools"]:
        row += main_cells(num["pools"][j]["pooled"]["selectors"], BL["pools"].get(j, {}).get("pooled"))
    else:
        row += ["---"] * len(MAIN)
    print(" & ".join(row) + " \\\\")
c8, c4 = BL["calibration"]["qwen3-8b"]["gain"], BL["calibration"]["qwen3-4b"]["gain"]
p8 = BL["pools"]["qwen3-8b"]["pooled"]["gain"]
print("\\midrule")
print(f"\\multicolumn{{3}}{{l}}{{\\textit{{no judge:}} math PRM vote$^\\ast$}} & "
      f"\\multicolumn{{5}}{{c}}{{{cell(*c8['prm:wvote'])} (Qwen3-4B's sets: {cell(*c4['prm:wvote'])})}} & "
      f"\\multicolumn{{5}}{{c}}{{{cell(*p8['prm:wvote'])}}} \\\\")

print("\n% ---- tab:judges-e1 rows (calibration sets, all selectors with intervals)")
for j in ORDER:
    e = num["e1"][j]
    for i, k in enumerate(SEL):
        v = e["selectors"][k]
        lab = (f"\\multirow{{4}}{{*}}{{{e['label']}}}" if i == 0 else "")
        acc = e["majority"] + v["gain"]
        print(f"{lab} & {k} & {acc:.1f} & ${v['gain']:+.1f}$\\ci{{{v['gain_ci'][0]:.1f}}}{{{v['gain_ci'][1]:.1f}}} & "
              f"{v['r']:.3f} & {v['d']:.3f} & {v['ratio']:.2f} [{v['ratio_ci'][0]:.2f}, {v['ratio_ci'][1]:.2f}] \\\\")
    print("\\midrule")

print("\n% ---- tab:judges-pools rows (registered cells of queue 29 + queue-26 Qwen3-8B, four selectors)")
cells = {(c["judge"], c["pool"], c["selector"]): c for c in res["cells"]}
for c in q26["cells"]:
    if c["selector"] in SEL:
        cells["qwen3-8b", c["pool"], c["selector"]] = c
for j in [x for x in ORDER if x in num["pools"]]:
    for p, plab in POOLS:
        for i, k in enumerate(SEL):
            c = cells[j, p, k]
            acc = num["pools"][j][p]["selectors"][k]["acc"]
            lab = f"{num['e1'][j]['label']}, {plab}" if i == 0 else ""
            dec = {"+": "$+$", "-": "$-$", "": ""}[c["decisive"]]
            print(f"{lab} & {k} & {dec} & ${c['gain_hat']:+.1f}$ & {acc:.1f} & ${c['gain']:+.1f}$\\ci{{{c['gain_ci'][0]:.1f}}}{{{c['gain_ci'][1]:.1f}}} & "
                  f"${c['D']:+.1f}$\\ci{{{c['D_ci'][0]:.1f}}}{{{c['D_ci'][1]:.1f}}} & {num['pools'][j][p]['selectors'][k]['r']:.3f} & "
                  f"{num['pools'][j][p]['selectors'][k]['d']:.3f} \\\\")
        print("\\midrule")

print("\n% ---- pooled (d), (e)")
for j, r in res["replications"].items():
    print(j, r["d"]["est"], r["d"]["ci"], r["e"]["est"], r["e"]["ci"])
print("\n% ---- tab:judges-readout rows")
for j in ORDER:
    e = num["e1"][j]["readout"]
    po = num["pools"].get(j, {}).get("readout")
    row = [num["e1"][j]["label"], f"{100 * e['first_slot']:.1f}\\%", f"{100 * po['first_slot']:.1f}\\%" if po else "---",
           f"{e['label_mass']:.4f} / {e['duel_mass']:.4f}", f"{po['label_mass']:.4f} / {po['duel_mass']:.4f}" if po else "---",
           f"{e['duel_p_correct']:.3f}", f"{po['duel_p_correct']:.3f}" if po else "---"]
    print(" & ".join(row) + " \\\\")
