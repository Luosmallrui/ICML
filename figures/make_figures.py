"""Build the paper figures (PDF) from the experiment outputs in ../../gonogo/results.

Run from anywhere:  python paper/figures/make_figures.py
Inputs are the saved summaries and reports; nothing here recomputes model outputs.

Style: one sans face (Arial) at 6.5-7.5 pt, hairline solid grids, markers with a white ring, legends next to the
data. Colours come from the validated categorical palette and keep one meaning across figures where they recur:
blue = physical slot / index selection, orange = printed label, violet = thinking. Ordered series (N) use one
blue ramp, light to dark.
"""
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "gonogo" / "results"

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED, FAINT, GRID, BAND = "#1b1b1a", "#52514e", "#8c8b86", "#c4c3be", "#e9e8e4", "#f4f3ef"
SEQ = ["#9ec5f4", "#5598e7", "#256abf", "#0d366b"]  # N = 4, 8, 16, 32: blue ramp 200 / 350 / 500 / 700

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FAINT,
    "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 2.5,
    "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.pad": 2,
    "ytick.major.pad": 2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.5, "lines.linewidth": 1.5,
    "lines.markersize": 4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.handlelength": 1.6, "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.2, "legend.borderaxespad": 0.2, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
})
COL, FULL = 3.25, 6.75
RING = dict(markeredgecolor="white", markeredgewidth=0.6)   # white ring keeps overlapping markers legible


def load(name):
    with open(RES / name, "rb") as f:
        return pickle.load(f)


def key(label, color, marker=None, ls="-", lw=1.5, ms=4):
    return Line2D([], [], color=color, marker=marker, linestyle=ls, linewidth=lw, markersize=ms, label=label, **RING)


# ---------------------------------------------------------------------------
# Figure: slot prior P(pick slot | slot holds a wrong candidate), Qwen3-8B, MATH500 (E1)
# ---------------------------------------------------------------------------
def fig_slot_prior():
    e1 = load("e1_summary_qwen3-8b.pkl")
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    for ax, mode, title in zip(axes, ("direct", "think"), ("Direct", "Thinking")):
        for N, c in zip((4, 8, 16, 32), SEQ):
            fa = np.array(e1[(mode, "math500", N, "fa")])
            x = np.linspace(0, 1, N)
            ax.plot(x, 100 * fa, color=c, linewidth=1.2, marker="o" if N <= 8 else None, markersize=3,
                    label=f"$N$ = {N}", **RING)
        ax.set_title(title)
        ax.set_xticks([0, 0.5, 1], ["first", "middle", "last"])
        ax.set_ylim(-3, 75)
        ax.set_yticks([0, 20, 40, 60])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("P(choose slot | wrong), %")
    axes[1].legend(loc="upper right", handlelength=1.2)
    fig.tight_layout(w_pad=0.8)
    fig.savefig(HERE / "slot_prior.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: selection accuracy vs N (E1, MATH500 mixed sets)
# ---------------------------------------------------------------------------
def fig_selection_vs_n():
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.5), sharey=True)
    Ns = (4, 8, 16, 32)
    series = [  # (mode, key, label, color, marker, linewidth)
        ("direct", "random pick", "random candidate", FAINT, None, 1.1),
        ("direct", "majority vote", "majority vote", INK2, None, 1.1),
        ("direct", "raw", "select, direct", BLUE, "o", 1.5),
        ("direct", "calibrated", "+ slot-prior calibration", ORANGE, "v", 1.5),
        ("direct", "vote K", "+ vote over 3 orders", AQUA, "s", 1.5),
        ("think", "raw", "select, thinking", VIOLET, "D", 1.5),
    ]
    for ax, model in zip(axes, ("qwen3-4b", "qwen3-8b")):
        e1 = load(f"e1_summary_{model}.pkl")
        for mode, k, label, color, marker, lw in series:
            y = [100 * float(e1[(mode, "math500", N, "acc")][k]) for N in Ns]
            ax.plot(Ns, y, color=color, marker=marker, linewidth=lw, markersize=3.4 if marker != "D" else 3,
                    label=label, zorder=3 if marker else 2, **RING)
        ax.set_xscale("log", base=2)
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.minorticks_off()
        ax.set_xlabel("candidates $N$")
        ax.set_title("Qwen3-4B" if model == "qwen3-4b" else "Qwen3-8B")
        ax.set_ylim(48, 97)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("selection accuracy, %")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 3, 4, 5, 1, 0]
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8)
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center", ncol=2,
               bbox_to_anchor=(0.53, -0.015), handlelength=1.8)
    fig.savefig(HERE / "selection_vs_n.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: accuracy vs position of the single correct candidate (position sweep), Qwen3-8B
# ---------------------------------------------------------------------------
def fig_position_curves():
    s = load("summary.pkl")["summary"]
    t = load("think_summary_qwen3-8b.pkl")["behaviour"]
    Ns = (4, 8, 16)
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.95), gridspec_kw=dict(width_ratios=[0.8, 1.05, 1.5]))
    spec = [("A", "select index, direct", BLUE, "o"), ("B", "aggregate answer, headers", ORANGE, "v"),
            ("C", "aggregate answer, no headers", AQUA, "s")]
    for ax, N in zip(axes, Ns):
        x = np.arange(1, N + 1)
        ms = 3.4 if N <= 8 else 2.8
        ax.axhline(100 / N, color=FAINT, linewidth=0.8, zorder=1)
        ax.plot(x, 100 * np.array(t[N]["all"]["curve"]), color=VIOLET, marker="D", markersize=ms - 0.4,
                label="select index, thinking", zorder=3, **RING)
        for mode, label, color, marker in spec:
            curve = s[("qwen3-8b", mode, N)]["curve"]
            ax.plot(x, 100 * np.array(curve), color=color, marker=marker, label=label, markersize=ms, zorder=4,
                    **RING)
        n_direct = s[("qwen3-8b", "A", N)]["n"]
        ax.set_title(f"$N$ = {N}")
        ax.text(1.0, 1.02, f"{n_direct} / {t[N]['n_prob']} sets", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=7, color=MUTED)
        ax.set_xlabel("position of the correct candidate")
        ax.set_xticks(x if N <= 8 else [1, 4, 8, 12, 16])
        ax.set_xlim(0.6, N + 0.4)
        ax.set_ylim(0, 88)
        ax.set_yticks([0, 25, 50, 75])
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy, %")
    for ax in axes[1:]:
        ax.tick_params(labelleft=True)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [1, 2, 3, 0]
    handles = [handles[i] for i in order] + [key("chance (1/$N$)", FAINT, lw=0.8)]
    labels = [labels[i] for i in order] + ["chance (1/$N$)"]
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=1.0)
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.02), handlelength=1.8)
    fig.savefig(HERE / "position_curves.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: E2, physical first position vs printed label "1" (effects on P(choose A))
# ---------------------------------------------------------------------------
ROW = re.compile(r"^\| (A 在首位 vs B 在首位|A 编号为 1 vs B 编号为 1) \| 选择 A \| [^|]+\| [^|]+\| ([+-][\d.]+) \| "
                 r"\[([+-][\d.]+), ([+-][\d.]+)\] \|$")

# Open-weight judges run through OpenRouter (api_select.py, greedy label after the pre-fill) on Qwen3-8B's layouts.
OPEN_API = ("qwen3-32b", "mistral-small-3.2-24b", "llama-3.1-8b", "gemma-3-27b", "gemma-3-12b", "glm-4-32b-0414")


def e2_effects(mode, model):
    if model.startswith(("gpt", "deepseek")) or model in OPEN_API:  # API judges on the Qwen3-8B layouts
        path = RES.parent / "out" / "e2_position_label" / "api" / f"report_e2_{model}_{mode}.md"
    else:
        name = f"report_e2_{mode}_{model}.md"
        # Queue 10 writes E2 reports to out/; older snapshots kept a copy in results/.
        path = next(p for p in (RES.parent / "out" / "e2_position_label" / name, RES / "e2_position_label" / name)
                    if p.exists())
    text = path.read_text(encoding="utf-8")
    out, stratum = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            stratum = "one" if "one_correct_pair" in line else "both"
        m = ROW.match(line)
        if m:
            factor = "position" if "首位" in m.group(1) else "label"
            out[stratum, factor] = tuple(float(v) for v in m.group(2, 3, 4))
    return out


E2_NAMES = {"qwen3-4b": "Qwen3-4B (self)", "qwen3-8b": "Qwen3-8B (self)", "qwen3-32b": "Qwen3-32B†",
            "mistral-small-3.2-24b": "Mistral-Small-24B†", "llama-3.1-8b": "Llama-3.1-8B†",
            "gemma-3-27b": "Gemma-3-27B†", "gemma-3-12b": "Gemma-3-12B†",
            "glm-4-32b-0414": "GLM-4-32B‡", "deepseek-flash-prefill": "DeepSeek-V4.1-Flash",
            "gpt-5.4-mini": "GPT-5.4-mini", "gpt-5.5": "GPT-5.5"}


def fig_e2():
    # Forest plot: one row per judge, the slot effect (blue circle) and the label effect (orange diamond) as a dodged
    # pair with 95% intervals; three shaded groups. Within the two no-reasoning groups judges are sorted by their
    # slot effect when A is correct and B wrong.
    groups = [("Open-weight, no reasoning", [("direct", m) for m in ("qwen3-8b", "qwen3-4b") + OPEN_API], True),
              ("Hosted, no reasoning", [("direct", m) for m in ("deepseek-flash-prefill", "gpt-5.4-mini", "gpt-5.5")],
               True),
              ("With reasoning", [("think", m) for m in ("qwen3-8b", "qwen3-4b", "gpt-5.4-mini", "gpt-5.5")], False)]
    eff = {(mode, m): e2_effects(mode, m) for _, rows, _ in groups for mode, m in rows}
    layout, y = [], 0.0          # (y, kind, payload)
    for title, rows, sort in groups:
        if sort:
            rows = sorted(rows, key=lambda r: -eff[r]["one", "position"][0])
        layout.append((y, "hdr", title))
        y -= 0.95
        for r in rows:
            layout.append((y, "row", r))
            y -= 1.0
        y -= 0.35
    fig, axes = plt.subplots(1, 2, figsize=(COL + 0.1, 4.1), sharey=True)
    for ax, stratum, title in zip(axes, ("one", "both"), ("A correct, B wrong", "Both correct")):
        shade = False
        for gi, (gtitle, rows, _) in enumerate(groups):
            ys = [yy for yy, kind, p in layout if kind == "row" and p in rows]
            if gi % 2 == 1:
                ax.axhspan(min(ys) - 0.55, max(ys) + 1.45, color=BAND, zorder=0, linewidth=0)
        for yy, kind, payload in layout:
            if kind != "row":
                continue
            e = eff[payload]
            for factor, color, marker, ms, dy in (("position", BLUE, "o", 4.3, 0.17), ("label", ORANGE, "D", 3.6, -0.17)):
                d, lo, hi = e[stratum, factor]
                ax.plot([lo, hi], [yy + dy] * 2, color=color, linewidth=1.25, alpha=0.5, solid_capstyle="butt",
                        zorder=2)
                ax.plot(d, yy + dy, marker=marker, color=color, markersize=ms, linestyle="none", zorder=3,
                        markeredgecolor="white", markeredgewidth=0.35)
        ax.axvline(0, color=MUTED, linewidth=0.7, zorder=1)
        ax.set_xlim(-22, 88)
        ax.set_xticks([0, 25, 50, 75])
        ax.set_ylim(y + 0.6, 0.6)
        ax.set_title(title, pad=3, loc="center", fontsize=8, fontweight="bold")
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    rows = [(yy, p) for yy, kind, p in layout if kind == "row"]
    axes[0].set_yticks([yy for yy, _ in rows], [E2_NAMES[p[1]] for _, p in rows])
    for tick in axes[0].get_yticklabels():
        tick.set_color(INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.955), w_pad=0.7)
    head = matplotlib.transforms.blended_transform_factory(fig.transFigure, axes[0].transData)
    for yy, kind, p in layout:
        if kind == "hdr":
            fig.text(0.005, yy, p, transform=head, ha="left", va="center", fontsize=8, fontweight="bold", color=INK)
    x0, x1 = axes[0].get_position().x0, axes[1].get_position().x1
    fig.text((x0 + x1) / 2, axes[0].get_position().y0 - 0.05, "effect on P(choose A), pp", ha="center", va="top",
             fontsize=8)
    handles = [Line2D([], [], color=c, marker=m, markersize=s, linewidth=1.25, alpha=1, label=l,
                      markeredgecolor="white", markeredgewidth=0.35)
               for c, m, s, l in ((BLUE, "o", 4.3, "A listed first (slot)"),
                                  (ORANGE, "D", 3.6, "A printed “Solution 1” (label)"))]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=((x0 + x1) / 2, 0.955),
               handlelength=1.5, columnspacing=1.0)
    fig.savefig(HERE / "e2_forest.pdf")   # per-stratum detail, appendix
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: which carrier drives the order effect (data: carrier_data.py -> carrier_data.json)
# ---------------------------------------------------------------------------
GROUP_STYLE = {"open": dict(color=BLUE, marker="o", ms=4.6, label="open-weight, no reasoning"),
               "hosted": dict(color=AQUA, marker="s", ms=4.2, label="hosted, no reasoning"),
               "think": dict(color=VIOLET, marker="^", ms=4.8, label="with reasoning")}
# Label offsets in points per (panel, judge key): (dx, dy, ha). Unlisted points stay unlabelled in that panel.
CARRIER_LABELS = {
    "a": {"qwen3-4b": (5, 1, "left"), "qwen3-8b": (5, -1, "left"), "qwen3-32b": (5, -2, "left"),
          "mistral": (3, -7, "left"), "llama": (5, 0, "left"), "gemma27": (5, 0, "left"),
          "glm": (-5, 3, "right"), "gemma12": (-5, -4, "right"), "deepseek": (0, -7, "center"),
          "gpt-mini": (5, 0, "left"), "gpt-5.5": (5, 1, "left"), "qwen3-8b-think": (4, 4, "left"),
          "gpt-mini-think": (-3, 6, "center"), "gpt-5.5-think": (-5, -3, "right")},
    "b": {"deepseek": (5, 0, "left"), "gpt-mini": (-5, 0, "right"), "gpt-5.5": (-5, 0, "right"),
          "gpt-5.5-think": (-5, -6, "right"), "gpt-mini-think": (-5, 6, "right"), "qwen3-8b-think": (5, 0, "left"),
          "llama": (5, -3, "left"), "qwen3-4b": (5, 1, "left")},
    "c": {"gpt-5.5-think": (-5, -2, "right")},
}


def fig_carrier():
    import json
    data = json.loads((HERE / "carrier_data.json").read_text(encoding="utf-8"))
    J = data["judges"]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.3), sharey=True, gridspec_kw=dict(width_ratios=[1.45, 1, 1]))

    def dot(ax, j, cross=False):
        st = GROUP_STYLE[j["group"]]
        hollow = j["mode"] == "think"
        if cross:
            ax.plot([j["label_lo"], j["label_hi"]], [j["slot"]] * 2, color=st["color"], lw=0.9, alpha=0.4, zorder=2)
            ax.plot([j["label"]] * 2, [j["slot_lo"], j["slot_hi"]], color=st["color"], lw=0.9, alpha=0.4, zorder=2)
        ax.plot(j["_x"], j["slot"], marker=st["marker"], markersize=st["ms"], linestyle="none", zorder=4,
                color=st["color"], markerfacecolor="white" if hollow else st["color"],
                markeredgecolor=st["color"] if hollow else "white", markeredgewidth=0.9 if hollow else 0.4)

    def name(ax, j, panel):
        off = CARRIER_LABELS[panel].get(j["key"])
        if off:
            dx, dy, ha = off
            ax.annotate(j["name"], (j["_x"], j["slot"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                        va="center", fontsize=6.5, color=INK2, zorder=5)

    # (a) slot effect against label effect, diagonal splits the two carriers
    ax = axes[0]
    lo, hi = -14, 40
    ax.fill_between([lo, hi], [lo, hi], [80, 80], color="#eef4fc", zorder=0, linewidth=0)
    ax.fill_between([lo, hi], [-10, -10], [lo, hi], color="#fdf1ea", zorder=0, linewidth=0)
    ax.plot([lo, hi], [lo, hi], color=FAINT, lw=0.8, zorder=1)
    ax.text(39, 73, "slot dominates", fontsize=7, color=INK2, style="italic", ha="right", va="top")
    ax.text(39.5, 30, "label\ndominates", fontsize=7, color=INK2, style="italic", ha="right", va="top",
            linespacing=1.0)
    for j in J:
        j["_x"] = j["label"]
        dot(ax, j, cross=True)
        name(ax, j, "a")
    ax.set_xlim(lo, hi)
    ax.set_ylim(-6, 76)
    ax.set_xticks([-10, 0, 10, 20, 30, 40])
    ax.set_yticks([0, 20, 40, 60])
    ax.set_xlabel("label effect: A printed “Solution 1”, pp")
    ax.set_ylabel("slot effect: A listed first, pp")
    ax.set_title("(a)  Which carrier dominates")

    # (b) lookup success against slot effect
    ax = axes[1]
    for j in J:
        j["_x"] = j["lookup"]
        dot(ax, j)
        name(ax, j, "b")
    ax.set_xlim(-2.5, 34.5)
    ax.set_xticks([0, 8, 16, 24, 32])
    ax.set_xlabel("lookups answered (of 32)")
    ax.set_title("(b)  Label lookup")
    ax.text(0.98, 0.97, f"Spearman ρ = {data['rho_lookup']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color=INK)

    # (c) accuracy against slot effect; Mistral and DeepSeek are equally accurate
    ax = axes[2]
    for j in J:
        j["_x"] = j["acc"]
        dot(ax, j)
        name(ax, j, "c")
    m = next(j for j in J if j["key"] == "mistral")
    d = next(j for j in J if j["key"] == "deepseek")
    ax.annotate("", xy=(m["acc"] + 1.3, d["slot"] + 2), xytext=(m["acc"] + 1.3, m["slot"] - 2),
                arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0))
    ax.text(m["acc"] + 2.2, (m["slot"] + d["slot"]) / 2, "same\naccuracy", fontsize=6.3, color=MUTED, va="center")
    ax.text(m["acc"] + 2.2, m["slot"] - 3.5, "Mistral-24B", fontsize=6.5, color=INK2, va="center")
    ax.text(m["acc"] + 2.2, d["slot"] + 3.5, "DeepSeek", fontsize=6.5, color=INK2, va="center")
    ax.set_xlim(61, 101)
    ax.set_xticks([65, 75, 85, 95])
    ax.set_xlabel("selection accuracy, %")
    ax.set_title("(c)  Accuracy")
    ax.text(0.98, 0.97, f"Spearman ρ = {data['rho_acc']:.2f}", transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color=INK)
    for ax in axes:
        ax.grid(True)
    for ax in axes[1:]:
        ax.tick_params(labelleft=True)
    handles = []
    for g in ("open", "hosted", "think"):
        st = GROUP_STYLE[g]
        handles.append(Line2D([], [], marker=st["marker"], markersize=st["ms"], linestyle="none", label=st["label"],
                              color=st["color"], markerfacecolor="white" if g == "think" else st["color"],
                              markeredgecolor=st["color"] if g == "think" else "white",
                              markeredgewidth=0.9 if g == "think" else 0.4))
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.9)
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02), handletextpad=0.2)
    fig.savefig(HERE / "e2_carrier.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: attention (Qwen3-8B, direct select): early-layer slot attention vs choices; layerwise share explained
# ---------------------------------------------------------------------------
def fig_attention():
    s = load("summary.pkl")["attn"]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.8), gridspec_kw=dict(width_ratios=[1, 1.25]))
    ax = axes[0]
    N = 8
    a = s[("qwen3-8b", "A", N)]
    early = np.mean(np.array(a["slot"])[:2], axis=0)
    early = early / early.sum()
    x = np.arange(1, N + 1)
    ax.bar(x - 0.19, 100 * early, width=0.34, color=BLUE, label="attention (layers 1–2)", zorder=2)
    ax.bar(x + 0.19, 100 * np.array(a["pick_share"]), width=0.34, color=INK2, label="choices", zorder=2)
    ax.set_xticks(x)
    ax.set_xlabel("slot ($N$ = 8)")
    ax.set_ylabel("share, %")
    ax.set_ylim(0, 72)
    ax.set_yticks([0, 20, 40, 60])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", handlelength=0.9, bbox_to_anchor=(-0.02, 1.0), ncol=1)
    ax = axes[1]
    c = s[("qwen3-8b", "choice")]
    ax.axhline(0, color=MUTED, linewidth=0.7)
    for N, col in zip((4, 8, 16, 32), SEQ):
        expl = np.array(c[N]["expl"])
        ax.plot(np.arange(1, len(expl) + 1), 100 * expl, color=col, label=f"$N$ = {N}", linewidth=1.1)
    ax.set_xlabel("layer")
    ax.set_ylabel("explained by attention, %")
    ax.set_ylim(-15, 60)
    ax.set_yticks([0, 25, 50])
    ax.set_xlim(0, 37)
    ax.set_xticks([1, 12, 24, 36])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left", ncol=2, handlelength=1.1, bbox_to_anchor=(-0.02, 1.0))
    fig.tight_layout(w_pad=0.8)
    fig.savefig(HERE / "attention.pdf")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: when selection beats voting, fix rate against break rate (data: gonogo/selection_map.py)
# ---------------------------------------------------------------------------
MAP_JSON = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo\out\selection_map\selection_map.json")
# judge in selection_map.json, short name, label offset (points) at the duel-posterior point
MAP_ROWS = [  # (selector in selection_map.json, row label, marker); one group per candidate type
    ("direct", [("Qwen3-8B, one call", "Qwen3-8B, one call", "o"), ("Qwen3-8B, duel posterior", "duel posterior", "D"),
                ("Qwen3-8B thinking, one call", "with reasoning", "^"),
                ("Qwen3-4B, one call", "Qwen3-4B, one call", "o"), ("Qwen3-4B, duel posterior", "duel posterior", "D"),
                ("Qwen3-4B thinking, one call", "with reasoning", "^"),
                ("DeepSeek, one call", "DeepSeek, one call", "o"), ("DeepSeek, duel posterior", "duel posterior", "D"),
                ("Llama-3.1-8B, one call", "Llama-3.1-8B, one call", "o"),
                ("Llama-3.1-8B, duel posterior", "duel posterior", "D")]),
    ("thinking", [("Qwen3-4B thinking, all", "all 8-subsets", "^"),
                  ("Qwen3-4B thinking, gated", "split vote, t ≤ 3", "^")]),
]


def fig_selection_map(groups=("direct",), out="selection_map.pdf"):
    """Body figure: non-thinking candidates only (2026-12-04 cut); groups=("direct", "thinking") gives the old figure."""
    import json
    data = json.loads(MAP_JSON.read_text(encoding="utf-8"))
    P = {p["selector"]: p for p in data["points"]}
    tp = data["thinking_population"]
    rho_of = {"Qwen3-4B thinking, all": tp["rho_all"], "Qwen3-4B thinking, gated": tp["rho_gated"]}
    map_rows = [(g, rows) for g, rows in MAP_ROWS if g in groups]
    span = sum(len(rows) + 1.35 for _, rows in map_rows) - 0.25
    height = 0.29 + 1.91 * span / 14.4          # 2.2 in for both groups, as before
    fig, ax = plt.subplots(figsize=(COL, height))
    ax.set_xscale("log")
    xlo, xhi = 0.3, 60
    y, ys, heads = 0.0, {}, []
    for g, rows in map_rows:
        heads.append((g, y))
        y -= 1.0
        for key, _, _ in rows:
            ys[key] = y
            y -= 1.0
        y -= 0.35
    ytop, ybot = 0.6, y + 0.9
    rd = P["Qwen3-8B, one call"]["rho"]
    d_rows = [ys[k] for k, _, _ in map_rows[0][1]]
    ax.fill_betweenx([max(d_rows) + 0.5, min(d_rows) - 0.5], rd, xhi, color="#eef4fc", lw=0, zorder=0)
    ax.plot([rd, rd], [max(d_rows) + 0.5, min(d_rows) - 0.5], color=BLUE, lw=0.9, zorder=1)
    ax.text(rd * 1.06, max(d_rows) + 0.75, f"ρ = {rd:.1f}", fontsize=6.3, color=BLUE, va="center", ha="left")
    for g, rows in map_rows:
        col = BLUE if g == "direct" else VIOLET
        for key, label, mk in rows:
            p, yy = P[key], ys[key]
            if g == "thinking":
                rho = rho_of[key]
                ax.fill_betweenx([yy + 0.42, yy - 0.42], rho, xhi, color="#f0eefc", lw=0, zorder=0)
                ax.plot([rho, rho], [yy + 0.42, yy - 0.42], color=VIOLET, lw=0.9, zorder=1)
                ax.text(rho * 0.94, yy + 0.3, f"ρ = {rho:.1f}", fontsize=6.3, color=VIOLET, va="center", ha="right")
            lo, hi = p["ci"]["ratio"]
            ax.plot([max(lo, xlo), min(hi, xhi)], [yy, yy], color=col, lw=0.8, alpha=0.45, zorder=2,
                    solid_capstyle="butt")
            hollow = mk == "o"
            ax.plot(p["ratio"], yy, marker=mk, ms={"o": 4.2, "D": 3.7, "^": 4.8}[mk], ls="none", zorder=4,
                    color="white" if hollow else col, mec=col if hollow else "white", mew=0.9 if hollow else 0.4)
            ax.text(xhi * 1.12, yy, f"{p['gain']:+.1f}".replace("-", "−"), fontsize=6.3, color=INK, va="center", ha="left")
            ax.text(xlo / 1.12, yy, label, fontsize=6.3, color=INK2 if label[0].islower() else INK, va="center",
                    ha="right")
    names = {"direct": "Non-thinking candidates (MATH500, AIME/HMMT)", "thinking": "Thinking candidates (AIME/HMMT), Qwen3-4B"}
    for g, yy in heads:
        ax.text(xlo / 1.12, yy, names[g], fontsize=6.6, color=INK, fontweight="bold", va="center", ha="right")
    ax.text(xhi * 1.12, 0.0, "Δ, pp", fontsize=6.3, color=INK2, va="center", ha="left")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ybot, ytop)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.minorticks_off()
    ax.set_xlabel("fixes per break, $r/d$")
    fig.subplots_adjust(left=0.43, right=0.9, top=1 - 0.022 / height, bottom=0.286 / height)
    fig.savefig(HERE / out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure (body): fixes per break of each judge, one call vs duel posterior, against the rho of three pools
# (data: gonogo/paper_judges_numbers.py -> out/judges/paper_numbers.json; E1 natural sets with N in {4, 8})
# ---------------------------------------------------------------------------
JUDGE_JSON = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo\out\judges\paper_numbers.json")
POOL_RHO = [("AIME", 0.637, AQUA), ("E1", None, MUTED), ("MATH-train", 0.818, BLUE)]   # M of the pool; E1 from data


def fig_judges_rd(out="judges_rd.pdf"):
    import json
    data = json.loads(JUDGE_JSON.read_text(encoding="utf-8"))["e1"]
    order = sorted(data, key=lambda j: data[j]["selectors"]["duel posterior"]["ratio"])
    height = 1.95
    fig, ax = plt.subplots(figsize=(COL, height))
    ax.set_xscale("log")
    xlo, xhi = 0.5, 20
    M_e1 = data["qwen3-8b"]["majority"] / 100
    n = len(order)
    for name, M, col in POOL_RHO:
        M = M_e1 if M is None else M
        rho = M / (1 - M)
        ax.plot([rho, rho], [-0.6, n - 0.35], color=col, lw=0.9, zorder=1, ls="-" if name != "E1" else (0, (2, 1.5)))
        dx, ha = {"AIME": (0.96, "right"), "E1": (1.04, "left"), "MATH-train": (1.05, "left")}[name]
        ax.text(rho * dx, n - 0.2, f"{name}\nρ = {rho:.1f}", fontsize=5.9, color=col, va="bottom", ha=ha,
                linespacing=0.95)
    for y, j in enumerate(order):
        one, duel = data[j]["selectors"]["one call"], data[j]["selectors"]["duel posterior"]
        lo, hi = duel["ratio_ci"]
        ax.plot([max(lo, xlo), min(hi, xhi)], [y, y], color=INK2, lw=0.8, alpha=0.5, zorder=2, solid_capstyle="butt")
        ax.annotate("", xy=(duel["ratio"], y), xytext=(one["ratio"], y),
                    arrowprops=dict(arrowstyle="-|>", color=FAINT, lw=0.7, shrinkA=2.5, shrinkB=3.2,
                                    mutation_scale=5), zorder=2)
        ax.plot(one["ratio"], y, marker="o", ms=4.0, ls="none", color="white", mec=INK2, mew=0.8, zorder=4)
        ax.plot(duel["ratio"], y, marker="D", ms=3.8, ls="none", color=INK, mec="white", mew=0.4, zorder=4)
        ax.text(xlo / 1.1, y, data[j]["label"].replace("-V4.1-Flash", ""), fontsize=6.4, color=INK, va="center",
                ha="right")
        ax.text(xhi * 1.08, y, f"{duel['gain']:+.1f}".replace("-", "−"), fontsize=6.3, color=INK, va="center",
                ha="left")
    ax.text(xhi * 1.08, n - 0.2, "Δ, pp", fontsize=5.9, color=INK2, va="bottom", ha="left")
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(-0.6, n + 0.75)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    ax.set_xticks([0.5, 1, 2, 5, 10, 20])
    ax.set_xticklabels(["0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("fixes per break, $r/d$")
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="white", mec=INK2, mew=0.8, ms=4.0, label="one call"),
                       Line2D([], [], marker="D", ls="none", color=INK, mec="white", mew=0.4, ms=3.8,
                              label="duel posterior")],
              loc="lower right", bbox_to_anchor=(1.0, -0.02), fontsize=6.2, handletextpad=0.2, borderaxespad=0.1)
    fig.subplots_adjust(left=0.2, right=0.9, top=0.985, bottom=0.17)
    fig.savefig(HERE / out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: registered predictions against observed gains (data: gonogo/out/oos/oos_results.json, written by
# oos_analyze.py, and gonogo/out/judges/judges_results.json, written by judges_analyze.py; nothing recomputed here)
# ---------------------------------------------------------------------------
OOS_JSON = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo\out\oos\oos_results.json")
JRES_JSON = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo\out\judges\judges_results.json")
PRED_POOL = {"math_train": ("MATH-train", BLUE), "aime_old": ("AIME", AQUA)}
PRED_NOTE = {  # (test, selector or judge, pool) -> (label, dx, dy, ha) in points
    ("1", "thinking one call", "aime_old"): ("one call with\nreasoning", -5, -1, "right"),
    ("1", "thinking one call", "math_train"): ("one call with\nreasoning", 5, -3, "left"),
    ("1", "one call", "math_train"): ("one call", 5, 0, "left"),
    ("1", "duel posterior", "aime_old"): ("duels, Qwen3-8B", 5, -1, "left"),
    ("2", "qwen3-32b", "aime_old"): ("duels, Qwen3-32B", 5, 2, "left"),
}


def fig_predict(out="predict.pdf"):
    import json
    q = json.loads(OOS_JSON.read_text(encoding="utf-8"))["cells"]
    j = json.loads(JRES_JSON.read_text(encoding="utf-8"))["cells"]
    pts = [("1", c["selector"], c) for c in q] + [("2", c["judge"], c) for c in j if c["selector"] == "duel posterior"]
    fig, ax = plt.subplots(figsize=(COL, 2.25))
    lo, hi = -17, 27
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (2, 1.5)), zorder=1)
    ax.axhline(0, color=FAINT, lw=0.6, zorder=1)
    ax.axvline(0, color=FAINT, lw=0.6, zorder=1)
    for test, key, c in pts:
        _, col = PRED_POOL[c["pool"]]
        x, y = c["gain_hat"], c["gain"]
        ax.plot([x, x], c["gain_ci"], color=col, lw=0.8, alpha=0.45, zorder=2, solid_capstyle="butt")
        dec = bool(c["decisive"])
        mk = "o" if test == "1" else "D"
        ax.plot(x, y, marker=mk, ms=4.2 if mk == "o" else 3.7, ls="none", color=col if dec else "white",
                mec=col if not dec else "white", mew=0.9 if not dec else 0.5, zorder=4)
        note = PRED_NOTE.get((test, key, c["pool"]))
        if note:
            lab, dx, dy, ha = note
            ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.9, ha=ha, va="center",
                        color=INK, linespacing=0.95)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("registered prediction $\\hat\\Delta$ (pp)")
    ax.set_ylabel("observed gain over voting $\\Delta$ (pp)")
    ax.set_xticks([-10, 0, 10, 20])
    ax.set_yticks([-10, 0, 10, 20])
    h = [Line2D([], [], marker="s", ls="none", color=BLUE, ms=4, label="MATH-train ($\\rho$ = 4.5)"),
         Line2D([], [], marker="s", ls="none", color=AQUA, ms=4, label="AIME ($\\rho$ = 1.8)"),
         Line2D([], [], marker="o", ls="none", color=INK2, mec="white", mew=0.5, ms=4.2, label="test 1: Qwen3-8B, 5 selectors"),
         Line2D([], [], marker="D", ls="none", color=INK2, mec="white", mew=0.5, ms=3.7, label="test 2: duels, 4 new judges"),
         Line2D([], [], marker="o", ls="none", color="white", mec=INK2, mew=0.9, ms=4.2, label="hollow: not decisive"),
         Line2D([], [], color=MUTED, lw=0.8, ls=(0, (2, 1.5)), label="prediction exact")]
    ax.legend(handles=h, loc="upper left", fontsize=5.9, handletextpad=0.15, borderaxespad=0.1, labelspacing=0.25)
    ax.set_aspect("equal")
    fig.subplots_adjust(left=0.16, right=0.98, top=0.98, bottom=0.17)
    fig.savefig(HERE / out)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure: compute against accuracy (data: gonogo/compute_pareto.py -> out/compute/compute_rows.json)
# ---------------------------------------------------------------------------
COMPUTE_JSON = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo\out\compute\compute_rows.json")
NONREASON = [("one call", "one call"), ("3-order vote", "3-order vote"), ("listwise posterior", "listwise posterior"),
             ("duel posterior", "duel posterior")]
PARETO_OFFSET = {"one call": (4, -3, "left"), "3-order vote": (4, -3, "left"), "listwise posterior": (0, -10, "center"),
                 "duel posterior": (-4, 3, "right")}


def _pareto_panel(ax, rows, w, small=False):
    def pipe(name):
        x = np.mean([r["cand_P"] + r["selP"][name] + w * (r["cand_G"] + r["selG"][name]) for r in rows]) / 1e3
        return x, 100 * np.mean([r["acc"][name] for r in rows])
    xs, ys = [], []
    for e in range(0, 200):
        if any(e > r["n_rest"] for r in rows):
            break
        xs.append(np.mean([r["cand_P"] + w * (r["cand_G"] + e * r["mean_sample_G"]) for r in rows]) / 1e3)
        ys.append(100 * np.mean([r["curve"][e] for r in rows]))
    ax.plot(xs, ys, color=BLUE, lw=1.6, zorder=2)
    ax.text(xs[-1], ys[-1] - 1.2, "majority vote,\nmore samples", color=BLUE, ha="right", va="top", fontsize=6.0,
            linespacing=0.95)
    for name, lab in NONREASON:
        x, y = pipe(name)
        hero = name == "duel posterior"
        ax.plot(x, y, marker="o", ms=4.6 if hero else 3.8, ls="none", color=ORANGE if hero else INK2, zorder=4, **RING)
        dx, dy, ha = PARETO_OFFSET[name]
        ax.annotate(lab, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=6.0, ha=ha,
                    va="bottom" if dy > 0 else "top", color=INK)
    x, y = pipe("think one call")
    sx = np.mean([r["solo"]["P"] + w * r["solo"]["G"] for r in rows]) / 1e3
    sy = 100 * np.mean([r["solo"]["acc"] for r in rows])
    for (px, py), lab, off in (((x, y), "selector\nwith reasoning", (0, -4)), ((sx, sy), "solve alone,\nreasoning", (0, -4))):
        ax.plot(px, py, marker="D", ms=3.8, ls="none", color="white", mec=VIOLET, mew=0.9, zorder=4)
        ax.annotate(lab, (px, py), xytext=off, textcoords="offset points", fontsize=5.8, ha="center", va="top",
                    color=VIOLET, linespacing=0.95)
    ax.set_xlim(0, None)
    ax.set_ylim(58, 94)
    ax.set_xlabel("tokens per set (thousands)" + ("" if small else f", decode = {w}× prefill"))
    ax.grid(axis="x", visible=False)


def fig_pareto(out="pareto.pdf"):
    import json
    rows = [r for r in json.loads(COMPUTE_JSON.read_text(encoding="utf-8")) if r["solo"] is not None]
    fig, ax = plt.subplots(figsize=(COL, 1.85))
    _pareto_panel(ax, rows, 4)
    ax.set_ylabel("accuracy (%)")
    fig.subplots_adjust(left=0.13, right=0.985, top=0.97, bottom=0.2)
    fig.savefig(HERE / out)
    plt.close(fig)


def fig_pareto_weights(out="pareto_weights.pdf"):
    import json
    rows = [r for r in json.loads(COMPUTE_JSON.read_text(encoding="utf-8")) if r["solo"] is not None]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 1.9), sharey=True)
    for ax, w in zip(axes, (1, 4, 10)):
        _pareto_panel(ax, rows, w, small=True)
        ax.set_title(f"decode token = {w}× prefill token", fontsize=7.5)
    axes[0].set_ylabel("accuracy (%)")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88, bottom=0.2, wspace=0.12)
    fig.savefig(HERE / out)
    plt.close(fig)


if __name__ == "__main__":
    fig_judges_rd()       # run gonogo/paper_judges_numbers.py first when the judge data change
    fig_predict()         # registered predictions vs observed gains (oos_results.json, judges_results.json)
    fig_pareto()        # run gonogo/compute_pareto.py first when its inputs change
    fig_pareto_weights()
    fig_slot_prior()
    fig_selection_vs_n()
    fig_position_curves()
    fig_e2()            # appendix forest plot (e2_forest.pdf)
    fig_carrier()       # Figure 2 (e2_carrier.pdf); run carrier_data.py first when the E2 data change
    fig_attention()
    fig_selection_map()   # run gonogo/selection_map.py first when its inputs change
    print("wrote", sorted(p.name for p in HERE.glob("*.pdf")))
