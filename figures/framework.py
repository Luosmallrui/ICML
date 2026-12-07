"""Framework figure for Section 8 (the decision-theoretic selection rule). Writes framework.pdf.

All numbers drawn here come from the paper's results: slot shares (Qwen3-8B, direct, N = 8; Section 6), the duel
matrix of a real set (MATH500 problem 100, N = 8: majority voting picks the wrong answer 15, the duel Borda sum the
correct 145), and the effects reported in Sections 7-8.

  python paper/figures/framework.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED, LIGHT = "#1b1b1a", "#52514e", "#8c8b86", "#c3c9d1"
GOOD, BAD = "#0f7a54", "#b3261e"
# panel families: (background, header/border, title ink)
PAL = {"diag": ("#f6f7f9", "#dfe3ea", "#3c4653"), "list": ("#f2f7fd", "#d3e3f8", "#1c5cab"),
       "duel": ("#f5f3fd", "#dedaf7", "#4a3aa7"), "em": ("#f0f8f5", "#cdebdf", "#0f7a54"),
       "out": ("#fdf7ef", "#f4e1c8", "#8a5110")}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "mathtext.fontset": "stix", "font.size": 7, "pdf.fonttype": 42})
W, H = 6.75, 3.12
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, fc, ec, lw=0.8, r=0.06, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=z))


def panel(x, y, w, h, kind, num, title):
    bg, head, ink = PAL[kind]
    box(x, y, w, h, bg, head, lw=0.9)
    box(x, y + h - 0.21, w, 0.21, head, head, lw=0, r=0.06, z=1.5)
    ax.add_patch(Rectangle((x, y + h - 0.21), w, 0.09, fc=head, ec="none", zorder=1.6))
    ax.add_patch(Circle((x + 0.13, y + h - 0.105), 0.065, fc=ink, ec="none", zorder=3))
    ax.text(x + 0.13, y + h - 0.107, str(num), fontsize=6.4, fontweight="bold", color="white", ha="center",
            va="center", zorder=4)
    ax.text(x + 0.24, y + h - 0.105, title, fontsize=7.5, fontweight="bold", color=ink, va="center", zorder=3)


def text(x, y, s, size=6.4, color=INK, **kw):
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=size, color=color, zorder=4, **kw)


def tag(x, y, s, good=True, size=5.9):
    c = GOOD if good else BAD
    ax.text(x, y, "✓" if good else "✗", fontsize=size + 0.6, color=c, va="center", zorder=4,
            fontfamily="DejaVu Sans", fontweight="bold")
    ax.text(x + 0.1, y, s, fontsize=size, color=c, va="center", zorder=4)


def arrow(x0, y0, x1, y1, color=MUTED, lw=0.9, ms=7):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw,
                                 zorder=5, shrinkA=0, shrinkB=0))


def chevron(x, y, color="#cfcbe9", w=0.12, h=0.26):
    ax.add_patch(Polygon([(x, y + h / 2), (x + w * 0.55, y + h / 2), (x + w, y), (x + w * 0.55, y - h / 2),
                          (x, y - h / 2), (x + w * 0.45, y)], closed=True, fc=color, ec="none", zorder=6))


def inset(x, y, w, h):
    a = fig.add_axes([x / W, y / H, w / W, h / H])
    a.set_facecolor("none")
    for s in a.spines.values():
        s.set_visible(False)
    a.tick_params(length=0, labelsize=5.6, colors=INK2, pad=1)
    return a


def doc_icon(x, y, s=0.17, color=INK2):
    ax.add_patch(Polygon([(x, y), (x + 0.75 * s, y), (x + 0.75 * s, y + 0.75 * s), (x + 0.5 * s, y + s), (x, y + s)],
                         closed=True, fc="white", ec=color, lw=0.7, zorder=4))
    for k in range(3):
        ax.plot([x + 0.12 * s, x + 0.6 * s], [y + (0.22 + 0.17 * k) * s] * 2, color=color, lw=0.5, zorder=5)


def llm_icon(x, y, s=0.27, color=BLUE):
    box(x, y, s, 0.78 * s, "white", color, lw=0.9, r=0.05, z=4)
    for dx in (0.32, 0.68):
        ax.add_patch(Circle((x + dx * s, y + 0.42 * s), 0.085 * s, fc=color, ec="none", zorder=5))
    ax.plot([x + 0.5 * s, x + 0.5 * s], [y + 0.78 * s, y + 0.95 * s], color=color, lw=0.8, zorder=4)
    ax.add_patch(Circle((x + 0.5 * s, y + 0.98 * s), 0.032, fc=color, ec="none", zorder=5))


TOP_Y, TOP_H = 1.0, 2.07
BOT_Y, BOT_H = 0.04, 0.88

# ------------------------------------------------------------------ 1 diagnosis
panel(0.05, TOP_Y, 1.87, TOP_H, "diag", 1, "Position-bound selection")
doc_icon(0.15, 2.6)
text(0.37, 2.73, "problem $x$ and $N$ sampled", size=6.3)
text(0.37, 2.62, "candidates with final answers", size=6.3)
ans = ["15", "145", "15", "70", "15", "325", "145", "115"]
for i, a in enumerate(ans):
    xx = 0.14 + i * 0.217
    ec = AQUA if a == "145" else ("#9aa3af" if a == "15" else LIGHT)
    box(xx, 2.22, 0.185, 0.24, "white", ec, lw=1.0 if a == "145" else 0.8, r=0.03, z=3)
    text(xx + 0.092, 2.39, f"S{i + 1}", size=5.0, color=MUTED, ha="center")
    text(xx + 0.092, 2.28, a, size=5.8, color=GOOD if a == "145" else INK, ha="center",
         fontweight="bold" if a == "145" else "normal")
text(0.14, 2.12, "correct: 145 (2 votes); majority: 15 (3, wrong)", size=5.5, color=MUTED)
llm_icon(0.16, 1.66, s=0.28)
text(0.3, 1.57, "selector", size=5.6, color=INK2, ha="center")
arrow(0.5, 1.77, 0.62, 1.77)
a1 = inset(0.66, 1.43, 1.2, 0.47)
share = [57.8, 6.9, 2.2, 3.4, 5.9, 5.3, 7.8, 10.6]
a1.bar(range(1, 9), share, width=0.62, color=[BLUE] + ["#a9c7ee"] * 7)
a1.set_xticks(range(1, 9))
a1.set_yticks([])
a1.set_ylim(0, 70)
a1.text(1.55, 55, "58% of choices", fontsize=5.6, color=BLUE, va="center")
a1.set_xlabel("slot ($N$ = 8, direct)", fontsize=5.4, color=INK2, labelpad=1)
tag(0.12, 1.2, "divide by slot prior: −5 to −8 pp", good=False, size=5.7)
tag(0.12, 1.09, "vote over all $N$ rotations: −15 pp", good=False, size=5.7)
chevron(1.94, 2.03)

# ------------------------------------------------------------------ 2 listwise posterior
panel(2.1, TOP_Y, 2.26, TOP_H, "list", 2, "Listwise posterior  (Eq. 1)")
box(2.16, 2.23, 1.1, 0.6, "white", PAL["list"][1], lw=0.7, r=0.04, z=2)
text(2.22, 2.74, "selector channel", size=6.1, color=PAL["list"][2], fontweight="bold")
text(2.22, 2.6, r"$P(s\mid z)=\mathrm{softmax}_s(\alpha_s+\beta_s z_s)$", size=6.5)
a2 = inset(2.47, 2.26, 0.72, 0.24)
a2.barh([1, 0], [0.74, 2.5], height=0.62, color=[BLUE, "#a9c7ee"])
a2.set_yticks([1, 0], ["slot 1", "middle"])
a2.set_xticks([])
a2.set_xlim(0, 3.9)
a2.text(0.82, 1, r"$\beta=0.74$", fontsize=5.6, va="center", color=INK2)
a2.text(2.58, 0, "2.4–2.7", fontsize=5.6, va="center", color=INK2)
box(3.31, 2.23, 0.98, 0.6, "white", PAL["list"][1], lw=0.7, r=0.04, z=2)
text(3.37, 2.74, "count prior", size=6.1, color=PAL["list"][2], fontweight="bold")
text(3.37, 2.6, r"$P(a^*\!=a\mid n)\propto e^{\gamma n_a}$", size=6.5)
a3 = inset(3.39, 2.29, 0.83, 0.2)
a3.bar(range(5), [3, 2, 1, 1, 1], width=0.6, color=["#9aa3af", AQUA, LIGHT, LIGHT, LIGHT])
a3.set_xticks(range(5), ["15", "145", "70", "325", "115"])
a3.tick_params(labelsize=5.0)
a3.set_yticks([])
text(2.16, 2.1, "Bayes decision; call $m$ scored by its expected log-likelihood:", size=5.9, color=INK2)
text(2.16, 1.88, r"$\mathrm{score}(a)=\gamma n_a+\sum_m\left[\sum_{s\in S_m(a)} p_{ms}\beta_s"
     r"-\log\left(1+\sum_{s\in S_m(a)}\pi_s(e^{\beta_s}-1)\right)\right]$", size=6.15)
text(2.16, 1.62, r"first order:  $\sum_{s\in S_m(a)}\beta_s\,(p_{ms}-\pi_s)$", size=6.5)
text(2.16, 1.45, "subtracts the mass that position alone predicts,", size=5.8, color=MUTED)
text(2.16, 1.35, "where calibration divides by the prior", size=5.8, color=MUTED)
tag(2.16, 1.2, "repairs rotation: +14.9 pp (8B), +10.0 pp (4B)", size=5.7)
tag(2.16, 1.09, "one call adds little: ≤ 0.1 nats in slot 1", good=False, size=5.7)
chevron(4.38, 2.03)

# ------------------------------------------------------------------ 3 order-balanced duels
panel(4.53, TOP_Y, 2.18, TOP_H, "duel", 3, "Order-balanced duels  (Eq. 2)")
for k, (l, r) in enumerate((("15", "145"), ("145", "15"))):
    yy = 2.72 - k * 0.19
    box(4.6, yy - 0.075, 0.42, 0.15, "white", PAL["duel"][1], lw=0.7, r=0.03, z=3)
    text(4.81, yy, f"{l}  |  {r}", size=5.8, ha="center")
text(5.08, 2.72, r"$\mathrm{logit}\,p_{ab}=h+s_a-s_b+\varepsilon_{ab}$", size=6.3)
text(5.08, 2.53, r"$d_{ab}=\frac{1}{2}(\mathrm{logit}\,p_{ab}-\mathrm{logit}\,p_{ba})$", size=6.3)
text(5.08, 2.4, "first-slot advantage $h$ cancels", size=5.6, color=MUTED)
M = np.array([[0.0, -2.12, -0.94, 3.56, -0.38], [2.12, 0.0, 3.06, 6.25, 0.25], [0.94, -3.06, 0.0, 5.69, -0.63],
              [-3.56, -6.25, -5.69, 0.0, -4.38], [0.38, -0.25, 0.63, 4.38, 0.0]])
keys = ["115", "145", "15", "325", "70"]
a4 = inset(4.78, 1.5, 0.66, 0.66)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [ORANGE, "#fbf8f4", VIOLET])
a4.imshow(M, cmap=cmap, vmin=-6.5, vmax=6.5)
a4.set_xticks([])
a4.set_yticks(range(5), keys)
a4.tick_params(labelsize=5.2)
a4.set_title("$d_{ab}$ (row beats column)", fontsize=5.5, color=INK2, pad=1.5)
arrow(5.47, 1.83, 5.58, 1.83)
borda = M.sum(1)
a5 = inset(5.62, 1.5, 0.42, 0.66)
a5.barh(range(5), borda, height=0.62, color=[AQUA if k == "145" else LIGHT for k in keys])
a5.set_ylim(4.5, -0.5)
a5.set_yticks([])
a5.set_xticks([])
a5.axvline(0, color=MUTED, lw=0.5)
a5.set_title(r"Borda $b_a$", fontsize=5.5, color=INK2, pad=1.5)
text(6.12, 2.08, "answer effect", size=5.6, color=INK2)
text(6.12, 1.94, r"$s_a=\delta z_a+u_a$", size=6.2)
text(6.12, 1.8, r"$u_a\sim\mathcal{N}(0,\tau^2)$", size=6.2)
text(6.12, 1.66, "shared by all", size=5.4, color=MUTED)
text(6.12, 1.57, "duels of $a$", size=5.4, color=MUTED)
text(4.6, 1.3, r"$\mathrm{score}(a)=\gamma n_a+\frac{\delta}{\sigma_\varepsilon^2+K\tau^2}\sum_{b\neq a} d_{ab}$", size=7.0)
tag(4.6, 1.11, "+6.1 pp vs voting (8B), +7.0 (32B); registered", size=5.6)

# ------------------------------------------------------------------ 4 label-free EM
panel(0.05, BOT_Y, 2.32, BOT_H, "em", 4, "Fitting without labels (EM)")
text(0.14, 0.64, r"E-step:  $q(a)=\mathrm{softmax}_a\left(\gamma n_a+\frac{\delta\, b_a}{\sigma_\varepsilon^2+K\tau^2}\right)$",
     size=6.5)
text(0.14, 0.46, r"M-step:  $\gamma$,  and $(\delta,\tau^2,\sigma_\varepsilon^2)$ from $b$ and", size=6.3)
text(0.14, 0.33, r"$C=\|d\|^2-\|b\|^2/K$, since $D^\top D=KI$ on $\mathbf{1}^\perp$", size=6.3)
tag(0.14, 0.15, "within 2 pp of supervised; beats voting for 3 of 4 judges", size=5.7)

# ------------------------------------------------------------------ 5 count-free duels
panel(2.45, BOT_Y, 2.18, BOT_H, "em", 5, "Duels without answer keys")
cx, cy, rr = 2.79, 0.37, 0.22
pts = [(cx + rr * np.cos(t), cy + rr * np.sin(t)) for t in np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, 9)[:-1]]
for i, j in ((0, 3), (1, 5), (2, 6), (4, 7), (0, 5)):
    ax.plot([pts[i][0], pts[j][0]], [pts[i][1], pts[j][1]], color=PAL["em"][2], lw=1.0, alpha=0.75, zorder=3)
for k, (px, py) in enumerate(pts):
    ok = k in (1, 4, 6)
    ax.add_patch(Circle((px, py), 0.042, fc=AQUA if ok else "white", ec=PAL["em"][2], lw=0.8, zorder=4))
text(3.1, 0.64, "8 candidates, 5 random pairs", size=6.0)
text(3.1, 0.53, "in both orders; least squares:", size=6.0)
text(3.1, 0.38, r"$\min_s\sum_{(a,b)\in G}(d_{ab}-s_a+s_b)^2$", size=6.4)
tag(3.1, 0.22, "71.2% vs 61.5% (3-order vote)", size=5.7)
text(3.2, 0.11, "Qwen3-8B, 0.87× tokens, post hoc", size=5.3, color=MUTED)

# ------------------------------------------------------------------ 6 regimes
panel(4.71, BOT_Y, 2.0, BOT_H, "out", 6, r"When duels pay off: $r/d>\rho$")
rows = [("Qwen3-8B, Qwen3-32B", "beat voting", GOOD), ("DeepSeek (less position-bound)", "tie listwise", INK),
        ("Qwen3-4B (shared errors)", r"needs $\tau^2$", INK), ("Llama, GLM, Gemma (weak duels)", "no gain", BAD),
        (r"$r, d$ frozen on one pool", "predict new", GOOD)]
for k, (cond, res, c) in enumerate(rows):
    yy = 0.69 - k * 0.135
    ax.add_patch(Circle((4.81, yy), 0.026, fc=PAL["out"][2], ec="none", zorder=4))
    text(4.87, yy, cond, size=5.9, color=INK2)
    text(6.64, yy, res, size=5.9, color=c, ha="right", fontweight="bold")

fig.savefig(HERE / "framework.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(HERE / "framework.png", dpi=220, bbox_inches="tight", pad_inches=0.01)
print("wrote framework.pdf")
