"""Assemble the method-paper main.tex from the diagnostic version (backup) + new front/body + new appendices.
Moves (never deletes) the old body sections into the appendix. Writes paper/main.tex with CRLF line endings."""
import re
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parent
PAPER = Path(r"C:\Users\DELL\Downloads\attention\attention\paper")
REPO = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo")
old = (S / "main.before_method_2026-12-06.tex").read_text(encoding="utf-8").replace("\r\n", "\n")
SEP = "% ============================================================================\n"


def cut(text, start, end):
    i = text.index(start)
    j = text.index(end, i + len(start)) if end else len(text)
    return text[i:j]


def once(text, a, b):
    assert text.count(a) == 1, (text.count(a), a[:80])
    return text.replace(a, b)


pre = old[:old.index("\\icmltitlerunning")]
B = lambda name: SEP + "\\section{" + name + "}"
setup = cut(old, B("Diagnostic Methodology and Setup"), B("Selection Is Dominated by Primacy"))
primacy = cut(old, B("Selection Is Dominated by Primacy"), B("What Carries the Bias?"))
carrier = cut(old, B("What Carries the Bias?"), B("Is It Attention?"))
attention = cut(old, B("Is It Attention?"), B("Consequences for Best-of-$N$ Selection"))
mitig = cut(old, B("Consequences for Best-of-$N$ Selection"), B("When Can Selection Beat Voting?"))
mapsec = cut(old, B("When Can Selection Beat Voting?"), B("Discussion and Limitations"))
disc = cut(old, B("Discussion and Limitations"), SEP + "\\section*{Impact Statement}")
tail = old[old.index("\\bibliography{refs}"):]
bib, app = tail.split("\\appendix\n\\onecolumn\n")
app_secs = {}
parts = re.split(r"(?m)^(?=\\section\{)", app)
head_app = parts[0]
for p in parts[1:]:
    lab = re.search(r"\\label\{(app:[^}]+)\}", p).group(1)
    app_secs[lab] = p
for lab in app_secs:
    app_secs[lab] = app_secs[lab].replace("\\end{document}", "").rstrip("\n") + "\n"
assert set(app_secs) == {"app:prompts", "app:hosted", "app:tables", "app:attention", "app:e3", "app:e4", "app:carrier",
                         "app:method", "app:map"}, app_secs.keys()


def sub(block):
    block = block.replace(SEP, "", 1)
    return re.sub(r"(?m)^\\section\{", r"\\subsection{", block, count=1)


# ---- old Section 3 -> app:setup
setup = setup.replace(SEP, "", 1)
setup = once(setup, "\\section{Diagnostic Methodology and Setup}\n\\label{sec:setup}\n",
             "\\section{Setup of the Diagnostic Designs}\n\\label{app:setup}\\label{sec:setup}\n"
             "% Moved from the body (Section 3) when the paper became a method paper (2026-12-06).\n")
# ---- old Sections 4-7 and 9 -> app:diagnosis
disc_b = sub(disc)
disc_b = once(disc_b, "\\subsection{Discussion and Limitations}\n\\label{sec:discussion}\n",
              "\\subsection{Implications and Limits of the Diagnosis}\n\\label{sec:diag-discussion}\n")
# two sentences whose scope the method paper's experiments have widened (updated, not removed)
disc_b = once(disc_b, "The natural-set experiments cover Qwen3, DeepSeek and Llama, all on math problems with checkable answers; other judges see only the crossed design, open-weight ones via greedy labels.",
              "The natural-set experiments cover seven judges (\\cref{tab:main}), all on math problems with checkable answers; Mistral, Gemma-3-27B, GLM-4-32B and the GPT judges see only the crossed design, the open-weight ones via greedy labels.")
disc_b = once(disc_b, "The out-of-sample test of \\cref{eq:breakeven} covers one judge on math, and the posteriors' break rates rose on harder problems.",
              "The out-of-sample tests of \\cref{eq:breakeven} cover five judges on math (\\cref{sec:predict}), and the posteriors' break rates rose on harder problems.")
diagnosis = ("\\section{Diagnosis of Listwise Selection}\n\\label{app:diagnosis}\n"
             "% Moved from the body (former Sections 4--7 and the former discussion) when the paper became a method paper\n"
             "% (2026-12-06); text unchanged apart from section levels.\n"
             "This appendix holds the full diagnosis that \\cref{sec:diagnosis} summarizes. The designs are described in "
             "\\cref{app:setup}.\n\n"
             + sub(primacy) + sub(carrier) + sub(attention) + sub(mitig) + disc_b)
# ---- old Section 8 -> top of app:map (equations now in the body)
m = mapsec.replace(SEP, "", 1)
m = once(m, "\\section{When Can Selection Beat Voting?}\n\\label{sec:map}\n", "")
i, j = m.index("% Source: gonogo/out/selection_map/report_selection_map.md (selection_map.py)\nA simple identity"), \
    m.index("\\paragraph{Primacy costs breaks.}")
m = m[:i] + ("% Moved from the body (former Section 8, 2026-12-06); the identity and criterion are now \\cref{eq:fixbreak,eq:breakeven}.\n"
             "\\Cref{fig:map} places every selector of the natural sets (all $N$) on the scale of \\cref{eq:breakeven}.\n\n") + m[j:]
m = once(m, "\\begin{figure}[t]\n  \\centering\n", "\\begin{figure}[h]\n  \\centering\n")
m = once(m, "\\includegraphics[width=\\columnwidth]{figures/selection_map.pdf}", "\\includegraphics[width=0.55\\textwidth]{figures/selection_map.pdf}")
mp = app_secs["app:map"]
mp = once(mp, "\\section{When Selection Beats Voting: Details}\n\\label{app:map}\n",
          "\\section{When Selection Beats Voting: Details}\n\\label{app:map}\\label{sec:map}\n")
k = mp.index("\\paragraph{Accounting.}")
mp = mp[:k] + m + mp[k:]
# ---- app:method: framework figure moved to the body; equations referenced
me = app_secs["app:method"]
f0 = me.index("% Moved from the body (Section 8) to fit the page limit.\n\\begin{figure*}[h]")
f1 = me.index("\\end{figure*}\n", f0) + len("\\end{figure*}\n")
me = me[:f0] + me[f1:]
me = once(me, "\\section{Selection Rule, Duels and Decoys}\n", "\\section{Method Details, Duels and Decoys}\n")
me = once(me, "The corrections of \\cref{sec:mitigation} fail in how they aggregate. Here we derive the selection rule from the decision objective $\\arg\\max_a P(a^*{=}a\\mid n,\\mathcal O)$, for two kinds of observation $\\mathcal O$: listwise calls and order-balanced duels (overview in \\cref{fig:framework}).",
          "This appendix gives the derivations behind \\cref{sec:method} (overview in \\cref{fig:framework}), the registered duel results on the natural sets of all sizes, the variants without labels or answer keys, and the decoys.")
# tab:ablation, moved from the body to fit the page limit (2026-12-07), opens this appendix
me = once(me, "the variants without labels or answer keys, and the decoys.",
          "the variants without labels or answer keys, and the decoys. \\Cref{tab:ablation} (discussed in \\cref{sec:experiments}) varies the registered rule.\n\n"
          + (S / "moved_tab_ablation.tex").read_text(encoding="utf-8").rstrip("\n"))
e0 = me.index("\\begin{equation}\n\\begin{split}")
e1 = me.index("\\end{equation}\n", e0) + len("\\end{equation}\n")
me = me[:e0] + "\\cref{eq:listwise}, " + me[e1:]
me = once(me, "the decision scores each call by its expected log-likelihood:\n\\cref{eq:listwise}, with",
          "the decision scores each call by its expected log-likelihood, which gives \\cref{eq:listwise} with")
e0 = me.index("\\begin{equation}\n\\mathrm{score}(a)=\\gamma n_a+\\frac{\\delta}")
e1 = me.index("\\end{equation}\n", e0) + len("\\end{equation}\n")
me = me[:e0] + "\\cref{eq:duel}. " + me[e1:]
me = once(me, "the same objective gives\n\\cref{eq:duel}. The Borda sum", "the same objective gives \\cref{eq:duel}. The Borda sum")
# ---- new appendices with generated rows
rows = subprocess.run([sys.executable, str(REPO / "paper_judges_tex.py")], capture_output=True, text=True, check=True).stdout
blocks = {}
for chunk in ("\n" + rows).split("\n% ---- ")[1:]:
    name, body = chunk.split("\n", 1)
    blocks[name.split()[0]] = body.strip()
judges = (S / "new_app_judges.tex").read_text(encoding="utf-8")
e1rows = blocks["tab:judges-e1"].rstrip()
if e1rows.endswith("\\midrule"):
    e1rows = e1rows[: -len("\\midrule")].rstrip()
prow = blocks["tab:judges-pools"].rstrip()
if prow.endswith("\\midrule"):
    prow = prow[: -len("\\midrule")].rstrip()
judges = once(judges, "%%JUDGES_E1%%", e1rows)
judges = once(judges, "%%JUDGES_POOLS%%", prow)
judges = once(judges, "%%JUDGES_READOUT%%", blocks["tab:judges-readout"])
# post hoc checks (paper_review_checks.py -> review.json; rows printed by paper_review_tex.py)
prows = subprocess.run([sys.executable, str(REPO / "paper_review_tex.py")], capture_output=True, text=True, check=True).stdout
pblocks = {}
for chunk in ("\n" + prows).split("\n% ---- ")[1:]:
    name, body = chunk.split("\n", 1)
    pblocks[name.split()[0]] = body.strip()
ph = pblocks["tab:posthoc"].rstrip()
if ph.endswith("\\midrule"):
    ph = ph[: -len("\\midrule")].rstrip()
judges = once(judges, "%%POSTHOC%%", ph)
judges = once(judges, "%%POSTHOC_PAIRS%%", pblocks["tab:posthoc-pairs"])
compute = (S / "new_app_compute.tex").read_text(encoding="utf-8")
# post hoc baselines (baselines_analyze.py -> baselines.json; rows printed by paper_baselines_tex.py)
brows = subprocess.run([sys.executable, str(REPO / "paper_baselines_tex.py")], capture_output=True, text=True, check=True).stdout
bblocks = {}
for chunk in ("\n" + brows).split("\n% ---- ")[1:]:
    name, body = chunk.split("\n", 1)
    bblocks[name.split()[0]] = body.strip()
baselines = (S / "new_app_baselines.tex").read_text(encoding="utf-8")
bj = bblocks["tab:bl-judges"].rstrip()
if bj.endswith("\\midrule"):
    bj = bj[: -len("\\midrule")].rstrip()
baselines = once(baselines, "%%BL_JUDGES%%", bj)
baselines = once(baselines, "%%BL_FREE%%", bblocks["tab:bl-free"])
# registered confirmation of the fused posterior (queue 31: confirm_analyze.py -> confirm_results.json;
# paper_confirm_numbers.py -> paper_confirm.json; rows printed by paper_confirm_tex.py)
crows = subprocess.run([sys.executable, str(REPO / "paper_confirm_tex.py")], capture_output=True, text=True, check=True).stdout
cblocks = {}
for chunk in ("\n" + crows).split("\n% ---- ")[1:]:
    name, body = chunk.split("\n", 1)
    cblocks[name.split()[0]] = body.strip()
confirm = (S / "new_app_confirm.tex").read_text(encoding="utf-8")
confirm = once(confirm, "%%CONFIRM_JUDGES%%", cblocks["tab:confirm-judges"])
confirm = once(confirm, "%%CONFIRM_CELLS%%", cblocks["tab:confirm-cells"])
# ---- main-table rows must equal the generated ones
front = (S / "new_front.tex").read_text(encoding="utf-8")
front = once(front, "%%FUSED_ROWS%%", cblocks["tab:fused"])
for line in blocks["tab:main"].splitlines():
    assert line in front, ("tab:main row differs from generated", line)

# ---- floats moved from the appendix into the body (placeholders %%MOVE{label}%% in new_front.tex)
def take_float(text, label):
    i = text.index("\\label{" + label + "}")
    b, env = max((text.rfind("\\begin{" + e + "}", 0, i), e) for e in ("figure*", "figure", "table*", "table"))
    e = text.index("\\end{" + env + "}\n", i) + len("\\end{" + env + "}\n")
    return text[:b] + "% " + label + " moved to the body (2026-12-06).\n" + text[e:], text[b:e]


for label in re.findall(r"%%MOVE\{([^}]+)\}%%", front):
    diagnosis, fl = take_float(diagnosis, label)
    if label == "fig:position":
        fl = once(fl, "aggregating an answer from headed candidates (B) also favours slot 1, while aggregating from unheaded candidates (C) favours the last slot.",
                  "asking for the final answer instead of an index also favours slot 1 when the candidates carry ``Solution~$k$'' headers (B), and the last slot when they do not (C; \\cref{app:setup}).")
    front = once(front, "%%MOVE{" + label + "}%%", "% Moved from the appendix (app:diagnosis) on 2026-12-06.\n" + fl.rstrip("\n"))
pre = once(pre, "\\usepackage{multirow}\n", "\\usepackage{multirow}\n\\usepackage{algorithm}\n\\usepackage{algorithmic}\n"
           "\\renewcommand{\\algorithmiccomment}[1]{\\hfill$\\triangleright$~#1}\n")

order = [app_secs["app:prompts"], me, judges, baselines, confirm, mp, compute, setup, diagnosis, app_secs["app:hosted"], app_secs["app:tables"],
         app_secs["app:attention"], app_secs["app:e3"], app_secs["app:e4"], app_secs["app:carrier"]]
out = pre + front + "\n" + bib + "\\appendix\n\\onecolumn\n" + head_app + "\n".join(s.rstrip("\n") + "\n" for s in order)
out = out.rstrip() + "\n\n\\end{document}\n"
assert out.count("\\end{document}") == 1


# ---- notation aligned with the body (review of 2026-12-06): contested masses mu_W/mu_C (were pi_R/pi_K, clashing with
# pi=softmax(alpha)), voting accuracy v (was m, the call index), incidence matrix A and slot information I_s (were D,
# clashing with the prediction error D). Appendix only; the body sources already use the new symbols.
def nrep(text, a, b, n):
    assert text.count(a) == n, (text.count(a), n, a[:80])
    return text.replace(a, b)


k = out.index("\\appendix\n\\onecolumn\n")
body, apx = out[:k], out[k:]
apx = nrep(apx, "\\hat\\Delta=\\hat r\\,\\pi_R-\\hat d\\,\\pi_K", "\\hat\\Delta=\\hat r\\,\\mu_W-\\hat d\\,\\mu_C", 3)
apx = nrep(apx, "with the new pool's $\\pi$,", "with the new pool's $\\mu_W$ and $\\mu_C$,", 1)
apx = nrep(apx, "For each set, $m$ averages the correctness", "For each set, $v$ averages the correctness", 1)
apx = nrep(apx, "has $x=m\\in\\{0,1\\}$", "has $x=v\\in\\{0,1\\}$", 1)
apx = nrep(apx, "$\\pi_R$ and $\\pi_K$ are the means of $c(1-m)$ and $c\\,m$ over all sets, with $c$ the indicator of a contested set, so $\\pi_R$ is also",
           "$\\mu_W$ and $\\mu_C$ are the means of $c(1-v)$ and $c\\,v$ over all sets, with $c$ the indicator of a contested set, so $\\mu_W$ is also", 1)
apx = nrep(apx, "$D_s=\\mathrm{KL}", "$I_s=\\mathrm{KL}", 1)
apx = nrep(apx, "the fitted $D_s$ is at most", "the fitted $I_s$ is at most", 1)
p0 = apx.index("\\paragraph{Duel rule.}")
p1 = apx.index("\n", p0)
para = nrep(apx[p0:p1], "DD^\\top", "AA^\\top", 2)
para = nrep(para, "$d=Ds+\\varepsilon$", "$d=As+\\varepsilon$", 1)
para, nsub = re.subn(r"(?<![A-Za-z\\])D(?![A-Za-z])", "A", para)
assert "$A$ is the incidence matrix" in para and not re.search(r"(?<![A-Za-z\\])D(?![a-z])", para), (nsub, para)
print("duel-rule paragraph: D -> A,", nsub + 4, "symbols")
apx = apx[:p0] + para + apx[p1:]
for sym in ("\\pi_R", "\\pi_K"):
    assert sym not in body + apx, sym
out = body + apx
(PAPER / "main.tex").write_bytes(out.replace("\n", "\r\n").encode("utf-8"))
print("wrote", len(out.splitlines()), "lines")
