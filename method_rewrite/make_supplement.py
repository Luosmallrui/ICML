"""Build the anonymized supplementary package (local only; nothing is uploaded).

paper/supplement/  and  paper/supplement.zip  hold
  plans/     the registered plans (Chinese, as registered),
  frozen/    calibration files, predictions and the SHA-256 manifest frozen before the second prediction test,
  code/      the experiment and analysis scripts (gonogo/*.py),
  README.md  and MANIFEST.sha256 over every file of the package.
Absolute paths are replaced by placeholders; the script fails if an identifying string survives.
The frozen manifest is checked against the local files before its paths are anonymized."""
import hashlib
import re
import shutil
import zipfile
from pathlib import Path

REPO = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo")
OUT = Path(r"C:\Users\DELL\Downloads\attention\attention\paper\supplement")

PLANS = ["out/method_bayes_select/run_designs_2026-11-27.md", "out/oos/oos_plan.md", "out/judges/judges_plan.md",
         "out/carrier/carrier_plan.md", "out/anchor/anchor_plan.md", "out/headroom/headroom_plan.md",
         "out/headroom/gated_plan.md", "out/baselines/baselines_plan.md", "out/confirm/confirm_plan.md"]
REPORTS = ["out/baselines/report_baselines.md", "out/confirm/report_confirm.md"]
FROZEN = ["out/oos/calibration.json", "out/oos/predictions.json", "out/judges/predictions.json",
          "out/judges/predictions.md", "out/judges/frozen_phase1.sha256"] + \
         [f"out/judges/calibration_{j}.json" for j in ("gemma-3-12b", "glm-4-9b", "llama-3.1-8b", "qwen3-32b")] + \
         ["out/confirm/frozen_params.json", "out/confirm/frozen.sha256"]

SCRUB = [
    (r"/data/home/\d+/supreme-octo-succotash/", "<repo>/"),
    (r"/data/home/\d+/", "<server-home>/"),
    (r"C:[/\\]+Users[/\\]+DELL[/\\]+Downloads[/\\]+attention[/\\]+repo[/\\]+", "<repo>/"),
    (r"C:[/\\]+Users[/\\]+DELL[/\\]+Downloads[/\\]+attention[/\\]+attention[/\\]+", "<snapshot>/"),
    (r"supreme-octo-succotash", "<repo>"),
    (r"(?i)luosmallrui", "<anon>"),
]
# Personal identifiers stay out of version control: one per line in identifiers.local.txt next to this script
# (gitignored); the build fails if that file is missing.
_IDS = [re.escape(s.strip()) for s in
        (Path(__file__).resolve().parent / "identifiers.local.txt").read_text(encoding="utf-8").splitlines() if s.strip()]
assert _IDS, "identifiers.local.txt is empty"
FORBIDDEN = re.compile(r"(?i)" + "|".join(_IDS + [r"supreme-octo", r"@gmail", r"Users[/\\]+DELL", r"sk-[A-Za-z0-9]{16}"]))


def scrub(text):
    for a, b in SCRUB:
        text = re.sub(a, b, text)
    hit = FORBIDDEN.search(text)
    assert hit is None, hit.group(0)
    return text


def check_frozen_manifest():
    """Every entry of frozen_phase1.sha256 must hash to the local copy of that file."""
    n = 0
    for line in (REPO / "out/judges/frozen_phase1.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split(None, 1)
        local = REPO / path.split("/gonogo/", 1)[1]
        assert hashlib.sha256(local.read_bytes()).hexdigest() == digest, path
        n += 1
    return n


def check_confirm_manifest():
    """The plan and the frozen parameters of the confirmation must hash to their digests in out/confirm/frozen.sha256
    (recorded before any fresh candidate was generated); both are shipped unchanged."""
    want = {}
    for line in (REPO / "out/confirm/frozen.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split(None, 1)
        want[path.split("/gonogo/", 1)[1]] = digest
    for rel in ("out/confirm/confirm_plan.md", "out/confirm/frozen_params.json"):
        data = (REPO / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == want[rel], rel
        assert scrub(data.decode("utf-8")) == data.decode("utf-8"), rel     # shipped byte for byte
    return len(want)


def main():
    n_frozen = check_frozen_manifest()
    n_confirm = check_confirm_manifest()
    if OUT.exists():
        shutil.rmtree(OUT)
    files = {}
    for rel in PLANS:
        files["plans/" + Path(rel).name] = REPO / rel
    for rel in REPORTS:
        files["reports/" + Path(rel).name] = REPO / rel
    for rel in FROZEN:
        files["frozen/" + rel.split("/", 1)[1]] = REPO / rel
    for p in sorted(REPO.glob("*.py")):
        files["code/" + p.name] = p
    for dst, src in files.items():
        out = OUT / dst
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(scrub(src.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    readme = f"""# Supplementary material

Anonymized for review. Absolute paths are replaced by `<repo>/`, `<snapshot>/` and `<server-home>/`;
no other content was changed.

* `plans/` - the registered plans, in the language in which they were written (Chinese):
  `run_designs_2026-11-27.md` (duel posterior on Qwen3-8B/4B, DeepSeek replication, Llama confirmation),
  `oos_plan.md` (first out-of-sample test), `judges_plan.md` (second test and the judges added later),
  `carrier_plan.md` (order-free word labels), `anchor_plan.md` (anchor masks),
  `headroom_plan.md` and `gated_plan.md` (selection with reasoning among thinking-mode candidates);
  `baselines_plan.md` (English) fixes the post hoc baselines of the appendix before any baseline score; its
  addenda 2 and 3 (fused posteriors) are exploratory. `confirm_plan.md` (English) is the registered confirmation of
  the fused posterior on fresh problems. Its header gives its time of writing as "about 17:00 CST"; that is a slip:
  the plan was fixed by 16:23 CST, and its digest was recorded in `frozen/confirm/frozen.sha256` before the first
  fresh candidate was generated (16:29 CST, same day).
* `reports/report_baselines.md` - every baseline cell with its 95% interval, including the columns that the
  appendix tables give without intervals. `reports/report_confirm.md` - the registered output of the confirmation
  (`confirm_analyze.py analyze`).
* `frozen/` - inputs frozen before the selectors ran on the new pools: the calibration rates and predictions of
  both tests, and `judges/frozen_phase1.sha256`, the SHA-256 manifest of the second test's calibration and
  predictions ({n_frozen} files; the digests were verified against these files when the package was built);
  `confirm/frozen_params.json`, every parameter of the confirmation, and `confirm/frozen.sha256`, the digests of the
  plan, these parameters, the fresh problems and the code ({n_confirm} files), recorded before generation; the
  digests of the plan and the parameters were verified when the package was built, and the code digests refer to the
  files before anonymization.
* `code/` - experiment and analysis scripts. Answer grading uses Math-Verify 0.8.0; judges run in vLLM.
  `paper_judges_numbers.py` and `paper_judges_tex.py` produce the main table, `oos_analyze.py` and
  `judges_analyze.py` the two prediction tests, `e6_analyze.py`, `e6_checks.py` and `e6_em.py` the duel posterior
  and its ablations, `selection_map.py` the fix/break accounting, `compute_pareto.py` the compute comparison, and
  `paper_review_checks.py` the post hoc checks of the appendix (transfer, EM on the new pools, duel minus listwise,
  prediction fit, latency); `baselines_run.py`, `baselines_api.py` and `baselines_analyze.py` the post hoc
  baselines, and `paper_baselines_tex.py` their appendix tables; `confirm_analyze.py` the confirmation (freeze,
  checks, registered analysis), `paper_confirm_numbers.py` its post hoc intervals and token counts, and
  `paper_confirm_tex.py` its tables.
* `MANIFEST.sha256` - SHA-256 of every file above.
"""
    (OUT / "README.md").write_text(scrub(readme), encoding="utf-8", newline="\n")
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT).as_posix()}"
             for p in sorted(OUT.rglob("*")) if p.is_file()]
    (OUT / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    zp = OUT.with_suffix(".zip")
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                z.write(p, "supplement/" + p.relative_to(OUT).as_posix())
    print(f"{len(lines) + 1} files, frozen manifest verified ({n_frozen} entries), {zp.stat().st_size / 1e6:.2f} MB -> {zp}")


if __name__ == "__main__":
    main()
