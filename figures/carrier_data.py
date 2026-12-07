"""Data for the carrier figure (Figure 3): per judge, on Qwen3-8B's position x label layouts (E2, N = 8),
the slot and label effects on P(choose A) averaged over the two strata (A correct and B wrong; both correct), with 95%
problem-bootstrap intervals, plus select accuracy and lookups answered (of 32).

Uses e2_compare.load / block_effects from the repo, so the per-stratum values equal compare_e2_judges.md and the
stratum averages equal report_lookup_carrier.md. Writes carrier_data.json next to this file.

  python paper/figures/carrier_data.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
REPO = Path(r"C:\Users\DELL\Downloads\attention\repo\gonogo")
sys.path.insert(0, str(REPO))
from e2_compare import block_effects, load  # noqa: E402

E2 = REPO / "out" / "e2_position_label"
JUDGES = [  # key, name, group, mode, file
    ("qwen3-8b", "Qwen3-8B", "open", "direct", E2 / "e2_direct_qwen3-8b.jsonl"),
    ("qwen3-4b", "Qwen3-4B", "open", "direct", E2 / "cross" / "e2_direct_qwen3-4b_on_qwen3-8b.jsonl"),
    ("qwen3-32b", "Qwen3-32B", "open", "direct", E2 / "api" / "e2_qwen3-32b_direct.jsonl"),
    ("mistral", "Mistral-24B", "open", "direct", E2 / "api" / "e2_mistral-small-3.2-24b_direct.jsonl"),
    ("llama", "Llama-3.1-8B", "open", "direct", E2 / "api" / "e2_llama-3.1-8b_direct.jsonl"),
    ("gemma27", "Gemma-3-27B", "open", "direct", E2 / "api" / "e2_gemma-3-27b_direct.jsonl"),
    ("gemma12", "Gemma-3-12B", "open", "direct", E2 / "api" / "e2_gemma-3-12b_direct.jsonl"),
    ("glm", "GLM-4-32B", "open", "direct", E2 / "api" / "e2_glm-4-32b-0414_direct.jsonl"),
    ("deepseek", "DeepSeek-V4.1", "hosted", "direct", E2 / "api" / "e2_deepseek-flash-prefill_direct.jsonl"),
    ("gpt-mini", "GPT-5.4-mini", "hosted", "direct", E2 / "api" / "e2_gpt-5.4-mini_direct.jsonl"),
    ("gpt-5.5", "GPT-5.5", "hosted", "direct", E2 / "api" / "e2_gpt-5.5_direct.jsonl"),
    ("qwen3-8b-think", "Qwen3-8B", "think", "think", E2 / "e2_think_qwen3-8b.jsonl"),
    ("gpt-mini-think", "GPT-5.4-mini", "think", "think", E2 / "api" / "e2_gpt-5.4-mini_think.jsonl"),
    ("gpt-5.5-think", "GPT-5.5", "think", "think", E2 / "api" / "e2_gpt-5.5_think.jsonl"),
]
B = 5000


def averaged(eff):
    """Stratum-averaged slot and label effects and their problem-bootstrap intervals."""
    strata = ("one_correct_pair", "both_correct_pair")
    pids = sorted({k[1] for k in eff})
    ix = {p: i for i, p in enumerate(pids)}
    tot = np.zeros((2, len(pids), 2))
    cnt = np.zeros((2, len(pids)))
    for k, v in eff.items():
        s = strata.index(k[0])
        tot[s, ix[k[1]]] += v[[0, 2]]   # position: choose A, label: choose A
        cnt[s, ix[k[1]]] += 1
    est = np.mean([tot[s].sum(0) / cnt[s].sum() for s in range(2)], axis=0)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(pids), (B, len(pids)))
    bs = np.mean([tot[s][draws].sum(1) / cnt[s][draws].sum(1)[:, None] for s in range(2)], axis=0)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    per = [tot[s].sum(0) / cnt[s].sum() for s in range(2)]
    return est, lo, hi, per


def main():
    out = []
    for key, name, group, mode, path in JUDGES:
        rows = load(path)
        est, lo, hi, per = averaged(block_effects(rows))
        sel = [r for r in rows if r.get("task") == "select" and "error" not in r]
        look = [r for r in rows if r.get("task") == "lookup" and "error" not in r]
        out.append(dict(key=key, name=name, group=group, mode=mode,
                        slot=100 * est[0], slot_lo=100 * lo[0], slot_hi=100 * hi[0],
                        label=100 * est[1], label_lo=100 * lo[1], label_hi=100 * hi[1],
                        slot_one=100 * per[0][0], slot_both=100 * per[1][0],
                        label_one=100 * per[0][1], label_both=100 * per[1][1],
                        acc=100 * np.mean([r["correct"] for r in sel]),
                        lookup=int(sum(bool(r["correct"]) for r in look)), n_lookup=len(look)))
        o = out[-1]
        print(f"{key:15s} slot {o['slot']:+5.1f} [{o['slot_lo']:+5.1f},{o['slot_hi']:+5.1f}] (one {o['slot_one']:+5.1f} "
              f"both {o['slot_both']:+5.1f})  label {o['label']:+5.1f} (one {o['label_one']:+5.1f} both "
              f"{o['label_both']:+5.1f})  acc {o['acc']:.1f}  lookup {o['lookup']}/{o['n_lookup']}")
    direct = [o for o in out if o["mode"] == "direct"]
    rho_l = spearmanr([o["lookup"] for o in direct], [o["slot"] for o in direct])
    rho_a = spearmanr([o["acc"] for o in direct], [o["slot"] for o in direct])
    print(f"Spearman lookup-slot {rho_l.statistic:+.2f} (p={rho_l.pvalue:.3f}), accuracy-slot {rho_a.statistic:+.2f} "
          f"(p={rho_a.pvalue:.3f}), n={len(direct)}")
    (HERE / "carrier_data.json").write_text(json.dumps(dict(judges=out, rho_lookup=rho_l.statistic,
                                                            p_lookup=rho_l.pvalue, rho_acc=rho_a.statistic,
                                                            p_acc=rho_a.pvalue), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
