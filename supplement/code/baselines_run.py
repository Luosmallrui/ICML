"""Per-candidate scores for the baselines of out/baselines/baselines_plan.md (review item M1; post hoc, no verdict).

Every distinct candidate (pid, k) of the given sets (N in {4, 8}) is scored once:

  pointwise   the judge reads one candidate and the pre-filled reply "Answer:"; P(Yes), P(No) from the first token
              (vLLM, top-20 logprobs), x = logit(P(Yes) / (P(Yes) + P(No))).
  prm         Qwen2.5-Math-PRM-7B with its model card's recipe: steps split at blank lines, joined with <extra_0>,
              positive-class probability at every step mark (transformers).
  orm         Skywork-Reward-V2-Llama-3.1-8B: scalar reward of (problem + generation instruction, candidate).
  confidence  the candidate's own generator (prompt re-built as gen_candidates.py did): mean token log-probability and
              self-certainty, the mean over tokens of KL(uniform || next-token distribution) over the full vocabulary.

Pools are given as --pool NAME SETS PROBLEMS GRADED (repeatable); output <out-dir>/<kind>_<tag>_<NAME>.jsonl, one
row per candidate. Absolute paths only (the server's home is an NFS mount where getcwd fails at random).

  python baselines_run.py pointwise --judge /…/models/Qwen3-8B --tag qwen3-8b --out-dir /…/out/baselines \
      --pool e1 /…/out/e1_sets_qwen3-8b.jsonl /…/data/problems.json /…/out/graded_qwen3-8b.jsonl [--limit 16]
  python baselines_run.py check --inp /…/out/baselines/pw_qwen3-8b_e1.jsonl [--min-mass 0.95]
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GEN_SUFFIX, dump_jsonl, load_jsonl, reply_separator, vllm_prompt  # noqa: E402

E1_NS = (4, 8)
PREFILL = {"answer": "Answer:", "answer-sp": "Answer: ",
           # readout probe, 2026-12-06: "Answer:" invited the math answer from Qwen3-8B (mass 0.63)
           "none": "", "verdict": "Verdict:", "correct": "Is the solution correct?", "judgement": "My judgement:"}
PRM_SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
EPS = 1e-6


def pointwise_content(problem, cand):
    return (f"Problem:\n{problem.strip()}\n\nBelow is a candidate solution to this problem. It may be incorrect.\n\n"
            f"Solution:\n{cand.strip()}\n\nIs this solution correct? Reply with only Yes or No.")


def units(pool):
    """Distinct candidates of the pool's sets with N in {4, 8}: list of dicts (pid, k, problem, text, correct, key)."""
    name, sets_p, probs_p, graded_p = pool
    for p in (sets_p, probs_p, graded_p):
        assert os.path.isabs(p), f"absolute paths only: {p}"
    sets = [s for s in load_jsonl(sets_p) if s["N"] in E1_NS]
    probs = {p["pid"]: p["problem"] for p in json.load(open(probs_p, encoding="utf-8"))}
    need = sorted({(s["pid"], int(k)) for s in sets for k in s["key"]})
    want = set(need)
    cands = {}
    with open(graded_p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r["pid"], r["k"]) in want:
                cands[r["pid"], r["k"]] = r
    missing = [u for u in need if u not in cands]
    assert not missing, f"{name}: {len(missing)} candidates missing, e.g. {missing[:3]}"
    out = [dict(pool=name, pid=p, k=k, problem=probs[p], text=cands[p, k]["text"], correct=cands[p, k]["correct"],
                key=cands[p, k]["key"]) for p, k in need]
    print(f"{name}: {len(sets)} sets, {len(out)} distinct candidates, {len({u['pid'] for u in out})} problems", flush=True)
    return out


def out_path(args, kind, pool):
    p = Path(args.out_dir) / f"{'smoke_' if args.limit else ''}{kind}_{args.tag}_{pool}.jsonl"
    assert p.is_absolute(), p
    return p


def save(rows, path):
    os.makedirs(path.parent, exist_ok=True)
    tmp = path.with_suffix(".jsonl.tmp")
    dump_jsonl(rows, str(tmp))
    os.replace(tmp, path)
    print(f"wrote {len(rows)} rows -> {path}", flush=True)


def base_row(u):
    return {k: u[k] for k in ("pool", "pid", "k", "correct", "key")}


# ---------------------------------------------------------------- pointwise judge (vLLM)

def yes_no(lp):
    """vLLM logprob dict of the first generated token -> (P(yes), P(no))."""
    y = n = 0.0
    for v in lp.values():
        t = (v.decoded_token or "").strip().lower()
        if t == "yes":
            y += math.exp(v.logprob)
        elif t == "no":
            n += math.exp(v.logprob)
    return y, n


def logit_yes(y, n):
    q = y / (y + n) if y + n > 0 else 0.5
    q = min(max(q, EPS), 1 - EPS)
    return math.log(q / (1 - q))


BOLD = "**"   # amendment 1: a reply that opens with the markdown bold marker is read at the token after it


def pointwise_prompt(tok, u, prefill):
    """Chat prompt of one pointwise call. The pre-fill (possibly empty) always follows the template's reply separator,
    so that the reply starts where the template renders one (GLM-4-0414: after '<|assistant|>' + newline)."""
    text = tok.apply_chat_template([{"role": "user", "content": pointwise_content(u["problem"], u["text"])}],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return vllm_prompt(tok, text + reply_separator(tok, False) + PREFILL[prefill])


def read_yes_no(llm, prompts):
    """[(P(yes), P(no), P(bold), greedy first token, prompt tokens)] for every prompt. P(yes) and P(no) include the
    path through a leading '**': P(** at token 1) x P(yes | **) from a second pass on prompt + '**'."""
    from vllm import SamplingParams
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    outs = llm.generate(prompts, sp, use_tqdm=False)
    first, bold = [], []
    for i, o in enumerate(outs):
        lp = o.outputs[0].logprobs[0]
        y, n = yes_no(lp)
        b = sum(math.exp(v.logprob) for v in lp.values() if (v.decoded_token or "").strip() == BOLD)
        first.append([y, n, b, o.outputs[0].text or "", len(o.prompt_token_ids)])
        if b > 1e-3:
            bold.append(i)
    if bold:
        o2 = llm.generate([prompts[i] + BOLD for i in bold], sp, use_tqdm=False)
        for i, o in zip(bold, o2):
            y2, n2 = yes_no(o.outputs[0].logprobs[0])
            first[i][0] += first[i][2] * y2
            first[i][1] += first[i][2] * n2
    return first


def load_llm(args):
    from vllm import LLM
    return LLM(model=args.judge, max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_util,
               enable_prefix_caching=True, max_num_batched_tokens=args.max_num_batched_tokens, seed=0,
               tensor_parallel_size=args.tp)


def run_pointwise(args):
    pools = [units(p) for p in args.pool]
    llm = load_llm(args)
    tok = llm.get_tokenizer()
    for pool, U in zip(args.pool, pools):
        if args.limit:
            U = U[:args.limit]
        t0 = time.time()
        prompts = [pointwise_prompt(tok, u, args.prefill) for u in U]
        rows = []
        for c0 in range(0, len(prompts), args.chunk):
            res = read_yes_no(llm, prompts[c0:c0 + args.chunk])
            for u, (y, n, b, top, npr) in zip(U[c0:c0 + args.chunk], res):
                rows.append(dict(base_row(u), judge=args.tag, prefill=args.prefill, p_yes=round(y, 6), p_no=round(n, 6),
                                 p_bold=round(b, 6), mass=round(y + n, 4), x=round(logit_yes(y, n), 5), n_prompt=npr,
                                 top=top))
            if (c0 // args.chunk) % 20 == 0:
                print(f"{pool[0]}: scored {len(rows)}/{len(U)} {time.time() - t0:.0f}s", flush=True)
        save(rows, out_path(args, "pw", pool[0]))


def probe(args):
    """Readout only: Yes/No mass and greedy first tokens of every pre-fill in --probe on the first --limit candidates
    of the first pool; nothing about correctness is printed."""
    U = units(args.pool[0])[:args.limit or 16]
    llm = load_llm(args)
    tok = llm.get_tokenizer()
    for name in args.probe.split(","):
        res = read_yes_no(llm, [pointwise_prompt(tok, u, name) for u in U])
        mass = [y + n for y, n, _, _, _ in res]
        tops = {}
        for r in res:
            tops[r[3]] = tops.get(r[3], 0) + 1
        print(f"PROBE {args.tag} {name!r}: mean mass {sum(mass) / len(mass):.4f}, min {min(mass):.4f}, greedy "
              f"{sorted(tops.items(), key=lambda t: -t[1])[:4]}", flush=True)


# ---------------------------------------------------------------- reward models (transformers)

def prm_steps(text):
    steps = [s.strip() for s in text.strip().split("\n\n")]
    return [s for s in steps if s]


def run_prm(args):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda").eval()
    sep = tok.encode("<extra_0>")[0]
    for pool in args.pool:
        U = units(pool)[:args.limit or None]
        rows, t0 = [], time.time()
        for i, u in enumerate(U):
            steps = prm_steps(u["text"])
            msgs = [{"role": "system", "content": PRM_SYSTEM}, {"role": "user", "content": u["problem"]},
                    {"role": "assistant", "content": "<extra_0>".join(steps) + "<extra_0>"}]
            conv = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            ids = tok.encode(conv, return_tensors="pt").to("cuda")
            with torch.no_grad():
                logits = model(input_ids=ids, use_cache=False)[0]   # the remote code predates the new cache API
            probs = F.softmax(logits.float(), dim=-1)[0]
            mask = ids[0] == sep
            sp = probs[mask][:, 1].tolist()
            assert len(sp) == len(steps), (u["pid"], u["k"], len(sp), len(steps))
            prod = math.exp(sum(math.log(max(p, 1e-12)) for p in sp))
            rows.append(dict(base_row(u), scorer=args.tag, steps=[round(p, 5) for p in sp], n_steps=len(sp),
                             prod=prod, min=min(sp), last=sp[-1], x=logit_yes(prod, 1 - prod), n_prompt=int(ids.shape[1])))
            if i % 200 == 0:
                print(f"{pool[0]}: {i + 1}/{len(U)} {time.time() - t0:.0f}s", flush=True)
        save(rows, out_path(args, "prm", pool[0]))


def run_orm(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16,
                                                               num_labels=1).to("cuda").eval()
    for pool in args.pool:
        U = units(pool)[:args.limit or None]
        rows, t0 = [], time.time()
        for i, u in enumerate(U):
            conv = [{"role": "user", "content": u["problem"] + GEN_SUFFIX}, {"role": "assistant", "content": u["text"]}]
            text = tok.apply_chat_template(conv, tokenize=False)
            if tok.bos_token and text.startswith(tok.bos_token):   # the tokenizer adds it again (model card)
                text = text[len(tok.bos_token):]
            enc = tok(text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                r = float(model(**enc).logits[0][0])
            rows.append(dict(base_row(u), scorer=args.tag, reward=r, x=r, n_prompt=int(enc["input_ids"].shape[1])))
            if i % 200 == 0:
                print(f"{pool[0]}: {i + 1}/{len(U)} {time.time() - t0:.0f}s", flush=True)
        save(rows, out_path(args, "orm", pool[0]))


def run_confidence(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16).to("cuda").eval()
    for pool in args.pool:
        U = units(pool)[:args.limit or None]
        rows, t0 = [], time.time()
        for i, u in enumerate(U):
            prompt = tok.apply_chat_template([{"role": "user", "content": u["problem"] + GEN_SUFFIX}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
            c_ids = tok(u["text"], add_special_tokens=False)["input_ids"]
            ids = torch.tensor([p_ids + c_ids], device="cuda")
            with torch.no_grad():
                h = model.model(input_ids=ids).last_hidden_state[0]
                n0 = len(p_ids) - 1                     # position predicting the first candidate token
                lp_sum = sc_sum = 0.0
                for a in range(n0, ids.shape[1] - 1, 1024):
                    b = min(a + 1024, ids.shape[1] - 1)
                    logp = torch.log_softmax(model.lm_head(h[a:b]).float(), dim=-1)
                    tgt = ids[0, a + 1:b + 1]
                    lp_sum += float(logp.gather(1, tgt[:, None]).sum())
                    V = logp.shape[1]
                    sc_sum += float((-math.log(V) - logp.mean(1)).sum())
            n = ids.shape[1] - 1 - n0
            rows.append(dict(base_row(u), scorer=args.tag, mean_logprob=lp_sum / n, self_certainty=sc_sum / n,
                             n_tokens=n, n_prompt=int(ids.shape[1])))
            if i % 200 == 0:
                print(f"{pool[0]}: {i + 1}/{len(U)} {time.time() - t0:.0f}s", flush=True)
        save(rows, out_path(args, "conf", pool[0]))


# ---------------------------------------------------------------- readout check (no accuracies)

def check(args):
    rows = load_jsonl(args.inp)
    if args.n:
        assert len(rows) == args.n, (len(rows), args.n)
    if "mass" in rows[0]:
        m = sum(r["mass"] for r in rows) / len(rows)
        low = sum(r["mass"] < 0.5 for r in rows)
        tops = {}
        for r in rows:
            tops[r["top"]] = tops.get(r["top"], 0) + 1
        print(f"{args.inp}: {len(rows)} rows, mean Yes/No mass {m:.4f}, {low} below 0.5, greedy tokens "
              f"{sorted(tops.items(), key=lambda t: -t[1])[:5]}", flush=True)
        if m < args.min_mass:
            print(f"MASS FAIL {m:.4f} < {args.min_mass}", flush=True)
            sys.exit(3)
    else:
        bad = [r for r in rows if r.get("x") is None and r.get("mean_logprob") is None]
        assert not bad, bad[:2]
        print(f"{args.inp}: {len(rows)} rows ok", flush=True)
    print("CHECK OK", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=("pointwise", "prm", "orm", "confidence", "check", "probe"))
    ap.add_argument("--pool", nargs=4, action="append", default=[], metavar=("NAME", "SETS", "PROBLEMS", "GRADED"))
    ap.add_argument("--judge", help="pointwise: judge model directory")
    ap.add_argument("--model-dir", help="prm / orm / confidence: model directory")
    ap.add_argument("--tag", help="scorer name in outputs")
    ap.add_argument("--out-dir")
    ap.add_argument("--prefill", choices=tuple(PREFILL), default="none")
    ap.add_argument("--limit", type=int, default=0, help="smoke: first K candidates of each pool")
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--max_model_len", type=int, default=32768)
    ap.add_argument("--gpu_util", type=float, default=0.92)
    ap.add_argument("--max_num_batched_tokens", type=int, default=32768)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--inp", help="check: output file")
    ap.add_argument("--n", type=int, default=0, help="check: expected row count")
    ap.add_argument("--min-mass", type=float, default=0.95)
    ap.add_argument("--probe", default="none,verdict,correct,judgement")
    args = ap.parse_args()
    if args.kind == "check":
        return check(args)
    ok = args.kind == "probe" or (args.out_dir and os.path.isabs(args.out_dir))
    assert args.tag and ok, "--tag and an absolute --out-dir are required"
    {"pointwise": run_pointwise, "probe": probe, "prm": run_prm, "orm": run_orm, "confidence": run_confidence}[args.kind](args)


if __name__ == "__main__":
    main()
