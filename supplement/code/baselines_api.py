"""Pointwise scoring by DeepSeek-V4.1-Flash on the calibration sets (out/baselines/baselines_plan.md; post hoc).

Same prompt and readout as baselines_run.py pointwise: one candidate per call, the reply pre-filled through DeepSeek's
beta chat prefix completion (or no pre-fill for --prefill none), P(Yes) and P(No) from the top-20 logprobs of the first
generated token. Rows are appended as they return; a restart skips candidates already saved without error. The key is
read from --key-file and never printed or written.

  python baselines_api.py --key-file ../../attention/deepseek.txt --prefill <name> \
      --sets ../../attention/gonogo/results/e1_sets_qwen3-8b.jsonl --problems data/problems.json \
      --graded <graded_qwen3-8b.jsonl> --out out/baselines/pw_deepseek_e1.jsonl [--limit 16]
"""
import argparse
import concurrent.futures as cf
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from api_select import Client, read_key  # noqa: E402
from baselines_run import E1_NS, PREFILL, logit_yes, pointwise_content  # noqa: E402


def load_units(sets_p, probs_p, graded_p):
    sets = [json.loads(l) for l in open(sets_p, encoding="utf-8") if l.strip()]
    sets = [s for s in sets if s["N"] in E1_NS]
    probs = {p["pid"]: p["problem"] for p in json.load(open(probs_p, encoding="utf-8"))}
    want = sorted({(s["pid"], int(k)) for s in sets for k in s["key"]})
    ws = set(want)
    cands = {}
    with open(graded_p, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if (r["pid"], r["k"]) in ws:
                cands[r["pid"], r["k"]] = r
    assert len(cands) == len(want), (len(cands), len(want))
    return [dict(pid=p, k=k, problem=probs[p], text=cands[p, k]["text"], correct=cands[p, k]["correct"],
                 key=cands[p, k]["key"]) for p, k in want]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--key-file", required=True)
    ap.add_argument("--base-url", default="https://api.deepseek.com")
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--prefill", choices=tuple(PREFILL), required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("--graded", required=True)
    ap.add_argument("--pool", default="e1")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--max-in-m", type=float, default=4.0, help="stop submitting after this many M prompt tokens")
    args = ap.parse_args()
    U = load_units(args.sets, args.problems, args.graded)
    if args.limit:
        U = U[:args.limit]
    done = set()
    if args.out.exists():
        for line in open(args.out, encoding="utf-8"):
            r = json.loads(line)
            if "error" not in r:
                assert r["prefill"] == args.prefill, "refusing to mix pre-fills in one file"
                done.add((r["pid"], r["k"]))
    todo = [u for u in U if (u["pid"], u["k"]) not in done]
    print(f"{len(U)} candidates, {len(done)} saved, {len(todo)} to call", flush=True)
    stop = threading.Event()
    client = Client(args.base_url, read_key(args.key_file, "DEEPSEEK_API_KEY"), args.timeout, stop)
    lock = threading.Lock()
    tot = dict(inp=0, cached=0, n=0, err=0)
    pre = PREFILL[args.prefill]

    def call(u):
        if stop.is_set():
            return None
        msgs = [{"role": "user", "content": pointwise_content(u["problem"], u["text"])}]
        if pre:
            msgs.append({"role": "assistant", "content": pre, "prefix": True})
        body = {"model": args.model, "messages": msgs, "max_tokens": 2, "logprobs": True, "top_logprobs": 20,
                "reasoning_effort": "none", "temperature": 0}
        js = client.post(body, beta=bool(pre))
        row = dict(pool=args.pool, pid=u["pid"], k=u["k"], correct=u["correct"], key=u["key"], judge="deepseek",
                   prefill=args.prefill, date=time.strftime("%Y-%m-%d"))
        if "error" in js:
            row["error"] = js["error"]
            if js.get("fatal"):
                stop.set()
            return row
        ch = js["choices"][0]
        lp = (ch.get("logprobs") or {}).get("content") or []
        def yn(pos):
            y = n = b = 0.0
            for a in pos.get("top_logprobs") or []:
                t = a["token"].strip().lower()
                if t == "yes":
                    y += math.exp(a["logprob"])
                elif t == "no":
                    n += math.exp(a["logprob"])
                elif t == "**":
                    b += math.exp(a["logprob"])
            return y, n, b

        y = n = b = 0.0
        if lp:
            y, n, b = yn(lp[0])
            if lp[0]["token"].strip() == "**" and len(lp) > 1:   # amendment 1: the path through a leading '**'
                y2, n2, _ = yn(lp[1])
                y, n = y + b * y2, n + b * n2
        us = js.get("usage") or {}
        row.update(p_yes=round(y, 6), p_no=round(n, 6), p_bold=round(b, 6), mass=round(y + n, 4), x=round(logit_yes(y, n), 5),
                   n_prompt=us.get("prompt_tokens") or 0,
                   n_cached=(us.get("prompt_tokens_details") or {}).get("cached_tokens") or us.get("prompt_cache_hit_tokens") or 0,
                   top=lp[0]["token"] if lp else (ch["message"].get("content") or "")[:20], resolved_model=js.get("model"))
        return row

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "a", encoding="utf-8") as f, cf.ThreadPoolExecutor(args.concurrency) as ex:
        futs = []
        for u in todo:
            futs.append(ex.submit(call, u))
        for i, fu in enumerate(cf.as_completed(futs)):
            row = fu.result()
            if row is None:
                continue
            with lock:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                tot["n"] += 1
                tot["err"] += "error" in row
                tot["inp"] += row.get("n_prompt", 0)
                tot["cached"] += row.get("n_cached", 0)
                if tot["inp"] > args.max_in_m * 1e6 and not stop.is_set():
                    print(f"token cap reached ({tot['inp'] / 1e6:.2f}M)", flush=True)
                    stop.set()
            if (i + 1) % 100 == 0:
                print(f"{i + 1}/{len(todo)} errors {tot['err']} tokens in {tot['inp'] / 1e6:.2f}M "
                      f"(cached {tot['cached'] / 1e6:.2f}M)", flush=True)
    print(f"done: {tot['n']} rows, {tot['err']} errors, {tot['inp'] / 1e6:.2f}M prompt tokens "
          f"({tot['cached'] / 1e6:.2f}M cached){' INCOMPLETE' if stop.is_set() else ''}", flush=True)


if __name__ == "__main__":
    main()
