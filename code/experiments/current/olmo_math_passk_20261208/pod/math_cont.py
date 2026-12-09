#!/usr/bin/env python3
"""math_cont.py: continue draws cut at the 32,768-token cap from their exact token prefix
(PREREG Amendment 3; POD side, run by math_cont.sh through sample_metrics.py).

    math_cont.py --model DIR --tokenizer DIR --name CKPT --rev REV --problems problems.jsonl
                 --sampler <pinned olmo32/sample.py> --sampler-sha256 HEX --cont <cont.jsonl>
                 --sources <out/ of the pod> --seed S --job <tag>_<ckpt> --out samples.jsonl.gz
                 [--meta meta.jsonl] [--tp 1] [--gpu_mem 0.92] [--max_num_seqs 16]
                 [--max_model_len 65536] [--margin 8]

Every line of --cont names one cut draw {"src": <source tag>, "pid", "chunk", "i", "n_tok"} of
out/<src>/<ckpt>/samples.jsonl.gz. For each:
  prefix = prompt ids + the stored generated ids, where the prompt ids are built by the pinned
           sample.py's own prompt_ids() (imported after its sha256 is checked: same chat template,
           same tokenizer folder, the problem text of the problem file), and the stored ids are
           the row's base64 int32 `ids` (exactly the tokens the engine generated);
  request: temperature and top_p from the same sample.py (1.0, 1.0), no stop strings (EOS only),
           max_tokens = max_model_len - len(prefix) - margin, one request per draw (n = 1), id
           "<pid>|<chunk>", submitted in the pinned order; the engine as in sample.py (bf16,
           generation_config="vllm", prefix caching, one seed for the engine) with
           max_model_len 65,536.
Refusals before any engine starts (exit 2, CONT_REFUSED ...): a source row missing or present
twice; a row whose finish is not "length", whose ids do not decode (skip_special_tokens=True, as
sample.py) to exactly its stored text, or whose id count is not its n_tok; a source meta line
whose chat-template sha256 is not the template's; a fresh prompt build that is not stable, does
not contain the problem text or does not end with the generation prompt; a prefix that leaves
no room to generate. After generation, the engine's echo of each prompt must be the prefix sent
(rows with a different echo are not written; exit 3).
Rows (one per continued draw, appended as they finish; a resumed run skips the draws present):
  pid, model, rev, job (this job), src_job (the original job), chunk, i (the original draw's),
  n_prompt, n_prev (stored tokens, the cap), n_cont (new tokens), n_tok (n_prev + n_cont: the
  whole response), n_ctx (n_prompt + n_tok), max_tokens, finish (of the continuation: stop, or
  length when the context is full), stop_reason, text (decode of stored + new ids, the whole
  response as the grader expects it), text_prev_ok (that text starts with the stored text, less
  the U+FFFD a cut inside a multi-byte character leaves at its end),
  ids_cont (base64 int32 of the new ids), seed.
Progress lines and the final meta line have sample.py's formats (math_lib.py reads them).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

GEN_PROMPT_END = "<|im_start|>assistant\n<think>"


def load_sampler(path: str, want_sha: str):
    with open(path, "rb") as f:
        raw = f.read()
    got = hashlib.sha256(raw).hexdigest()
    if got != want_sha:
        print(f"CONT_REFUSED sampler {path}: sha256 {got} is not the pinned {want_sha}", flush=True)
        raise SystemExit(2)
    spec = importlib.util.spec_from_file_location("olmo32_sample_pinned", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # defines TEMPLATE, prompt_ids, ...; main() is not run
    return mod


def b64_ids(s: str) -> list[int]:
    return np.frombuffer(base64.b64decode(s), dtype=np.int32).tolist()


def ids_b64(ids: list[int]) -> str:
    return base64.b64encode(np.asarray(ids, dtype=np.int32).tobytes()).decode()


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def read_jsonl_gz(path: str) -> list[dict]:
    rows = []
    if not os.path.exists(path):
        return rows
    try:
        with gzip.open(path, "rt") as f:
            for ln in f:
                try:
                    rows.append(json.loads(ln))
                except json.JSONDecodeError:
                    break  # a cut tail (math_cont.sh repairs the file before a resume)
    except (EOFError, OSError):
        pass
    return rows


def refuse(msgs: list[str]) -> int:
    for m in msgs[:20]:
        print(f"CONT_REFUSED {m}", flush=True)
    print(f"CONT_REFUSED {len(msgs)} problem(s); no engine was started", flush=True)
    return 2


def main() -> int:
    ap = argparse.ArgumentParser()
    for k in ("--model", "--tokenizer", "--name", "--rev", "--problems", "--sampler",
              "--sampler-sha256", "--cont", "--sources", "--job", "--out"):  # fmt: skip
        ap.add_argument(k, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--meta", default=None)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.92)
    ap.add_argument("--max_num_seqs", type=int, default=16)
    ap.add_argument("--max_model_len", type=int, default=65_536)
    ap.add_argument("--margin", type=int, default=8)
    args = ap.parse_args()

    smp = load_sampler(args.sampler, args.sampler_sha256)
    from transformers import AutoTokenizer

    probs = {r["pid"]: r for r in read_jsonl(args.problems)}
    todo = read_jsonl(args.cont)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tsha = hashlib.sha256(smp.TEMPLATE.encode()).hexdigest()

    # ---- the stored rows, checked one by one
    bad: list[str] = []
    wanted = {f"{c['src']}|{c['pid']}|{c['chunk']}|{c['i']}" for c in todo}
    if len(wanted) != len(todo):
        bad.append("the pinned list names a draw twice")
    rids = [f"{c['pid']}|{c['chunk']}" for c in todo]
    if len(set(rids)) != len(rids):
        bad.append("two pinned draws share a request id <pid>|<chunk>")
    src_rows: dict[str, dict] = {}
    for src in sorted({c["src"] for c in todo}):
        d = os.path.join(args.sources, src, args.name)
        for r in read_jsonl_gz(os.path.join(d, "samples.jsonl.gz")):
            k = f"{src}|{r['pid']}|{r['chunk']}|{r.get('i', 0)}"
            if k not in wanted:
                continue
            if k in src_rows:
                bad.append(f"{src}/{args.name}: row {k} present twice")
            src_rows[k] = r
        mp = os.path.join(d, "meta.jsonl")
        metas = read_jsonl(mp) if os.path.exists(mp) else []
        if not metas:
            bad.append(f"{src}/{args.name}: no sample.py meta line (template not verifiable)")
        for m in metas:
            if m.get("template_sha256") != tsha:
                bad.append(f"{src}/{args.name}: meta template_sha256 {m.get('template_sha256')}")
    prompts: dict[str, list[int]] = {}
    reqs = []
    for c in todo:
        k = f"{c['src']}|{c['pid']}|{c['chunk']}|{c['i']}"
        r = src_rows.get(k)
        if r is None:
            bad.append(f"{k}: not in the source samples")
            continue
        ids = b64_ids(r["ids"])
        if r.get("finish") != "length":
            bad.append(f"{k}: finish {r.get('finish')!r}, not 'length'")
        if len(ids) != int(r["n_tok"]) or len(ids) != int(c["n_tok"]):
            bad.append(f"{k}: {len(ids)} ids but n_tok {r['n_tok']} (pinned {c['n_tok']})")
        if tok.decode(ids, skip_special_tokens=True) != r["text"]:
            bad.append(f"{k}: decoding the stored ids does not reproduce the stored text")
        pid = c["pid"]
        if pid not in prompts:
            p1 = list(smp.prompt_ids(tok, probs[pid]["problem"]))
            p2 = list(smp.prompt_ids(tok, probs[pid]["problem"]))
            txt = tok.decode(p1, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if p1 != p2:
                bad.append(f"{pid}: two fresh builds of the prompt differ")
            if probs[pid]["problem"] not in txt or not txt.endswith(GEN_PROMPT_END):
                bad.append(f"{pid}: the fresh prompt does not hold the problem text and end with "
                           "the generation prompt")  # fmt: skip
            prompts[pid] = p1
        prefix = prompts[pid] + ids
        mt = args.max_model_len - len(prefix) - args.margin
        if mt < 1:
            bad.append(f"{k}: a prefix of {len(prefix)} tokens leaves no room")
        reqs.append((c, r, ids, prefix, mt))
    if bad:
        return refuse(bad)

    done = {(r["pid"], r["chunk"], r.get("i", 0)) for r in read_jsonl_gz(args.out)}
    reqs = [q for q in reqs if (q[0]["pid"], q[0]["chunk"], q[0]["i"]) not in done]
    print(f"{len(reqs)} requests to run ({len(done)} draws already continued); prompt template "
          f"sha256 {tsha[:12]}; temperature {smp.TEMPERATURE}, top_p {smp.TOP_P}",
          flush=True)  # fmt: skip
    if not reqs:
        return 0

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind

    t0 = time.time()
    llm = LLM(model=args.model, tokenizer=args.tokenizer, dtype="bfloat16",
              tensor_parallel_size=args.tp, generation_config="vllm",
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              enable_prefix_caching=True, seed=args.seed, max_num_seqs=args.max_num_seqs,
              disable_log_stats=False)  # fmt: skip
    t_load = time.time() - t0
    eng = llm.llm_engine
    by_rid = {}
    for c, r, ids, prefix, mt in reqs:
        sp = SamplingParams(n=1, temperature=smp.TEMPERATURE, top_p=smp.TOP_P, max_tokens=mt,
                            detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)  # fmt: skip
        rid = f"{c['pid']}|{c['chunk']}"
        by_rid[rid] = (c, r, ids, prefix, mt)
        eng.add_request(rid, {"prompt_token_ids": prefix}, sp)
    t1 = time.time()
    n_tok = n_samp = n_len = echo_bad = 0
    last = t1
    with gzip.open(args.out, "at") as f:
        while eng.has_unfinished_requests():
            for o in eng.step():
                if not o.finished:
                    continue
                c, r, ids, prefix, mt = by_rid[o.request_id]
                echo = getattr(o, "prompt_token_ids", None)
                if echo is not None and list(echo) != prefix:
                    echo_bad += 1
                    print(f"ECHO_MISMATCH {o.request_id}: the engine's prompt is not the prefix "
                          "sent; row not written", flush=True)  # fmt: skip
                    continue
                comp = o.outputs[0]
                new = list(comp.token_ids)
                text = tok.decode(ids + new, skip_special_tokens=True)
                rec = {"pid": c["pid"], "model": args.name, "rev": args.rev, "job": args.job,
                       "src_job": r.get("job"), "chunk": c["chunk"], "i": c["i"],
                       "n_prompt": len(prefix) - len(ids), "n_prev": len(ids),
                       "n_cont": len(new), "n_tok": len(ids) + len(new),
                       "n_ctx": len(prefix) + len(new), "max_tokens": mt,
                       "finish": comp.finish_reason, "stop_reason": comp.stop_reason,
                       "text": text,
                       "text_prev_ok": text.startswith(r["text"].rstrip("\ufffd")),
                       "ids_cont": ids_b64(new), "seed": args.seed}  # fmt: skip
                f.write(json.dumps(rec) + "\n")
                f.flush()
                n_tok += len(new)
                n_samp += 1
                n_len += comp.finish_reason == "length"
            now = time.time()
            if now - last > 60:
                print(f"[{time.strftime('%H:%M:%S')}] {now - t1:.0f}s samples={n_samp} "
                      f"gen_tok={n_tok} tok/s={n_tok / (now - t1):.0f} length_cut={n_len}",
                      flush=True)  # fmt: skip
                last = now
    t_gen = time.time() - t1
    import torch

    meta = {"job": args.job, "name": args.name, "rev": args.rev, "model_dir": args.model,
            "seed": args.seed, "n_requests": len(reqs), "samples": n_samp, "gen_tokens": n_tok,
            "length_cut": n_len, "echo_mismatch": echo_bad, "t_load_s": round(t_load, 1),
            "t_gen_s": round(t_gen, 1), "tok_per_s": round(n_tok / max(t_gen, 1e-9), 1),
            "max_model_len": args.max_model_len, "margin": args.margin,
            "temperature": smp.TEMPERATURE, "top_p": smp.TOP_P, "tp": args.tp,
            "max_num_seqs": args.max_num_seqs, "template_sha256": tsha,
            "prompt_sampler_sha256": args.sampler_sha256, "kind": "continuation",
            "vllm": vllm.__version__, "torch": torch.__version__,
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "utc_end": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}  # fmt: skip
    print(json.dumps(meta), flush=True)
    if args.meta:
        with open(args.meta, "a") as g:
            g.write(json.dumps(meta) + "\n")
    return 3 if echo_bad else 0


if __name__ == "__main__":
    sys.exit(main())
