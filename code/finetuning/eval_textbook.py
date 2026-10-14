"""Sample a checkpoint, with or without a trained elicit_frontier LoRA adapter, on prompt files (textbook sets), for Lean judging.

    cd code && uv run python finetuning/eval_textbook.py --ckpt <ckpt.pt> [--adapter <lr>.adapter.pt --budget k --mask_seed m]
        --sets v1=<v1.jsonl> hand14=<...> --k 8 --temperature 0.8 --out <dir>

Per set: <out>/<set>/samples.jsonl rows {name, prompt, n_lines, samples: [ND proof or 'LEANPARSE ...']} (the judge_samples.py
format) and <out>/<set>/sample.json (timing, env stats, batch used). Sampling is Dan's state_sample.env_generate, gate off,
48 environment steps, 256 tokens per action, as in lora_frontier.py; nothing is scored here (judge_samples.py, Lean, afterwards).
With --adapter the LoRA modules are attached exactly as lora_frontier.py attaches them and the saved A/B tensors are copied in
(the file's budget / mask_seed / ckpt must match); without it the checkpoint is sampled unchanged.
"""
import argparse, contextlib, json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lora_frontier import attach_lora, load_ckpt  # noqa: E402  (adds Dan's fork to sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--budget", default=None); ap.add_argument("--mask_seed", type=int, default=0); ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--sets", nargs="+", required=True, help="name=path.jsonl")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--sample_batch", type=int, default=256)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="first n problems per set (smoke tests)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    dev = a.device
    model, tok, _ = load_ckpt(a.ckpt, dev)
    meta = dict(vars(a), torch=str(torch.__version__), ckpt=os.path.basename(a.ckpt), n_params=sum(p.numel() for p in model.parameters()))
    for p in model.parameters():
        p.requires_grad_(False)
    if a.adapter:
        assert a.budget is not None, "--budget needed with --adapter"
        st = torch.load(a.adapter, map_location=dev, weights_only=True)
        assert st["budget"] == a.budget and st["mask_seed"] == a.mask_seed and st["ckpt"] == os.path.basename(a.ckpt), {k: st[k] for k in ("budget", "mask_seed", "ckpt")}
        torch.manual_seed(a.mask_seed)
        params = attach_lora(model, st.get("rank", a.rank))
        assert len(params) == len(st["params"]), (len(params), len(st["params"]))
        for p, v in zip(params, st["params"]):
            p.data.copy_(v.to(dev))
        meta.update(adapter=os.path.basename(a.adapter), adapter_lr=st.get("lr"), adapter_rank=st.get("rank"),
                    adapter_nonzero_B=int(sum((v != 0).sum().item() for v in st["params"][1::2])))
    model.eval()
    if dev == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        torch.autocast = lambda *args, **kw: contextlib.nullcontext()
    import state_sample  # noqa: E402  (Dan's)
    os.makedirs(a.out, exist_ok=True)
    for spec in a.sets:
        name, path = spec.split("=", 1)
        recs = [json.loads(l) for l in open(path) if l.strip()]
        if a.limit:
            recs = recs[:a.limit]
        prompts = [r["prompt"] for r in recs for _ in range(a.k)]
        d = f"{a.out}/{name}"; os.makedirs(d, exist_ok=True)
        ts = time.time(); stats = {}
        with torch.no_grad():
            flat = state_sample.env_generate(model, tok, prompts, greedy=False, temperature=a.temperature, max_action=256,
                                             max_steps=48, batch=a.sample_batch, seed=a.sample_seed, stats=stats, gate=False)
        done = sum(1 for s in flat if not s.startswith("LEANPARSE"))
        with open(f"{d}/samples.jsonl", "w") as f:
            for i, r in enumerate(recs):
                f.write(json.dumps(dict(name=r["name"], prompt=r["prompt"], n_lines=r.get("n_lines"), nuance=r.get("nuance"),
                                        samples=flat[i * a.k:(i + 1) * a.k])) + "\n")
        info = dict(meta, set=name, set_path=path, n=len(recs), sample_n=len(flat), sample_completed=done,
                    sample_secs=round(time.time() - ts), sample_env=state_sample.env_stats_json(stats),
                    utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        json.dump(info, open(f"{d}/sample.json", "w"), indent=1)
        print({k: info[k] for k in ("set", "n", "sample_n", "sample_completed", "sample_secs")}, flush=True)


if __name__ == "__main__":
    main()
