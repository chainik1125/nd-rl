"""Elicitation frontier (Donoway et al., "Quantifying Elicitation of Latent Capabilities in Language Models", NeurIPS 2025)
for Dan's state model (finetuning / elicit_frontier).

One run = one point: attach LoRA adapters (A Kaiming, B zero, rank --rank) to every projection matrix of every block
(qkv, proj, fc1, fc2), pool all adapter entries, pick --budget of them uniformly at random (--mask_seed), and train only
those (gradient mask; AdamW betas .9/.95, wd 0, clip 1, constant --lr, --recs proofs per step) to convergence: the
validation loss is read after every epoch and training stops after --patience epochs without improvement (the paper's
rule for generative tasks); the best-validation adapter is kept. Recorded: the frozen model's losses (train/val/test),
the first-epoch online codelength (MDL: every batch coded before the update that uses it, each example once) and the
frozen model's codelength on the same tokens, best validation loss, test loss, and a check that only masked entries
moved. --budget full trains every base weight instead (the gap-closure ceiling). --random_init replaces the checkpoint's
weights with a fresh initialisation of the same architecture (the paper's teaching control).

    cd code && ND_OFFLINE=1 uv run python finetuning/lora_frontier.py --ckpt <pt> --train s0/stream_new_train.jsonl \
        --val s0/stream_new_val.jsonl --test s0/stream_new_test.jsonl --budget 100 --mask_seed 0 --lr 0.1 \
        --out run.json [--save_adapter run.adapter.pt]
    ... --load_adapter run.adapter.pt --sample 8 --temperature 0.8 --samples run.samples.jsonl --out run.sample.json

Training runs under fp16 autocast with a GradScaler on CUDA (--no_amp for fp32; run 1 of elicit_frontier was fp32); every
loss evaluation (train0/val0/test0, per-epoch val, final test/train) is fp32. Sampling uses Dan's state_sample.env_generate (gate off): --sample proofs per test theorem, written as ND text for
local Lean judging (code/finetuning/judge_samples.py). Losses are on action tokens only (Dan's state_train.loss_on).
Dan's worktree is read-only (DAN_FORK, default ~/.cache/nd-rl/fork_dan).
"""
import argparse, contextlib, json, math, os, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
FD = os.environ.get("DAN_FORK", os.path.expanduser("~/.cache/nd-rl/fork_dan"))
sys.path.insert(0, FD)
from model import load_ckpt  # noqa: E402  (Dan's)
import state_train as ST  # noqa: E402  (Dan's)

LIN = ("qkv", "proj", "fc1", "fc2")


class LoRALinear(nn.Module):
    """y = base(x) + B A x. A: Kaiming-uniform (r x in), B: zeros (out x r), scale 1 (alpha = r), as in the paper."""

    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.empty(r, base.in_features, dtype=base.weight.dtype, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, dtype=base.weight.dtype, device=base.weight.device))

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.A), self.B)


def attach_lora(model, r):
    """Wrap every block linear; returns the adapter parameters in a fixed order (A, B per module)."""
    params = []
    for blk in model.blocks:
        for name in LIN:
            lin = getattr(blk, name)
            assert isinstance(lin, nn.Linear), (name, type(lin))
            w = LoRALinear(lin, r)
            setattr(blk, name, w)
            params += [w.A, w.B]
    return params


def pick_mask(params, k, seed):
    """k entries uniformly at random over the concatenated pool -> list of bool masks shaped like params."""
    N = sum(p.numel() for p in params)
    assert 1 <= k <= N, (k, N)
    pick = sorted(random.Random(seed).sample(range(N), k))
    masks, off, j = [], 0, 0
    for p in params:
        mk = torch.zeros(p.numel(), dtype=torch.bool)
        while j < len(pick) and pick[j] < off + p.numel():
            mk[pick[j] - off] = True
            j += 1
        masks.append(mk.view_as(p).to(p.device))
        off += p.numel()
    return masks, N


def loss_eval(model, data, tok, dev, seed=999, bs=32):
    """-> (nats per action token, action tokens) with a fixed renaming seed, so every model codes the same strings."""
    rng = random.Random(seed)
    was = model.training
    model.eval()
    tot = n = 0
    with torch.no_grad():
        for s in range(0, len(data), bs):
            x, m = ST.batch(data, list(range(s, min(s + bs, len(data)))), tok, rng, dev)
            k = int(m[:, 1:].sum())
            tot += ST.loss_on(model, x, m).item() * k
            n += k
    model.train(was)
    return tot / n, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--random_init", action="store_true", help="teaching control: same architecture, fresh init (--init_seed)")
    ap.add_argument("--init_seed", type=int, default=0)
    ap.add_argument("--train"); ap.add_argument("--val"); ap.add_argument("--test", required=True)
    ap.add_argument("--budget", default="100", help="number of adapter entries to train, or 'full' for all base weights")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--mask_seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--recs", type=int, default=8, help="proofs per step")
    ap.add_argument("--patience", type=int, default=2)
    ap.add_argument("--min_epochs", type=int, default=1)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="data order / renaming augmentation seed")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    ap.add_argument("--save_adapter", default=None)
    ap.add_argument("--load_adapter", default=None, help="skip training; load trained entries (or the full state) and sample")
    ap.add_argument("--no_amp", action="store_true", help="train in fp32 (default: fp16 autocast + GradScaler on CUDA; evaluation is always fp32)")
    ap.add_argument("--sample", type=int, default=0, help="proofs to sample per test theorem (0 = none)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--sample_batch", type=int, default=1024)
    ap.add_argument("--sample_seed", type=int, default=0)
    ap.add_argument("--sample_limit", type=int, default=0, help="only the first n test theorems (smoke tests)")
    ap.add_argument("--samples", default=None, help="JSONL of sampled ND proofs per test theorem")
    a = ap.parse_args()
    dev = a.device
    torch.manual_seed(a.seed)
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    t0 = time.time()
    model, tok, _ = load_ckpt(a.ckpt, dev)
    if a.random_init:
        from best_model import ALiBiGPT
        torch.manual_seed(a.init_seed)
        model = ALiBiGPT(**model.cfg).to(dev)
        model.eval()
    full = a.budget == "full"
    k = None if full else int(a.budget)
    out = dict(vars(a), torch=str(torch.__version__), ckpt=os.path.basename(a.ckpt),
               test=os.path.basename(a.test), train=os.path.basename(a.train) if a.train else None,
               val=os.path.basename(a.val) if a.val else None, n_params=sum(p.numel() for p in model.parameters()))
    for p in model.parameters():
        p.requires_grad_(full)
    if full:
        params, masks, pool = list(model.parameters()), None, sum(p.numel() for p in model.parameters())
    else:
        torch.manual_seed(a.mask_seed)  # the A initialisation is part of the mask seed, as in the paper's "seed s"
        params = attach_lora(model, a.rank)
        masks, pool = pick_mask(params, k, a.mask_seed)
    out.update(pool_size=pool, k=pool if full else k)
    init = [p.detach().clone() for p in params]
    test, sk = ST.load(a.test, tok, 0)
    assert sk == 0, sk
    if a.sample_limit:
        test = test[:a.sample_limit]

    if a.load_adapter:
        st = torch.load(a.load_adapter, map_location=dev, weights_only=True)
        assert st["budget"] == a.budget and st["mask_seed"] == a.mask_seed and st["ckpt"] == os.path.basename(a.ckpt), st
        for p, v in zip(params, st["params"]):
            p.data.copy_(v.to(dev))
        out["loaded_adapter"] = os.path.basename(a.load_adapter)
    else:
        assert a.train and a.val, "training needs --train and --val"
        train, sk1 = ST.load(a.train, tok, 0)
        val, sk2 = ST.load(a.val, tok, 0)
        assert sk1 == sk2 == 0, (sk1, sk2)
        out.update(n_train=len(train), n_val=len(val), n_test=len(test))
        train0, ntr = loss_eval(model, train, tok, dev)
        val0, _ = loss_eval(model, val, tok, dev)
        test0, _ = loss_eval(model, test, tok, dev)
        out.update(train0=train0, val0=val0, test0=test0)
        opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
        amp = dev == "cuda" and not a.no_amp  # T4: fp32 matmuls are the bottleneck (~24k tokens per step); fp16 tensor cores are ~8x
        scaler = torch.amp.GradScaler(device="cuda", enabled=amp)
        out.update(amp=amp, amp_dtype="float16" if amp else None)
        rng = random.Random(a.seed)
        best = (val0, 0, [p.detach().clone() for p in params])
        curve, mdl_nats, mdl_tok, stop = [], 0.0, 0, "max_epochs"
        model.train()
        for ep in range(1, a.max_epochs + 1):
            perm = list(range(len(train)))
            rng.shuffle(perm)
            tl = tn = 0.0
            for s in range(0, len(perm), a.recs):
                idx = perm[s:s + a.recs]
                x, m = ST.batch(train, idx, tok, rng, dev)
                ntok = int(m[:, 1:].sum())
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                    loss = ST.loss_on(model, x, m)
                if amp and not torch.isfinite(loss):  # fp16 overflow in the forward pass: redo this batch in fp32
                    loss = ST.loss_on(model, x, m)
                if not torch.isfinite(loss):
                    stop = "nan"
                    break
                if ep == 1:  # online codelength: this batch is coded before the update that uses it
                    mdl_nats += loss.item() * ntok
                    mdl_tok += ntok
                tl += loss.item() * ntok
                tn += ntok
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if masks:
                    for p, mk in zip(params, masks):
                        if p.grad is not None:
                            p.grad.mul_(mk)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)  # skips the step when a scaled gradient overflowed
                scaler.update()
            if stop == "nan":
                break
            v, _ = loss_eval(model, val, tok, dev)
            curve.append(dict(epoch=ep, train=tl / max(tn, 1), val=v, secs=round(time.time() - t0)))
            print({k_: round(v_, 5) if isinstance(v_, float) else v_ for k_, v_ in curve[-1].items()}, flush=True)
            if v < best[0] - 1e-6:
                best = (v, ep, [p.detach().clone() for p in params])
            elif ep >= a.min_epochs and ep - best[1] >= a.patience:
                stop = "patience"
                break
        model.eval()
        for p, b in zip(params, best[2]):
            p.data.copy_(b)
        changed = sum(int((p.detach() != i0).sum()) for p, i0 in zip(params, init))
        if masks:
            leak = sum(int(((p.detach() != i0) & ~mk).sum()) for p, i0, mk in zip(params, init, masks))
            assert leak == 0, f"{leak} unmasked entries moved"
        test_l, _ = loss_eval(model, test, tok, dev)
        train_l, _ = loss_eval(model, train, tok, dev)
        out.update(epochs=len(curve), best_epoch=best[1], stopped=stop, curve=curve, val=best[0], test=test_l, train_final=train_l,
                   changed_entries=changed, mdl_bits=mdl_nats / math.log(2), mdl_tokens=mdl_tok,
                   mdl0_bits=train0 * mdl_tok / math.log(2), compression_bits=(train0 * mdl_tok - mdl_nats) / math.log(2),
                   loss_improvement_test=test0 - test_l, loss_improvement_val=val0 - best[0], train_secs=round(time.time() - t0))
        if a.save_adapter:
            torch.save(dict(budget=a.budget, mask_seed=a.mask_seed, ckpt=os.path.basename(a.ckpt), rank=a.rank, lr=a.lr,
                            params=[p.detach().cpu() for p in params]), a.save_adapter)

    if a.sample:
        if dev == "cuda" and torch.cuda.get_device_capability()[0] < 8:  # no bf16 tensor cores (T4 / P100): sample in fp32
            torch.autocast = lambda *args, **kw: contextlib.nullcontext()
        import state_sample  # noqa: E402  (Dan's; imports record, sample, state_env)
        import json as _json
        recs = [_json.loads(l) for l in open(a.test) if l.strip()]
        if a.sample_limit:
            recs = recs[:a.sample_limit]
        prompts = [r["prompt"] for r in recs for _ in range(a.sample)]
        ts = time.time()
        bs = a.sample_batch
        while True:  # a 15 GB T4 runs out of memory at batch 1024 when the generations get long: halve and retry
            stats = {}
            try:
                flat = state_sample.env_generate(model, tok, prompts, greedy=False, temperature=a.temperature, max_action=256,
                                                 max_steps=48, batch=bs, seed=a.sample_seed, stats=stats, gate=False)
                break
            except torch.OutOfMemoryError:
                if bs <= 32:
                    raise
                bs //= 2
                if dev == "cuda":
                    torch.cuda.empty_cache()
                print({"sample_oom": True, "retry_batch": bs}, flush=True)
        done = sum(1 for s in flat if not s.startswith("LEANPARSE"))
        out.update(sample_secs=round(time.time() - ts), sample_n=len(flat), sample_completed=done, sample_batch_used=bs,
                   sample_env=state_sample.env_stats_json(stats))
        if a.samples:
            with open(a.samples, "w") as f:
                for i, r in enumerate(recs):
                    f.write(_json.dumps(dict(name=r["name"], prompt=r["prompt"], n_lines=r.get("n_lines"),
                                             samples=flat[i * a.sample:(i + 1) * a.sample])) + "\n")
    out["secs"] = round(time.time() - t0)
    json.dump(out, open(a.out, "w"), indent=1)
    print({k_: out.get(k_) for k_ in ("k", "lr", "epochs", "val0", "val", "test0", "test", "compression_bits", "sample_completed", "secs")}, flush=True)


if __name__ == "__main__":
    main()
