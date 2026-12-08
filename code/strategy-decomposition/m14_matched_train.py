"""Run the pinned T1 fine-tuner with an explicitly paired, token-matched batch schedule."""

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def cost(record):
    return sum(len(p) + len(q) for p, q in record)


def clean_records(data, draws):
    # An integer denotes a whole proof. A pair identifies one complete state/action example.
    return [data[d] if isinstance(d, int) else [data[d[0]][d[1]]] for d in draws]


class Replacement:
    """Replace a budget with complete clean proof records of exactly the same nonpad size."""

    def __init__(self, data):
        self.by_length = defaultdict(list)
        self.data = data
        for i, row in enumerate(data):
            self.by_length[cost(row)].append(i)
        self.lengths = sorted(self.by_length)
        self.last = [0]
        self.pairs = defaultdict(list)
        for i, row in enumerate(data):
            for j, (prefix, action) in enumerate(row):
                self.pairs[len(prefix) + len(action)].append((i, j))

    def fill(self, amount, rng):
        # Small remainders use exact change. Above that range draw ordinary replay rows uniformly.
        lim = min(amount, 2 * max(self.lengths) + 512)
        for n in range(len(self.last), lim + 1):
            length = next((v for v in self.lengths if v <= n and self.last[n - v] >= 0), -1)
            self.last.append(length)
        out = []
        while amount > lim:
            i = rng.randrange(len(self.data))
            size = cost(self.data[i])
            if amount - size > lim or self.last[amount - size] >= 0:
                out.append(i)
                amount -= size
        if self.last[amount] < 0:
            # Some small budgets fall between attainable whole-proof lengths. Fill them
            # with complete clean state/action examples, preserving every shared replay row.
            last = [0]
            lengths = sorted(self.pairs)
            for n in range(1, amount + 1):
                last.append(next((v for v in lengths if v <= n and last[n - v] >= 0), -1))
            if last[amount] < 0:
                raise ValueError(f"No exact clean replacement for {amount} tokens")
            while amount:
                choices = [v for v in lengths if v <= amount and last[amount - v] >= 0]
                length = rng.choice(choices)
                out.append(rng.choice(self.pairs[length]))
                amount -= length
            return out
        while amount:
            valid = [v for v in self.lengths if v <= amount and self.last[amount - v] >= 0]
            length = rng.choice(valid)
            out.append(rng.choice(self.by_length[length]))
            amount -= length
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "generated", "init", "out", "schedule"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--arm", choices=("expert", "replay"), required=True)
    p.add_argument("--round", type=int, required=True)
    p.add_argument("--steps", type=int, default=600)
    p.add_argument("--records", type=int, default=128)
    a = p.parse_args()
    sys.path.insert(0, os.environ["DAN_FORK"])
    import record
    import state_train as trainer

    trainer.torch.set_num_threads(4)
    original_load, original_batch = trainer.load, trainer.batch
    counts = Counter()
    position = 0
    expert = a.arm == "expert"
    plan = [] if expert else json.loads(a.schedule.read_text())
    labels = [json.loads(line)["live"] for line in a.generated.open()] if expert else []
    presented = set()

    def load_rows(fn, tok, cap):
        base, skip = original_load(str(a.replay), tok, cap)
        if skip or not base:
            raise ValueError("Clean replay failed to encode")
        nonlocal retained, matcher
        retained = len(base)
        if expert:
            generated, skip = original_load(str(a.generated), tok, cap)
            if skip or len(generated) != len(labels):
                raise ValueError("Generated proof failed to encode")
            matcher = Replacement(base)
            return base + generated, 0
        return base, 0

    retained, matcher = 0, None
    replacement_rng = random.Random(140100 + a.round)

    def batch(data, idxs, tok, rng, dev):
        nonlocal position
        if expert:
            shared = [i for i in idxs if i < retained]
            new = [i for i in idxs if i >= retained]
            replacements = matcher.fill(sum(cost(data[i]) for i in new), replacement_rng)
            target = sum(cost(data[i]) for i in idxs)
            control = shared + replacements
            if sum(map(cost, clean_records(data, control))) != target:
                raise RuntimeError("Token mismatch")
            plan.append(dict(rows=control, tokens=target))
            presented.update(i - retained for i in new)
            counts["generated_presentations"] += len(new)
            counts["live_presentations"] += sum(labels[i - retained] for i in new)
        else:
            draws = plan[position]["rows"]
            counts["single_action_replacements"] += sum(not isinstance(d, int) for d in draws)
            data = clean_records(data, draws)
            idxs = range(len(data))
            target = sum(map(cost, data))
            if target != plan[position]["tokens"]:
                raise ValueError("Replay schedule changed")
        counts["tokens"] += target
        position += 1
        return original_batch(data, idxs, tok, rng, dev)

    trainer.load, trainer.batch = load_rows, batch
    # The stock trainer counts its original indices even when replay substitutes a batch.
    # Feed the registry the realized token count, as well as recording it in our receipt.
    original_count = record.count

    def count(**values):
        if "train_tokens" in values:
            values["train_tokens"] = plan[position - 1]["tokens"]
        return original_count(**values)

    record.count = count
    sys.argv = [
        "state_train.py",
        "--data",
        str(a.replay),
        "--init",
        str(a.init),
        "--out",
        str(a.out),
        "--steps",
        str(a.steps),
        "--recs",
        str(a.records),
        "--lr",
        "0.0003",
        "--min_lr",
        "0.00003",
        "--warmup",
        "50",
        "--cap",
        "0",
        "--seed",
        str(a.round),
        "--max_tokens",
        "16384",
    ]
    trainer.main()
    if position != a.steps or len(plan) != a.steps:
        raise RuntimeError("Incomplete paired updates")
    if expert:
        a.schedule.write_text(json.dumps(plan))
    a.out.with_suffix(".metrics.json").write_text(
        json.dumps(
            dict(
                counts,
                updates=position,
                generated_mix_rows_presented=len(presented),
                live_mix_rows_presented=sum(labels[i] for i in presented),
            )
        )
    )


if __name__ == "__main__":
    main()
