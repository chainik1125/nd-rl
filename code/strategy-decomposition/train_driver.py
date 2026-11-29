"""Run Dan's pinned trainers with observation of presented actions and fixed supplied replay."""

import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from encoded_overlap import action_line_ids, consumer_roles, records
from encoder import load
from proof_methods import decompose, nd


def argument(flag):
    return sys.argv[sys.argv.index(flag) + 1]


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload) + "\n")
    tmp.replace(path)


def train():
    import numpy as np
    import record
    import state_train
    import state_train_best

    if not state_train.torch.cuda.is_available():
        raise RuntimeError("registered training requires CUDA")
    data_path = Path(argument("--data"))
    output = Path(argument("--out"))
    # The standard loop selects whole records. The best recipe exhausts random
    # epochs of flattened action pairs, popping shuffled cuts from the end.
    visits = Counter()
    epoch = {}
    counters = Counter()
    skipped_indices = set()
    original_count = record.count
    original_load = state_train.load
    original_batch = state_train.batch
    original_epoch = state_train_best.token_batches

    def count(**values):
        counters.update(values)
        return original_count(**values)

    def checked_load(fn, *args, **kwargs):
        if Path(fn) != data_path:
            return original_load(fn, *args, **kwargs)
        original_decompose = state_train.decompose
        row_index = -1

        def track_row(*values, **options):
            nonlocal row_index
            row_index += 1
            try:
                return original_decompose(*values, **options)
            except (state_train.ParseFail, ValueError, AssertionError, IndexError):
                skipped_indices.add(row_index)
                raise

        state_train.decompose = track_row
        try:
            data, skipped = original_load(fn, *args, **kwargs)
        finally:
            state_train.decompose = original_decompose
        if skipped != len(skipped_indices):
            raise ValueError("could not reconcile training-loader skips")
        return data, skipped

    def batch(data, indices, *args):
        if not isinstance(indices, range):  # validation uses range objects
            visits.update(indices)
        return original_batch(data, indices, *args)

    def batches(*args):
        order, cuts = original_epoch(*args)
        epoch.update(
            order=order, remaining=cuts, all_cuts=list(cuts), number=epoch.get("number", 0) + 1
        )
        return order, cuts

    record.count, state_train.load, state_train.batch = count, checked_load, batch
    state_train_best.token_batches = batches
    state_train.main()
    frequencies = None
    if epoch:
        order = epoch["order"].numpy()
        frequencies = np.full(len(order), epoch["number"] - 1, dtype=np.int64)
        for start, end, _, _ in epoch["all_cuts"][len(epoch["remaining"]) :]:
            frequencies[order[start:end]] += 1
    primitive = Counter()
    selected = selected_live = presented = offset = 0
    env = load()
    kept = 0
    for i, row in enumerate(records(data_path)):
        if i in skipped_indices:
            continue
        record_visits = visits[kept]
        kept += 1
        proof = row["proof"]
        roles = consumer_roles(proof)
        selected += bool(roles)
        lines = nd.parse_proof(proof.split())
        if roles and roles.keys() & decompose(lines).live:
            selected_live += 1
        rules = {ln.idx: ln.rule for ln in lines}
        for idx in action_line_ids(env, proof):
            n = record_visits if frequencies is None else int(frequencies[offset])
            offset += 1
            primitive[rules[idx] if idx is not None else "exact"] += n
            if idx in roles:
                presented += n
    if frequencies is not None and offset != len(frequencies):
        raise ValueError("action attribution disagrees with the training loader")
    write_json(
        str(output) + ".exposure.json",
        {
            "updates": counters["train_steps"],
            "loader_skipped": len(skipped_indices),
            "tokens": counters["train_tokens"],
            "presented_actions": primitive,
            "chain_consumer_presentations": presented,
            "training_rows_with_written_chain": selected,
            "training_rows_with_live_chain": selected_live,
        },
    )


def ladder():
    import state_ladder_ei as driver

    round_id = int(argument("--start_round"))
    folder = Path(argument("--outdir")) / argument("--name")
    folder.mkdir(parents=True, exist_ok=True)
    replay_path = Path(argument("--train"))
    original_run = subprocess.run

    class ReplayRandom(random.Random):
        def sample(self, population, k, **kwargs):
            result = super().sample(population, k, **kwargs)
            # In the uniform T1 recipe this is the sole sample of training records.
            if population and isinstance(population[0], dict) and "proof" in population[0]:
                if k != len(population):
                    raise ValueError("expected complete frozen replay draw")
                return list(population)
            return result

    rng = ReplayRandom(int(argument("--seed")) * 7919)
    if round_id > 1:
        version, state, gauss = json.loads((folder / f"rng_{round_id - 1}.json").read_text())
        rng.setstate((version, tuple(state), gauss))

    def run(cmd, **kwargs):
        if cmd[1] != "state_train.py":
            raise ValueError(f"unexpected T1 subprocess {cmd[1]}")
        return original_run([sys.executable, __file__, "train", *cmd[2:]], **kwargs)

    driver.random = SimpleNamespace(Random=lambda seed: rng)
    driver.subprocess = SimpleNamespace(run=run)
    if sum(1 for _ in records(replay_path)) != int(argument("--retain")):
        raise ValueError("supplied replay size disagrees with --retain")
    driver.main()
    write_json(folder / f"rng_{round_id}.json", rng.getstate())


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    sys.path.insert(0, os.environ["DAN_FORK"])
    if mode == "train":
        train()
    elif mode == "ladder":
        ladder()
    else:
        raise SystemExit("expected train or ladder")
