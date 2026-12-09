"""Run Dan's pinned trainers with observation of presented actions and fixed supplied replay."""

import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from contextlib import nullcontext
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


def screen_record_digest(row):
    from base_screen import update_pairs

    digest = hashlib.sha256()
    update_pairs(digest, row)
    return digest.digest()


def audit_screen_loaders():
    """Run the fork's row-independent Stage-1 loader on CPU and verify each ordered subset."""
    import gzip
    import shutil
    import tempfile

    import state_train
    from base_screen import EXPERIMENT, K12, TRAINING, sha256_file
    from tokenizer import make_tokenizer

    release = json.loads((EXPERIMENT / "training-manifest.json").read_text())
    if sha256_file(K12) != release["k12_sha256"]:
        raise ValueError("Unexpected original K12")
    with tempfile.TemporaryDirectory() as folder:
        raw = Path(folder) / "k12.jsonl"
        with gzip.open(K12, "rb") as src, raw.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        rows, skipped = state_train.load(str(raw), make_tokenizer("lean_staten"), 12)
    if skipped or len(rows) != release["source_rows"]:
        raise ValueError("Pinned loader skipped or changed original rows")
    summaries = [(screen_record_digest(row), len(row)) for row in rows]
    del rows
    result = {}
    for model, spec in release["models"].items():
        mask = (TRAINING / f"{model}.keep").read_bytes()
        if hashlib.sha256(mask).hexdigest() != spec["keep_sha256"]:
            raise ValueError(f"Mask hash changed for {model}")
        digest = hashlib.sha256()
        pairs = 0
        for keep, (row_hash, n) in zip(mask, summaries, strict=True):
            if keep:
                digest.update(row_hash)
                pairs += n
        if (sum(mask), pairs, digest.hexdigest()) != (
            spec["rows"],
            spec["pairs"],
            spec["encoded_sha256"],
        ):
            raise ValueError(f"Actual Stage-1 inputs differ for {model}")
        result[model] = dict(rows=sum(mask), pairs=pairs, encoded_sha256=digest.hexdigest())
    print(json.dumps(dict(loader_skipped=skipped, models=result), indent=2))


def check_screen_loader(data, skipped, spec):

    digest = hashlib.sha256()
    pairs = 0
    for row in data:
        digest.update(screen_record_digest(row))
        pairs += len(row)
    if (skipped, len(data), pairs, digest.hexdigest()) != (
        0,
        spec["rows"],
        spec["pairs"],
        spec["encoded_sha256"],
    ):
        raise ValueError("Actual trainer state/action records differ from the audited pool")


def train(screen_model=None, three_step=False):
    import numpy as np
    import record
    import state_train
    import state_train_best

    if not state_train.torch.cuda.is_available():
        raise RuntimeError("registered training requires CUDA")
    data_path = Path(argument("--data"))
    output = Path(argument("--out"))
    screen_spec = None
    if screen_model is not None:
        from base_screen import EXPERIMENT, definition, sha256_file
        from build_base_screen_eval import witnesses

        seed = 0
        steps = 23951
        if three_step:
            from three_step import evidence as triple_evidence

            screen_spec = json.loads((Path("inputs") / "pool.json").read_text())
            seed = int(argument("--seed"))
            if seed not in (0, 1, 2):
                raise ValueError("Unregistered holdout seed")
            steps = screen_spec["updates"][seed]
        else:
            task, detector = definition(screen_model)
            release = json.loads((EXPERIMENT / "training-manifest.json").read_text())
            screen_spec = release["models"][screen_model]
        if sha256_file(data_path) != screen_spec["pool_sha256"]:
            raise ValueError("The supplied training pool differs from the registered exclusion")
        fixed = {
            "--recipe": "best",
            "--mode": "lean_staten",
            "--cap": "12",
            "--seed": str(seed),
            "--best_steps": str(steps),
        }
        if "--best_dims" in sys.argv or any(
            argument(flag) != value for flag, value in fixed.items()
        ):
            raise ValueError("Expected the registered Stage-1 state/action recipe")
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
        if metrics is not None and values.get("train_steps"):
            print(
                json.dumps(
                    dict(
                        step=counters["train_steps"],
                        tokens=values["train_tokens"],
                        total_tokens=counters["train_tokens"],
                    )
                ),
                file=metrics,
            )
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
        if screen_spec is not None:
            check_screen_loader(data, skipped, screen_spec)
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
    with (output.parent / "metrics.jsonl").open("x") if screen_model else nullcontext() as metrics:
        state_train.main()
    frequencies = None
    if epoch:
        order = epoch["order"].numpy()
        frequencies = np.full(len(order), epoch["number"] - 1, dtype=np.int64)
        for start, end, _, _ in epoch["all_cuts"][len(epoch["remaining"]) :]:
            frequencies[order[start:end]] += 1
    component_presentations = Counter()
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
        lines = nd.parse_proof(proof.split())
        if three_step:
            tags = triple_evidence(lines)
            roles = dict(tags["triple"])
            component_ids = {key: dict(tags[key]) for key in ("forward", "left")}
        elif screen_spec is not None:
            roles = {hit["root"]: True for hit in witnesses(lines, task)[detector]}
        else:
            roles = consumer_roles(proof)
        selected += bool(roles)
        if roles and roles.keys() & decompose(lines).live:
            selected_live += 1
        rules = {ln.idx: ln.rule for ln in lines}
        for idx in action_line_ids(env, proof):
            n = record_visits if frequencies is None else int(frequencies[offset])
            offset += 1
            primitive[rules[idx] if idx is not None else "exact"] += n
            if three_step:
                for key, ids in component_ids.items():
                    if idx in ids:
                        component_presentations[key] += n
            if idx in roles:
                presented += n
    if frequencies is not None and offset != len(frequencies):
        raise ValueError("action attribution disagrees with the training loader")
    evidence = dict(
        updates=counters["train_steps"],
        loader_skipped=len(skipped_indices),
        tokens=counters["train_tokens"],
        presented_actions=primitive,
    )
    if screen_spec is None:
        evidence.update(
            chain_consumer_presentations=presented,
            training_rows_with_written_chain=selected,
            training_rows_with_live_chain=selected_live,
        )
    else:
        if frequencies is None or not primitive.total() or selected or presented:
            raise ValueError("The registered training exposure check failed")
        evidence.update(
            model=screen_model,
            checkpoint_sha256=sha256_file(output),
            pool_sha256=screen_spec["pool_sha256"],
            encoded_sha256=screen_spec["encoded_sha256"],
            training_rows_with_written_match=selected,
            training_rows_with_live_match=selected_live,
            omitted_consumer_presentations=presented,
        )
    if three_step:
        if counters["train_steps"] != steps or not all(
            component_presentations[k] for k in ("left", "forward")
        ):
            raise ValueError("Incomplete three-step pretraining or component exposure")
        evidence.update(seed=seed, component_presentations=component_presentations)
    write_json(str(output) + ".exposure.json", evidence)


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
    elif mode == "screen-audit-loader":
        audit_screen_loaders()
    elif mode == "three-step-train":
        train("three-step", three_step=True)
    elif mode == "screen-train":
        train(sys.argv.pop(1))
    elif mode == "ladder":
        ladder()
    else:
        raise SystemExit("expected train, screen-train MODEL, screen-audit-loader, or ladder")
