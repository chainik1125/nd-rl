"""Train and evaluate the paired m14 reliability pilot from the verified pod bundle."""

import gzip
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from base_screen_control import sample_command, store
from base_screen_score import classify, lean_version, replay_attempt
from build_chain_recovery import read_rows, sha256_file
from build_omitted_k12 import write_rows

HERE = Path(__file__).resolve().parent
ARMS = ("expert", "replay")


def read(path):
    return json.loads(path.read_text())


def sha_manifest(folder, files):
    return {str(p.relative_to(folder)): sha256_file(p) for p in sorted(files)}


def verified(folder, marker):
    receipt = folder / marker
    if not receipt.exists():
        return False
    for name, digest in read(receipt).items():
        if not (folder / name).is_file():
            return False
        if sha256_file(folder / name) != digest:
            raise ValueError(f"Hash mismatch: {name}")
    return True


def score(raw, panel, folder, k, training):
    book = list(read_rows(panel))
    seen = set()
    counts = {r["name"]: dict(valid=0, live=0, attempts=k) for r in book}
    accepted = {}
    stream = iter(read_rows(raw))
    with gzip.open(folder / "verdicts.jsonl.gz", "wt") as verdicts:
        while batch := list(islice(stream, 512)):
            items = []
            for rec in batch:
                i = rec["thm"]
                key = (i, rec["k"])
                if not (
                    0 <= i < len(book)
                    and rec["name"] == book[i]["name"]
                    and rec["set"] == "panel"
                    and 0 <= key[1] < k
                    and key not in seen
                ):
                    raise ValueError("Sampler row identity mismatch")
                seen.add(key)
                prompt = book[i]["prompt"]
                proof, tactics = replay_attempt(rec, prompt)
                items.append(
                    dict(name=rec["name"], record=rec, prompt=prompt, proof=proof, tactics=tactics)
                )
            for item, (verdict, evidence) in zip(items, classify(items, 4), strict=True):
                name = item["name"]
                live = False
                if verdict == "accepted":
                    live = any(h["live"] for h in evidence["specific"])
                    counts[name]["valid"] += 1
                    counts[name]["live"] += int(live)
                    if training:
                        proof = item["proof"]
                        accepted[name, proof] = dict(
                            name=name, prompt=item["prompt"], proof=proof, live=live
                        )
                print(
                    json.dumps(dict(name=name, k=item["record"]["k"], verdict=verdict, live=live)),
                    file=verdicts,
                )
    if len(seen) != len(book) * k:
        raise ValueError("Missing generation attempts")
    if training:
        write_rows(folder / "accepted.jsonl", accepted.values())
    store(folder / "counts.json", counts)


def sample(folder, ckpt, panel, cfg, seed, training, device):
    marker = "readout.json"
    identity = dict(
        checkpoint=sha256_file(ckpt),
        panel=sha256_file(panel),
        k=cfg["k"],
        temperature=cfg["temperature" if training else "eval_temperature"],
        seed=seed,
    )
    if verified(folder, marker) and read(folder / "sample-inputs.json") == identity:
        return read(folder / "counts.json")
    folder.mkdir(parents=True, exist_ok=True)
    # Stage incomplete outputs outside the durable directory, then publish their receipt last.
    with tempfile.TemporaryDirectory(dir=folder.parents[2]) as tmp:
        stage = Path(tmp)
        store(stage / "sample-inputs.json", identity)
        raw = stage / "raw.jsonl"
        cmd = sample_command(
            ckpt,
            raw,
            cfg["k"],
            cfg["temperature" if training else "eval_temperature"],
            seed,
            device,
        )
        cmd[cmd.index("--batch") + 1] = str(512 if training else 64)
        cmd += ["--threads", "4"]
        subprocess.run(cmd, check=True, env=dict(os.environ, ND_PANEL_SET=str(panel.resolve())))
        score(raw, panel, stage, cfg["k"], training)
        with raw.open("rb") as src, gzip.open(stage / "raw.jsonl.gz", "wb", compresslevel=1) as dst:
            shutil.copyfileobj(src, dst)
        raw.unlink()
        hashes = sha_manifest(stage, stage.iterdir())
        for p in stage.iterdir():
            p.replace(folder / p.name)
        store(folder / marker, hashes)
    return read(folder / "counts.json")


def training_mix(out, round_id, cfg):
    found = defaultdict(dict)
    for i in range(1, round_id + 1):
        for row in read_rows(out / f"r{i}/rollout/accepted.jsonl"):
            # Environment replay numbers ND lines from N1. Ignore duplicate accepted attempts.
            found[row["name"]][row["proof"]] = row
    rng = random.Random(7919 * cfg["seed"] + round_id)
    for name in sorted(found):
        rows = list(found[name].values())
        rng.shuffle(rows)
        for row in rows[: cfg["max_per_theorem"]]:
            for _ in range(cfg["rl_weight"]):
                yield row


def train_pair(folder, previous, replay, generated, cfg, r, accepted, device):
    identity = dict(
        initial={arm: sha256_file(ckpt) for arm, ckpt in previous.items()},
        generated=sha256_file(generated),
        accepted=accepted,
    )
    if verified(folder, "training.json") and read(folder / "train-inputs.json") == identity:
        return read(folder / "updates.json")
    if device == "cuda":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("Registered run requires CUDA")
    with tempfile.TemporaryDirectory(dir=folder.parents[1]) as tmp:
        stage = Path(tmp)
        store(stage / "train-inputs.json", identity)
        schedule = stage / "batches.json"
        metrics = {}
        for arm in ARMS:
            ckpt = stage / f"{arm}.pt"
            if accepted:
                cmd = [
                    sys.executable,
                    str(HERE / "m14_matched_train.py"),
                    "--arm",
                    arm,
                    "--round",
                    str(r),
                    "--init",
                    str(previous[arm]),
                    "--out",
                    str(ckpt),
                    "--replay",
                    str(replay),
                    "--generated",
                    str(generated),
                    "--schedule",
                    str(schedule),
                    "--steps",
                    str(cfg["steps"]),
                    "--records",
                    str(cfg["records"]),
                ]
                subprocess.run(cmd, check=True, env=dict(os.environ, ND_OFFLINE="1"))
                metrics[arm] = read(ckpt.with_suffix(".metrics.json"))
            else:
                shutil.copyfile(previous[arm], ckpt)
                metrics[arm] = dict(
                    updates=0, tokens=0, generated_presentations=0, live_presentations=0
                )
        for field in ("tokens", "updates"):
            if metrics["expert"][field] != metrics["replay"][field]:
                raise ValueError("Unmatched training budget")
        store(stage / "updates.json", metrics)
        hashes = sha_manifest(stage, stage.iterdir())
        for p in stage.iterdir():
            p.replace(folder / p.name)
        store(folder / "training.json", hashes)
        return metrics


def analyze(out, labels, cfg):
    groups = {
        s: [r for r in labels if r["split"] == "test" and r["label"] == s]
        for s in ("target", "alternative", "optional")
    }
    for group in groups.values():
        group.sort(key=lambda r: r["pair"] or "")
    if [r["pair"] for r in groups["target"]] != [r["pair"] for r in groups["alternative"]]:
        raise ValueError("Invalid paired test labels")
    rng = np.random.default_rng(72)
    n = len(groups["target"])
    indices = rng.integers(n, size=(2000, n))

    def column(path, label, field):
        cells = read(path / "counts.json")
        return np.array([cells[row["name"]][field] for row in groups[label]])

    def estimate(d):
        obs = d * 100 / cfg["k"]
        return dict(
            pp=float(obs.mean()),
            ci95_pp=np.quantile(obs[indices].mean(axis=1), [0.025, 0.975]).tolist(),
        )

    base = out / "test/baseline"
    baseline = column(base, "target", "live")
    series = []
    cumulative = 0
    descriptive = {}
    paths = {"baseline": base}
    for r in range(1, cfg["rounds"] + 1):
        expert = out / f"test/expert-r{r}"
        replay = out / f"test/replay-r{r}"
        paths.update({f"expert-r{r}": expert, f"replay-r{r}": replay})
        hits = column(expert, "target", "live")
        b = estimate(hits - baseline)
        c = estimate(hits - column(replay, "target", "live"))
        solve = {
            g: column(expert, g, "valid") - column(replay, g, "valid")
            for g in ("target", "alternative")
        }
        cumulative += read(out / f"r{r}/updates.json")["expert"]["updates"]
        series.append(
            dict(
                round=r,
                attempts=r * sum(cfg["groups"].values()) * cfg["k"],
                updates=cumulative,
                vs_baseline=b,
                vs_replay=c,
                specific_solving=estimate(solve["target"] - solve["alternative"]),
                meets_threshold=b["pp"] >= 5 and c["pp"] >= 5,
                half_or_more=int((hits * 2 >= cfg["k"]).sum()),
                baseline_zero_to_half=int(((baseline == 0) & (hits * 2 >= cfg["k"])).sum()),
            )
        )
    for key, path in paths.items():
        descriptive[key] = {}
        for g in groups:
            v = column(path, g, "valid")
            h = column(path, g, "live")
            descriptive[key][g] = dict(
                attempts=len(v) * cfg["k"],
                valid=int(v.sum()),
                live=int(h.sum()),
                valid_other=int((v - h).sum()),
                solve_rate=float(v.mean() / cfg["k"]),
                live_rate=float(h.mean() / cfg["k"]),
                pass_at_k=float((v > 0).mean()),
                solved_at_k=int((v > 0).sum()),
                strategy_at_k=int((h > 0).sum()),
                problems=len(v),
            )
    return dict(
        rounds=series,
        first_crossing=next((x["round"] for x in series if x["meets_threshold"]), None),
        primary_met=series[-1]["meets_threshold"],
        test_counts=descriptive,
    )


def run(inputs, out, cfg, sync, device="cuda"):
    out.mkdir(parents=True, exist_ok=True)
    base = inputs / "m14.pt"
    bound = dict(
        config=cfg, labels_sha256=sha256_file(inputs / "groups.jsonl"), lean=lean_version()
    )
    for p, h in [
        (base, cfg["checkpoint"]),
        *((inputs / f, cfg["inputs"][f]) for f in ("replay.jsonl", "rollout.jsonl")),
        *((inputs / f, cfg["eval"][f]) for f in ("dev.jsonl", "test.jsonl")),
    ]:
        if sha256_file(p) != h:
            raise ValueError(f"Changed input: {p}")
    if (out / "binding.json").exists() and read(out / "binding.json") != bound:
        raise ValueError("Resume binding changed")
    store(out / "binding.json", bound)
    previous = dict.fromkeys(ARMS, base)
    sample(out / "dev/baseline", base, inputs / "dev.jsonl", cfg, cfg["eval_seed"], False, device)
    history = []
    for r in range(1, cfg["rounds"] + 1):
        folder = out / f"r{r}"
        counts = sample(
            folder / "rollout",
            previous["expert"],
            inputs / "rollout.jsonl",
            cfg,
            cfg["seed"] * 1000 + r,
            True,
            device,
        )
        accepted = sum(v["valid"] for v in counts.values())
        mix = folder / "generated.jsonl"
        write_rows(mix, training_mix(out, r, cfg))
        updates = train_pair(
            folder, previous, inputs / "replay.jsonl", mix, cfg, r, accepted, device
        )
        previous = {arm: folder / f"{arm}.pt" for arm in ARMS}
        for arm in ARMS:
            sample(
                out / f"dev/{arm}-r{r}",
                previous[arm],
                inputs / "dev.jsonl",
                cfg,
                cfg["eval_seed"],
                False,
                device,
            )
        history.append(
            dict(
                round=r,
                rollouts=sum(v["attempts"] for v in counts.values()),
                accepted=accepted,
                live_accepted=sum(v["live"] for v in counts.values()),
                training=updates,
            )
        )
        write_rows(out / "metrics.jsonl", history)
        sync()
    checkpoints = [("baseline", base)] + [
        (f"{a}-r{r}", out / f"r{r}/{a}.pt") for r in range(1, cfg["rounds"] + 1) for a in ARMS
    ]
    for name, ckpt in checkpoints:
        sample(
            out / "test" / name, ckpt, inputs / "test.jsonl", cfg, cfg["eval_seed"], False, device
        )
    store(out / "summary.json", analyze(out, list(read_rows(inputs / "groups.jsonl")), cfg))
    # The laptop checks each saved artifact after pulling the completed job.
    store(
        out / "outputs.json",
        sha_manifest(
            out,
            (
                p
                for p in out.rglob("*")
                if p.is_file()
                and p.name not in ("worker.log", "outputs.json")
                and not p.name.startswith("exit-")
            ),
        ),
    )
    sync()


if __name__ == "__main__":
    inputs = Path("inputs").resolve()
    out = Path(os.environ["BASE_SCREEN_OUT"])

    def upload():
        subprocess.run(
            ["hf", "buckets", "sync", str(out), os.environ["BASE_SCREEN_URI"], "--format", "quiet"],
            check=True,
        )

    run(inputs, out, read(inputs / "registration.json"), upload)
