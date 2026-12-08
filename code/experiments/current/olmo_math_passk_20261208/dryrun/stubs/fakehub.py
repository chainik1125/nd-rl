"""Deterministic fake checkpoint files for the dry run (shared by bin/hf and the huggingface_hub
stub)."""

import hashlib

N_SHARDS = 14


def shard_names(n=N_SHARDS):
    return [f"model-{i:05d}-of-{n:05d}.safetensors" for i in range(1, n + 1)]


def shard_bytes(repo, commit, i):
    base = f"{repo}|{commit}|{i}|".encode()
    size = 1000 + i
    return (base * (size // len(base) + 1))[:size]


def total_bytes(n=N_SHARDS):
    return sum(1000 + i for i in range(1, n + 1))


def sha256(b):
    return hashlib.sha256(b).hexdigest()
