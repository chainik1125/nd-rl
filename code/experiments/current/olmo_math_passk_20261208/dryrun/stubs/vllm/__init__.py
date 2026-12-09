"""FAKE vLLM for the dry run (no GPU, no model).

Dan's olmo32/sample.py runs UNCHANGED on top of it, so the records it writes have exactly the real
schema and the resume / chunk logic is his.

Randomness is modelled on vLLM 0.11 without per-request seeds: ONE generator seeded by
LLM(seed=...) is consumed in the order requests are admitted, so the same seed with the same
request order replays the same outputs (the property that makes a repeated seed dangerous), and
different seeds give independent outputs.

A response is "<reasoning words></think>\n\nThe final answer is $\\boxed{<n>}$." with <n> the
problem's answer with probability p (0.6 for a model directory named s2300*, 0.2 for dpo*, else
0.35), otherwise a random integer; a fraction FAKE_P_CUT is cut at max_tokens (finish "length", no
</think>). One token = one character (the fake tokenizer). A prompt that already holds a response
(math_cont.py's prefix: prompt + stored ids) gets a fresh response of the same kind as its
continuation, so a continued draw either finishes (</think>, boxed answer) or fills the context
(finish "length" at max_tokens). Like vLLM, the engine refuses prompt + max_tokens beyond
max_model_len, and each finished output echoes its prompt_token_ids.
env: FAKE_PROBLEMS (problems.jsonl, to know answers), FAKE_STEP_S (0.05 s per engine step),
     FAKE_TOK_PER_STEP (10), FAKE_LEN_LO / FAKE_LEN_HI (60 / 380 characters), FAKE_P_CUT (0.1),
     FAKE_LOAD_S (0.5), FAKE_KV (2000 "tokens"), FAKE_PAUSE_AFTER / FAKE_PAUSE_S (one pause of S
     seconds after N finished requests: a stall the watchdog must report without anything being
     killed).
"""

import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from vllm.sampling_params import RequestOutputKind, SamplingParams  # noqa: F401
from vllm.v1.metrics import reader as _reader

__version__ = "0.0.0+fake"
WORDS = (
    "so",
    "then",
    "we",
    "check",
    "the",
    "case",
    "where",
    "n",
    "is",
    "even",
    "odd",
    "sum",
    "of",
    "divisors",
    "mod",
    "three",
    "hence",
    "count",
    "pairs",
    "wait",
    "recompute",
    "this",
    "gives",
    "factor",
    "prime",
    "bound",
)


def _env(name, default, typ=float):
    return typ(os.environ.get(name, default))


def _log(msg):
    print(f"INFO {time.strftime('%m-%d %H:%M:%S')} [fake_vllm] {msg}", file=sys.stderr, flush=True)


class _Comp:
    def __init__(self, index, token_ids, finish_reason):
        self.index, self.token_ids, self.finish_reason, self.stop_reason = (
            index,
            token_ids,
            finish_reason,
            None,
        )


class _Out:
    def __init__(self, request_id, outputs, prompt_token_ids=None):
        self.request_id, self.outputs, self.finished = request_id, outputs, True
        self.prompt_token_ids = prompt_token_ids


class _Engine:
    def __init__(self, seed, max_num_seqs, model):
        self.rng = np.random.default_rng(seed)
        self.max_num_seqs = max_num_seqs
        name = os.path.basename(os.path.normpath(model))
        self.p_correct = (
            0.6 if name.startswith("s2300") else 0.2 if name.startswith("dpo") else 0.35
        )
        self.waiting, self.running = [], []
        self.answers = {}
        fp = os.environ.get("FAKE_PROBLEMS")
        if fp and os.path.exists(fp):
            for ln in Path(fp).read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    self.answers[hashlib.sha256(r["problem"].encode()).hexdigest()] = str(
                        r["answer"]
                    )
        self.step_s = _env("FAKE_STEP_S", 0.05)
        self.tps = _env("FAKE_TOK_PER_STEP", 10, int)
        self.kv_cap = _env("FAKE_KV", 2000, int)
        self.pause_after, self.pause_s, self.paused = (
            _env("FAKE_PAUSE_AFTER", 0, int),
            _env("FAKE_PAUSE_S", 0),
            False,
        )
        self.finished = 0
        self.max_model_len = None  # set by LLM
        self.last_log = time.time()
        self.gen_since_log = 0

    def add_request(self, request_id, prompt, params):
        if not getattr(self, "sp_logged", False):
            self.sp_logged = True
            _log(
                f"FAKE_SP temperature={params.temperature} top_p={params.top_p} n={params.n} "
                f"max_tokens={params.max_tokens}"
            )
        ids = list(prompt["prompt_token_ids"])
        if self.max_model_len and len(ids) + params.max_tokens > self.max_model_len:
            raise ValueError(
                f"fake vLLM: prompt {len(ids)} + max_tokens {params.max_tokens} > max_model_len "
                f"{self.max_model_len}"
            )
        self.waiting.append((request_id, ids, params))
        _reader.STATE["waiting"] = len(self.waiting)

    def has_unfinished_requests(self):
        return bool(self.waiting or self.running)

    def _draw(self, prompt_ids, sp):
        text = "".join(map(chr, prompt_ids))
        problem = text.split("<|im_start|>user\n", 1)[-1].rsplit(
            "<|im_end|>\n<|im_start|>assistant", 1
        )[0]
        ans = self.answers.get(hashlib.sha256(problem.encode()).hexdigest())
        length = int(self.rng.integers(_env("FAKE_LEN_LO", 60, int), _env("FAKE_LEN_HI", 380, int)))
        right = self.rng.random() < self.p_correct
        guess = ans if (right and ans is not None) else str(int(self.rng.integers(0, 1000)))
        cut = self.rng.random() < _env("FAKE_P_CUT", 0.1)
        words = " ".join(self.rng.choice(WORDS, size=max(4, length // 5)))
        if cut:
            body = (words + " ") * (sp.max_tokens // max(len(words), 1) + 2)
            return body[: sp.max_tokens], "length"
        tail = f"</think>\n\nThe final answer is $\\boxed{{{guess}}}$."
        body = words[: max(0, length - len(tail))] + tail
        if len(body) >= sp.max_tokens:
            return body[: sp.max_tokens], "length"
        return body, "stop"

    def step(self):
        time.sleep(self.step_s)
        while self.waiting and len(self.running) < self.max_num_seqs:
            rid, ids, sp = self.waiting.pop(0)
            kids = [self._draw(ids, sp) for _ in range(sp.n)]
            steps = max(math.ceil(len(t) / self.tps) for t, _ in kids)
            self.running.append(
                {"rid": rid, "kids": kids, "left": steps, "done": 0, "plen": len(ids), "ids": ids}
            )
            _reader.STATE["prompt_tokens"] += len(ids)
        kv = 0
        outs = []
        for r in list(self.running):
            r["left"] -= 1
            r["done"] += 1
            kv += r["plen"] + r["done"] * self.tps
            if r["left"] <= 0:
                self.running.remove(r)
                comps = [_Comp(j, [ord(c) for c in t], fin) for j, (t, fin) in enumerate(r["kids"])]
                outs.append(_Out(r["rid"], comps, r["ids"]))
                ntok = sum(len(t) for t, _ in r["kids"])
                _reader.STATE["generation_tokens"] += ntok
                _reader.STATE["request_success"] += 1
                self.gen_since_log += ntok
                self.finished += 1
        if kv > self.kv_cap:
            _reader.STATE["num_preemptions"] += 1
        _reader.STATE.update(
            running=len(self.running),
            waiting=len(self.waiting),
            kv_cache_usage=min(1.0, kv / self.kv_cap),
        )
        now = time.time()
        if now - self.last_log > 2:
            _log(
                f"Engine 000: Avg prompt throughput: 0.0 tokens/s, Avg generation throughput: "
                f"{self.gen_since_log / (now - self.last_log):.1f} tokens/s, "
                f"Running: {len(self.running)} reqs, Waiting: {len(self.waiting)} reqs, "
                f"GPU KV cache usage: {100 * min(1.0, kv / self.kv_cap):.1f}%, "
                f"Prefix cache hit rate: 0.0%"
            )
            self.last_log, self.gen_since_log = now, 0
        if self.pause_after and not self.paused and self.finished >= self.pause_after:
            self.paused = True
            _log(f"FAKE_PAUSE {self.pause_s} s (a stall)")
            time.sleep(self.pause_s)
        return outs


class LLM:
    def __init__(
        self,
        model,
        tokenizer=None,
        dtype=None,
        tensor_parallel_size=1,
        generation_config=None,
        max_model_len=None,
        gpu_memory_utilization=0.9,
        enable_prefix_caching=True,
        seed=0,
        max_num_seqs=256,
        disable_log_stats=True,
        **kw,
    ):
        if not (
            os.path.isfile(os.path.join(model, "config.json"))
            and any(f.endswith(".safetensors") for f in os.listdir(model))
        ):
            raise FileNotFoundError(f"fake vLLM: no weights in {model}")
        if generation_config != "vllm":
            raise ValueError("sample.py passes generation_config='vllm'")
        _log(
            f"FAKE_ENV cuda={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"port={os.environ.get('VLLM_PORT')} cache={os.environ.get('VLLM_CACHE_ROOT')} "
            f"offline={os.environ.get('HF_HUB_OFFLINE')} seed={seed} max_num_seqs={max_num_seqs} "
            f"tp={tensor_parallel_size} gpu_mem={gpu_memory_utilization}"
        )
        time.sleep(_env("FAKE_LOAD_S", 0.5))
        _log("GPU KV cache size: 267,536 tokens")
        _log(f"Maximum concurrency for {max_model_len:,} tokens per request: 23.60x")
        self.llm_engine = _Engine(seed, max_num_seqs, model)
        self.llm_engine.max_model_len = max_model_len
