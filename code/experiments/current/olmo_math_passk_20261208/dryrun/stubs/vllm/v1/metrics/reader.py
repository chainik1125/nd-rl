"""FAKE vllm.v1.metrics.reader for the dry run.

The same names and Counter / Gauge shapes as vLLM 0.11's reader, fed by the fake engine in
../../__init__.py instead of Prometheus."""

from dataclasses import dataclass

STATE = {
    "num_preemptions": 0,
    "running": 0,
    "waiting": 0,
    "kv_cache_usage": 0.0,
    "generation_tokens": 0,
    "prompt_tokens": 0,
    "request_success": 0,
}


@dataclass
class Metric:
    name: str
    labels: dict


@dataclass
class Counter(Metric):
    value: int


@dataclass
class Gauge(Metric):
    value: float


def get_metrics_snapshot():
    lab = {"engine": "0", "model_name": "fake"}
    s = dict(STATE)
    return [
        Counter("vllm:num_preemptions", lab, s["num_preemptions"]),
        Gauge("vllm:num_requests_running", lab, s["running"]),
        Gauge("vllm:num_requests_waiting", lab, s["waiting"]),
        Gauge("vllm:kv_cache_usage_perc", lab, s["kv_cache_usage"]),
        Counter("vllm:generation_tokens", lab, s["generation_tokens"]),
        Counter("vllm:prompt_tokens", lab, s["prompt_tokens"]),
        Counter("vllm:request_success", dict(lab, finished_reason="stop"), s["request_success"]),
    ]
