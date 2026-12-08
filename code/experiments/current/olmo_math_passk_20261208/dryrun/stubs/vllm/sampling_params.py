"""FAKE vllm.sampling_params for the dry run."""

import enum


class RequestOutputKind(enum.Enum):
    CUMULATIVE = 0
    DELTA = 1
    FINAL_ONLY = 2


class SamplingParams:
    def __init__(
        self,
        n=1,
        temperature=1.0,
        top_p=1.0,
        max_tokens=16,
        detokenize=True,
        output_kind=None,
        seed=None,
        **kw,
    ):
        self.n, self.temperature, self.top_p, self.max_tokens = n, temperature, top_p, max_tokens
        self.detokenize, self.output_kind, self.seed = detokenize, output_kind, seed
        if seed is not None:
            raise ValueError("the dry run models sample.py, which never sets a per-request seed")
