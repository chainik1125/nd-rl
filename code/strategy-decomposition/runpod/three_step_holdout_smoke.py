"""Validate the real pinned training loader and both holdout screen boundaries on CPU."""

import gzip
import json
import os
import shutil
import sys
from pathlib import Path

from train_driver import check_screen_loader

sys.path.insert(0, os.environ["DAN_FORK"])
import state_train  # noqa: E402
from three_step_holdout import eligible  # noqa: E402
from tokenizer import make_tokenizer  # noqa: E402

inputs = Path("inputs")
pool = json.loads((inputs / "pool.json").read_text())
data = Path("training-smoke.jsonl")
with gzip.open(inputs / "train.jsonl.gz", "rb") as src, data.open("wb") as dst:
    shutil.copyfileobj(src, dst)
loaded, skipped = state_train.load(str(data), make_tokenizer("lean_staten"), 12)
check_screen_loader(loaded, skipped, pool)
full = {k: dict(hits=100, valid=200, attempts=1024) for k in ("left", "forward")}
strata = {k: dict(hits=80, valid=160, attempts=1024) for k in full}
strata["target"] = dict(hits=5, attempts=2048)
assert eligible(strata, full)["passed"]
strata["left"]["valid"] = 159
assert not eligible(strata, full)["passed"]
strata["left"]["valid"] = 160
strata["target"]["hits"] = 6
assert not eligible(strata, full)["passed"]
print(
    f"Checked {len(loaded)} actual loader rows, {pool['pairs']} encoded pairs, "
    f"{skipped} skips; holdout gates verified."
)
