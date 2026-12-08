"""FAKE huggingface_hub for the dry run: HfApi().model_info with the commit and the shards' LFS
sha256 of fakehub."""

import os
import re
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fakehub  # noqa: E402

__version__ = "0.0.0+fake"


class HfApi:
    def model_info(self, repo_id, revision=None, files_metadata=False):
        sha = revision if revision and re.fullmatch(r"[0-9a-f]{40}", revision) else "f" * 40
        sib = [
            SimpleNamespace(
                rfilename=n,
                lfs=SimpleNamespace(sha256=fakehub.sha256(fakehub.shard_bytes(repo_id, sha, i))),
            )
            for i, n in enumerate(fakehub.shard_names(), 1)
        ]
        sib.append(SimpleNamespace(rfilename="config.json", lfs=None))
        return SimpleNamespace(sha=sha, siblings=sib)
