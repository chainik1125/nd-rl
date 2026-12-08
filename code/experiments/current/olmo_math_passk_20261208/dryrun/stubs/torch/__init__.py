"""FAKE torch for the dry run: only what sample.py reads for its meta line."""

import os

__version__ = "0.0.0+fake"


class cuda:  # noqa: N801
    @staticmethod
    def device_count():
        return len([g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g != ""])

    @staticmethod
    def get_device_name(i):
        return "FAKE-GPU"
