"""Supervise sequential base-screen jobs under one campaign ledger and budget."""

import argparse
from pathlib import Path

import chain_choice_launch as supervisor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "pull", "cleanup"):
        command = commands.add_parser(name)
        if name in ("plan", "run"):
            command.add_argument("--job", required=True)
            command.add_argument("--bundle", type=Path, required=True)
            command.add_argument("--max-hourly-rate", type=float, required=True)
        if name == "run":
            command.add_argument("--retry", action="store_true")
    parser.set_defaults(
        run_id="base-screen-1",
        experiment="base-strategy-screen",
        max_hours=54,
        max_usd=135,
        gpu="NVIDIA A100 80GB PCIe",
    )
    supervisor.main(parser.parse_args())


if __name__ == "__main__":
    main()
