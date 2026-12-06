"""Supervise sequential base-screen jobs under one campaign ledger and budget."""

import argparse
from pathlib import Path

import chain_choice_launch as supervisor

# Both bundles use the same checkpoint, frozen panels, sampler and scorer.
M03_BUNDLE_REPAIR = (
    "m03-control",
    "c0f5ae1db66fae83da89242314af17eb42d741914eadf397f4b4c7c780121c50",
    "6aa719d21d949299a8649ab33de591052fcb3e6c2f3f4b46773d76383938511c",
)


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
        bundle_repairs={M03_BUNDLE_REPAIR},
    )
    args = parser.parse_args()
    if args.command == "run" and args.job.endswith(("-train", "-holdout")):
        import json

        from base_screen_campaign import BUNDLES
        from base_screen_priority import control_result, last_attempt, sha256_file

        supervisor.configure(args.run_id, args.experiment, args.max_hours, args.max_usd)
        model = args.job.split("-")[0]
        control = last_attempt(f"{model}-control")
        if not control or not control.get("completed"):
            parser.error(f"{model}: complete the paired exposed control before training")
        registered = next((p[model] for p in json.loads(BUNDLES.read_text()) if model in p), {})
        if control["bundle"] != registered.get("control"):
            parser.error(f"{model}: control bundle differs from registration")
        reasons = control_result(model, control, supervisor.LOCAL)
        if reasons:
            parser.error(f"{model}: training deferred: " + ", ".join(reasons))
        if sha256_file(args.bundle) != registered["train"] or args.job != f"{model}-train":
            parser.error(f"{model}: holdout job or bundle differs from registration")
    supervisor.main(args)


if __name__ == "__main__":
    main()
