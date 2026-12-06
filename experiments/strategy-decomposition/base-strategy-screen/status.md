---
written_on: 2026-12-06
---

# First control launch

**First readout recovered, four still pending.** The downloaded worker log and exit receipt show that pod `4bpnrmacngjvw9` generated the complete omitted-K12 sample and exited at the scorer's manifest check. The v1 bundle omitted the Lean README and three fixtures. In a local replay using the extracted v2 bundle, the production control driver verified the original receipt, scored 3,200 saved attempts (100 problems × 32 attempts, one seed), wrote a complete readout and reached the discovery sampler. The replay used a local copy and did not publish results to the bucket. [Local metrics](artifacts/m03-resume-check.Ur7dEi/out/metrics.jsonl) · [Registered retry](proposal.md)

**Pod termination confirmed at 17:03:05 UTC.** The laptop supervisor recorded 139 seconds from creation to confirmed termination at $2.09/hour (approximately $0.08 of GPU time). The provider subsequently returned “pod not found.” The laptop’s attempt to download the job then received HTTP 401 from the private Hugging Face bucket. This error leaves the worker outcome unknown. The launcher now reads the repository’s local HF credential for bucket operations and can recover an existing completion receipt with `code/.venv/bin/python code/strategy-decomposition/runpod/base_screen_launch.py pull`. A recovery attempt in the agent shell was blocked at DNS resolution. [Ledger](artifacts/launcher.json)

**Launched from the laptop, 2026-12-06 17:00:46 UTC.** Runpod reports pod `4bpnrmacngjvw9` running on one NVIDIA A100 80GB PCIe at $2.09/hour. The launcher ledger identifies the job as the exposed `m03-control` and confirms the registered bundle hash. The first scientific readout and shutdown receipt are pending. [Launcher ledger](artifacts/launcher.json)

**Earlier sandbox attempt, 2026-12-06 16:59 UTC.** The registered `m03-control` launcher rebuilt its frozen bundle and passed offline preflight. Its first Runpod CLI catalog request returned `network_error`. The local execution sandbox could not resolve `api.runpod.io` and disallowed the request for network-enabled execution. There is no pod receipt or experiment spend from this attempt.

The separate catalog connector reported a secure A100 PCIe rate of $2.09/hour. Bundle transfer and independent shutdown verification require network access from the launcher. The local CPU smoke used the pinned full-K12 control on a separate toy theorem and exercised both sampling and scoring. Scientific panel sampling is pending. The exact first-job command is registered in commit `643b44ea`. [Launch script](launch-m03-control.sh) · [Launcher output](artifacts/m03-launch.wNagnE)
