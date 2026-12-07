---
written_on: 2026-12-07
---

# Does excluding an application result suppress its use in a construction?

Train m14 and m15 as an exploratory follow-up selected after the original 23 control panels were evaluated. Use a 3% full-data control attempt floor and retain the 20% prompt coverage, both temperatures, and component-skill checks. The original campaign used a 5% floor and deferred both candidates. The common named target is using an application result as the left input of a new conjunction. m14 excludes this specific dependency. m15 excludes the broader Apply → Construct family. [Original results](../base-strategy-screen/results.md) · [Frozen training and evaluation protocol](../base-strategy-screen/proposal.md#protocol)

Start each model from seed 0 using 9.56M parameters and 23,951 updates. The m14 corpus has 147,234 proofs and m15 has 135,469. Use the registered compressed corpora, frozen control reports, original per-model sampling seeds, original panels and Lean scorer. The bundle hashes pin the data, controls and follow-up code. [Bundle registration](registration.json) · [Source masks](../base-strategy-screen/training-manifest.json)

Based on the exposed model’s discovery rates and the previous conditional-proof results, we expect both holdouts to exceed five named hits in 2,048 fresh attempts. Record any valid proof, named hits, own-exclusion hits, live uses, and problem coverage against each paired control. Always measure the 100 omitted original problems, discovery and retained skills. Confirm on 256 fresh problems at each of temperatures 0.8 and 1.0 only when the preliminary holdout criteria pass. Keep the original holdout thresholds of five hits per detector on each preliminary panel, 80% relative component competence and sixteen hits per detector per confirmation temperature. An exploratory pass identifies a candidate for a separately budgeted RL study. This run performs pretraining and evaluation only.

From the repository root run the command below. It launches m14 followed by m15 on one secure A100 PCIe at a time. The worker and supervisor enforce termination. Each job has 90 minutes cumulative across attempts, giving this pair at most three A100-hours or $6.27 at $2.09/hour, subject to the remaining shared campaign cap. The private bucket prefix is `hf://buckets/cyu-later/nd-figures/strategy-decomposition/base-screen-1/jobs/`, with separate `m14-explore3/` and `m15-explore3/` directories. Each completed job is pulled and its checkpoint hash and decision are verified before continuing. Use the same command to resume from verified receipts. [Launcher](../../../code/strategy-decomposition/runpod/base_screen_followup.py)

```sh
nohup code/.venv/bin/python -u code/strategy-decomposition/runpod/base_screen_followup.py run > experiments/strategy-decomposition/base-strategy-screen/artifacts/m14-m15-followup.log 2>&1 < /dev/null &
```
