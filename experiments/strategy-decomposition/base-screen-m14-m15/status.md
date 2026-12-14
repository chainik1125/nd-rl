# m14 and m15 follow-up status

**Both jobs completed and verified.** m14 produced 821 specific hits and m15 produced 882 family hits, each in 2,048 discovery attempts. The records show successful exits and confirmed termination of both pods. No RL ran. [Results](results.md)

**m14 completed, m15 allocated.** The m14 checkpoint and all 2,048 discovery verdicts and detector witnesses verified locally. The excluded dependency appeared 821 times. The scheduler then allocated m15 on pod `xdbeyj7f4s937l`. [Follow-up readouts](readout-counts.csv)

**Laptop launch at 16:17:14 UTC, December 7.** The launcher allocated m14 on A100 pod `eu9ppu91qy645l`, which Runpod reported as running. m15 follows verification of the m14 readouts. [Launcher ledger](../base-strategy-screen/artifacts/launcher.json)

**Initial agent launch attempt, December 7.** Both frozen bundles passed checksum verification and both saved full-data controls passed the 3% exploratory floor. The laptop supervisor attempted the launch and stopped when its preflight could not resolve the Hugging Face private-bucket host. The shared ledger had zero follow-up entries after the attempt. The network-enabled laptop command in the proposal launches and verifies both in sequence. [Launch instructions](proposal.md) · [Attempt log](../base-strategy-screen/artifacts/m14-m15-followup.log)

DONE 2026-12-07 16:53:34 UTC
