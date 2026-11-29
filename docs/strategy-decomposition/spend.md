# Spend (strategy-decomposition)

Running total: **$0.00** (nothing created as of 2026-11-28). Default compute: Runpod A40 secure pod at $0.59/h, one pod per paired seed (both arms sequentially, then the replay-only control), self-terminating at `ND_DEADLINE`. `code/strategy-decomposition/runpod/up.sh` appends the START line; the worker's own termination or `down.sh` (backstop) ends the session and `down.sh` appends the END line. Replace estimates with the console figure. Plan for the chain-recovery experiment: 51–62 A40-hours ≈ $30–37 (log 2026-11-28); the gate stage alone ≈ $1.50.

| date | pod | what | hours | cost | running total |
|---|---|---|---|---|---|
