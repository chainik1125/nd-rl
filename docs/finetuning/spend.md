# Spend (finetuning)

| date | what | hours | rate | cost | running total |
| --- | --- | --- | --- | --- | --- |
| 2026-10-10 | workstream created; CPU only so far | 0 | – | $0.00 | $0.00 |
| 2026-10-11 | edl_mock, 8 prequential runs | laptop CPU | – | $0.00 | $0.00 |
| 2026-10-12 | Kaggle: trivial GPU cell left running (checklist A) | ≈ 0.5 GPU h (free quota) | $0/h | $0.00 | $0.00 |
| 2026-10-14 | Kaggle: elicit_frontier run 1 (kernel v1 1 s + v2 3.62 h on T4×2) | 7.3 GPU h (free quota) | $0/h | $0.00 | $0.00 |
| 2026-10-14 | Kaggle: edl_trajectory kernel v1, 03:22–16:23 UTC on T4×2, session lost with no output (status.md) | 13.0 h wall ≈ 26 GPU h if both T4s count; Kaggle's quota meter did not charge it | $0/h | $0.00 | $0.00 |
| 2026-10-14 | Kaggle: elicit_frontier run 2 (nd-rl-elicit-frontier-resume v1), 15:17–16:23 UTC on T4×2, session lost with no output | 1.1 h wall ≈ 2.2 GPU h; not charged by the quota meter | $0/h | $0.00 | $0.00 |
| 2026-10-14 | Kaggle: nd-rl-gpu-diag (one-minute GPU health check after the two losses) | ≈ 0.05 GPU h | $0/h | $0.00 | $0.00 |
| 2026-10-14 | Kaggle weekly GPU quota meter at 16:25 UTC: 15,003 s = 4.17 h used of 108,000 s = 30 h, refresh 2026-10-17 00:00 UTC (read through the Kaggle MCP endpoint with the scoped token). Our own tally of wall hours is higher; the meter apparently counts only sessions that ended normally. | – | – | – | $0.00 |
| 2026-10-14 | Kaggle: elicit_frontier run 2 as four shard kernels nd-rl-elicit-frontier-s0..s3 (16:35–19:17 UTC, T4×2 each, fp16 training): 1.06 + 1.31 + 1.35 + 1.33 h wall, 80/80 points | 5.05 h wall; Kaggle's meter charged 5.06 h (33,241 s used at 19:20 UTC vs 15,003 s before), so a T4×2 session counts one hour per hour | $0/h | $0.00 | $0.00 |
| 2026-10-14 | laptop CPU: untrained-checkpoint baseline sampling (4 × 1,024 proofs) + Lean judging of 84 points | ≈ 0.5 h CPU | – | $0.00 | $0.00 |
| 2026-10-15 | laptop CPU: textbook_transfer, 20 models × 7 sets × 8 samples (75,680 proofs; 12.3 h of sampler wall time over 6.3 h of clock, two workers) + Lean judging | ≈ 13 h CPU | – | $0.00 | $0.00 |
| 2026-10-15 | Kaggle: edl_trajectory rerun as two shard kernels nd-rl-edl-trajectory-s0/s1 (03:30–03:44 UTC, T4×2 each): 0.13 + 0.15 h session time; quota meter 34,272 s = 9.52 h used of 30 h at 04:20 UTC (refresh 2026-10-17 00:00 UTC) | 0.29 h T4×2 | Kaggle free | $0.00 | $0.00 |
