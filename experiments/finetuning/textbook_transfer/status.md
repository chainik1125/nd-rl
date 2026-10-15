# status: textbook_transfer

2026-10-14 proposal.md written; models.json frozen (20 models, md5s); audit.json 0 hits; eval_textbook.py smoke-tested
(8 problems x 4 samples, 5 s). Pre-run check (base s0 k1000 m0 on stream_new_test, CPU) running.
Pre-run check passed: base s0 k1000 m0 on stream_new_test, CPU, 8 samples, Lean 4.35.0: avg solve 0.109 / pass@8 0.336 (T4 run 2: 0.107 / 0.289); 267 s sampling with 3 threads.
2026-10-14T20:31:03Z START 20 models, sets ['v1', 'hand14', 'batch3', 'derived_plain', 'v0', 'lean_v2'] + textbook72, k 8, T 0.8, CPU, 2 workers x 3 threads, pid 39203
2026-10-14T20:42:14Z done base_s0_untrained 11.2 min
2026-10-14T20:59:54Z done base_s1_untrained 17.7 min
2026-10-14T21:01:36Z done r8_s0_untrained 30.6 min
2026-10-14T21:53:21Z RESTART: workers 71448/73371 (r8_s1_untrained, base_s0_k100_m0) had slowed ~20x per env step after ~21:05Z (same work per set, 2 GB RSS, ~10k page faults/s; a fresh process sampled at normal speed), driver 39203 stopped; driver now runs one process per set and resumes finished sets.
2026-10-14T21:53:21Z START 20 models, sets ['v1', 'hand14', 'batch3', 'derived_plain', 'v0', 'lean_v2'] + textbook72, k 8, T 0.8, CPU, 2 workers x 3 threads, pid 84170
2026-10-14T22:07:58Z RESTART 2: memory, not CPU, was the bottleneck (worker on r8_s1 derived_plain reached 3.9 GB RSS at batch 256, pages free ~100 MB, swap 2.3 GB; no thermal warning). Sampling batch 256 -> 64 from here on (same k, T, seed; batch changes only which prompts share a wave). Sets finished at batch 256: the three done models and base_s0_k100_m0 v1/hand14/batch3/derived_plain/v0, r8_s1_untrained v1/hand14/batch3.
2026-10-14T22:07:58Z START 20 models, sets ['v1', 'hand14', 'batch3', 'derived_plain', 'v0', 'lean_v2'] + textbook72, k 8, T 0.8, batch 64, CPU, 2 workers x 3 threads, pid 89861
2026-10-14T22:10:10Z done base_s0_k100_m0 2.2 min
2026-10-14T22:42:56Z done base_s0_k1000_m0 32.8 min
2026-10-14T22:45:52Z done r8_s1_untrained 37.9 min
2026-10-14T23:04:26Z done base_s0_k10000_m0 21.5 min
2026-10-14T23:08:30Z done base_s0_k100000_m0 22.6 min
2026-10-14T23:26:15Z done base_s1_k100_m0 21.8 min
2026-10-14T23:48:49Z done base_s1_k1000_m0 40.3 min
2026-10-15T00:22:11Z done base_s1_k10000_m0 55.9 min
2026-10-15T00:26:41Z done base_s1_k100000_m0 37.9 min
2026-10-15T00:53:14Z done r8_s0_k100_m0 31.1 min
2026-10-15T00:57:46Z done r8_s0_k1000_m0 31.1 min
2026-10-15T01:55:43Z done r8_s0_k10000_m0 62.5 min
2026-10-15T01:57:26Z done r8_s0_k100000_m0 59.7 min
2026-10-15T02:21:24Z done r8_s1_k1000_m0 24.0 min
2026-10-15T02:22:15Z done r8_s1_k100_m0 26.5 min
2026-10-15T02:50:12Z done r8_s1_k10000_m0 28.8 min
2026-10-15T02:50:53Z done r8_s1_k100000_m0 28.6 min
2026-10-15T02:50:53Z SAMPLING FINISHED 20/20 ok
2026-10-15T02:52:01Z all 20 models sampled (140 sample files, 75,680 samples, 40,849 complete proofs, 12.26 h of sampler wall time inside 6.3 h of clock from the 20:31Z launch, two restarts) and Lean-judged once (Lean 4.35.0); analyze_transfer.py summary written; reviewer recount and results.md next.
DONE 2026-10-15T02:56:57Z — 20/20 models, 140/140 cells judged (Lean 4.35.0), reviewer recount agrees (run/recount.md), results.md written and committed.
