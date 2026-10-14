# status: edl_trajectory

2026-10-12 proposal written; `--device/--order_seed/--save` added to `edl_mock.py`; streams s1, s2 built; kernel
script dry-run on the laptop in smoke mode. Not launched on Kaggle yet (waiting for Charles to push the kernel).
2026-10-13 committed f24acf4; dataset `cyulater123/nd-rl-code-streams` created (ready, code at f24acf4 + streams s0–s2).
Ready to launch: `kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle` (Charles).
RUNNING 2026-10-14T03:22:37Z — kernel version 1 pushed by Charles's go (kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle); status QUEUED at push.
2026-10-14T14:30Z still RUNNING after 11 h (planned ≤ 2.5 h; the frontier kernel showed T4 training at ~4× the laptop estimate). Kaggle's 12 h session cap falls at ≈ 15:23 UTC; the kernel stops dispatching at ND_MAX_HOURS=6 so running runs finish and the rest stay pending. Expect the session to end ERROR even if the script finishes: the code snapshot at /kaggle/working/code shadows the stdlib `code` module for Kaggle's post-run nbconvert (seen on the frontier kernel); outputs survive. Fixed for future pushes (code snapshot now under /tmp/nd_rl_code).
