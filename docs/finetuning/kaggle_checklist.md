# Kaggle checklist for the finetuning runs (written 2026-10-11)

Free quota: about 30 GPU hours per week per account (read the exact figure in Settings), sessions up to
12 h, P100 16 GB or T4 ×2. Our model is 9.56M parameters, so any of them is fine.

## A. Account and notebook (once)
- [X] Sign up at https://www.kaggle.com, then Settings → Phone verification (SMS). No GPU without it.
- [X] New notebook → Settings panel: Accelerator = GPU T4 ×2 (or P100); Internet = On; Environment =
      pin to the current image so reruns are reproducible.
- [X] Add-ons → Secrets: `HF_TOKEN` (write token for OUR bucket, see D), and a GitHub token if
      https://github.com/chainik1125/nd-rl is private. Never paste either in a cell.
- [X] Run one trivial GPU cell and confirm the quota counter appears in Settings, then **stop the session**
      (bottom-left running-sessions panel). Quota counts wall-clock from the moment a GPU session starts, idle
      included; edit with Accelerator = None and switch to GPU only for a Save & Run All commit.

## B. Inputs: one private Kaggle Dataset, e.g. `nd-rl-dan-inputs` (attach to the notebook; mounts read-only under /kaggle/input/)
Dan's bucket is public-read: `curl -L -o <file> <url>` works with no token.

**Staged locally (2026-10-11):** `~/.cache/nd-rl/kaggle_dataset/` holds `ckpts/` (3 bases + ladder r1–r8 × 3 seeds),
`found/` (found_1, found_8 × 3 seeds), `code/` (nd-takehome at 0c492902, nd-rl snapshot by commit), `streams/`,
`MD5SUMS.txt` and `dataset-metadata.json` (`stage.sh` rebuilds it; idempotent). The Kaggle MCP server has no
create-dataset tool, so the upload goes through the CLI (`uv tool install kaggle`, done):
1. kaggle.com → Settings → API → **Create Legacy API Key** (the new scoped token reads but every upload returns 401
   "Unauthorized access"; verified 2026-10-11); save as `~/.kaggle/kaggle.json`, `chmod 600`. (Secret; never in git.)
2. Put your Kaggle username in `dataset-metadata.json` (`"id": "<username>/nd-rl-dan-inputs"`).
3. `cd ~/.cache/nd-rl/kaggle_dataset && kaggle datasets create -p . --dir-mode zip -q` (private by default; ≈ 2.5 GB).
4. Later changes: `kaggle datasets version -p . -m "<what changed>" --dir-mode zip`.

**Done 2026-10-12:** private dataset `cyulater123/nd-rl-dan-inputs` (status ready), version 1 = ckpts.zip 920 MB,
found.zip 33 MB, code.zip 25 MB, streams.zip, MD5SUMS.txt (plus stray stage/upload files to drop in v2). Kaggle unpacked
the dir-mode archives, so the files mount directly as `/kaggle/input/nd-rl-dan-inputs/{ckpts,found,streams,code}/...`;
it also unpacked the two code archives, so Dan's worktree is at
`/kaggle/input/nd-rl-dan-inputs/code/nd-takehome-0c492902/` (set `DAN_FORK` to it) and our code at
`.../code/nd-rl-code-1f2eb39/code/`; copy ours to `/kaggle/working` before `uv sync` (the input mount is read-only).

- [ ] Bases: https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/best-state/ckpts/bs/stage1_best12_s{0,1,2}_b1200.pt
- [ ] EI ladder rounds: https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/best-state/ckpts/bs/ladder/la_T1_best12_s{0,1,2}_r{1..8}.pt
- [ ] (not staged yet; dataset v2 when F2 extends) GRPO arms: https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/grpo-best/ckpts/gb/gb_{default,unlikely,passk,distinct}_s{0,1,2}_r{1..8}.pt (distinct only to r4/r5)
- [ ] (not staged yet) Replay-only controls: https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/rl-from-ckpt/ckpts/rfc/control/rc_best12_s{0,1,2}_p{1600,5000,12000,16000,end}_r{1..8}.pt
- [ ] Found proofs for streams: https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/best-state/artifacts/bs/la_T1_best12_s{0,1,2}/found_{1..8}.jsonl (20 MB at r1 to ≈ 400 MB at r8)
- [ ] Listing API to check names and sizes first: https://huggingface.co/api/buckets/dan-pandori/nd-rl/tree/best-state/ckpts/bs/ladder
- [ ] K12 (replay / val head, 1 GB): https://huggingface.co/buckets/dan-pandori/nd-rl/resolve/cap-horizon/data/kh/train_k12.jsonl.gz
- [ ] Dan's code, read-only: `git clone https://github.com/dan-pandori/nd-takehome && git -C nd-takehome checkout 0c4929026d3b138362125e65a044fb5f85cdbd46`, zipped into the dataset. Never edit it; set `DAN_FORK=/kaggle/input/<dataset>/nd-takehome`.
- [X] Our streams: `experiments/finetuning/edl_trajectory/data/s{0,1,2}/*.jsonl` (gitignored; md5s in each `manifest.json`),
      shipped in the `nd-rl-code-streams` dataset (C.3). s0 = edl_mock's streams (same md5s). Lean-judged 2026-10-13:
      1,536/1,536 accepted by Lean 4.35.0, 0 ND disagreements, so the dataset needs no new version.
- [ ] Record every md5 you upload in `experiments/finetuning/<exp>/MANIFEST.json`; verify with `md5sum` in the notebook before the run.

## C. The run: a script kernel pushed from the CLI (no notebook cells to type)
Written 2026-10-12. The F2 cheap run is `experiments/finetuning/edl_trajectory/` (proposal, status, `kaggle/`).
1. [X] Code: `edl_mock.py` has `--device`, `--order_seed` (the ordering variable) and `--save` (θ* in Dan's format);
       `edl_stream.py` takes `--base_seed/--donor_seed`; streams for seeds 1 and 2 built and audited (0 leaks).
2. [X] Kernel: `kaggle/edl_f2_kernel.py` (grid of 87 runs, md5 checks, one worker per GPU, resumable, stop rules,
       `status.md`/`summary.json`/`runs.tar.gz` under `/kaggle/working/edl_trajectory/`) and `kaggle/kernel-metadata.json`
       (private, GPU on, internet on, both datasets attached). Dry-run on the laptop in `ND_SMOKE=1` mode.
3. [X] Second dataset `cyulater123/nd-rl-code-streams` (code snapshot by commit + streams, ≈ 17 MB; created 2026-10-13,
       status ready, 911 files, code at commit f24acf4, all 15 stream files listed) so the 2.3 GB one stays static: `~/.cache/nd-rl/kaggle_code/stage_code.sh`, then `kaggle datasets version -p . -m "..." --dir-mode zip`
       after every commit the kernel needs. The kernel asserts exactly one `code/nd-rl-code-*/` folder.
4. [ ] **Launch (uses GPU quota from this moment; Charles's call):**
       `kaggle kernels push -p experiments/finetuning/edl_trajectory/kaggle` → Kaggle starts a Save & Run All of the script.
       Status: `kaggle kernels status cyulater123/nd-rl-edl-trajectory`. Expected ≤ 2.5 h on T4 ×2, ≤ 5 h on one GPU.
5. [ ] Accelerator type cannot be set from the metadata (only on/off). If the kernel page shows P100 instead of T4 ×2
       that is fine (one worker). Do not open the kernel in the editor with a GPU attached; quota counts wall-clock.
6. [ ] Pull: `kaggle kernels output cyulater123/nd-rl-edl-trajectory -p experiments/finetuning/edl_trajectory/kaggle_output`,
       then move `runs/*.jsonl` into `experiments/finetuning/edl_trajectory/runs/` (gitignored `.log`s stay out).
7. The kernel runs under the Kaggle image's Python (torch with CUDA preinstalled), not our uv venv: `edl_mock.py` imports
   only torch and Dan's modules; every run row records `torch.__version__` and the device (questions.md 11).
8. `ND_OFFLINE=1` and `DAN_FORK=/kaggle/input/nd-rl-dan-inputs/code/nd-takehome-0c492902` are set by the kernel.

## C2. The elicitation-frontier run (`experiments/finetuning/elicit_frontier/`, written 2026-10-13)
Follows Donoway et al. NeurIPS 2025 (random LoRA-entry budgets 10–100,000, train to convergence, per-budget lr grid,
first-epoch MDL, teaching control); Charles's choices: 2 ladder seeds, 2 mask seeds, 9 budgets.
1. [X] Code: `code/finetuning/lora_frontier.py` (runner), `judge_samples.py` (local Lean judging of sampled proofs),
       `audit_streams.py`; streams 256/128/128 per seed, Lean-judged, audited (0 hits).
2. [X] Kernel `kaggle/frontier_kernel.py` + `kernel-metadata.json` (95 points, 380 training runs, sampling of each point's
       best-validation run; resumable; 10 h / 3-failure stop rules). Streams ride in the small dataset under `streams_frontier/`.
3. [ ] **Launch (Charles):** `kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle`; status with
       `kaggle kernels status cyulater123/nd-rl-elicit-frontier`. Expected ≈ 7–8 GPU-hours, under 5 h with two GPUs.
4. [ ] Pull: `kaggle kernels output cyulater123/nd-rl-elicit-frontier -p experiments/finetuning/elicit_frontier/kaggle_output`,
       untar `out.tar.gz` into `runs/`, then judge locally:
       `cd code && uv run python finetuning/judge_samples.py --points ../experiments/finetuning/elicit_frontier/runs/points --out ../experiments/finetuning/elicit_frontier/runs/solve_rates.json`
       (Lean 4.35.0 here; version recorded in the output). Then results.md, recount, spend.
5. The edl_trajectory kernel (C) is independent and Kaggle runs two GPU kernels at once (Charles, 2026-10-13), so both can be
   pushed together.
6. **If a run stops early** (10 h stop rule, 12 h session limit, or an error): push the resume folder, which is the same
   script with the first run's output attached as a kernel source so finished points are restored and skipped:
   `kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle_resume` (edl_trajectory:
   `.../edl_trajectory/kaggle_resume`). Afterwards pull both outputs and merge `points/` (or `runs/`) locally, later run
   overriding. A kernel cannot source itself, so a second resume needs a `kaggle_resume2` copy listing both earlier kernels.

## D. Saving a trained model
- The format is Dan's: `torch.save({'cfg': model.cfg, 'state': model.state_dict(), 'tok_mode': tok.mode, 'extra': {...}}, path)`,
  which `model.load_ckpt` reads back. Dan's `save_ckpt` writes exactly this and, with `ND_OFFLINE=1`, skips his upload.
  `edl_mock.py --save <path>` writes that dict for the final fit (38 MB each; verified to reload with `load_ckpt`
  2026-10-12). The F2 grid does not save (87 × 38 MB); use `--save` for named runs only.
- Name: `<exp>/<run>_theta_star.pt`; compute md5 in the notebook.
- Upload from the notebook to our bucket `hf://buckets/cyu-later/nd-rl` (public, like Dan's; the token in `.env` is needed only to write). With the token from Secrets:
  `pip install -U huggingface_hub && hf auth login --token $HF_TOKEN && hf buckets cp <local.pt> hf://buckets/cyu-later/nd-rl/finetuning/<exp>/<run>_theta_star.pt`.
- Fallback if the bucket is not set up yet: leave the `.pt` under `/kaggle/working` (kept with the committed version,
  20 GB cap) or publish it as a private Kaggle Model, and move it to the bucket later.
- In git: only `MANIFEST.json` with `{name, md5, bytes, uri, utc}` per checkpoint, the metrics JSONL, `results.md`.
  Never the `.pt`, never the token.

## E. After the run
- [ ] Pull `runs/*.jsonl`, write `results.md` (read 20 raw rows), `status.md` ends `DONE <UTC>`.
- [ ] Scoring rule (CLAUDE.md 2026-10-13): any solve-rate number is judged by Lean 4 through `code/textbook_problem/lean.py`
      with `lean --version` recorded; the EDL kernel judges nothing (losses only); stream admission verdicts are in
      `data/s<seed>/manifest.json` (`lean_judge`).
- [ ] `docs/finetuning/spend.md`: one line, $0, with the Kaggle GPU hours used.
- [ ] Independent recount of the headline numbers before they go in a conclusion.
