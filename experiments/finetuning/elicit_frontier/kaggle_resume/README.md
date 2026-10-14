Resume push for a frontier run that stopped early (10 h stop rule or the 12 h session limit). Same script (symlink to
../kaggle/frontier_kernel.py); the only difference is `kernel_sources`, which mounts the first run's output under
/kaggle/input/nd-rl-elicit-frontier/ so every finished point is restored and skipped and only the rest run.

    kaggle kernels push -p experiments/finetuning/elicit_frontier/kaggle_resume

A kernel cannot list itself as a source, so if the resume run also stops early, copy this folder to `kaggle_resume2`, set the
id to `...-resume2`, and list both earlier kernels in `kernel_sources`. Afterwards pull every run's output and merge their
`points/` folders locally (later runs override earlier ones) before judging.
