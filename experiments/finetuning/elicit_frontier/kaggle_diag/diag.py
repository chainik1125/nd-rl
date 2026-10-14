"""List the Kaggle input mounts (CPU only, no GPU) to see how the datasets appear inside a kernel."""
import glob, os
for root in sorted(glob.glob("/kaggle/input/*")):
    print("==", root)
    for dp, dn, fn in os.walk(root):
        depth = dp[len(root):].count(os.sep)
        if depth <= 3:
            print(f"{'  ' * depth}{dp[len(root):] or '/'}  dirs={len(dn)} files={len(fn)}  e.g. {fn[:3]}")
        if depth >= 3:
            dn[:] = []
for pat in ("/kaggle/input/**/lora_frontier.py", "/kaggle/input/**/edl_mock.py", "/kaggle/input/**/streams_frontier/*/manifest.json",
            "/kaggle/input/**/SNAPSHOT.txt", "/kaggle/input/**/state_train.py"):
    print(pat, "->", sorted(glob.glob(pat, recursive=True))[:5])
for f in glob.glob("/kaggle/input/**/SNAPSHOT.txt", recursive=True):
    print(f, open(f).read().strip())
print("ckpts:", len(glob.glob("/kaggle/input/nd-rl-dan-inputs/ckpts/*.pt")))
