"""One-minute GPU health check (finetuning). Pushed after both GPU sessions vanished on 2026-10-14 ~16:20 UTC with no log:
does a GPU session start, see its accelerators and datasets, run a matmul, and return output?"""
import glob, os, subprocess, time
t0 = time.time()
print("utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], capture_output=True, text=True).stdout)
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "ngpu", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    x = torch.randn(2048, 2048, device=f"cuda:{i}")
    with torch.autocast("cuda", dtype=torch.float16):
        y = x @ x
    torch.cuda.synchronize(i)
    print(f"gpu{i} matmul ok dtype={y.dtype} {y.float().abs().mean().item():.3f}")
for f in sorted(glob.glob("/kaggle/input/**/SNAPSHOT.txt", recursive=True)):
    print(f, open(f).read().strip()[:200])
print("ckpts:", len(glob.glob("/kaggle/input/**/ckpts/*.pt", recursive=True)))
with open("/kaggle/working/diag_gpu.txt", "w") as f:
    f.write(f"ok {time.time() - t0:.1f}s\n")
print("done", f"{time.time() - t0:.1f}s")
