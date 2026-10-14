"""Judge every proof in the EDL stream files with Lean 4 (CLAUDE.md scoring rule of 2026-10-13), the pinned
nd_verify as a second opinion, and record the verdicts in each stream folder's manifest.

    cd code && uv run python finetuning/lean_judge_streams.py --dirs ../experiments/finetuning/edl_trajectory/data/s0 ...

Writes <dir>/lean_judge.json (per-file counts, disagreements by name, lean version, lean_tools manifest check) and
adds a "lean_judge" block to <dir>/manifest.json. Does not modify the stream files: a Lean-rejected proof is reported
and must be dropped by a rebuild (edl_stream.py --judge lean), never edited in place.
"""
import argparse, glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "../textbook_problem"), os.path.join(HERE, "../ws3")]
import ndpath  # noqa: E402,F401
import lean  # noqa: E402
from strict_verify import safe_verify  # noqa: E402


def lean_version():
    exe = lean.lean_check.find_lean()
    return subprocess.run([exe, "--version"], capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", nargs="+", required=True); ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    bad = lean.verify_manifest(); assert not bad, f"lean_tools differs from MANIFEST.json: {bad}"
    ver = lean_version(); t0 = time.time()
    for d in a.dirs:
        rep = {"lean_version": ver, "lean_tools_manifest_ok": True, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": {}}
        for fn in sorted(glob.glob(f"{d}/stream_*.jsonl")):
            rows = [json.loads(l) for l in open(fn) if l.strip()]
            oks = lean.check([(r["prompt"], r["proof"]) for r in rows], workers=a.workers)
            nd = [safe_verify(r["prompt"], r["proof"])[0] for r in rows]
            rep["files"][os.path.basename(fn)] = {
                "n": len(rows), "lean_accepted": sum(oks), "lean_rejected": [r["name"] for r, o in zip(rows, oks) if not o],
                "nd_accepted": sum(nd), "disagree": [r["name"] for r, o, v in zip(rows, oks, nd) if o != v]}
            print(os.path.basename(d), os.path.basename(fn), rep["files"][os.path.basename(fn)] | {"lean_rejected": len(rep["files"][os.path.basename(fn)]["lean_rejected"])}, f"{time.time() - t0:.0f}s", flush=True)
        json.dump(rep, open(f"{d}/lean_judge.json", "w"), indent=1)
        mf = f"{d}/manifest.json"; man = json.load(open(mf))
        man["lean_judge"] = {"lean_version": ver, "utc": rep["utc"], "files": {k: {"n": v["n"], "lean_accepted": v["lean_accepted"], "nd_accepted": v["nd_accepted"], "disagree": len(v["disagree"])} for k, v in rep["files"].items()}}
        json.dump(man, open(mf, "w"), indent=1)
    print("DONE", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
