"""Every lock in the pod driver must work on the pod's /workspace, which is NFS (nfs4).

Linux emulates flock() over NFS with byte-range locks, so a shared lock needs a descriptor open
for reading and an exclusive lock one open for writing ("Bad file descriptor" otherwise). Local
disks do not check this: `exec 5> file; flock -s 5` passed every local test and failed on the pod
(2026-12-08). The static check reads each `flock` on a descriptor and the `exec` that opened it;
the dry run's bin/flock enforces the same rule at run time."""

import os
import re
import subprocess
from pathlib import Path

import pytest

X = Path(__file__).resolve().parents[1]
SCRIPTS = sorted((X / "pod").glob("*.sh"))
EXEC_RE = re.compile(r"\bexec\s+((?:\d+(?:<>|>>|>|<)\s*\S+\s*)+)")
REDIR_RE = re.compile(r"(\d+)(<>|>>|>|<)\s*(\S+)")
FLOCK_RE = re.compile(r"\bflock\s+((?:-[a-zA-Z]+\s+(?:\d+\s+)?)*)(\d+)\b")


def lock_uses(text: str):
    """(line, fd, mode 's'|'x', redirection that opened fd) for every flock on a descriptor."""
    opened: dict[str, str] = {}
    for n, ln in enumerate(text.splitlines(), 1):
        code = ln.split("#", 1)[0] if not ln.lstrip().startswith("#") else ""
        for ex in EXEC_RE.finditer(code):
            for fd, op, target in REDIR_RE.findall(ex.group(1)):
                if target != "&-":
                    opened[fd] = op
        for m in FLOCK_RE.finditer(code):
            opts, fd = m.group(1), m.group(2)
            mode = "s" if re.search(r"(^|\s)-[a-zA-Z]*s", opts) else "x"
            yield n, fd, mode, opened.get(fd)


def test_every_flock_has_the_access_mode_nfs_requires():
    seen = 0
    for sh in SCRIPTS:
        for n, fd, mode, op in lock_uses(sh.read_text()):
            seen += 1
            assert op is not None, f"{sh.name}:{n}: flock on fd {fd} with no exec that opened it"
            if mode == "s":
                assert op in ("<>", "<"), f"{sh.name}:{n}: shared flock on fd {fd} opened '{op}'"
            else:
                assert op in ("<>", ">", ">>"), f"{sh.name}:{n}: exclusive flock on '{op}'"
    assert seen >= 9  # queue, lanes, cleanup (2), job, job lanes, use lock, download lock


def test_the_static_check_catches_the_bug_found_on_the_pod():
    bad = 'exec 5> "$MODELS/$CK.use"\nflock -s -w 900 5 || finish 4 "no lock"\n'
    good = 'exec 5<> "$MODELS/$CK.use"\nflock -s -w 900 5 || finish 4 "no lock"\n'
    assert [u[3] for u in lock_uses(bad)] == [">"]
    assert [u[3] for u in lock_uses(good)] == ["<>"]


def test_python_locks_open_files_for_writing():
    src = (X / "pod" / "math_lib.py").read_text()
    for m in re.finditer(r"fcntl\.flock\((\w+), fcntl\.(LOCK_\w+)\)", src):
        assert m.group(2) == "LOCK_EX", "a shared fcntl lock needs a file opened for reading"
        opener = re.search(rf"open\([^)]*\"(\w\+?)\"\) as {m.group(1)}", src)
        assert opener and ("w" in opener.group(1) or "+" in opener.group(1))


@pytest.mark.skipif(not Path("/proc/self/fdinfo").exists(), reason="needs /proc")
def test_dryrun_flock_shim_refuses_like_nfs(tmp_path):
    env = dict(os.environ, PATH=f"{X / 'dryrun' / 'bin'}:{os.environ['PATH']}")
    f = tmp_path / "x.use"

    def sh(cmd: str) -> int:
        return subprocess.run(["bash", "-c", cmd], env=env, capture_output=True).returncode

    assert sh(f"exec 5> {f}; flock -s -w 2 5") != 0  # the pod's failure, reproduced
    assert sh(f"exec 5<> {f}; flock -s -w 2 5") == 0
    assert sh(f"exec 9> {f}; flock -n 9") == 0
    assert sh(f"exec 9< {f}; flock -n -x 9") != 0
