#!/bin/sh
# Refresh the resume copy of the kernel script from ../kaggle before a resume push (a copy, not a symlink, so the Kaggle CLI uploads it as-is).
cd "$(dirname "$0")" && cp ../kaggle/edl_f2_kernel.py edl_f2_kernel.py && echo synced
