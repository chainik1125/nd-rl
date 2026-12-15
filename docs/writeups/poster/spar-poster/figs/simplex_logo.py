#!/usr/bin/env python3
"""Print-resolution Simplex logo lockup (fractal belief simplex + "Simplex" wordmark) for the poster title band.

The fractal is a direct port of the "classical" mode of https://www.simplexaisafety.com/logo.js at rest
(hoverNudge = 0): HMM belief states to depth 9, deduplicated on a 1/500 grid, coloured by barycentric RGB,
with opacity 0.09 + 0.91 * (p / p_max)^0.3. The wordmark is Georgia (the site's heading fallback, as in its og-image).

Run (from this folder):  uv run --no-project --with matplotlib --with numpy python simplex_logo.py
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.setrecursionlimit(10000)
HERE = os.path.dirname(os.path.abspath(__file__))
S3 = 0.8660254
ALPHA, X, DEPTH = 0.85, 0.05, 9


def belief_points():
    bm, ym = (1 - ALPHA) / 2, 1 - 2 * X
    T = [np.array([[(ALPHA if j == z else bm) * (ym if i == j else X) for j in range(3)] for i in range(3)])
         for z in range(3)]
    pts, seen = [], set()

    def explore(b, depth, prob):
        key = (int(b[0] * 500 + 0.5), int(b[1] * 500 + 0.5))
        if key in seen:
            return
        seen.add(key)
        if depth > 0:
            pts.append((b[1] + 0.5 * b[2], b[2] * S3, b.copy(), prob))
        if depth >= DEPTH:
            return
        for M in T:
            n = b @ M
            s = n.sum()
            explore(n / s, depth + 1, prob * s)

    explore(np.full(3, 1 / 3), 0, 1.0)
    return pts


def main():
    pts = belief_points()
    xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
    # The site fades low-probability states (alpha 0.09 + 0.91 (p/pmax)^0.3); at print size that reads washed out,
    # so we draw every state opaque, which matches the solid look of the site's og-image.
    rgba = np.array([[int(b[0] * 255) / 255, int(b[1] * 255) / 255, int(b[2] * 255) / 255, 1.0]
                     for _, _, b, pr in pts])
    print(f"{len(pts)} belief states")

    H = 2.0                      # triangle height, inches (the PNG is scaled in LaTeX; only proportions matter)
    tri_w = H / S3
    gap = 0.30 * H
    cap = 0.60 * H               # wordmark cap height, close to the MATS wordmark/torch ratio
    fsize_pt = cap / 0.692 * 72  # Georgia cap height ~0.692 em
    fig = plt.figure(figsize=(tri_w + gap + 3.2 * H, H * 1.02))
    W = fig.get_figwidth()
    ax = fig.add_axes([0, 0.01, tri_w / W, 1 / 1.02])
    ax.set_xlim(0, 1); ax.set_ylim(0, S3); ax.set_aspect("equal"); ax.axis("off")
    r_in = 0.0125 * tri_w        # dot radius relative to the drawing width (site: ~0.01)
    ax.scatter(xs, ys, s=(2 * r_in * 72) ** 2, c=rgba, marker="o", linewidths=0)
    fig.text((tri_w + gap) / W, 0.01 + 0.004, "Simplex", fontsize=fsize_pt, family="Georgia",
             color="#1C1C1C", ha="left", va="baseline")
    out = os.path.join(HERE, "simplex_logo.png")
    fig.savefig(out, dpi=700, transparent=True, bbox_inches="tight", pad_inches=0.02)
    print("wrote", out)


if __name__ == "__main__":
    main()
