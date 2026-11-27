"""Plots results.csv from zbuffer_bench into results.png.

Usage: python plot_results.py [results.csv]
Speedups come from the speedup_vs_cpu_single column. A --gpu-only file has none until
fill_speedup.py has filled it.
The OpenMP bar shows the runs with tile 32 and 16 threads. A file without them shows the
closest: tile 32 first, then the most threads. Repeated runs are shown as their median.
Needs matplotlib (pip install matplotlib).
"""
import csv
import statistics
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ORDER = ["cpu_single_thread", "cpu_openmp", "gpu_v1_two_pass", "gpu_v2_packed_atomic", "gpu_v3_tile_binning"]
LABELS = {
    "cpu_single_thread": "CPU single thread",
    "cpu_openmp": "CPU OpenMP",
    "gpu_v1_two_pass": "GPU V1 two-pass",
    "gpu_v2_packed_atomic": "GPU V2 packed atomic",
    "gpu_v3_tile_binning": "GPU V3 tile binning",
}
COLORS = ["#8a8a8a", "#4d4d4d", "#e07b39", "#3a7dc9", "#3aa36b"]


def openmp_preference(row):
    """Ranks an OpenMP run, higher is better: tile 32, then 16 threads, then more threads."""
    threads = int(row.get("cpu_threads") or 0)
    return row.get("cpu_tile") == "32", threads == 16, threads


def main(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("no rows in " + path)

    # runs_of[(scene, resolution)][implementation] = every matching row
    runs_of = defaultdict(lambda: defaultdict(list))
    for r in rows:
        key = (r["scene"], f'{r["width"]}x{r["height"]}')
        runs_of[key][r["implementation"]].append(r)

    # frame_ms[(scene, resolution)][implementation], and the same for vs_single
    frame_ms = defaultdict(dict)
    vs_single = defaultdict(dict)
    for key, per_implementation in runs_of.items():
        for implementation, runs in per_implementation.items():
            if implementation == "cpu_openmp":
                best = max(map(openmp_preference, runs))
                runs = [r for r in runs if openmp_preference(r) == best]
            frame_ms[key][implementation] = statistics.median(float(r["frame_ms"]) for r in runs)
            speedups = [float(r["speedup_vs_cpu_single"] or 0) for r in runs]  # blank or 0: none
            speedups = [s for s in speedups if s > 0]
            vs_single[key][implementation] = statistics.median(speedups) if speedups else 0
    keys = list(frame_ms.keys())
    implementations = [i for i in ORDER if any(i in frame_ms[k] for k in keys)]

    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(keys) * 0.9), 9))
    width = 0.8 / len(implementations)
    for panel, (axis, speedup) in enumerate(zip(axes, [False, True])):
        for n, implementation in enumerate(implementations):
            xs, ys = [], []
            for x, key in enumerate(keys):
                ms = frame_ms[key].get(implementation)
                if ms is None:
                    continue
                if speedup:
                    if vs_single[key][implementation] <= 0:
                        continue
                    ys.append(vs_single[key][implementation])
                else:
                    ys.append(ms)
                xs.append(x + (n - (len(implementations) - 1) / 2) * width)
            axis.bar(xs, ys, width, label=LABELS.get(implementation, implementation), color=COLORS[ORDER.index(implementation)])
        axis.set_yscale("log")
        axis.set_xticks(range(len(keys)))
        axis.set_xticklabels([f"{s}\n{r}" for s, r in keys], fontsize=8)
        axis.set_ylabel("speedup over CPU single thread (log)" if speedup else "frame time, ms (log)")
        axis.grid(axis="y", which="both", alpha=0.25)
        if panel == 0:
            axis.legend(fontsize=8, ncol=len(implementations), loc="upper left")
    fig.tight_layout()
    fig.savefig("results.png", dpi=130)
    print("wrote results.png")
    if not any(value > 0 for per_key in vs_single.values() for value in per_key.values()):
        print(f"note: the speedup chart is empty, {path} has no speedups. For GPU-only results run fill_speedup.py first.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results.csv")
