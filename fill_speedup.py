"""Fills the speedup columns of results_gpu.csv from the CPU results of another run.

Usage: python fill_speedup.py results_gpu.csv results_cpu.csv [--cpu-name "CPU model"]

Rows are matched on scene and resolution:
  single-thread baseline  median frame_ms of the cpu_single_thread rows
  OpenMP baseline         median frame_ms of the cpu_openmp rows with 16 threads and tile 32
  speedup                 CPU frame_ms / GPU frame_ms
The triangle and fragment counts must be equal in both files, otherwise the runs did not
measure the same work. Rows with different counts or no baseline get a blank speedup and
cpu_name. The GPU file is rewritten in place. Standard library only.
"""
import argparse
import csv
import os
import statistics
import sys

OPENMP_THREADS = "16"
OPENMP_TILE = "32"
COUNT_FIELDS = ["input_triangles", "rasterized_triangles", "fragments"]


def read_rows(path):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        sys.exit("no rows in " + path)
    return reader.fieldnames, rows


def key_of(row):
    return row["scene"], row["width"], row["height"]


def main():
    parser = argparse.ArgumentParser(description="Fill GPU speedups from a CPU results file.")
    parser.add_argument("gpu_csv")
    parser.add_argument("cpu_csv")
    parser.add_argument("--cpu-name", help="CPU model that produced the CPU results")
    args = parser.parse_args()

    fields, gpu_rows = read_rows(args.gpu_csv)
    _, cpu_rows = read_rows(args.cpu_csv)

    problems = []
    for row in gpu_rows:
        if not row["implementation"].startswith("gpu_"):
            continue
        label = f'{row["scene"]} {row["width"]}x{row["height"]} {row["implementation"]}'
        matching = [c for c in cpu_rows if key_of(c) == key_of(row)]
        single = [float(c["frame_ms"]) for c in matching if c["implementation"] == "cpu_single_thread"]
        openmp = [
            float(c["frame_ms"])
            for c in matching
            if c["implementation"] == "cpu_openmp"
            and c["cpu_threads"] == OPENMP_THREADS
            and c["cpu_tile"] == OPENMP_TILE
        ]
        # Never keep a result from an earlier run when this one cannot replace it.
        row["speedup_vs_cpu_single"] = ""
        row["speedup_vs_cpu_openmp"] = ""
        if "cpu_name" in row:
            row["cpu_name"] = ""
        if not single or not openmp:
            problems.append(label + ": no CPU baseline")
            continue
        # A speedup only means something when both runs did the same work.
        same_work = True
        for field in COUNT_FIELDS:
            expected = sorted({c[field] for c in matching})
            if expected != [row[field]]:
                problems.append(f"{label}: {field} is {row[field]}, CPU file has {', '.join(expected)}")
                same_work = False
        if not same_work:
            continue
        frame_ms = float(row["frame_ms"])
        row["speedup_vs_cpu_single"] = f"{statistics.median(single) / frame_ms:.6g}"
        row["speedup_vs_cpu_openmp"] = f"{statistics.median(openmp) / frame_ms:.6g}"
        if args.cpu_name:
            row["cpu_name"] = args.cpu_name

    temporary = args.gpu_csv + ".tmp"
    with open(temporary, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(gpu_rows)
    os.replace(temporary, args.gpu_csv)

    print(f"updated {args.gpu_csv} ({len(gpu_rows)} rows)")
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print("  " + problem)
        sys.exit(1)
    print("every row has a baseline, and triangle and fragment counts match the CPU file")


if __name__ == "__main__":
    main()
