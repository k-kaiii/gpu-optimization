#!/usr/bin/env bash
# Runs the proposal's evaluation matrix and appends everything to results.csv.
# Put bunny / dragon files in meshes/ (see README) to include them.
EXE=./build/zbuffer_bench
rm -f results.csv

for R in 640x480 1280x720 1920x1080; do
    $EXE --scene cubes --cubes 5 --res $R
    $EXE --scene sphere --tris 70000 --res $R
    $EXE --scene sphere --tris 870000 --res $R
    if [ -f meshes/bun_zipper.ply ]; then $EXE --mesh meshes/bun_zipper.ply --res $R; fi
    if [ -f meshes/dragon_vrip.ply ]; then $EXE --mesh meshes/dragon_vrip.ply --res $R; fi
done

# Overdraw sweep: same screen area, more and more stacked layers.
for L in 1 4 16 64; do
    $EXE --scene layers --layers $L --res 1920x1080
done

python3 plot_results.py results.csv
