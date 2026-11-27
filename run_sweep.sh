#!/usr/bin/env bash
# Runs the proposal's evaluation matrix and appends everything to results.csv.
# Put bunny / dragon files in meshes/ (see README) to include them.
EXE=./build/zbuffer_bench
rm -f results.csv

for R in 640x480 1280x720 1920x1080; do
    $EXE --scene cubes --cubes 5 --res $R
    $EXE --scene sphere --tris 70000 --res $R
    $EXE --scene sphere --tris 870000 --res $R
    for M in bun_zipper.ply stanford-bunny.obj xyzrgb_dragon.obj dragon_vrip.ply; do
        if [ -f meshes/$M ]; then $EXE --mesh meshes/$M --res $R; fi
    done
done

# Overdraw sweep: same screen area, more and more stacked layers.
for L in 1 4 16 64; do
    $EXE --scene layers --layers $L --res 1920x1080
done

python3 plot_results.py results.csv
