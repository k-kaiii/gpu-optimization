#!/usr/bin/env bash
set -euo pipefail

EXE=./build/zbuffer_bench

run() {
    if ! "$EXE" "$@"; then
        echo "Error after running zbuffer_bench $* with a message it exited with a failure status"
    fi
}

rm -f results.csv

for R in 640x480 1280x720 1920x1080; do
    run --scene cubes --cubes 5 --res "$R"
    run --scene sphere --tris 70000 --res "$R"
    run --scene sphere --tris 870000 --res "$R"

    for M in bun_zipper.ply stanford-bunny.obj xyzrgb_dragon.obj dragon_vrip.ply; do
        if [ -f "meshes/$M" ]; then
            run --mesh "meshes/$M" --res "$R"
        fi
    done
done

for L in 1 4 16 64; do
    run --scene layers --layers "$L" --res 1920x1080
done

python3 plot_results.py results.csv