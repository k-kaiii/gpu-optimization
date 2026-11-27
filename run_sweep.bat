@echo off
rem Runs the proposal's evaluation matrix and appends everything to results.csv.
rem Put bunny / dragon files in meshes\ (see README) to include them.
setlocal
set EXE=build\Release\zbuffer_bench.exe
if not exist %EXE% set EXE=build\zbuffer_bench.exe
if exist results.csv del results.csv

for %%R in (640x480 1280x720 1920x1080) do (
    %EXE% --scene cubes --cubes 5 --res %%R
    %EXE% --scene sphere --tris 70000 --res %%R
    %EXE% --scene sphere --tris 870000 --res %%R
    if exist meshes\bun_zipper.ply %EXE% --mesh meshes\bun_zipper.ply --res %%R
    if exist meshes\dragon_vrip.ply %EXE% --mesh meshes\dragon_vrip.ply --res %%R
)

rem Overdraw sweep: same screen area, more and more stacked layers.
for %%L in (1 4 16 64) do (
    %EXE% --scene layers --layers %%L --res 1920x1080
)

python plot_results.py results.csv
endlocal
