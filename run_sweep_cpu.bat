@echo off
rem CPU-only sweep: scenes x resolutions x OpenMP thread counts, then a tile-size sweep.
rem Run from the zbuffer-cuda-poc folder. Results go to results_cpu.csv.
setlocal
set EXE=build\Release\zbuffer_bench.exe
set CSV=results_cpu.csv
set OUT=output_cpu
set BUNNY=..\models\bunny\reconstruction\bun_zipper.ply
set DRAGON=..\models\dragon_recon\dragon_vrip.ply

if not exist %EXE% (
    echo Build first: %EXE% not found
    exit /b 1
)
if exist %CSV% del %CSV%

rem Part 1: thread sweep
for %%T in (1 2 4 8 12 16) do (
    set OMP_NUM_THREADS=%%T
    for %%R in (640x480 1280x720 1920x1080) do (
        echo ===== threads %%T, %%R =====
        %EXE% --scene cubes --cubes 5 --res %%R --csv %CSV% --out %OUT%
        %EXE% --mesh %BUNNY% --res %%R --csv %CSV% --out %OUT%
        %EXE% --mesh %DRAGON% --res %%R --csv %CSV% --out %OUT%
    )
)

rem Part 2: tile-size sweep (dragon, 1080p, all 16 threads)
set OMP_NUM_THREADS=16
for %%S in (8 16 32 64) do (
    echo ===== tile %%S =====
    %EXE% --mesh %DRAGON% --res 1920x1080 --cpu-tile %%S --csv %CSV% --out %OUT%
)

echo Done. Results in %CSV%
endlocal