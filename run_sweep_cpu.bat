@echo off
rem CPU-only sweep: scenes x resolutions x OpenMP thread counts, then a tile-size sweep.
rem Run from the project folder. Results go to results_cpu.csv.
setlocal
set EXE=build\zbuffer_bench.exe
if not exist %EXE% set EXE=build\Release\zbuffer_bench.exe
set CSV=results_cpu.csv
set OUT=output_cpu
set BUNNY=models\bunny\reconstruction\bun_zipper.ply
set DRAGON=models\dragon_recon\dragon_vrip.ply
set FAILED=0

if not exist %EXE% (
    echo Build first: zbuffer_bench.exe not found in build\
    exit /b 1
)
if not exist %BUNNY% (
    echo Missing model file: %BUNNY%
    exit /b 1
)
if not exist %DRAGON% (
    echo Missing model file: %DRAGON%
    exit /b 1
)
if exist %CSV% del %CSV%

rem Part 1: thread sweep
for %%T in (1 2 4 8 12 16) do (
    set OMP_NUM_THREADS=%%T
    for %%R in (640x480 1280x720 1920x1080) do (
        echo ===== threads %%T, %%R =====
        %EXE% --scene cubes --cubes 5 --res %%R --csv %CSV% --out %OUT% || set FAILED=1
        %EXE% --mesh %BUNNY% --res %%R --csv %CSV% --out %OUT% || set FAILED=1
        %EXE% --mesh %DRAGON% --res %%R --csv %CSV% --out %OUT% || set FAILED=1
    )
)

rem Part 2: tile-size sweep (dragon, 1080p, all 16 threads)
set OMP_NUM_THREADS=16
for %%S in (8 16 32 64) do (
    echo ===== tile %%S =====
    %EXE% --mesh %DRAGON% --res 1920x1080 --cpu-tile %%S --csv %CSV% --out %OUT% || set FAILED=1
)

if %FAILED%==1 (
    echo A run failed or had mismatched pixels. Check the messages above. %CSV% may be incomplete.
    exit /b 1
)
echo Done. Results in %CSV%
endlocal