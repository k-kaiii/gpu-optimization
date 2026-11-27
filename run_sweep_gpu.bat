@echo off
rem GPU-only sweep: 3 scenes x 3 resolutions x V1, V2, V3.
rem Writes results_gpu.csv (27 rows) and the images in output_gpu\.
rem Then fill the speedups: python -I fill_speedup.py results_gpu.csv path\to\results_cpu.csv
setlocal
cd /d "%~dp0"
set EXE=build\zbuffer_bench.exe
if not exist %EXE% set EXE=build\Release\zbuffer_bench.exe
set CSV=results_gpu.csv
set OUT=output_gpu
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

for %%R in (640x480 1280x720 1920x1080) do (
    %EXE% --scene cubes --cubes 5 --res %%R --gpu-only --iters 20 --csv %CSV% --out %OUT%
    if errorlevel 1 set FAILED=1
    %EXE% --mesh %BUNNY% --res %%R --gpu-only --iters 20 --csv %CSV% --out %OUT%
    if errorlevel 1 set FAILED=1
    %EXE% --mesh %DRAGON% --res %%R --gpu-only --iters 20 --csv %CSV% --out %OUT%
    if errorlevel 1 set FAILED=1
)

if %FAILED%==1 (
    echo A run failed or had mismatched pixels. Check the messages above and %OUT%\*_diff_*.bmp
    exit /b 1
)
echo Done. Results in %CSV%, images in %OUT%\
endlocal
