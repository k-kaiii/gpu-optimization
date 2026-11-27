@echo off
rem Everything in one go: build, quick check, CPU sweep, GPU sweep, speedups, charts.
rem Needs the CUDA build tools, Python and matplotlib (pip install matplotlib).
rem REPLACES results_cpu.csv, results_gpu.csv, results_cpu.png and results_gpu.png.
rem Close other heavy programs first, so the timings are not disturbed.
setlocal
cd /d "%~dp0"
set "VCVARS=%ProgramFiles(x86)%\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"

echo.
echo ===== 0/6 Checking tools
python -c "import matplotlib" || (
    echo Python with matplotlib is needed. Run: pip install matplotlib
    goto failed
)
rem Load the Visual Studio compiler unless this prompt already has it.
where cl >nul 2>nul || if exist "%VCVARS%" call "%VCVARS%" >nul 2>nul
where cl >nul 2>nul || (
    echo C++ compiler not found. Run this from "x64 Native Tools Command Prompt for VS 2022".
    goto failed
)
echo OK

echo.
echo ===== 1/6 Building
if not exist build\CMakeCache.txt (
    cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release || goto failed
)
cmake --build build --config Release || goto failed

echo.
echo ===== 2/6 Quick check
set EXE=build\zbuffer_bench.exe
if not exist %EXE% set EXE=build\Release\zbuffer_bench.exe
%EXE% --scene cubes --res 640x480 --csv "" || goto failed

echo.
echo ===== 3/6 CPU sweep
call .\run_sweep_cpu.bat || goto failed

echo.
echo ===== 4/6 GPU sweep
call .\run_sweep_gpu.bat || goto failed

echo.
echo ===== 5/6 Speedups
rem The CPU name for the GPU results is read from the CPU results.
set "CPU_NAME="
for /f "usebackq delims=" %%N in (`python -c "import csv; print(next(csv.DictReader(open('results_cpu.csv', newline='')))['cpu_name'])"`) do set "CPU_NAME=%%N"
if not defined CPU_NAME (
    echo Could not read the CPU name from results_cpu.csv
    goto failed
)
python fill_speedup.py results_gpu.csv results_cpu.csv --cpu-name "%CPU_NAME%" || goto failed

echo.
echo ===== 6/6 Charts
rem plot_results.py always writes results.png, so each chart is renamed.
python plot_results.py results_gpu.csv || goto failed
move /y results.png results_gpu.png >nul || goto failed
python plot_results.py results_cpu.csv || goto failed
move /y results.png results_cpu.png >nul || goto failed

echo.
echo ALL DONE
echo   Results: results_cpu.csv  results_gpu.csv
echo   Charts:  results_cpu.png  results_gpu.png
echo   Images:  output_cpu\  output_gpu\
pause
exit /b 0

:failed
echo.
echo STOPPED: the step above failed. Later steps were not run.
pause
exit /b 1
