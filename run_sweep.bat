@echo off
rem Whole GPU evaluation in one command: build, sweep, profile, plot.
rem
rem   run_sweep.bat           everything
rem   run_sweep.bat skip64    leave out 64 layers (screen flicker or driver reset)
rem
rem Writes results.csv, results.png, v_compare.ncu-rep, v_compare.txt and console.log.
setlocal
cd /d "%~dp0"
if "%~1"=="__inner" goto inner

rem Run this script again, copying all of its output to console.log.
rem Relative name: a full path with "&" in it would break this line.
set "SWEEP_COMMAND=call .\%~nx0 __inner %~1 2>&1"
powershell -NoProfile -Command "& $env:ComSpec /d /c $env:SWEEP_COMMAND | ForEach-Object { Write-Host $_; $_ } | Set-Content console.log -Encoding utf8; exit $LASTEXITCODE"
exit /b %ERRORLEVEL%

:inner
rem Own build folder, so a build\ made with another CMake generator does not get in the way.
set "BUILD=build-nmake"
set "EXE=%BUILD%\zbuffer_bench.exe"
set "FAILED="

echo ===== Setup
rem CUDA needs the 64-bit compiler. Load Visual Studio 2022, unless this prompt already has it.
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
where cl >nul 2>nul && if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto have_compiler
for /f "usebackq delims=" %%I in (`vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%I\VC\Auxiliary\Build\vcvars64.bat" >nul
where cl >nul 2>nul && if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto have_compiler
echo STOPPED: no 64-bit Visual Studio 2022 C++ compiler. Install the Build Tools with C++, or use a normal Command Prompt.
exit /b 1
:have_compiler

rem Use the default python if it has matplotlib, otherwise the "zbuffer" conda environment.
set "ZBUFFER_ENV=%USERPROFILE%\anaconda3\envs\zbuffer"
set "PY=python"
rem "call" matters: python can be a .bat shim, such as pyenv-win, which would otherwise end this script.
call python -c "import matplotlib" >nul 2>nul || set "PY=%ZBUFFER_ENV%\python.exe"
call "%PY%" -c "import matplotlib" >nul 2>nul || (echo STOPPED: no Python with matplotlib. Run: python -m pip install matplotlib & exit /b 1)

rem meshes\dragon_vrip.ply is optional, these two are required.
for %%M in (stanford-bunny.obj xyzrgb_dragon.obj) do if not exist meshes\%%M (echo STOPPED: missing meshes\%%M, see README.md. & exit /b 1)

echo.
echo ===== Build
rem Build for the GPU in this PC. To override, set CUDA_ARCH first, for example: set CUDA_ARCH=75
if not defined CUDA_ARCH set "CUDA_ARCH=native"
cmake -S . -B %BUILD% -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DZBUFFER_CPU_ONLY=OFF -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% || (echo STOPPED: configure failed. & exit /b 1)
rem --clean-first: never benchmark an old executable.
cmake --build %BUILD% --clean-first || (echo STOPPED: build failed. & exit /b 1)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

echo.
echo ===== Sweep
del results.csv results.png v_compare.ncu-rep v_compare.txt 2>nul
rem A file that is open elsewhere survives "del". Stop, so old results never pass as new ones.
for %%F in (results.csv results.png v_compare.ncu-rep v_compare.txt) do if exist %%F (echo STOPPED: cannot delete %%F. Close the program that has it open. & exit /b 1)
for %%R in (640x480 1280x720 1920x1080) do (
    call :run --scene cubes --cubes 5 --res %%R
    call :run --scene sphere --tris 70000 --res %%R
    call :run --scene sphere --tris 870000 --res %%R
    for %%M in (stanford-bunny.obj xyzrgb_dragon.obj dragon_vrip.ply) do (
        if exist meshes\%%M call :run --mesh meshes\%%M --res %%R
    )
)
set "LAYERS=1 4 16 64"
if /i "%~2"=="skip64" set "LAYERS=1 4 16"
for %%L in (%LAYERS%) do call :run --scene layers --layers %%L --res 1920x1080

echo.
echo ===== Profile
rem The 4th launch of each kernel is the first after the 3 warm-up frames.
rem Profiled timings are slower, so this CSV and these images stay in the build folder.
rem PYTHONNOUSERSITE stops ncu's bundled Python from crashing on user packages.
set PYTHONNOUSERSITE=1
call ncu --set full -f -o v_compare --kernel-id "::regex:v1DepthPass|v1TrianglePass|v2PackedPass|v3Count|v3Scatter|v3TileRaster:4" %EXE% --scene sphere --tris 870000 --res 1920x1080 --iters 1 --cpu-iters 1 --csv %BUILD%\ncu_results.csv --out %BUILD%\ncu_output || (echo FAILED: Nsight Compute & set FAILED=1)
rem The .ncu-rep file is binary. This text copy opens in any editor.
call ncu --import v_compare.ncu-rep >v_compare.txt || (echo FAILED: text copy of the Nsight report & set FAILED=1)
rem Cleared again: the plot step may need a matplotlib installed in the user packages.
set "PYTHONNOUSERSITE="

echo.
echo ===== Plot
rem A conda environment that is not activated needs its DLL folder on PATH.
if not "%PY%"=="python" set "PATH=%ZBUFFER_ENV%\Library\bin;%PATH%"
call "%PY%" plot_results.py results.csv || (echo FAILED: plot_results.py & set FAILED=1)

echo.
if defined FAILED (echo Some steps FAILED. Search console.log for "FAILED". & exit /b 1)
echo All steps passed: every implementation matched the CPU reference on every pixel.
exit /b 0

rem Runs one benchmark. "||" catches any non-zero exit: crash, mismatched pixels, unwritable CSV.
:run
echo.
echo ----- zbuffer_bench %*
%EXE% %* || (echo FAILED: zbuffer_bench %* & set FAILED=1)
exit /b 0
