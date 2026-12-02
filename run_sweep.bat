@echo off
setlocal
cd /d "%~dp0"

if "%~1"=="__inner" goto inner

set "SWEEP_COMMAND=call .\%~nx0 __inner %~1 2>&1"
powershell -NoProfile -Command "& $env:ComSpec /d /c $env:SWEEP_COMMAND | ForEach-Object { Write-Host $_; $_ } | Set-Content console.log -Encoding utf8; exit $LASTEXITCODE"
exit /b %ERRORLEVEL%

:inner
set "BUILD=build-nmake"
set "EXE=%BUILD%\zbuffer_bench.exe"
set "FAILED="
echo ===== Setup
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
where cl >nul 2>nul && if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto have_compiler

for /f "usebackq delims=" %%I in (`vswhere -latest -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do call "%%I\VC\Auxiliary\Build\vcvars64.bat" >nul

where cl >nul 2>nul && if /i "%VSCMD_ARG_TGT_ARCH%"=="x64" goto have_compiler
echo Error after looking for a compiler with a message no 64-bit Visual Studio 2022 C++ compiler, install the Build Tools with C++ or use a normal Command Prompt
exit /b 1

:have_compiler
set "ZBUFFER_ENV=%USERPROFILE%\anaconda3\envs\zbuffer"
set "PY=python"
call python -c "import matplotlib" >nul 2>nul || set "PY=%ZBUFFER_ENV%\python.exe"
call "%PY%" -c "import matplotlib" >nul 2>nul || (echo Error after looking for Python with a message no Python with matplotlib, run python -m pip install matplotlib & exit /b 1)

for %%M in (stanford-bunny.obj xyzrgb_dragon.obj) do if not exist meshes\%%M (echo Error after looking for meshes\%%M with a message it is missing, see README.md & exit /b 1)

echo.
echo ===== Build
if not defined CUDA_ARCH set "CUDA_ARCH=native"
cmake -S . -B %BUILD% -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DZBUFFER_CPU_ONLY=OFF -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% || (echo Error after configuring with a message CMake failed & exit /b 1)
cmake --build %BUILD% --clean-first || (echo Error after building with a message the build failed & exit /b 1)
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo.
echo ===== Sweep
del results.csv results.png v_compare.ncu-rep v_compare.txt 2>nul

for %%F in (results.csv results.png v_compare.ncu-rep v_compare.txt) do if exist %%F (echo Error after deleting %%F with a message it is still there, close the program that has it open & exit /b 1)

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
set PYTHONNOUSERSITE=1
call ncu --set full -f -o v_compare --kernel-id "::regex:v1_depth_pass|v1_triangle_pass|v2_packed_pass|v3_count|v3_scatter|v3_tile_raster:4" %EXE% --scene sphere --tris 870000 --res 1920x1080 --iters 1 --cpu-iters 1 --csv %BUILD%\ncu_results.csv --out %BUILD%\ncu_output || (echo Error after running Nsight Compute with a message the step FAILED & set FAILED=1)
call ncu --import v_compare.ncu-rep >v_compare.txt || (echo Error after writing the text copy of the Nsight report with a message the step FAILED & set FAILED=1)
set "PYTHONNOUSERSITE="
echo.
echo ===== Plot

if not "%PY%"=="python" set "PATH=%ZBUFFER_ENV%\Library\bin;%PATH%"

call "%PY%" plot_results.py results.csv || (echo Error after running plot_results.py with a message the step FAILED & set FAILED=1)
echo.

if defined FAILED (echo Some steps FAILED. Search console.log for "FAILED". & exit /b 1)

echo All steps passed: every implementation matched the CPU reference on every pixel.
exit /b 0

:run
echo.
echo ----- zbuffer_bench %*
%EXE% %* || (echo Error after running zbuffer_bench %* with a message the step FAILED & set FAILED=1)
exit /b 0