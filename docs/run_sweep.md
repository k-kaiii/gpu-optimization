# How `run_sweep.bat` works

[`run_sweep.bat`](../run_sweep.bat) runs the whole GPU evaluation on Windows with one command. It starts
logging, checks the machine, builds, benchmarks, profiles and plots. For setup and the list of output files, see
[Full sweep and plots](../README.md#full-sweep-and-plots) in the README.

```bat
run_sweep.bat
run_sweep.bat skip64
```

The script is described below in 8 groups, in file order. If you edit the script, update the line numbers here.

| Group | What it does | Lines |
|---|---|---|
| 1 | [Header](#1-header) | 1-10 |
| 2 | [Logging](#2-logging) | 12-16 |
| 3 | [Setup](#3-setup) | 18-42 |
| 4 | [Build](#4-build) | 44-51 |
| 5 | [Sweep](#5-sweep) | 53-68 |
| 6 | [Profile](#6-profile) | 70-80 |
| 7 | [Plot](#7-plot) | 82-86 |
| 8 | [Result and the `:run` subroutine](#8-result-and-the-run-subroutine) | 88-98 |

## 1. Header

[Lines 1-10](../run_sweep.bat#L1-L10)

- `@echo off` hides the commands themselves. Lines starting with `rem` are comments.
- `setlocal` keeps the script's variables from leaking into your terminal.
- `cd /d "%~dp0"` moves to the script's folder, so relative paths always work.
- The only option is `skip64`. Any other argument is ignored. `__inner` is used internally by group 2.

## 2. Logging

[Lines 12-16](../run_sweep.bat#L12-L16)

The script runs itself a second time with `__inner`. PowerShell shows each output line on screen and writes it
to `console.log` (UTF-8). `2>&1` includes error messages, and the exit code is passed back to the caller. The
script calls itself by file name, so a folder path containing `&` does not break the line.

## 3. Setup

[Lines 18-42](../run_sweep.bat#L18-L42). A failed check stops the script before anything is built.

| Item | Lines | Behavior |
|---|---|---|
| Variables | 20-22 | `BUILD` is the build folder, `EXE` is the program's path. `FAILED` stays empty unless a step fails |
| Compiler | 25-32 | Needs the 64-bit compiler. Unless the prompt already has it, `vswhere` finds Visual Studio 2022 with C++ tools and `vcvars64.bat` loads it |
| Python | 34-39 | Needs matplotlib. Uses the default `python`, otherwise `%USERPROFILE%\anaconda3\envs\zbuffer\python.exe`. Started with `call`, so a `python.bat` shim (pyenv-win) works too |
| Meshes | 41-42 | `stanford-bunny.obj` and `xyzrgb_dragon.obj` are required. `dragon_vrip.ply` is optional |

The Stanford dragon is optional because the 870k-triangle synthetic sphere is about the same size and can stand
in for it. Without the dragon, its three runs are skipped.

## 4. Build

[Lines 44-51](../run_sweep.bat#L44-L51)

- CMake configures `build-nmake\` with `NMake Makefiles`, with the GPU code switched on. The script has its own
  folder, so a `build\` folder you made by hand is left alone.
- The GPU code is built for the GPU in the PC (`native`). To override that, set `CUDA_ARCH` before running the
  script, for example `set CUDA_ARCH=75`. The variable stays set in that Command Prompt window until you clear it.
- `--clean-first` rebuilds everything, so an old executable is never benchmarked.
- `nvidia-smi` records the GPU name, driver version and memory size in the log.

## 5. Sweep

[Lines 53-68](../run_sweep.bat#L53-L68)

- Deletes the old `results.csv`, `results.png`, `v_compare.ncu-rep` and `v_compare.txt`. If one cannot be
  deleted, usually because it is open in another program, the script stops.
- **Main loop (lines 58-65):** 640x480, 1280x720 and 1920x1080, each with the cubes, the 70k and 870k spheres,
  and every mesh found. With all three meshes that is 18 runs.
- **Overdraw sweep (lines 66-68):** 1, 4, 16 and 64 layers at 1920x1080. `skip64` leaves out 64 layers, for use
  if it makes the screen flicker or resets the display driver.

## 6. Profile

[Lines 70-80](../run_sweep.bat#L70-L80)

- Runs Nsight Compute on the 870k sphere at 1920x1080 and writes `v_compare.ncu-rep`.
- Writes `v_compare.txt`, a text copy of the report, because the `.ncu-rep` file is binary. Each kernel has its
  own section; start with `Duration` and the lines marked `OPT`.
- `--kernel-id` ending in `:4` profiles the fourth launch of each selected kernel, the first after the three
  warm-up frames.
- Timings taken under the profiler are slower, so this run writes its CSV and images under `build-nmake\` and
  adds nothing to `results.csv`.
- `PYTHONNOUSERSITE=1` stops the Python bundled with `ncu` from loading user packages and crashing. It is cleared
  afterwards, so the plot step can use a matplotlib installed in the user packages.

## 7. Plot

[Lines 82-86](../run_sweep.bat#L82-L86)

Turns `results.csv` into `results.png`. If the conda Python is used, its DLL folder is added to PATH first,
because plotting crashes without it.

## 8. Result and the `:run` subroutine

[Lines 88-98](../run_sweep.bat#L88-L98)

- Exits with code **0** if every step passed. Otherwise it exits with code **1**, and you can search
  `console.log` for `FAILED` to find the steps.
- `:run` works like a small function, started with `call`. It runs one benchmark, and `||` records a failure on
  any non-zero exit, including crashes, mismatched pixels and a `results.csv` that cannot be written. The sweep
  then continues.
