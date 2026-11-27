# Z-buffer rasterization in CUDA: proof of concept

A small benchmark that renders the same scene with five rasterizers and checks that every GPU image is
**pixel-for-pixel identical** to the CPU reference:

| Implementation | Idea |
|---|---|
| `cpu_single_thread` | Reference. One core, triangles in order. |
| `cpu_openmp` | Bin triangles to 32×32 tiles (in parallel), then one OpenMP thread per tile. No races. |
| `gpu_v1_two_pass` | One thread per triangle. Pass 1: `atomicMin` on depth as unsigned int. Pass 2: rasterize again and `atomicMin` the triangle index where depth equals the winner. Then resolve. |
| `gpu_v2_packed_atomic` | One thread per triangle, one 64-bit `atomicMin` on `(depth << 32) \| triangleIndex`. Then resolve. |
| `gpu_v3_tile_binning` | Count → prefix sum → scatter triangles into 16×16 tiles. One block per tile, one thread per pixel, triangles batched through shared memory. **No atomics during rasterization.** |

Display (CUDA–OpenGL interop) is deliberately left out. This program proves correctness and speed first; the
window is the next step (see the end of this file).

## Quick start: run everything (Windows)

`run_all.bat` builds the program, runs the CPU and GPU sweeps, fills in the speedups and draws both charts.

### 1. Install once
* NVIDIA GPU and display driver
* Visual Studio 2022 **Build Tools** or **Community**, with **Desktop development with C++**
* CUDA Toolkit (the script was tested with 12.9)
* Python 3, CMake 3.24 or newer and matplotlib, using **A** or **B** below

The bunny and dragon files the script uses are already in `models\`.

If you copied the project folder from another computer, delete its `build\` folder first.

### 2A. Without Anaconda
Install Python from python.org and tick **Add python.exe to PATH**. Then open
**x64 Native Tools Command Prompt for VS 2022** from the Start menu:
```bat
cd /d C:\path\to\gpu-optimization
python -m pip install matplotlib cmake
run_all.bat
```
Next time, skip the `pip install` line.

### 2B. With Anaconda or Miniconda
Open **Anaconda Prompt**. The first time:
```bat
cd /d C:\path\to\gpu-optimization
conda env create -f environment.yml
conda activate zbuffer
run_all.bat
```
Next time, skip the `conda env create` line. Conda provides only Python, CMake and matplotlib; the driver, CUDA
Toolkit and Visual Studio must still be installed.

`run_all.bat` loads the compiler by itself only for **Build Tools** in the default folder. If it says the compiler
was not found (for example with Community), start it from the x64 Native Tools prompt. With conda, run
`conda activate zbuffer` in that prompt first; if `conda` is not recognized there, run
`call C:\path\to\anaconda3\Scripts\activate.bat zbuffer` instead.

### GPUs other than RTX 30-series
The build targets `sm_86` by default. For another GPU, configure the build once before running the script, from
the x64 Native Tools prompt (89 = RTX 40, 75 = RTX 20 / GTX 16):
```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
```
If `build\` already exists from an earlier attempt, delete it first.

### Running it
* Plug in AC power, use a performance power mode and close other heavy programs.
* The script stops at the first failed step and ends with `ALL DONE` when everything worked.
* It **replaces** earlier results:

| Output | Content |
|---|---|
| `results_cpu.csv`, `results_gpu.csv` | timings |
| `results_cpu.png`, `results_gpu.png` | charts |
| `output_cpu\`, `output_gpu\` | rendered images |

* Compare the GPU rows of the two CSV files. If the same scene and version differ widely, the GPU's power state
  probably changed during the run, so fix the power settings and run again.

## Build

### Windows (Visual Studio 2022 + CUDA Toolkit 13.x)
From a "x64 Native Tools Command Prompt for VS 2022":
```bat
cmake -S . -B build
cmake --build build --config Release
build\Release\zbuffer_bench.exe --scene sphere --tris 70000 --res 1920x1080
```
The default architecture is `sm_86` (RTX 30-series, including the RTX 3050 Ti laptop GPU). On another GPU, pass
`-DCMAKE_CUDA_ARCHITECTURES=89` (RTX 40), `75` (RTX 20 / GTX 16), and so on.

Without CMake, a single nvcc line also works:
```bat
nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "/O2 /openmp /fp:precise" src\main.cpp src\scene.cpp src\cpu_raster.cpp src\gpu_raster.cu -o zbuffer_bench.exe
```

### Linux
```bash
cmake -S . -B build && cmake --build build -j
./build/zbuffer_bench --scene sphere --tris 70000 --res 1920x1080
```

### Teammates without an NVIDIA GPU
```bash
cmake -S . -B build -DZBUFFER_CPU_ONLY=ON && cmake --build build --config Release
```
This build runs the CPU single-thread and OpenMP rows only. It is still useful for working on scenes, the CPU
baseline, and the plots.

## Run

```
zbuffer_bench --scene cubes  --cubes 5            # 125 interpenetrating cubes, 1,500 triangles
zbuffer_bench --scene sphere --tris 870000         # bumpy sphere, stand-in for the dragon
zbuffer_bench --scene layers --layers 64           # 64 stacked big quads: overdraw and load-imbalance stress
zbuffer_bench --mesh meshes/stanford-bunny.obj     # Stanford bunny (.obj or ASCII .ply)
  --res 1920x1080   --iters 20   --cpu-iters 3   --no-cull   --out output   --csv results.csv
```

Example output (CPU-only build on a 2-core cloud machine; with a GPU, three more rows appear):
```
Scene sphere69960 @ 640x480: 69960 input triangles -> 25328 rasterized (44102 back faces culled, ...)
Fragments 101717 over 89563 covered pixels -> average depth complexity 1.14

implementation           frame ms    bin ms    raster   resolve    vs single    vs OpenMP  mismatches
cpu_single_thread           3.459     ...                                1.0x         0.7x   reference
cpu_openmp                  2.514     ...                                1.4x         1.0x           0
Correctness: every implementation matches the CPU reference exactly.
```

* **frame ms** is the median over `--iters` frames, measured with CUDA events, and includes clearing, binning,
  rasterization and resolve. Host↔device transfers are reported separately, as the proposal requires.
* **mismatches** counts pixels whose winning triangle differs from the CPU reference. It must be 0. If it is
  not, a `_diff_v*.bmp` is written with wrong pixels in red.
* Images go to `output/<scene>_<resolution>_{cpu,v1,v2,v3}.bmp`. Every run appends one row per implementation
  to `results.csv`.
* The program prints the CPU model and GPU name. Copy those into the report's hardware table.

### Full sweep and plots
`run_sweep.bat` (Windows) or `./run_sweep.sh` runs the proposal's matrix (the synthetic scenes and every mesh found in `meshes/` × 3 resolutions, plus an
overdraw sweep of 1/4/16/64 layers) and then `python plot_results.py` writes `results.png` (needs
`pip install matplotlib`).

### Mesh files (not stored in the repository)
The meshes are large, so `.gitignore` excludes them. Download them into `meshes/`. `run_sweep` uses whichever
of these files it finds:

| File in `meshes/` | Model | Triangles | Where to get it |
|---|---|---|---|
| `stanford-bunny.obj` | Stanford Bunny | 69,451 | [common-3d-test-models](https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj) (`.obj` copy of `bun_zipper.ply`) |
| `xyzrgb_dragon.obj` | XYZ RGB Asian Dragon, simplified | 249,882 | [common-3d-test-models](https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/xyzrgb_dragon.obj) |
| `dragon_vrip.ply` | Stanford Dragon | 871,414 | [`dragon_recon.tar.gz`](https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz) → `dragon_recon/dragon_vrip.ply` |

Together they give three mesh sizes (about 70k, 250k and 870k triangles) for the speedup plots. The original
Stanford bunny (`bunny.tar.gz` → `bunny/reconstruction/bun_zipper.ply`) also works; keep only one bunny file, or it runs twice.

The loader reads `.obj` and ASCII `.ply`. Binary `.ply` is not supported; convert it to `.obj` first.

Linux / macOS / Git Bash:
```bash
curl -L -o meshes/stanford-bunny.obj https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj
curl -L -o meshes/xyzrgb_dragon.obj  https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/xyzrgb_dragon.obj
curl -L https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz | tar -xzf - -C meshes --strip-components=1 dragon_recon/dragon_vrip.ply
```
Windows 10/11 ships `curl` and `tar`, so the same three commands also work in a Command Prompt.

## Why the GPU image can match the CPU exactly

All five implementations call the same `sampleTriangle()` in `src/raster_common.h`:

1. **Fixed-point vertices** (1/256 pixel) and **64-bit integer edge functions**, so coverage is bit-exact on
   both processors.
2. **Top-left fill rule**: a pixel centre on a shared edge belongs to exactly one triangle. Check: a single
   quad gives depth complexity exactly 1.00.
3. **No fused multiply-add** in the depth interpolation: the device uses `__fmul_rn` / `__fadd_rn`, and the host
   compiler runs with `-ffp-contract=off` (GCC/Clang) or `/fp:precise` (MSVC). Without this, the GPU's fused
   multiply-add gives different low bits and ties flip.
4. **Deterministic ties**: at equal depth the lower triangle index wins. V2/V3 get this for free from the packed
   64-bit minimum. V1 needs its second pass to use `atomicMin` on the index; a plain write would race.

This is what lets the report say "0 mismatched pixels" instead of "small floating-point differences".

## What this already tells you about the proposal

* **V2 does not remove the second pass; it makes it cheap.** After the 64-bit atomic, you still need a
  per-pixel resolve (index → color). What disappears is V1's second *rasterization over all triangles*.
  Compare V1 and V2 on the `raster` column, not just the total.
* **V3's real advantage is having no atomics at all**: each pixel belongs to one thread, so its depth sits in
  a register. Shared memory holds batches of triangles instead of a depth tile.
* **Binning has a real cost on dense meshes.** On the 870k-triangle sphere at 640×480, the OpenMP version
  with one thread is 2.2× slower than the plain loop, because binning sub-pixel triangles costs about as much
  as rasterizing them. Expect the same crossover for V3. The `bin ms` column shows it directly, and the
  printed "tiles per triangle" shows how much duplication large triangles cause.
* **The `layers` scene shows V1's load imbalance**: 64 layers is only 128 triangles, so only 128 GPU threads
  exist, each looping over about a million pixels. That's the case tile binning is meant to fix.

## Profiling with Nsight Compute
```bat
ncu --set full -k regex:"v1DepthPass|v2PackedPass|v3TileRaster" -c 3 -o v_compare ^
    build\Release\zbuffer_bench.exe --scene sphere --tris 870000 --res 1920x1080 --iters 1 --cpu-iters 1
```
On Windows, first enable GPU performance counters (NVIDIA Control Panel → Developer → Manage GPU Performance
Counters → allow all users), or run from an administrator prompt. Kernels are built with `-lineinfo`, so Nsight
Compute can map stalls to source lines.

## Credits
* **Stanford Bunny, Stanford Dragon, XYZ RGB Asian Dragon:** Stanford University Computer Graphics Laboratory,
  [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). The XYZ RGB dragon was scanned by
  XYZ RGB Inc. The `.obj` copies come from Alec Jacobson's
  [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models).
* **Thrust** (bundled with the CUDA Toolkit) for the exclusive scan in V3 binning.
* Rasterization method: Pineda, "A Parallel Algorithm for Polygon Rasterization," SIGGRAPH 1988 (edge functions);
  Laine & Karras, "High-Performance Software Rasterization on GPUs," HPG 2011 (tile binning).

## Laptop notes
* Plug in AC power and use a "best performance" power mode. Laptop GPUs throttle, which is why every number is
  a median after warm-up.
* Very slow V1 runs (huge `--layers` at high resolution) can exceed the Windows GPU watchdog (about 2 s per
  kernel). Lower the layer count if the display driver resets.
* For the interop window later: on Optimus laptops the OpenGL context must be created on the NVIDIA GPU, or
  `cudaGraphicsGLRegisterBuffer` fails. Add `extern "C" { __declspec(dllexport) unsigned long NvOptimusEnablement = 1; }`
  to the program, or force the NVIDIA GPU for the executable in the NVIDIA Control Panel.

## Known simplifications
* Triangles crossing the near plane are **rejected, not clipped**, and so are vertices beyond an 8192-pixel
  guard band. Every implementation sees the same triangle list, so this doesn't affect the comparison, but
  don't fly the camera into the mesh.
* Flat Lambert shading per triangle. Shading is not the subject of the project.
* The front end (transform, cull, snap) runs on the CPU once and is not timed. If you move it to the GPU, time
  it as its own stage.

## Layout
```
src/raster_common.h   shared rasterization rules (the only place they are defined)
src/scene.{h,cpp}     scenes, .obj/.ply loader, transform + cull + snap to ScreenTriangle
src/cpu_raster.*      single-thread reference, OpenMP tiled version, resolve
src/gpu_raster.*      V1, V2, V3 kernels + CUDA event timing (plain C++ interface)
src/main.cpp          options, timing, correctness check, BMP/CSV output
run_sweep.{bat,sh}    the evaluation matrix
run_all.bat           build + CPU sweep + GPU sweep + speedups + charts (Windows)
run_sweep_cpu.bat     CPU sweep: thread counts and tile sizes -> results_cpu.csv
run_sweep_gpu.bat     GPU sweep -> results_gpu.csv
fill_speedup.py       adds CPU speedups to results_gpu.csv
environment.yml       conda environment: Python, CMake, matplotlib
plot_results.py       results CSV -> results.png
```

## Next steps
1. Run `run_sweep.bat` on the RTX 3050 Ti and look at the V1/V2/V3 crossover before building anything else.
2. Add the window: a GLFW + GLAD Pixel Buffer Object registered with CUDA, mapped each frame. The resolve
   kernel writes straight into it instead of `image`, with a key to switch versions and a "show difference" mode.
3. Optional V1 extra worth measuring: read the depth before calling `atomicMin` and skip the atomic when the
   fragment is already behind. It's a one-line change and shows how much of V1's cost is atomic traffic.
