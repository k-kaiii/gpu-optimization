> For reviewers: [benchmark results of this project (Google Drive)](https://drive.google.com/drive/folders/1PassUmvIM-XnMBTqNdXjhUGqEValf9XG?usp=sharing)

# Z-buffer rasterization in CUDA

## Goal
This project measures how much a GPU speeds up z-buffer rasterization, and which CUDA design works best. The
same scene is rendered by a CPU baseline and three CUDA versions, and every GPU image must match the CPU image
pixel for pixel.

| Implementation | Idea |
|---|---|
| `cpu_single_thread` | Baseline and correctness reference. One core, triangles in order. |
| `cpu_openmp` | Triangles are binned to 32×32 tiles, then one OpenMP thread handles each tile. |
| `gpu_v1_two_pass` | One thread per triangle. Pass 1 uses `atomicMin` on depth, pass 2 rasterizes again and picks the triangle index at the winning depth. |
| `gpu_v2_packed_atomic` | One thread per triangle and one 64-bit `atomicMin` on `(depth << 32) \| triangleIndex`. |
| `gpu_v3_tile_binning` | Triangles are sorted into 16×16 tiles (count, prefix sum, scatter). One block per tile and one thread per pixel, so rasterization needs no atomics. |

## Team members and contributions

| Member | Student ID | Contribution |
|---|---|---|
| Karun Tancharoen | 66070503407 | CPU baseline: OBJ/PLY loading, model-view-projection and viewport transform, single-thread and OpenMP rasterizers that serve as the correctness reference |
| Punyanuch Kajornchaikitti | 66070503438 | GPU design: V1 two-pass atomic, V2 packed 64-bit atomic and V3 tile binning kernels |
| Peeradon Deewan | 66070503444 | Evaluation: correctness check against the CPU image, benchmark sweep, timing method, Nsight Compute profiling, test meshes |
| Sikantchaya Thepa | 66070503452 | Expected-outcome analysis and results interpretation: performance hypotheses, V1/V2/V3 crossover analysis |

All members contributed to the report and the presentation.

## Hardware and software needed
* An NVIDIA GPU with CUDA support. The default build targets `sm_86` (RTX 30 series, such as the RTX 3050
  laptop GPU).
* Windows 10 or 11 with Visual Studio 2022 Build Tools (C++), CUDA Toolkit 12.9 or newer, and CMake.
* Python with matplotlib for the plots.
* Nsight Compute (installed with the CUDA Toolkit) for profiling. GPU performance counters must be enabled in
  the NVIDIA Control Panel (Developer → Manage GPU Performance Counters → allow all users).

The project is built and tested on Windows only. A Linux version is not provided.

On a laptop, plug in AC power and use the best performance power mode, because laptop GPUs throttle.

## How to reproduce the results

1. Get the sample inputs. The program generates the synthetic scenes (cubes, sphere, and layers) itself, so
   only the meshes need to be downloaded into `meshes/`. They are not stored in the repository because of their
   size.
   ```bat
   curl -L -o meshes/stanford-bunny.obj https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj
   curl -L -o meshes/xyzrgb_dragon.obj  https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/xyzrgb_dragon.obj
   curl -L https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz | tar -xzf - -C meshes --strip-components=1 dragon_recon/dragon_vrip.ply
   ```
   The first two are required. The Stanford dragon (`dragon_vrip.ply`) is optional.

2. Run the full evaluation from a normal Command Prompt:
   ```bat
   run_sweep.bat
   run_sweep.bat skip64   & rem use this if 64 layers makes the screen flicker or resets the driver
   ```
   The script loads the 64-bit Visual Studio 2022 compiler, does a clean build in `build-nmake\` for the GPU
   in the PC, runs every scene at 640×480, 1280×720 and 1920×1080, profiles the V1, V2 and V3 kernels with
   Nsight Compute, and plots the results. To build for another GPU, run `set CUDA_ARCH=75` (or another value)
   first. [How `run_sweep.bat` works](docs/run_sweep.md) explains each step.

| Output file | Contents |
|---|---|
| `results.csv` | One row per implementation per run (110 rows with all meshes and 64 layers) |
| `results.png` | Frame time and speedup charts |
| `v_compare.ncu-rep` | Nsight Compute report for the V1, V2 and V3 kernels |
| `v_compare.txt` | Text copy of that report |
| `console.log` | Everything the script printed |

## Verifying results
Every run compares each CPU and GPU image with the single-thread CPU image, pixel by pixel. The
`mismatches` column in the console and the `mismatched_pixels` column in `results.csv` must be 0 in every row.
When a pixel differs, the program writes a `_diff_v*.bmp` with the wrong pixels in red and exits with code 1,
so `run_sweep.bat` marks that run as FAILED. A correct sweep ends with "All steps passed: every implementation
matched the CPU reference on every pixel.", and `console.log` contains no "FAILED".

## Benchmark outputs and profiling evidence
The outputs of the final run (`results.csv`, `results.png`, `v_compare.ncu-rep`, `v_compare.txt`, and
`console.log`) are in the
[Google Drive folder](https://drive.google.com/drive/folders/1PassUmvIM-XnMBTqNdXjhUGqEValf9XG?usp=sharing).
`v_compare.ncu-rep` is the Nsight Compute profile of the V1, V2, and V3 kernels on the 870k-triangle sphere at
1920×1080, and it opens in the Nsight Compute app. `v_compare.txt` is a text copy of the same report.

### Building and running by hand
From an "x64 Native Tools Command Prompt for VS 2022":
```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\zbuffer_bench.exe --scene sphere --tris 70000 --res 1920x1080
```
For another GPU, add `-DCMAKE_CUDA_ARCHITECTURES=89` (RTX 40), `75` (RTX 20 / GTX 16), and so on. Without an
NVIDIA GPU, `-DZBUFFER_CPU_ONLY=ON` builds the two CPU versions only.

```
zbuffer_bench --scene cubes  --cubes 5            # 125 interpenetrating cubes
zbuffer_bench --scene sphere --tris 870000         # bumpy sphere with 870k triangles
zbuffer_bench --scene layers --layers 64           # 64 stacked quads, overdraw stress test
zbuffer_bench --mesh meshes/stanford-bunny.obj     # .obj or ASCII .ply
  --res 1920x1080   --iters 20   --cpu-iters 3   --no-cull   --out output   --csv results.csv
```

`frame ms` is the median over `--iters` frames, measured with CUDA events. It includes clearing, binning,
rasterization, and resolve. Host-device transfers are reported separately. The program also prints the CPU
model and GPU name for the hardware table.

## Why the GPU image matches the CPU exactly
All five implementations call the same `sampleTriangle()` in `src/raster_common.h`. Vertices are snapped to
fixed point (1/256 pixel) and edge functions use 64-bit integers, so coverage is the same on both processors.
A top-left fill rule gives each pixel on a shared edge to exactly one triangle. The depth calculation avoids
fused multiply-add (`__fmul_rn` / `__fadd_rn` on the device, `/fp:precise` on the host), because a fused
multiply-add changes the low bits and flips ties. At equal depth, the lower triangle index wins.

## Live window (CUDA-OpenGL interop)
An optional build shows the GPU image in a window. The resolve kernel writes straight into an OpenGL pixel
buffer, so the image never goes back to the CPU. CMake downloads GLFW 3.4 if it is not installed.
```bat
cmake -S . -B build-window -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DZBUFFER_WINDOW=ON
cmake --build build-window
build-window\zbuffer_bench.exe --mesh meshes\stanford-bunny.obj --window --version 3 --res 1920x1080
```
Keys: 1/2/3 switch version, Space pauses the rotation, Left/Right turn the model, C compares the frame with
the CPU image, Esc closes. The window must run on the NVIDIA GPU; if registering the buffer fails, set
`zbuffer_bench.exe` to the high-performance NVIDIA processor in the NVIDIA Control Panel.

## Known simplifications
* Triangles crossing the near plane are rejected, not clipped. Every implementation sees the same triangle
  list, so the comparison is not affected.
* Shading is flat Lambert per triangle.
* The front end (transform, culling, snapping) runs once on the CPU and is not timed.
* Very slow V1 runs can exceed the Windows GPU watchdog (about 2 s per kernel). Lower the layer count if the
  display driver resets.

## Layout
```
src/raster_common.h   shared rasterization rules
src/scene.{h,cpp}     scenes, .obj/.ply loader, transform, culling and snapping
src/cpu_raster.*      CPU baseline: single-thread and OpenMP versions
src/gpu_raster.*      optimized CUDA versions V1, V2 and V3, with CUDA event timing
src/main.cpp          options, timing, correctness check, BMP/CSV output
src/display.{h,cpp}   --window mode
CMakeLists.txt        build file
run_sweep.bat         full evaluation (Windows)
docs/run_sweep.md     how run_sweep.bat works
plot_results.py       results.csv -> results.png
```

## Credits
* Stanford Bunny, Stanford Dragon and XYZ RGB Asian Dragon: Stanford University Computer Graphics Laboratory,
  [Stanford 3D Scanning Repository](https://graphics.stanford.edu/data/3Dscanrep/). The `.obj` copies come from
  Alec Jacobson's [common-3d-test-models](https://github.com/alecjacobson/common-3d-test-models).
* Thrust (part of the CUDA Toolkit) for the prefix sum in V3.
* [GLFW](https://www.glfw.org/) 3.4 (zlib/libpng license) for the window in the optional `--window` build.
* Pineda, "A Parallel Algorithm for Polygon Rasterization," SIGGRAPH 1988 (edge functions); Laine and Karras,
  "High-Performance Software Rasterization on GPUs," HPG 2011 (tile binning).
