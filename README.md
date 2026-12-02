> **For reviewers: [our benchmark results (Google Drive)](https://drive.google.com/drive/folders/1PassUmvIM-XnMBTqNdXjhUGqEValf9XG?usp=sharing)**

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

The display from the proposal (CUDA–OpenGL interop) is the `--window` mode, an optional build; see
[Live window](#live-window-cudaopengl-interop).

## Team members and contributions

| Member | Student ID | Contribution |
|---|---|---|
| Karun Tancharoen | 66070503407 | CPU baseline: OBJ/PLY loading, model-view-projection and viewport transform, single-thread and OpenMP rasterizers that serve as the correctness reference |
| Punyanuch Kajornchaikitti | 66070503438 | GPU design: V1 two-pass atomic, V2 packed 64-bit atomic and V3 tile binning kernels |
| Peeradon Deewan | 66070503444 | Evaluation: correctness check against the CPU image, benchmark sweep, timing method, Nsight Compute profiling, test meshes |
| Sikantchaya Thepa | 66070503452 | Expected-outcome analysis and results interpretation: performance hypotheses, V1/V2/V3 crossover analysis |

All members contributed to the report and the presentation.

## Build

### Windows (Visual Studio 2022 or newer + CUDA Toolkit 12.9 or newer)
From a "x64 Native Tools Command Prompt for VS 2022":
```bat
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build
build\zbuffer_bench.exe --scene sphere --tris 70000 --res 1920x1080
```
The NMake generator needs only the Build Tools. CMake's default Visual Studio generator also works if the CUDA
installer added its Visual Studio integration; the executable is then in `build\Release\`.

The default architecture is `sm_86` (RTX 30-series, including the RTX 3050 laptop GPU). On another GPU, pass
`-DCMAKE_CUDA_ARCHITECTURES=89` (RTX 40), `75` (RTX 20 / GTX 16), and so on. `run_sweep.bat` is different: it
builds for the GPU in the PC (`native`). To override that, run `set CUDA_ARCH=75` (or another value) in the same
Command Prompt before the script.

Without CMake, a single nvcc line also works:
```bat
nvcc -O3 -std=c++17 -arch=sm_86 -Xcompiler "/O2 /openmp /fp:precise /Zc:preprocessor" src\main.cpp src\scene.cpp src\cpu_raster.cpp src\gpu_raster.cu -o zbuffer_bench.exe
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
=== Z-buffer rasterization benchmark ===
Scene        : sphere69960 at 640x480
Triangles    : 69960 input, 25328 rasterized
Rejected     : 44102 back faces culled, ...
Fragments    : 101717 over 89563 covered pixels, average depth complexity 1.14

=== Summary ===
implementation           frame ms    bin ms    raster   resolve    vs single    vs OpenMP  mismatches
cpu_single_thread           3.459     ...                                1.0x         0.7x   reference
cpu_openmp                  2.514     ...                                1.4x         1.0x           0
result                : PASS, every implementation matches the CPU reference exactly
```

* **frame ms** is the median over `--iters` frames, measured with CUDA events, and includes clearing, binning,
  rasterization and resolve. Host↔device transfers are reported separately, as the proposal requires.
* **mismatches** counts pixels whose winning triangle differs from the CPU reference. It must be 0. If it is
  not, a `_diff_v*.bmp` is written with wrong pixels in red.
* Images go to `output/<scene>_<resolution>_{cpu,v1,v2,v3}.bmp`. Every run appends one row per implementation
  to `results.csv`.
* The program prints the CPU model and GPU name. Copy those into the report's hardware table.

### Full sweep and plots
`run_sweep.bat` (Windows) or `./run_sweep.sh` runs the proposal's matrix (the synthetic scenes and the meshes in
`meshes/` × 3 resolutions, plus an overdraw sweep of 1/4/16/64 layers) and `plot_results.py` writes `results.png`
(needs `pip install matplotlib`). The two scripts differ in which [mesh files](#mesh-files-not-stored-in-the-repository)
they expect.

On Windows, `run_sweep.bat` does the whole GPU run from a normal Command Prompt. It loads the 64-bit Visual
Studio 2022 compiler, does a clean build in its own `build-nmake\` folder, runs the matrix, profiles with Nsight
Compute, and plots. It needs
`stanford-bunny.obj` and `xyzrgb_dragon.obj` in `meshes\` (the Stanford dragon is optional) and Python with
matplotlib (the default `python`, or a conda environment named `zbuffer` under `%USERPROFILE%\anaconda3`).

```bat
run_sweep.bat
run_sweep.bat skip64   & rem if 64 layers makes the screen flicker or resets the driver
```

| File it writes | Contents |
|---|---|
| `results.csv` | One row per implementation per run: 110 rows with all meshes and 64 layers |
| `results.png` | Frame time and speedup charts |
| `v_compare.ncu-rep` | Nsight Compute report for the V1, V2 and V3 kernels (open in the Nsight Compute app) |
| `v_compare.txt` | Text copy of that report, readable in any editor |
| `console.log` | Everything the script printed |

The script ends with a summary and exits with code 1 if any step failed, including mismatched pixels.
For a section-by-section explanation of the script, see [How `run_sweep.bat` works](docs/run_sweep.md).

### Mesh files (not stored in the repository)
The meshes are large, so `.gitignore` excludes them. Download them into `meshes/`. `run_sweep.bat` requires
`stanford-bunny.obj` and `xyzrgb_dragon.obj`, also runs `dragon_vrip.ply` if it is there, and ignores other files.
`run_sweep.sh` runs whichever mesh files it finds.

| File in `meshes/` | Model | Triangles | Where to get it |
|---|---|---|---|
| `stanford-bunny.obj` | Stanford Bunny | 69,451 | [common-3d-test-models](https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj) (`.obj` copy of `bun_zipper.ply`) |
| `xyzrgb_dragon.obj` | XYZ RGB Asian Dragon, simplified | 249,882 | [common-3d-test-models](https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/xyzrgb_dragon.obj) |
| `dragon_vrip.ply` | Stanford Dragon | 871,414 | [`dragon_recon.tar.gz`](https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz) → `dragon_recon/dragon_vrip.ply` |

Together they give three mesh sizes (about 70k, 250k and 870k triangles) for the speedup plots. The original
Stanford bunny (`bunny.tar.gz` → `bunny/reconstruction/bun_zipper.ply`) also works with `run_sweep.sh`; keep only one bunny file there, or it runs twice. `run_sweep.bat` uses only
`stanford-bunny.obj`.

The loader reads `.obj` and ASCII `.ply`. Binary `.ply` is not supported; convert it to `.obj` first.

Linux / macOS / Git Bash:
```bash
curl -L -o meshes/stanford-bunny.obj https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/stanford-bunny.obj
curl -L -o meshes/xyzrgb_dragon.obj  https://raw.githubusercontent.com/alecjacobson/common-3d-test-models/master/data/xyzrgb_dragon.obj
curl -L https://graphics.stanford.edu/pub/3Dscanrep/dragon/dragon_recon.tar.gz | tar -xzf - -C meshes --strip-components=1 dragon_recon/dragon_vrip.ply
```
Windows 10/11 ships `curl` and `tar`, so the same three commands also work in a Command Prompt.

## Why the GPU image can match the CPU exactly

All five implementations call the same `sample_triangle()` in `src/raster_common.h`:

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
`run_sweep.bat` runs this after the sweep. To run it alone, from a Command Prompt:
```bat
set PYTHONNOUSERSITE=1
ncu --set full -f -o v_compare --kernel-id "::regex:v1_depth_pass|v1_triangle_pass|v2_packed_pass|v3_count|v3_scatter|v3_tile_raster:4" ^
    build\zbuffer_bench.exe --scene sphere --tris 870000 --res 1920x1080 --iters 1 --cpu-iters 1 --csv build\ncu_results.csv --out build\ncu_output
set PYTHONNOUSERSITE=
```
The last line clears the variable again, so later Python commands in the same window still see user packages.
The `:4` profiles each kernel's fourth launch, the first after the three warm-up frames. Keep `--csv` pointed
away from `results.csv`, because timings taken under the profiler include its overhead. In PowerShell, call
`ncu.exe` itself, or the `|` characters are lost on the way through `ncu.bat`. On Windows, first enable GPU performance counters (NVIDIA Control Panel → Developer → Manage GPU Performance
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

## Live window (CUDA–OpenGL interop)
The proposal's display. An OpenGL pixel buffer is registered with CUDA once. Every frame it is mapped, the
resolve kernel writes the image straight into it, and OpenGL copies it into a texture on the GPU and draws it.
The image never goes back to the CPU.

It needs GLFW, so it is a separate build option. CMake uses an installed GLFW if it finds one, otherwise it
downloads the GLFW 3.4 source (about 1.6 MB, checked against a SHA-256 hash) into the build folder the first
time.

On Linux, the downloaded GLFW builds both its X11 and Wayland backends, so install both sets of development
packages first. To use only one, add `-DGLFW_BUILD_WAYLAND=OFF` (X11 only) or `-DGLFW_BUILD_X11=OFF` (Wayland
only) to the first `cmake` command.

```bat
cmake -S . -B build-window -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DZBUFFER_WINDOW=ON
cmake --build build-window
build-window\zbuffer_bench.exe --scene cubes --cubes 5 --window
build-window\zbuffer_bench.exe --mesh meshes\stanford-bunny.obj --window --version 3 --res 1920x1080
```
The scene options work as in the benchmark. `--version 1|2|3` picks the starting version and `--no-spin`
starts with the rotation paused. `run_sweep.bat` does not use this option.

| Key | Action |
|---|---|
| 1 / 2 / 3 | Switch to V1 / V2 / V3 |
| Space | Pause or resume the rotation |
| Left / Right | Turn the model 5° |
| C | Render the current frame again, compare it with the CPU (OpenMP) image, print the mismatch count |
| Esc | Close |

The title bar shows the GPU frame time (CUDA events, same as the benchmark's frame ms), the CPU front end
time, the triangle upload time and the frame rate. The transform, culling and fixed-point snapping run on the
CPU, so while the model spins they run every frame. On dense meshes they limit the frame rate, not the GPU: the
870k sphere takes about 26 ms on the CPU and about 1.3 ms with V3 on an RTX 5060 laptop GPU. Pause the
rotation to see the GPU rate alone.

## Laptop notes
* Plug in AC power and use a "best performance" power mode. Laptop GPUs throttle, which is why every number is
  a median after warm-up.
* Very slow V1 runs (huge `--layers` at high resolution) can exceed the Windows GPU watchdog (about 2 s per
  kernel). Lower the layer count if the display driver resets.
* The live window must run on the NVIDIA GPU, or `cudaGraphicsGLRegisterBuffer` fails. `src/display.cpp`
  exports `NvOptimusEnablement` to ask for it. If the window still prints an error about registering the
  buffer, set `zbuffer_bench.exe` to the high-performance NVIDIA processor in the NVIDIA Control Panel.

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
src/display.{h,cpp}   --window: GLFW window, OpenGL pixel buffer mapped into CUDA
run_sweep.{bat,sh}    the evaluation matrix
docs/run_sweep.md     how run_sweep.bat works, group by group
plot_results.py       results.csv -> results.png
```

## Next steps
1. Run `run_sweep.bat` on the RTX 3050 and look at the V1/V2/V3 crossover before building anything else.
2. Optional V1 extra worth measuring: read the depth before calling `atomicMin` and skip the atomic when the
   fragment is already behind. It's a one-line change and shows how much of V1's cost is atomic traffic.
