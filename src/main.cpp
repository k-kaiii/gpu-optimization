// main.cpp
// Benchmark + correctness driver.
//   1. Builds one scene and converts it to screen-space triangles (shared front end).
//   2. Renders it with CPU single-thread (reference), CPU OpenMP, GPU V1, V2, V3.
//   3. Compares every image's per-pixel triangle index to the reference (must be 0 mismatches).
//   4. Prints a table, writes .bmp images, appends one row per implementation to a CSV file.
//
// Build with -DZBUFFER_CPU_ONLY (CMake option ZBUFFER_CPU_ONLY=ON) to run on machines without
// an NVIDIA GPU; the GPU rows are then skipped.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_raster.h"
#include "scene.h"
#ifndef ZBUFFER_CPU_ONLY
#include "gpu_raster.h"
#endif
#ifdef ZBUFFER_WINDOW
#include "display.h"
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace {

struct Options {
    std::string scene = "sphere";
    std::string meshPath;
    int triangles = 70000;
    int cubesPerSide = 5;
    int layers = 16;
    int width = 1280, height = 720;
    int gpuIterations = 20;
    int cpuIterations = 3;
    int cpuTileSize = 32;
    float yaw = 30.0f, pitch = 20.0f;
    bool yawSet = false;
    bool cull = true;
    bool skipCpuSingle = false;
    bool window = false;
    int windowVersion = 2;
    bool windowSpin = true;
    std::string outputDirectory = "output";
    std::string csvPath = "results.csv";
};

void printUsage() {
    std::printf(
        "Usage: zbuffer_bench [options]\n"
        "  --scene cubes|sphere|layers|mesh   scene to render (default sphere)\n"
        "  --mesh PATH          .obj or ASCII .ply file, implies --scene mesh (Stanford bunny / dragon)\n"
        "  --tris N             sphere: approximate triangle count (default 70000)\n"
        "  --cubes N            cubes: N x N x N interpenetrating cubes (default 5 -> 1500 triangles)\n"
        "  --layers N           layers: N full-screen quads, back to front (default 16)\n"
        "  --res WxH            resolution (default 1280x720)\n"
        "  --iters N            timed GPU frames after warm-up, median reported (default 20)\n"
        "  --cpu-iters N        timed CPU frames, median reported (default 3)\n"
        "  --cpu-tile N         OpenMP tile size in pixels (default 32)\n"
        "  --yaw DEG --pitch DEG  model rotation (layers default to 0 0)\n"
        "  --no-cull            keep back faces\n"
        "  --skip-cpu-single    reference = OpenMP (for huge runs; OpenMP is checked equal to single anyway)\n"
        "  --out DIR            image output directory (default output)\n"
        "  --csv PATH           CSV file to append to (default results.csv, empty string disables)\n"
        "  --window             live view instead of the benchmark (build with -DZBUFFER_WINDOW=ON)\n"
        "  --version 1|2|3      --window: GPU version to start with (default 2; keys 1/2/3 switch)\n"
        "  --no-spin            --window: start with the rotation paused (Space toggles)\n");
}

bool parseOptions(int argc, char** argv, Options& o) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value after %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--scene") o.scene = next();
        else if (a == "--mesh") { o.meshPath = next(); o.scene = "mesh"; }
        else if (a == "--tris") o.triangles = std::stoi(next());
        else if (a == "--cubes") o.cubesPerSide = std::stoi(next());
        else if (a == "--layers") o.layers = std::stoi(next());
        else if (a == "--res") {
            std::string r = next();
            size_t x = r.find('x');
            if (x == std::string::npos) return false;
            o.width = std::stoi(r.substr(0, x));
            o.height = std::stoi(r.substr(x + 1));
        }
        else if (a == "--iters") o.gpuIterations = std::max(1, std::stoi(next()));
        else if (a == "--cpu-iters") o.cpuIterations = std::max(1, std::stoi(next()));
        else if (a == "--cpu-tile") o.cpuTileSize = std::max(4, std::stoi(next()));
        else if (a == "--yaw") { o.yaw = std::stof(next()); o.yawSet = true; }
        else if (a == "--pitch") { o.pitch = std::stof(next()); o.yawSet = true; }
        else if (a == "--no-cull") o.cull = false;
        else if (a == "--skip-cpu-single") o.skipCpuSingle = true;
        else if (a == "--out") o.outputDirectory = next();
        else if (a == "--csv") o.csvPath = next();
        else if (a == "--window") o.window = true;
        else if (a == "--version") {
            o.windowVersion = std::stoi(next());
            if (o.windowVersion < 1 || o.windowVersion > 3) { std::fprintf(stderr, "--version must be 1, 2 or 3\n"); return false; }
        }
        else if (a == "--no-spin") o.windowSpin = false;
        else if (a == "--help" || a == "-h") { printUsage(); std::exit(0); }
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return false; }
    }
    if (o.scene == "layers" && !o.yawSet) { o.yaw = 0.0f; o.pitch = 0.0f; }
    return o.width > 0 && o.height > 0;
}

std::string cpuBrandString() {
    char brand[49] = {0};
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(registers, 0x80000000);
    if ((unsigned)registers[0] >= 0x80000004u)
        for (int i = 0; i < 3; ++i) __cpuid(reinterpret_cast<int*>(brand + 16 * i), 0x80000002 + i);
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int r[4];
    if (__get_cpuid(0x80000000, &r[0], &r[1], &r[2], &r[3]) && r[0] >= 0x80000004u)
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(0x80000002 + i, &r[0], &r[1], &r[2], &r[3]);
            std::memcpy(brand + 16 * i, r, 16);
        }
#endif
    std::string s = brand;
    s.erase(0, s.find_first_not_of(' '));
    return s.empty() ? "unknown CPU" : s;
}

double medianOf(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

template <typename Function>
double timeCpuMedianMs(int iterations, Function&& function) {
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        function();
        auto t1 = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return medianOf(samples);
}

uint64_t countMismatches(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    uint64_t mismatches = 0;
    for (size_t i = 0; i < a.size(); ++i) mismatches += a[i] != b[i];
    return mismatches;
}

void writeBmp(const std::string& path, const std::vector<uint32_t>& rgba, int width, int height) {
    const int rowBytes = (width * 3 + 3) & ~3;
    const uint32_t dataSize = (uint32_t)rowBytes * height;
    const uint32_t fileSize = 54 + dataSize;
    unsigned char header[54] = {'B', 'M'};
    auto put32 = [&](int offset, uint32_t v) { for (int k = 0; k < 4; ++k) header[offset + k] = (v >> (8 * k)) & 0xFF; };
    put32(2, fileSize); put32(10, 54); put32(14, 40); put32(18, (uint32_t)width); put32(22, (uint32_t)height);
    header[26] = 1; header[28] = 24; put32(34, dataSize);
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<char*>(header), 54);
    std::vector<unsigned char> row(rowBytes, 0);
    for (int y = height - 1; y >= 0; --y) {  // BMP rows are stored bottom-up
        for (int x = 0; x < width; ++x) {
            uint32_t c = rgba[(size_t)y * width + x];
            row[x * 3 + 0] = (c >> 16) & 0xFF;
            row[x * 3 + 1] = (c >> 8) & 0xFF;
            row[x * 3 + 2] = c & 0xFF;
        }
        out.write(reinterpret_cast<char*>(row.data()), rowBytes);
    }
}

// Mismatched pixels in solid red over a dimmed copy of the reference.
std::vector<uint32_t> makeDifferenceImage(const std::vector<uint32_t>& referenceImage,
                                          const std::vector<uint32_t>& referenceIds,
                                          const std::vector<uint32_t>& testIds) {
    std::vector<uint32_t> out(referenceImage.size());
    for (size_t i = 0; i < out.size(); ++i) {
        if (referenceIds[i] != testIds[i]) { out[i] = 0xFF0000FFu; continue; }
        uint32_t c = referenceImage[i];
        uint32_t gray = (((c & 0xFF) + ((c >> 8) & 0xFF) + ((c >> 16) & 0xFF)) / 3) / 3;
        out[i] = gray | (gray << 8) | (gray << 16) | 0xFF000000u;
    }
    return out;
}

struct ResultRow {
    std::string implementation;
    double frameMs = 0, binMs = 0, rasterMs = 0, resolveMs = 0;
    uint64_t mismatches = 0;
    bool checked = false;
};

}  // namespace

int main(int argc, char** argv) {
    Options o;
    if (!parseOptions(argc, argv, o)) { printUsage(); return 2; }

    // ---------------------------------------------------------------- scene
    Mesh mesh;
    std::string sceneLabel;
    if (o.scene == "cubes") {
        mesh = makeCubeGrid(o.cubesPerSide, 12345u);
        normalizeMesh(mesh);
        sceneLabel = "cubes" + std::to_string(o.cubesPerSide);
    } else if (o.scene == "sphere") {
        mesh = makeBumpySphere(o.triangles);
        normalizeMesh(mesh);
        sceneLabel = "sphere" + std::to_string(mesh.indices.size() / 3);
    } else if (o.scene == "layers") {
        mesh = makeLayerStack(o.layers);
        sceneLabel = "layers" + std::to_string(o.layers);
    } else if (o.scene == "mesh") {
        std::string error;
        if (!loadMeshFile(o.meshPath, mesh, error)) { std::fprintf(stderr, "mesh load failed: %s\n", error.c_str()); return 1; }
        normalizeMesh(mesh);
        sceneLabel = std::filesystem::path(o.meshPath).stem().string();
    } else {
        std::fprintf(stderr, "unknown scene %s\n", o.scene.c_str());
        return 2;
    }

    if (o.window) {
#ifdef ZBUFFER_WINDOW
        DisplayOptions display;
        display.width = o.width;
        display.height = o.height;
        display.yawDegrees = o.yaw;
        display.pitchDegrees = o.pitch;
        display.cullBackFaces = o.cull;
        display.spin = o.windowSpin;
        display.version = static_cast<GpuVersion>(o.windowVersion);
        display.sceneLabel = sceneLabel;
        std::printf("CPU   : %s, %d OpenMP threads\n", cpuBrandString().c_str(), openMPThreadCount());
        return runDisplayWindow(mesh, display);
#else
        std::fprintf(stderr, "--window is not in this build. Configure with -DZBUFFER_WINDOW=ON.\n");
        return 2;
#endif
    }

    CameraSettings camera;
    camera.yawDegrees = o.yaw;
    camera.pitchDegrees = o.pitch;
    camera.cullBackFaces = o.cull;
    Scene scene = buildScreenTriangles(mesh, o.width, o.height, camera);
    const std::string resolutionLabel = std::to_string(o.width) + "x" + std::to_string(o.height);

    std::printf("CPU : %s, %d OpenMP threads\n", cpuBrandString().c_str(), openMPThreadCount());
#ifndef ZBUFFER_CPU_ONLY
    GpuRasterizer gpu(o.width, o.height);
    std::printf("GPU : %s\n", gpu.deviceDescription().c_str());
#else
    std::printf("GPU : skipped (built with ZBUFFER_CPU_ONLY)\n");
#endif
    std::printf("Scene %s @ %s: %zu input triangles -> %zu rasterized (%zu back faces culled, %zu clipped, %zu off-screen/degenerate)\n",
                sceneLabel.c_str(), resolutionLabel.c_str(), scene.inputTriangles, scene.triangles.size(),
                scene.culledBackFaces, scene.rejectedClipping, scene.rejectedOffscreenOrDegenerate);

    std::filesystem::create_directories(o.outputDirectory);
    const std::string prefix = (std::filesystem::path(o.outputDirectory) / (sceneLabel + "_" + resolutionLabel)).string();
    std::vector<ResultRow> rows;

    // ---------------------------------------------------------------- CPU
    std::vector<uint64_t> packed;
    std::vector<uint32_t> referenceIds, referenceImage, testIds, testImage;
    CpuRasterStats stats;

    double cpuSingleMs = 0;
    if (!o.skipCpuSingle) {
        cpuSingleMs = timeCpuMedianMs(o.cpuIterations, [&] {
            rasterizeCpuSingleThread(scene, packed, &stats);
            resolvePacked(packed, scene.colors, referenceIds, referenceImage, false);
        });
        rows.push_back({"cpu_single_thread", cpuSingleMs, 0, 0, 0, 0, false});
    }

    double cpuOpenMPMs = timeCpuMedianMs(o.cpuIterations, [&] {
        rasterizeCpuOpenMP(scene, packed, o.cpuTileSize);
        resolvePacked(packed, scene.colors, testIds, testImage, true);
    });
    if (o.skipCpuSingle) {
        referenceIds = testIds;
        referenceImage = testImage;
        rows.push_back({"cpu_openmp", cpuOpenMPMs, 0, 0, 0, 0, false});
    } else {
        rows.push_back({"cpu_openmp", cpuOpenMPMs, 0, 0, 0, countMismatches(referenceIds, testIds), true});
    }
    writeBmp(prefix + "_cpu.bmp", referenceImage, o.width, o.height);

    uint64_t coveredPixels = 0;
    for (uint32_t id : referenceIds) coveredPixels += id != NO_TRIANGLE;
    if (!o.skipCpuSingle)
        std::printf("Fragments %llu over %llu covered pixels -> average depth complexity %.2f\n",
                    (unsigned long long)stats.fragments, (unsigned long long)coveredPixels,
                    coveredPixels ? (double)stats.fragments / coveredPixels : 0.0);

    // ---------------------------------------------------------------- GPU
    double uploadMs = 0, downloadMs = 0;
    uint64_t tileListEntries = 0;
#ifndef ZBUFFER_CPU_ONLY
    uploadMs = gpu.uploadScene(scene);
    const struct { GpuVersion version; const char* name; const char* file; } versions[] = {
        {GpuVersion::V1TwoPass, "gpu_v1_two_pass", "_v1.bmp"},
        {GpuVersion::V2PackedAtomic, "gpu_v2_packed_atomic", "_v2.bmp"},
        {GpuVersion::V3TileBinning, "gpu_v3_tile_binning", "_v3.bmp"},
    };
    for (const auto& v : versions) {
        for (int i = 0; i < 3; ++i) gpu.render(v.version);  // warm-up (also sizes V3's tile list)
        std::vector<double> total, bin, raster, resolve;
        for (int i = 0; i < o.gpuIterations; ++i) {
            GpuFrameTiming t = gpu.render(v.version);
            total.push_back(t.totalMs); bin.push_back(t.binMs); raster.push_back(t.rasterMs); resolve.push_back(t.resolveMs);
        }
        downloadMs = gpu.download(testIds, testImage);
        if (v.version == GpuVersion::V3TileBinning) tileListEntries = gpu.lastTileListEntries();
        ResultRow row{v.name, medianOf(total), medianOf(bin), medianOf(raster), medianOf(resolve),
                      countMismatches(referenceIds, testIds), true};
        rows.push_back(row);
        writeBmp(prefix + v.file, testImage, o.width, o.height);
        if (row.mismatches)
            writeBmp(prefix + "_diff" + std::string(v.file), makeDifferenceImage(referenceImage, referenceIds, testIds),
                     o.width, o.height);
    }
#endif

    // ---------------------------------------------------------------- report
    const double singleBaseline = o.skipCpuSingle ? 0.0 : cpuSingleMs;
    std::printf("\n%-22s %10s %9s %9s %9s %12s %12s %11s\n", "implementation", "frame ms", "bin ms", "raster",
                "resolve", "vs single", "vs OpenMP", "mismatches");
    for (const auto& r : rows) {
        char vsSingle[32] = "-", vsOpenMP[32] = "-", mismatch[32] = "reference";
        if (singleBaseline > 0) std::snprintf(vsSingle, sizeof vsSingle, "%.1fx", singleBaseline / r.frameMs);
        std::snprintf(vsOpenMP, sizeof vsOpenMP, "%.1fx", cpuOpenMPMs / r.frameMs);
        if (r.checked) std::snprintf(mismatch, sizeof mismatch, "%llu", (unsigned long long)r.mismatches);
        std::printf("%-22s %10.3f %9.3f %9.3f %9.3f %12s %12s %11s\n", r.implementation.c_str(), r.frameMs, r.binMs,
                    r.rasterMs, r.resolveMs, vsSingle, vsOpenMP, mismatch);
    }
#ifndef ZBUFFER_CPU_ONLY
    std::printf("\nTransfers (not in frame time): upload triangles %.3f ms, download image %.3f ms\n", uploadMs, downloadMs);
    std::printf("V3 tile list entries: %llu (%.2f tiles per triangle)\n", (unsigned long long)tileListEntries,
                scene.triangles.empty() ? 0.0 : (double)tileListEntries / scene.triangles.size());
#endif
    bool allMatch = true;
    for (const auto& r : rows) allMatch = allMatch && (!r.checked || r.mismatches == 0);
    std::printf("Correctness: %s. Images written to %s_*.bmp\n",
                allMatch ? "every implementation matches the CPU reference exactly"
                         : "MISMATCH, see the _diff_*.bmp images (red = wrong pixel)",
                prefix.c_str());

    if (!o.csvPath.empty()) {
        bool writeHeader = !std::filesystem::exists(o.csvPath) || std::filesystem::file_size(o.csvPath) == 0;
        std::ofstream csv(o.csvPath, std::ios::app);
        if (writeHeader)
            csv << "scene,input_triangles,rasterized_triangles,width,height,fragments,implementation,frame_ms,bin_ms,"
                   "raster_ms,resolve_ms,speedup_vs_cpu_single,speedup_vs_cpu_openmp,mismatched_pixels,upload_ms,download_ms\n";
        for (const auto& r : rows) {
            csv << sceneLabel << ',' << scene.inputTriangles << ',' << scene.triangles.size() << ',' << o.width << ','
                << o.height << ',' << stats.fragments << ',' << r.implementation << ',' << r.frameMs << ',' << r.binMs << ','
                << r.rasterMs << ',' << r.resolveMs << ',' << (singleBaseline > 0 ? singleBaseline / r.frameMs : 0.0)
                << ',' << cpuOpenMPMs / r.frameMs << ',' << (r.checked ? std::to_string(r.mismatches) : "")
                << ',' << uploadMs << ',' << downloadMs << '\n';
        }
        csv.close();  // flushes, so a failed write shows up here
        if (!csv) {   // not opened (for example open in Excel) or not fully written
            std::fprintf(stderr, "cannot write %s\n", o.csvPath.c_str());
            return 1;
        }
    }
    return allMatch ? 0 : 1;
}
