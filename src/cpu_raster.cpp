// cpu_raster.cpp
#include "cpu_raster.h"

#include <algorithm>
#include <chrono>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using Clock = std::chrono::steady_clock;
double msBetween(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}
}  // namespace

int openMPThreadCount() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void rasterizeCpuSingleThread(const Scene& scene, std::vector<uint64_t>& packed, CpuRasterStats* stats,
                              CpuStageTimes* times) {
    const int width = scene.width;
    const auto t0 = Clock::now();
    packed.assign((size_t)scene.width * scene.height, EMPTY_PACKED);
    const auto t1 = Clock::now();
    uint64_t fragments = 0;
    for (uint32_t id = 0; id < (uint32_t)scene.triangles.size(); ++id) {
        const ScreenTriangle& t = scene.triangles[id];
        for (int y = t.minY; y <= t.maxY; ++y) {
            uint64_t* row = &packed[(size_t)y * width];
            for (int x = t.minX; x <= t.maxX; ++x) {
                float depth;
                if (!sampleTriangle(t, x, y, depth)) continue;
                ++fragments;
                uint64_t value = packDepthAndTriangle(depth, id);
                if (value < row[x]) row[x] = value;
            }
        }
    }
    if (stats) stats->fragments = fragments;
    if (times) {
        times->clearMs = msBetween(t0, t1);
        times->binMs = 0;
        times->rasterMs = msBetween(t1, Clock::now());
    }
}

void rasterizeCpuOpenMP(const Scene& scene, std::vector<uint64_t>& packed, int tileSize, CpuStageTimes* times) {
    const int width = scene.width, height = scene.height;
    const int tilesX = (width + tileSize - 1) / tileSize;
    const int tilesY = (height + tileSize - 1) / tileSize;
        const auto t0 = Clock::now();
    // Every thread clears its own part of the buffer (the GPU clears in parallel too).
    packed.resize((size_t)width * height);
    const int64_t pixelCount = (int64_t)packed.size();
#pragma omp parallel for
    for (int64_t i = 0; i < pixelCount; ++i) packed[i] = EMPTY_PACKED;
    const auto t1 = Clock::now();

    // Parallel binning, same scheme as GPU V3: each thread takes a contiguous chunk of
    // triangles, (1) counts how many land in each tile, (2) a prefix sum over
    // (tile, thread) gives every thread its own slots, (3) each thread writes its slots.
    // Chunks are contiguous and processed in thread order, so each tile's list stays in
    // ascending triangle order. A serial binning loop made OpenMP slower than one core
    // on dense meshes, which would make the GPU speedup look better than it is.
    const int tileCount = tilesX * tilesY;
    const int64_t triangleCount = (int64_t)scene.triangles.size();
    const int threads = openMPThreadCount();
    std::vector<uint32_t> counts((size_t)threads * tileCount, 0);  // counts[thread * tileCount + tile]
    std::vector<uint32_t> tileStart(tileCount + 1, 0);
    std::vector<uint32_t> tileList;

    auto chunkBegin = [&](int thread) { return triangleCount * thread / threads; };
    auto forEachTile = [&](const ScreenTriangle& t, auto&& visit) {
        for (int ty = t.minY / tileSize; ty <= t.maxY / tileSize; ++ty)
            for (int tx = t.minX / tileSize; tx <= t.maxX / tileSize; ++tx) visit(ty * tilesX + tx);
    };

#pragma omp parallel num_threads(threads)
    {
#ifdef _OPENMP
        const int thread = omp_get_thread_num();
#else
        const int thread = 0;
#endif
        uint32_t* myCounts = &counts[(size_t)thread * tileCount];
        for (int64_t id = chunkBegin(thread); id < chunkBegin(thread + 1); ++id)
            forEachTile(scene.triangles[id], [&](int tile) { ++myCounts[tile]; });
#pragma omp barrier
#pragma omp single
        {
            uint32_t running = 0;  // exclusive prefix sum, tile-major then thread
            for (int tile = 0; tile < tileCount; ++tile) {
                tileStart[tile] = running;
                for (int k = 0; k < threads; ++k) {
                    uint32_t c = counts[(size_t)k * tileCount + tile];
                    counts[(size_t)k * tileCount + tile] = running;  // becomes this thread's write cursor
                    running += c;
                }
            }
            tileStart[tileCount] = running;
            tileList.resize(running);
        }  // implicit barrier
        for (int64_t id = chunkBegin(thread); id < chunkBegin(thread + 1); ++id)
            forEachTile(scene.triangles[id], [&](int tile) { tileList[myCounts[tile]++] = (uint32_t)id; });
    }
    const auto t2 = Clock::now();

#pragma omp parallel for schedule(dynamic, 1)
    for (int tile = 0; tile < tileCount; ++tile) {
        const int tileX0 = (tile % tilesX) * tileSize, tileY0 = (tile / tilesX) * tileSize;
        const int tileX1 = std::min(tileX0 + tileSize, width) - 1, tileY1 = std::min(tileY0 + tileSize, height) - 1;
        for (uint32_t slot = tileStart[tile]; slot < tileStart[tile + 1]; ++slot) {
            const uint32_t id = tileList[slot];
            const ScreenTriangle& t = scene.triangles[id];
            const int x0 = std::max(t.minX, tileX0), x1 = std::min(t.maxX, tileX1);
            const int y0 = std::max(t.minY, tileY0), y1 = std::min(t.maxY, tileY1);
            for (int y = y0; y <= y1; ++y) {
                uint64_t* row = &packed[(size_t)y * width];
                for (int x = x0; x <= x1; ++x) {
                    float depth;
                    if (!sampleTriangle(t, x, y, depth)) continue;
                    uint64_t value = packDepthAndTriangle(depth, id);
                    if (value < row[x]) row[x] = value;
                }
            }
        }
    }
    if (times) {
        times->clearMs = msBetween(t0, t1);
        times->binMs = msBetween(t1, t2);
        times->rasterMs = msBetween(t2, Clock::now());
    }
}

void resolvePacked(const std::vector<uint64_t>& packed, const std::vector<uint32_t>& colors,
                   std::vector<uint32_t>& triangleIds, std::vector<uint32_t>& image, bool useOpenMP) {
    triangleIds.resize(packed.size());
    image.resize(packed.size());
    const int64_t pixelCount = (int64_t)packed.size();
#pragma omp parallel for if (useOpenMP)
    for (int64_t i = 0; i < pixelCount; ++i) {
        uint32_t id = (uint32_t)(packed[i] & 0xFFFFFFFFu);
        triangleIds[i] = id;
        image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
    }
}