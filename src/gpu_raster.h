// gpu_raster.h
// Plain C++ interface so main.cpp does not need CUDA headers.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "scene.h"

struct GpuFrameTiming {
    float totalMs = 0;    // clear + binning + rasterization + resolve, measured with CUDA events
    float clearMs = 0;    // reset the buffers (V1/V2: per pixel, V3: per tile)
    float binMs = 0;      // V3 only: count + prefix sum + scatter
    float rasterMs = 0;   // V1: depth pass + triangle index pass. V2/V3: the single pass
    float resolveMs = 0;  // per-pixel shading from the winning triangle index
};

enum class GpuVersion { V1TwoPass = 1, V2PackedAtomic = 2, V3TileBinning = 3 };

class GpuRasterizer {
public:
    GpuRasterizer(int width, int height);
    ~GpuRasterizer();
    GpuRasterizer(const GpuRasterizer&) = delete;
    GpuRasterizer& operator=(const GpuRasterizer&) = delete;

    std::string deviceDescription() const;
    std::string deviceName() const;         // GPU model only, for the CSV
    float uploadScene(const Scene& scene);  // returns host -> device milliseconds
    GpuFrameTiming render(GpuVersion version);
    float download(std::vector<uint32_t>& triangleIds, std::vector<uint32_t>& image);  // returns milliseconds
    uint64_t lastTileListEntries() const;  // V3: total triangle references across all tiles

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};
