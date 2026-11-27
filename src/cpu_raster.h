// cpu_raster.h
#pragma once

#include <cstdint>
#include <vector>

#include "scene.h"

struct CpuRasterStats {
    uint64_t fragments = 0;  // covered (pixel, triangle) samples, i.e. total depth tests
};

// One core, triangles in submission order. This is the reference image.
// stats may be null; the fragment counter is a single increment and does not affect timing.
void rasterizeCpuSingleThread(const Scene& scene, std::vector<uint64_t>& packed, CpuRasterStats* stats);

// OpenMP: bin triangles to screen tiles, then one thread per tile. Tiles never share
// pixels, so there are no races and no locks. Binning time is included.
void rasterizeCpuOpenMP(const Scene& scene, std::vector<uint64_t>& packed, int tileSize);

// packed buffer -> triangle index per pixel + final RGBA image.
void resolvePacked(const std::vector<uint64_t>& packed, const std::vector<uint32_t>& colors,
                   std::vector<uint32_t>& triangleIds, std::vector<uint32_t>& image, bool useOpenMP);

int openMPThreadCount();
