#pragma once

#include <stdint.h>
#include <vector>

#include "scene.h"

struct CpuRasterStats {
    uint64_t fragments = 0;
};

void rasterize_cpu_single_thread(
    const Scene& scene,
    std::vector<uint64_t>& packed,
    CpuRasterStats* stats
);
void rasterize_cpu_openmp(
    const Scene& scene,
    std::vector<uint64_t>& packed,
    int tile_size
);
void resolve_packed(
    const std::vector<uint64_t>& packed,
    const std::vector<uint32_t>& colors,
    std::vector<uint32_t>& triangle_ids,
    std::vector<uint32_t>& image,
    bool use_openmp
);
int openmp_thread_count();