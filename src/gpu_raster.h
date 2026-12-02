#pragma once

#include <stdint.h>
#include <memory>
#include <string>
#include <vector>

#include "scene.h"

struct GpuFrameTiming {
    float total_ms = 0;
    float bin_ms = 0;
    float raster_ms = 0;
    float resolve_ms = 0;
};

enum class GpuVersion {
    V1_TWO_PASS = 1,
    V2_PACKED_ATOMIC = 2,
    V3_TILE_BINNING = 3
};

class GpuRasterizer {
public:
    GpuRasterizer(
        int width,
        int height
    );
    ~GpuRasterizer();
    GpuRasterizer(const GpuRasterizer&) = delete;
    GpuRasterizer& operator=(const GpuRasterizer&) = delete;
    std::string device_description() const;
    float upload_scene(const Scene& scene);
    GpuFrameTiming render(
        GpuVersion version,
        uint32_t* device_image = nullptr
    );
    float download(
        std::vector<uint32_t>& triangle_ids,
        std::vector<uint32_t>& image
    );
    uint64_t last_tile_list_entries() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};