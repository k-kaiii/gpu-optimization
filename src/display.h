#pragma once

#include <string>

#include "gpu_raster.h"
#include "scene.h"

struct DisplayOptions {
    int width = 1280, height = 720;
    float yaw_degrees = 30.0f, pitch_degrees = 20.0f;
    bool cull_back_faces = true;
    bool spin = true;
    GpuVersion version = GpuVersion::V2_PACKED_ATOMIC;
    std::string scene_label;
};

int run_display_window(
    const Mesh& mesh,
    const DisplayOptions& options
);