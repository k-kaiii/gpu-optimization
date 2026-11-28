// display.h
// Live window (CUDA-OpenGL interop). The GPU rasterizer's resolve kernel writes each frame
// straight into a mapped OpenGL pixel buffer, which is copied into a texture on the GPU and
// drawn as one full-window quad. The image never travels back to the CPU.
#pragma once

#include <string>

#include "gpu_raster.h"
#include "scene.h"

struct DisplayOptions {
    int width = 1280, height = 720;  // rasterizer resolution = window size
    float yawDegrees = 30.0f, pitchDegrees = 20.0f;
    bool cullBackFaces = true;
    bool spin = true;                // rotate the model; the front end then reruns every frame
    GpuVersion version = GpuVersion::V2PackedAtomic;
    std::string sceneLabel;
};

// Returns the process exit code. Blocks until the window is closed.
int runDisplayWindow(const Mesh& mesh, const DisplayOptions& options);
