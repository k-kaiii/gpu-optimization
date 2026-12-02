#pragma once

#include <stdint.h>
#include <string>
#include <vector>

#include "raster_common.h"

struct Vector3 {
    float x, y, z;
};

struct Mesh {
    std::vector<Vector3> positions;
    std::vector<uint32_t> indices;
    std::vector<uint32_t> triangle_base_colors;
};

struct Scene {
    int width = 0;
    int height = 0;
    std::vector<ScreenTriangle> triangles;
    std::vector<uint32_t> colors;
    size_t input_triangles = 0;
    size_t culled_back_faces = 0;
    size_t rejected_clipping = 0;
    size_t rejected_offscreen_or_degenerate = 0;
};

struct CameraSettings {
    float yaw_degrees = 30.0f;
    float pitch_degrees = 20.0f;
    float distance = 2.5f;
    float field_of_view_degrees = 60.0f;
    bool cull_back_faces = true;
};

Mesh make_cube_grid(
    int cubes_per_side,
    uint32_t seed
);
Mesh make_bumpy_sphere(int target_triangles);
Mesh make_layer_stack(int layer_count);
bool load_mesh_file(
    const std::string& path,
    Mesh& mesh,
    std::string& error
);
void normalize_mesh(Mesh& mesh);
Scene build_screen_triangles(
    const Mesh& mesh,
    int width,
    int height,
    const CameraSettings& camera
);