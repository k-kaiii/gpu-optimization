// scene.h
// Mesh generation / loading and the shared front end (transform, cull, snap).
// The front end runs on the CPU once; every rasterizer receives the same
// ScreenTriangle array, matching the proposal's "CPU receives triangles already
// converted to screen positions and depth".
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "raster_common.h"

struct Vector3 {
    float x, y, z;
};

struct Mesh {
    std::vector<Vector3> positions;
    std::vector<uint32_t> indices;              // 3 per triangle, counter-clockwise = front face
    std::vector<uint32_t> triangleBaseColors;   // one RGBA (0xAABBGGRR) per triangle
};

struct Scene {
    int width = 0;
    int height = 0;
    std::vector<ScreenTriangle> triangles;  // triangle index = position in this array
    std::vector<uint32_t> colors;           // shaded color per triangle
    size_t inputTriangles = 0;
    size_t culledBackFaces = 0;
    size_t rejectedClipping = 0;            // behind near plane, beyond far plane, or outside guard band
    size_t rejectedOffscreenOrDegenerate = 0;
};

// Grid of randomly rotated cubes that interpenetrate their neighbours (12 triangles each).
Mesh makeCubeGrid(int cubesPerSide, uint32_t seed);
// UV sphere with bumps, so the surface occludes itself. Triangle count is approximate.
Mesh makeBumpySphere(int targetTriangles);
// Stack of large screen-covering quads ordered back to front: maximum overdraw and
// very large triangles, the worst case for one-thread-per-triangle rasterization.
Mesh makeLayerStack(int layerCount);
// Loads .obj or ASCII .ply (the Stanford bunny and dragon ship as ASCII .ply).
bool loadMeshFile(const std::string& path, Mesh& mesh, std::string& error);

// Centers the mesh and scales it to fit in a sphere of radius 1.
void normalizeMesh(Mesh& mesh);

struct CameraSettings {
    float yawDegrees = 30.0f;
    float pitchDegrees = 20.0f;
    float distance = 2.5f;
    float fieldOfViewDegrees = 60.0f;
    bool cullBackFaces = true;
};

Scene buildScreenTriangles(const Mesh& mesh, int width, int height, const CameraSettings& camera);
