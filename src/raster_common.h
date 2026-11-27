// raster_common.h
// Rasterization rules shared by EVERY implementation (CPU single-thread, CPU OpenMP,
// GPU V1, GPU V2, GPU V3). Because all of them call the same sampleTriangle(),
// the GPU images can be compared to the CPU reference pixel-for-pixel with zero
// tolerance. If you change a rule, change it here and every version follows.
//
// Determinism rules:
//   1. Vertices are snapped to fixed point (1/256 pixel) on the host. Edge functions
//      are evaluated in 64-bit integers, so coverage is bit-exact on CPU and GPU.
//   2. Top-left fill rule: a pixel centre lying exactly on a shared edge belongs to
//      exactly one of the two triangles (no double hits, no cracks).
//   3. Depth is interpolated in float with explicitly rounded multiply/add on the
//      device (__fmul_rn/__fadd_rn), so nvcc cannot fuse them into fused multiply-add.
//      The host compiler must not contract them either (see CMakeLists.txt).
//   4. Ties at equal depth go to the LOWER triangle index. The 64-bit packed value
//      (depthBits << 32) | triangleIndex gives this for free with a single min().
#pragma once

#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define RASTER_HD __host__ __device__ __forceinline__
#else
#define RASTER_HD inline
#endif

constexpr int SUBPIXEL_BITS = 8;
constexpr int SUBPIXEL_ONE = 1 << SUBPIXEL_BITS;
constexpr int SUBPIXEL_HALF = SUBPIXEL_ONE / 2;

constexpr uint32_t NO_TRIANGLE = 0xFFFFFFFFu;
constexpr uint64_t EMPTY_PACKED = 0xFFFFFFFFFFFFFFFFull;  // depth = "infinity", no triangle
constexpr uint32_t BACKGROUND_COLOR = 0xFF302820u;         // RGBA packed as 0xAABBGGRR

// One triangle after the front end: already in screen space, already culled,
// bounding box already clipped to the screen. Both CPU and GPU read exactly this.
struct ScreenTriangle {
    int x0, y0, x1, y1, x2, y2;   // fixed point screen coordinates (pixels * 256), y points down
    float z0, z1, z2;             // depth in [0, 1], 0 = near plane
    float inverseArea;            // 1 / (twice the signed area), computed once on the host
    int minX, minY, maxX, maxY;   // pixel bounding box, clipped to the screen
};

// Signed edge function of point (px, py) against the directed edge a -> b.
RASTER_HD int64_t edgeFunction(int ax, int ay, int bx, int by, int px, int py) {
    return (int64_t)(bx - ax) * (int64_t)(py - ay) - (int64_t)(by - ay) * (int64_t)(px - ax);
}

// Top-left rule for our orientation (positive area, y down):
// a "top" edge is horizontal and points right, a "left" edge points up.
// Pixels exactly on a top or left edge are inside; on other edges they are outside.
RASTER_HD int64_t topLeftBias(int ax, int ay, int bx, int by) {
    int dx = bx - ax;
    int dy = by - ay;
    bool isTopLeft = (dy < 0) || (dy == 0 && dx > 0);
    return isTopLeft ? 0 : -1;
}

#ifdef __CUDA_ARCH__
#define RASTER_FMUL(a, b) __fmul_rn((a), (b))
#define RASTER_FADD(a, b) __fadd_rn((a), (b))
#else
#define RASTER_FMUL(a, b) ((a) * (b))
#define RASTER_FADD(a, b) ((a) + (b))
#endif

RASTER_HD uint32_t floatBits(float value) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(value);
#else
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
#endif
}

// Tests the centre of pixel (px, py) against the triangle.
// Returns true when covered and writes the interpolated depth.
RASTER_HD bool sampleTriangle(const ScreenTriangle& t, int px, int py, float& depth) {
    if (px < t.minX || px > t.maxX || py < t.minY || py > t.maxY) return false;

    const int sx = (px << SUBPIXEL_BITS) + SUBPIXEL_HALF;
    const int sy = (py << SUBPIXEL_BITS) + SUBPIXEL_HALF;

    const int64_t w0 = edgeFunction(t.x1, t.y1, t.x2, t.y2, sx, sy);
    const int64_t w1 = edgeFunction(t.x2, t.y2, t.x0, t.y0, sx, sy);
    const int64_t w2 = edgeFunction(t.x0, t.y0, t.x1, t.y1, sx, sy);

    if (w0 + topLeftBias(t.x1, t.y1, t.x2, t.y2) < 0) return false;
    if (w1 + topLeftBias(t.x2, t.y2, t.x0, t.y0) < 0) return false;
    if (w2 + topLeftBias(t.x0, t.y0, t.x1, t.y1) < 0) return false;

    // Screen-space linear interpolation is correct for post-projection depth (z / w).
    float z = RASTER_FADD(RASTER_FADD(RASTER_FMUL((float)w0, t.z0), RASTER_FMUL((float)w1, t.z1)),
                          RASTER_FMUL((float)w2, t.z2));
    z = RASTER_FMUL(z, t.inverseArea);
    // Clamp so the float bits stay a valid unsigned ordering (non-negative floats only).
    z = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
    depth = z;
    return true;
}

// (depthBits << 32) | triangleIndex. Smaller = closer; equal depth -> lower index wins.
RASTER_HD uint64_t packDepthAndTriangle(float depth, uint32_t triangleIndex) {
    return ((uint64_t)floatBits(depth) << 32) | (uint64_t)triangleIndex;
}
