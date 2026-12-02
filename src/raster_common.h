#pragma once

#include <stdint.h>
#include <string.h>

#ifdef __CUDACC__
#define RASTER_HD __host__ __device__ __forceinline__
#else
#define RASTER_HD inline
#endif

constexpr int SUBPIXEL_BITS = 8;
constexpr int SUBPIXEL_ONE = 1 << SUBPIXEL_BITS;
constexpr int SUBPIXEL_HALF = SUBPIXEL_ONE / 2;
constexpr uint32_t NO_TRIANGLE = 0xFFFFFFFFu;
constexpr uint64_t EMPTY_PACKED = 0xFFFFFFFFFFFFFFFFull;
constexpr uint32_t BACKGROUND_COLOR = 0xFF302820u;

struct ScreenTriangle {
    int x0, y0, x1, y1, x2, y2;
    float z0, z1, z2;
    float inverse_area;
    int min_x, min_y, max_x, max_y;
};

RASTER_HD int64_t edge_function(
    int ax,
    int ay,
    int bx,
    int by,
    int px,
    int py
) {
    return (int64_t)(bx - ax) * (int64_t)(py - ay) - (int64_t)(by - ay) * (int64_t)(px - ax);
}

RASTER_HD int64_t top_left_bias(
    int ax,
    int ay,
    int bx,
    int by
) {
    int dx = bx - ax;
    int dy = by - ay;
    bool is_top_left = (dy < 0) || (dy == 0 && dx > 0);

    return is_top_left ? 0 : -1;
}

RASTER_HD float raster_fmul(
    float a,
    float b
) {
    float product;
#ifdef __CUDA_ARCH__
    product = __fmul_rn(
        a,
        b
    );
#else
    product = a * b;
#endif

    return product;
}

RASTER_HD float raster_fadd(
    float a,
    float b
) {
    float sum;
#ifdef __CUDA_ARCH__
    sum = __fadd_rn(
        a,
        b
    );
#else
    sum = a + b;
#endif

    return sum;
}

RASTER_HD uint32_t float_bits(float value) {
    uint32_t bits;
#ifdef __CUDA_ARCH__
    bits = __float_as_uint(value);
#else
    memcpy(
        &bits,
        &value,
        sizeof(bits)
    );
#endif

    return bits;
}

RASTER_HD bool sample_triangle(
    const ScreenTriangle& t,
    int px,
    int py,
    float& depth
) {
    if (px < t.min_x || px > t.max_x || py < t.min_y || py > t.max_y) {
        return false;
    }

    const int sx = (px << SUBPIXEL_BITS) + SUBPIXEL_HALF;
    const int sy = (py << SUBPIXEL_BITS) + SUBPIXEL_HALF;
    const int64_t w0 = edge_function(
        t.x1,
        t.y1,
        t.x2,
        t.y2,
        sx,
        sy
    );
    const int64_t w1 = edge_function(
        t.x2,
        t.y2,
        t.x0,
        t.y0,
        sx,
        sy
    );
    const int64_t w2 = edge_function(
        t.x0,
        t.y0,
        t.x1,
        t.y1,
        sx,
        sy
    );

    if (w0 + top_left_bias(
        t.x1,
        t.y1,
        t.x2,
        t.y2
    ) < 0) {
        return false;
    }

    if (w1 + top_left_bias(
        t.x2,
        t.y2,
        t.x0,
        t.y0
    ) < 0) {
        return false;
    }

    if (w2 + top_left_bias(
        t.x0,
        t.y0,
        t.x1,
        t.y1
    ) < 0) {
        return false;
    }

    float z = raster_fadd(
        raster_fadd(
            raster_fmul(
                (float)w0,
                t.z0
            ),
            raster_fmul(
                (float)w1,
                t.z1
            )
        ),
        raster_fmul(
            (float)w2,
            t.z2
        )
    );
    z = raster_fmul(
        z,
        t.inverse_area
    );
    z = z < 0.0f ? 0.0f : (z > 1.0f ? 1.0f : z);
    depth = z;

    return true;
}

RASTER_HD uint64_t pack_depth_and_triangle(
    float depth,
    uint32_t triangle_index
) {
    return ((uint64_t)float_bits(depth) << 32) | (uint64_t)triangle_index;
}