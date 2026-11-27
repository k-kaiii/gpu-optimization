// gpu_raster.cu
// V1: one thread per triangle, 32-bit depth atomicMin, then a second rasterization
//     pass that records which triangle produced the winning depth, then resolve.
// V2: one thread per triangle, a single 64-bit atomicMin on (depth << 32) | index,
//     then resolve. Removes the second rasterization pass (not the resolve pass).
// V3: bin triangles into 16x16 tiles, one block per tile, one thread per pixel.
//     Each pixel is owned by exactly one thread, so its depth lives in a register
//     and NO atomics are needed during rasterization. Shared memory holds batches
//     of triangles that the whole block tests against.
#include "gpu_raster.h"
#include "raster_common.h"

#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

#include <cstdio>
#include <cstdlib>
#include <sstream>

#define CUDA_CHECK(call)                                                                              \
    do {                                                                                              \
        cudaError_t error_ = (call);                                                                  \
        if (error_ != cudaSuccess) {                                                                  \
            std::fprintf(stderr, "CUDA error '%s' at %s:%d\n", cudaGetErrorString(error_), __FILE__, \
                         __LINE__);                                                                   \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

namespace {

constexpr int TRIANGLE_BLOCK_THREADS = 128;
constexpr int PIXEL_BLOCK_THREADS = 256;
constexpr int TILE_SIZE = 16;
constexpr int TILE_THREADS = TILE_SIZE * TILE_SIZE;  // one thread per pixel of a tile
constexpr int TILE_BATCH = TILE_THREADS;             // triangles loaded into shared memory at once

int blocksFor(int64_t items, int threads) { return (int)((items + threads - 1) / threads); }

// ---------------------------------------------------------------- V1
__global__ void v1DepthPassKernel(const ScreenTriangle* triangles, int triangleCount, int width,
                                  unsigned int* depthBuffer) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= triangleCount) return;
    const ScreenTriangle t = triangles[id];
    for (int y = t.minY; y <= t.maxY; ++y)
        for (int x = t.minX; x <= t.maxX; ++x) {
            float depth;
            if (sampleTriangle(t, x, y, depth)) atomicMin(&depthBuffer[y * width + x], floatBits(depth));
        }
}

__global__ void v1TrianglePassKernel(const ScreenTriangle* triangles, int triangleCount, int width,
                                     const unsigned int* depthBuffer, unsigned int* triangleIds) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= triangleCount) return;
    const ScreenTriangle t = triangles[id];
    for (int y = t.minY; y <= t.maxY; ++y)
        for (int x = t.minX; x <= t.maxX; ++x) {
            float depth;
            if (!sampleTriangle(t, x, y, depth)) continue;
            int pixel = y * width + x;
            // Several triangles can tie on the winning depth: lowest index wins, same as the CPU.
            if (floatBits(depth) == depthBuffer[pixel]) atomicMin(&triangleIds[pixel], (unsigned int)id);
        }
}

__global__ void resolveTriangleIdsKernel(const unsigned int* triangleIds, const uint32_t* colors, int pixelCount,
                                         uint32_t* image) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixelCount) return;
    unsigned int id = triangleIds[i];
    image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
}

// ---------------------------------------------------------------- V2
__global__ void v2PackedPassKernel(const ScreenTriangle* triangles, int triangleCount, int width,
                                   unsigned long long* packed) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= triangleCount) return;
    const ScreenTriangle t = triangles[id];
    for (int y = t.minY; y <= t.maxY; ++y)
        for (int x = t.minX; x <= t.maxX; ++x) {
            float depth;
            if (sampleTriangle(t, x, y, depth))
                atomicMin(&packed[y * width + x], (unsigned long long)packDepthAndTriangle(depth, (uint32_t)id));
        }
}

__global__ void resolvePackedKernel(const unsigned long long* packed, const uint32_t* colors, int pixelCount,
                                    unsigned int* triangleIds, uint32_t* image) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pixelCount) return;
    unsigned int id = (unsigned int)(packed[i] & 0xFFFFFFFFull);
    triangleIds[i] = id;
    image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
}

// ---------------------------------------------------------------- V3
__global__ void v3CountKernel(const ScreenTriangle* triangles, int triangleCount, int tilesX,
                              unsigned int* tileCounts) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= triangleCount) return;
    const ScreenTriangle t = triangles[id];
    for (int ty = t.minY / TILE_SIZE; ty <= t.maxY / TILE_SIZE; ++ty)
        for (int tx = t.minX / TILE_SIZE; tx <= t.maxX / TILE_SIZE; ++tx) atomicAdd(&tileCounts[ty * tilesX + tx], 1u);
}

__global__ void v3ScatterKernel(const ScreenTriangle* triangles, int triangleCount, int tilesX,
                                const unsigned int* tileOffsets, unsigned int* tileCursors,
                                unsigned int* tileList) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= triangleCount) return;
    const ScreenTriangle t = triangles[id];
    for (int ty = t.minY / TILE_SIZE; ty <= t.maxY / TILE_SIZE; ++ty)
        for (int tx = t.minX / TILE_SIZE; tx <= t.maxX / TILE_SIZE; ++tx) {
            int tile = ty * tilesX + tx;
            unsigned int slot = atomicAdd(&tileCursors[tile], 1u);
            tileList[tileOffsets[tile] + slot] = (unsigned int)id;  // order inside a tile is not deterministic,
        }                                                           // but min() on the packed value does not care
}

__global__ void __launch_bounds__(TILE_THREADS)
v3TileRasterKernel(const ScreenTriangle* triangles, const unsigned int* tileCounts,
                   const unsigned int* tileOffsets, const unsigned int* tileList, int width, int height,
                   int tilesX, unsigned long long* packed) {
    __shared__ ScreenTriangle batch[TILE_BATCH];
    __shared__ unsigned int batchIds[TILE_BATCH];

    const int tile = blockIdx.x;
    const int px = (tile % tilesX) * TILE_SIZE + (threadIdx.x % TILE_SIZE);
    const int py = (tile / tilesX) * TILE_SIZE + (threadIdx.x / TILE_SIZE);
    const bool insideScreen = px < width && py < height;
    const unsigned int count = tileCounts[tile];
    const unsigned int start = tileOffsets[tile];

    unsigned long long best = EMPTY_PACKED;  // this pixel's depth + triangle, kept in a register
    for (unsigned int base = 0; base < count; base += TILE_BATCH) {
        const unsigned int batchSize = min((unsigned int)TILE_BATCH, count - base);
        if (threadIdx.x < batchSize) {
            unsigned int id = tileList[start + base + threadIdx.x];
            batchIds[threadIdx.x] = id;
            batch[threadIdx.x] = triangles[id];
        }
        __syncthreads();
        if (insideScreen) {
            for (unsigned int i = 0; i < batchSize; ++i) {
                float depth;
                if (sampleTriangle(batch[i], px, py, depth)) {
                    unsigned long long value = packDepthAndTriangle(depth, batchIds[i]);
                    if (value < best) best = value;
                }
            }
        }
        __syncthreads();
    }
    if (insideScreen) packed[py * width + px] = best;  // one write per pixel, no clear needed
}

}  // namespace

struct GpuRasterizer::Impl {
    int width = 0, height = 0, pixelCount = 0;
    int tilesX = 0, tilesY = 0, tileCount = 0;
    int triangleCount = 0, triangleCapacity = 0;
    uint64_t tileListCapacity = 0, tileListEntries = 0;

    ScreenTriangle* triangles = nullptr;
    uint32_t* colors = nullptr;
    unsigned int* depthBuffer = nullptr;
    unsigned int* triangleIds = nullptr;
    unsigned long long* packed = nullptr;
    uint32_t* image = nullptr;
    unsigned int* tileCounts = nullptr;
    unsigned int* tileOffsets = nullptr;
    unsigned int* tileCursors = nullptr;
    unsigned int* tileList = nullptr;

    cudaEvent_t start{}, afterClear{}, afterBinning{}, afterRaster{}, afterResolve{};
};

GpuRasterizer::GpuRasterizer(int width, int height) : impl(new Impl) {
    Impl& s = *impl;
    s.width = width;
    s.height = height;
    s.pixelCount = width * height;
    s.tilesX = (width + TILE_SIZE - 1) / TILE_SIZE;
    s.tilesY = (height + TILE_SIZE - 1) / TILE_SIZE;
    s.tileCount = s.tilesX * s.tilesY;
    int deviceCount = 0;
    cudaError_t probe = cudaGetDeviceCount(&deviceCount);
    if (probe != cudaSuccess || deviceCount == 0) {
        std::fprintf(stderr,
                     "No usable NVIDIA GPU (%s).\nUpdate the NVIDIA driver, or build the CPU-only version with "
                     "-DZBUFFER_CPU_ONLY=ON.\n",
                     probe != cudaSuccess ? cudaGetErrorString(probe) : "no devices found");
        std::exit(1);
    }
    CUDA_CHECK(cudaSetDevice(0));
    CUDA_CHECK(cudaMalloc(&s.depthBuffer, sizeof(unsigned int) * s.pixelCount));
    CUDA_CHECK(cudaMalloc(&s.triangleIds, sizeof(unsigned int) * s.pixelCount));
    CUDA_CHECK(cudaMalloc(&s.packed, sizeof(unsigned long long) * s.pixelCount));
    CUDA_CHECK(cudaMalloc(&s.image, sizeof(uint32_t) * s.pixelCount));
    CUDA_CHECK(cudaMalloc(&s.tileCounts, sizeof(unsigned int) * s.tileCount));
    CUDA_CHECK(cudaMalloc(&s.tileOffsets, sizeof(unsigned int) * s.tileCount));
    CUDA_CHECK(cudaMalloc(&s.tileCursors, sizeof(unsigned int) * s.tileCount));
    CUDA_CHECK(cudaEventCreate(&s.start));
    CUDA_CHECK(cudaEventCreate(&s.afterClear));
    CUDA_CHECK(cudaEventCreate(&s.afterBinning));
    CUDA_CHECK(cudaEventCreate(&s.afterRaster));
    CUDA_CHECK(cudaEventCreate(&s.afterResolve));
}

GpuRasterizer::~GpuRasterizer() {
    Impl& s = *impl;
    cudaFree(s.triangles); cudaFree(s.colors); cudaFree(s.depthBuffer); cudaFree(s.triangleIds);
    cudaFree(s.packed); cudaFree(s.image); cudaFree(s.tileCounts); cudaFree(s.tileOffsets);
    cudaFree(s.tileCursors); cudaFree(s.tileList);
    cudaEventDestroy(s.start); cudaEventDestroy(s.afterClear); cudaEventDestroy(s.afterBinning);
    cudaEventDestroy(s.afterRaster); cudaEventDestroy(s.afterResolve);
}

static cudaDeviceProp currentDeviceProperties() {
    int device = 0;
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDevice(&device));
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    return properties;
}

std::string GpuRasterizer::deviceName() const {
    return currentDeviceProperties().name;
}

std::string GpuRasterizer::deviceDescription() const {
    const cudaDeviceProp properties = currentDeviceProperties();
    int runtimeVersion = 0, driverVersion = 0;
    cudaRuntimeGetVersion(&runtimeVersion);
    cudaDriverGetVersion(&driverVersion);
    std::ostringstream out;
    out << properties.name << " (compute capability " << properties.major << "." << properties.minor << ", "
        << properties.multiProcessorCount << " streaming multiprocessors, "
        << (properties.totalGlobalMem >> 20) << " MiB, runtime " << runtimeVersion / 1000 << "."
        << (runtimeVersion % 1000) / 10 << ", driver supports " << driverVersion / 1000 << "."
        << (driverVersion % 1000) / 10 << ")";
    return out.str();
}

float GpuRasterizer::uploadScene(const Scene& scene) {
    Impl& s = *impl;
    s.triangleCount = (int)scene.triangles.size();
    if (s.triangleCount > s.triangleCapacity) {
        cudaFree(s.triangles);
        cudaFree(s.colors);
        CUDA_CHECK(cudaMalloc(&s.triangles, sizeof(ScreenTriangle) * s.triangleCount));
        CUDA_CHECK(cudaMalloc(&s.colors, sizeof(uint32_t) * s.triangleCount));
        s.triangleCapacity = s.triangleCount;
    }
    CUDA_CHECK(cudaEventRecord(s.start));
    if (s.triangleCount > 0) {
        CUDA_CHECK(cudaMemcpy(s.triangles, scene.triangles.data(), sizeof(ScreenTriangle) * s.triangleCount,
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(s.colors, scene.colors.data(), sizeof(uint32_t) * s.triangleCount,
                              cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaEventRecord(s.afterResolve));
    CUDA_CHECK(cudaEventSynchronize(s.afterResolve));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s.start, s.afterResolve));
    return ms;
}

GpuFrameTiming GpuRasterizer::render(GpuVersion version) {
    Impl& s = *impl;
    const int triangleBlocks = blocksFor(s.triangleCount, TRIANGLE_BLOCK_THREADS);
    const int pixelBlocks = blocksFor(s.pixelCount, PIXEL_BLOCK_THREADS);
    const bool haveTriangles = s.triangleCount > 0;

    CUDA_CHECK(cudaEventRecord(s.start));
    switch (version) {
        case GpuVersion::V1TwoPass:
            CUDA_CHECK(cudaMemset(s.depthBuffer, 0xFF, sizeof(unsigned int) * s.pixelCount));
            CUDA_CHECK(cudaMemset(s.triangleIds, 0xFF, sizeof(unsigned int) * s.pixelCount));
            break;
        case GpuVersion::V2PackedAtomic:
            CUDA_CHECK(cudaMemset(s.packed, 0xFF, sizeof(unsigned long long) * s.pixelCount));
            break;
        case GpuVersion::V3TileBinning:  // packed needs no clear: every pixel is written once
            CUDA_CHECK(cudaMemset(s.tileCounts, 0, sizeof(unsigned int) * s.tileCount));
            CUDA_CHECK(cudaMemset(s.tileCursors, 0, sizeof(unsigned int) * s.tileCount));
            break;
    }
    CUDA_CHECK(cudaEventRecord(s.afterClear));

    if (version == GpuVersion::V3TileBinning) {
        if (haveTriangles)
            v3CountKernel<<<triangleBlocks, TRIANGLE_BLOCK_THREADS>>>(s.triangles, s.triangleCount, s.tilesX,
                                                                      s.tileCounts);
        thrust::exclusive_scan(thrust::device, s.tileCounts, s.tileCounts + s.tileCount, s.tileOffsets);
        unsigned int lastOffset = 0, lastCount = 0;  // total list size, needed to size the list buffer
        CUDA_CHECK(cudaMemcpy(&lastOffset, s.tileOffsets + s.tileCount - 1, sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(&lastCount, s.tileCounts + s.tileCount - 1, sizeof(unsigned int),
                              cudaMemcpyDeviceToHost));
        s.tileListEntries = (uint64_t)lastOffset + lastCount;
        if (s.tileListEntries > s.tileListCapacity) {  // grows during the warm-up frame only
            cudaFree(s.tileList);
            s.tileListCapacity = s.tileListEntries + s.tileListEntries / 4 + 1024;
            CUDA_CHECK(cudaMalloc(&s.tileList, sizeof(unsigned int) * s.tileListCapacity));
        }
        if (haveTriangles)
            v3ScatterKernel<<<triangleBlocks, TRIANGLE_BLOCK_THREADS>>>(s.triangles, s.triangleCount, s.tilesX,
                                                                        s.tileOffsets, s.tileCursors, s.tileList);
    }
    CUDA_CHECK(cudaEventRecord(s.afterBinning));

    switch (version) {
        case GpuVersion::V1TwoPass:
            if (haveTriangles) {
                v1DepthPassKernel<<<triangleBlocks, TRIANGLE_BLOCK_THREADS>>>(s.triangles, s.triangleCount,
                                                                              s.width, s.depthBuffer);
                v1TrianglePassKernel<<<triangleBlocks, TRIANGLE_BLOCK_THREADS>>>(
                    s.triangles, s.triangleCount, s.width, s.depthBuffer, s.triangleIds);
            }
            break;
        case GpuVersion::V2PackedAtomic:
            if (haveTriangles)
                v2PackedPassKernel<<<triangleBlocks, TRIANGLE_BLOCK_THREADS>>>(s.triangles, s.triangleCount,
                                                                               s.width, s.packed);
            break;
        case GpuVersion::V3TileBinning:
            v3TileRasterKernel<<<s.tileCount, TILE_THREADS>>>(s.triangles, s.tileCursors, s.tileOffsets,
                                                              s.tileList, s.width, s.height, s.tilesX, s.packed);
            break;
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s.afterRaster));

    if (version == GpuVersion::V1TwoPass)
        resolveTriangleIdsKernel<<<pixelBlocks, PIXEL_BLOCK_THREADS>>>(s.triangleIds, s.colors, s.pixelCount,
                                                                        s.image);
    else
        resolvePackedKernel<<<pixelBlocks, PIXEL_BLOCK_THREADS>>>(s.packed, s.colors, s.pixelCount,
                                                                   s.triangleIds, s.image);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(s.afterResolve));
    CUDA_CHECK(cudaEventSynchronize(s.afterResolve));

    GpuFrameTiming timing;
    CUDA_CHECK(cudaEventElapsedTime(&timing.totalMs, s.start, s.afterResolve));
    CUDA_CHECK(cudaEventElapsedTime(&timing.clearMs, s.start, s.afterClear));
    CUDA_CHECK(cudaEventElapsedTime(&timing.binMs, s.afterClear, s.afterBinning));
    CUDA_CHECK(cudaEventElapsedTime(&timing.rasterMs, s.afterBinning, s.afterRaster));
    CUDA_CHECK(cudaEventElapsedTime(&timing.resolveMs, s.afterRaster, s.afterResolve));
    return timing;
}

float GpuRasterizer::download(std::vector<uint32_t>& triangleIds, std::vector<uint32_t>& image) {
    Impl& s = *impl;
    triangleIds.resize(s.pixelCount);
    image.resize(s.pixelCount);
    CUDA_CHECK(cudaEventRecord(s.start));
    CUDA_CHECK(cudaMemcpy(image.data(), s.image, sizeof(uint32_t) * s.pixelCount, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(s.afterResolve));
    CUDA_CHECK(cudaEventSynchronize(s.afterResolve));
    // The triangle index buffer is only needed for the correctness check, so it is not timed.
    CUDA_CHECK(cudaMemcpy(triangleIds.data(), s.triangleIds, sizeof(unsigned int) * s.pixelCount,
                          cudaMemcpyDeviceToHost));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, s.start, s.afterResolve));
    return ms;
}

uint64_t GpuRasterizer::lastTileListEntries() const { return impl->tileListEntries; }
