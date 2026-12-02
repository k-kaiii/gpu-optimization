#include "gpu_raster.h"
#include "raster_common.h"

#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace {

constexpr int TRIANGLE_BLOCK_THREADS = 128;
constexpr int PIXEL_BLOCK_THREADS = 256;
constexpr int TILE_SIZE = 16;
constexpr int TILE_THREADS = TILE_SIZE * TILE_SIZE;
constexpr int TILE_BATCH = TILE_THREADS;

void check_cuda(const char* message) {
    cudaError_t error = cudaGetLastError();

    if (error != cudaSuccess) {
        printf(
            "Error after %s with a message %s\n",
            message,
            cudaGetErrorString(error)
        );
        exit(EXIT_FAILURE);
    }
}

int blocks_for(
    int64_t items,
    int threads
) {
    return (int)((items + threads - 1) / threads);
}

__global__ void v1_depth_pass_kernel(
    const ScreenTriangle* triangles,
    int triangle_count,
    int width,
    unsigned int* depth_buffer
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= triangle_count) {
        return;
    }

    const ScreenTriangle t = triangles[id];

    for (int y = t.min_y; y <= t.max_y; ++y) {
        for (int x = t.min_x; x <= t.max_x; ++x) {
            float depth;

            if (sample_triangle(
                t,
                x,
                y,
                depth
            )) {
                atomicMin(
                    &depth_buffer[y * width + x],
                    float_bits(depth)
                );
            }
        }
    }
}

__global__ void v1_triangle_pass_kernel(
    const ScreenTriangle* triangles,
    int triangle_count,
    int width,
    const unsigned int* depth_buffer,
    unsigned int* triangle_ids
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= triangle_count) {
        return;
    }

    const ScreenTriangle t = triangles[id];

    for (int y = t.min_y; y <= t.max_y; ++y) {
        for (int x = t.min_x; x <= t.max_x; ++x) {
            float depth;

            if (!sample_triangle(
                t,
                x,
                y,
                depth
            )) {
                continue;
            }

            int pixel = y * width + x;

            if (float_bits(depth) == depth_buffer[pixel]) {
                atomicMin(
                    &triangle_ids[pixel],
                    (unsigned int)id
                );
            }
        }
    }
}

__global__ void resolve_triangle_ids_kernel(
    const unsigned int* triangle_ids,
    const uint32_t* colors,
    int pixel_count,
    uint32_t* image
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= pixel_count) {
        return;
    }

    unsigned int id = triangle_ids[i];
    image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
}

__global__ void v2_packed_pass_kernel(
    const ScreenTriangle* triangles,
    int triangle_count,
    int width,
    unsigned long long* packed
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= triangle_count) {
        return;
    }

    const ScreenTriangle t = triangles[id];

    for (int y = t.min_y; y <= t.max_y; ++y) {
        for (int x = t.min_x; x <= t.max_x; ++x) {
            float depth;

            if (sample_triangle(
                t,
                x,
                y,
                depth
            )) {
                atomicMin(
                    &packed[y * width + x],
                    (unsigned long long)pack_depth_and_triangle(
                        depth,
                        (uint32_t)id
                    )
                );
            }
        }
    }
}

__global__ void resolve_packed_kernel(
    const unsigned long long* packed,
    const uint32_t* colors,
    int pixel_count,
    unsigned int* triangle_ids,
    uint32_t* image
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= pixel_count) {
        return;
    }

    unsigned int id = (unsigned int)(packed[i] & 0xFFFFFFFFull);
    triangle_ids[i] = id;
    image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
}

__global__ void v3_count_kernel(
    const ScreenTriangle* triangles,
    int triangle_count,
    int tiles_x,
    unsigned int* tile_counts
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= triangle_count) {
        return;
    }

    const ScreenTriangle t = triangles[id];

    for (int ty = t.min_y / TILE_SIZE; ty <= t.max_y / TILE_SIZE; ++ty) {
        for (int tx = t.min_x / TILE_SIZE; tx <= t.max_x / TILE_SIZE; ++tx) {
            atomicAdd(
                &tile_counts[ty * tiles_x + tx],
                1u
            );
        }
    }
}

__global__ void v3_scatter_kernel(
    const ScreenTriangle* triangles,
    int triangle_count,
    int tiles_x,
    const unsigned int* tile_offsets,
    unsigned int* tile_cursors,
    unsigned int* tile_list
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;

    if (id >= triangle_count) {
        return;
    }

    const ScreenTriangle t = triangles[id];

    for (int ty = t.min_y / TILE_SIZE; ty <= t.max_y / TILE_SIZE; ++ty) {
        for (int tx = t.min_x / TILE_SIZE; tx <= t.max_x / TILE_SIZE; ++tx) {
            int tile = ty * tiles_x + tx;
            unsigned int slot = atomicAdd(
                &tile_cursors[tile],
                1u
            );
            tile_list[tile_offsets[tile] + slot] = (unsigned int)id;
        }
    }
}

__global__ void __launch_bounds__(TILE_THREADS) v3_tile_raster_kernel(
    const ScreenTriangle* triangles,
    const unsigned int* tile_counts,
    const unsigned int* tile_offsets,
    const unsigned int* tile_list,
    int width,
    int height,
    int tiles_x,
    unsigned long long* packed
) {
    __shared__ ScreenTriangle batch[TILE_BATCH];
    __shared__ unsigned int batch_ids[TILE_BATCH];
    const int tile = blockIdx.x;
    const int px = (tile % tiles_x) * TILE_SIZE + (threadIdx.x % TILE_SIZE);
    const int py = (tile / tiles_x) * TILE_SIZE + (threadIdx.x / TILE_SIZE);
    const bool inside_screen = px < width && py < height;
    const unsigned int count = tile_counts[tile];
    const unsigned int start = tile_offsets[tile];
    unsigned long long best = EMPTY_PACKED;

    for (unsigned int base = 0; base < count; base += TILE_BATCH) {
        const unsigned int batch_size = min(
            (unsigned int)TILE_BATCH,
            count - base
        );

        if (threadIdx.x < batch_size) {
            unsigned int id = tile_list[start + base + threadIdx.x];
            batch_ids[threadIdx.x] = id;
            batch[threadIdx.x] = triangles[id];
        }

        __syncthreads();

        if (inside_screen) {
            for (unsigned int i = 0; i < batch_size; ++i) {
                float depth;

                if (sample_triangle(
                    batch[i],
                    px,
                    py,
                    depth
                )) {
                    unsigned long long value = pack_depth_and_triangle(
                        depth,
                        batch_ids[i]
                    );

                    if (value < best) {
                        best = value;
                    }
                }
            }
        }

        __syncthreads();
    }

    if (inside_screen) {
        packed[py * width + px] = best;
    }
}

}

struct GpuRasterizer::Impl {
    int width = 0, height = 0, pixel_count = 0;
    int tiles_x = 0, tiles_y = 0, tile_count = 0;
    int triangle_count = 0, triangle_capacity = 0;
    uint64_t tile_list_capacity = 0, tile_list_entries = 0;
    ScreenTriangle* triangles = nullptr;
    uint32_t* colors = nullptr;
    unsigned int* depth_buffer = nullptr;
    unsigned int* triangle_ids = nullptr;
    unsigned long long* packed = nullptr;
    uint32_t* image = nullptr;
    unsigned int* tile_counts = nullptr;
    unsigned int* tile_offsets = nullptr;
    unsigned int* tile_cursors = nullptr;
    unsigned int* tile_list = nullptr;
    cudaEvent_t start{}, after_binning{}, after_raster{}, after_resolve{};
};

GpuRasterizer::GpuRasterizer(
    int width,
    int height
) : impl(new Impl) {
    Impl& s = *impl;
    s.width = width;
    s.height = height;
    s.pixel_count = width * height;
    s.tiles_x = (width + TILE_SIZE - 1) / TILE_SIZE;
    s.tiles_y = (height + TILE_SIZE - 1) / TILE_SIZE;
    s.tile_count = s.tiles_x * s.tiles_y;
    int device_count = 0;
    cudaError_t probe = cudaGetDeviceCount(&device_count);

    if (probe != cudaSuccess || device_count == 0) {
        printf(
            "Error after looking for a GPU with a message %s, update the NVIDIA driver or build the CPU-only version with -DZBUFFER_CPU_ONLY=ON\n",
            probe != cudaSuccess ? cudaGetErrorString(probe) : "no devices found"
        );
        exit(EXIT_FAILURE);
    }

    cudaSetDevice(0);
    check_cuda("Device selection 1");
    cudaMalloc(
        &s.depth_buffer,
        sizeof(unsigned int) * s.pixel_count
    );
    check_cuda("Allocation 1");
    cudaMalloc(
        &s.triangle_ids,
        sizeof(unsigned int) * s.pixel_count
    );
    check_cuda("Allocation 2");
    cudaMalloc(
        &s.packed,
        sizeof(unsigned long long) * s.pixel_count
    );
    check_cuda("Allocation 3");
    cudaMalloc(
        &s.image,
        sizeof(uint32_t) * s.pixel_count
    );
    check_cuda("Allocation 4");
    cudaMalloc(
        &s.tile_counts,
        sizeof(unsigned int) * s.tile_count
    );
    check_cuda("Allocation 5");
    cudaMalloc(
        &s.tile_offsets,
        sizeof(unsigned int) * s.tile_count
    );
    check_cuda("Allocation 6");
    cudaMalloc(
        &s.tile_cursors,
        sizeof(unsigned int) * s.tile_count
    );
    check_cuda("Allocation 7");
    cudaEventCreate(&s.start);
    check_cuda("Event 1");
    cudaEventCreate(&s.after_binning);
    check_cuda("Event 2");
    cudaEventCreate(&s.after_raster);
    check_cuda("Event 3");
    cudaEventCreate(&s.after_resolve);
    check_cuda("Event 4");
}

GpuRasterizer::~GpuRasterizer() {
    Impl& s = *impl;
    cudaFree(s.triangles);
    check_cuda("Free 1");
    cudaFree(s.colors);
    check_cuda("Free 2");
    cudaFree(s.depth_buffer);
    check_cuda("Free 3");
    cudaFree(s.triangle_ids);
    check_cuda("Free 4");
    cudaFree(s.packed);
    check_cuda("Free 5");
    cudaFree(s.image);
    check_cuda("Free 6");
    cudaFree(s.tile_counts);
    check_cuda("Free 7");
    cudaFree(s.tile_offsets);
    check_cuda("Free 8");
    cudaFree(s.tile_cursors);
    check_cuda("Free 9");
    cudaFree(s.tile_list);
    check_cuda("Free 10");
    cudaEventDestroy(s.start);
    check_cuda("Destroy 1");
    cudaEventDestroy(s.after_binning);
    check_cuda("Destroy 2");
    cudaEventDestroy(s.after_raster);
    check_cuda("Destroy 3");
    cudaEventDestroy(s.after_resolve);
    check_cuda("Destroy 4");
}

std::string GpuRasterizer::device_description() const {
    int device = 0;
    cudaDeviceProp properties{};
    cudaGetDevice(&device);
    check_cuda("Device query 1");
    cudaGetDeviceProperties(
        &properties,
        device
    );
    check_cuda("Device query 2");
    int runtime_version = 0;
    int driver_version = 0;
    cudaRuntimeGetVersion(&runtime_version);
    check_cuda("Version query 1");
    cudaDriverGetVersion(&driver_version);
    check_cuda("Version query 2");
    char description[512];
    snprintf(
        description,
        sizeof(description),
        "%s (compute capability %d.%d, %d streaming multiprocessors, %zu MiB, runtime %d.%d, driver supports %d.%d)",
        properties.name,
        properties.major,
        properties.minor,
        properties.multiProcessorCount,
        (size_t)(properties.totalGlobalMem >> 20),
        runtime_version / 1000,
        (runtime_version % 1000) / 10,
        driver_version / 1000,
        (driver_version % 1000) / 10
    );

    return description;
}

float GpuRasterizer::upload_scene(const Scene& scene) {
    Impl& s = *impl;
    s.triangle_count = (int)scene.triangles.size();

    if (s.triangle_count > s.triangle_capacity) {
        cudaFree(s.triangles);
        check_cuda("Free 11");
        cudaFree(s.colors);
        check_cuda("Free 12");
        cudaMalloc(
            &s.triangles,
            sizeof(ScreenTriangle) * s.triangle_count
        );
        check_cuda("Allocation 8");
        cudaMalloc(
            &s.colors,
            sizeof(uint32_t) * s.triangle_count
        );
        check_cuda("Allocation 9");
        s.triangle_capacity = s.triangle_count;
    }

    cudaEventRecord(s.start);
    check_cuda("Recording 1");

    if (s.triangle_count > 0) {
        cudaMemcpy(
            s.triangles,
            scene.triangles.data(),
            sizeof(ScreenTriangle) * s.triangle_count,
            cudaMemcpyHostToDevice
        );
        check_cuda("Copy 1");
        cudaMemcpy(
            s.colors,
            scene.colors.data(),
            sizeof(uint32_t) * s.triangle_count,
            cudaMemcpyHostToDevice
        );
        check_cuda("Copy 2");
    }

    cudaEventRecord(s.after_resolve);
    check_cuda("Recording 2");
    cudaEventSynchronize(s.after_resolve);
    check_cuda("Stop 1");
    float ms = 0;
    cudaEventElapsedTime(
        &ms,
        s.start,
        s.after_resolve
    );
    check_cuda("Duration 1");

    return ms;
}

GpuFrameTiming GpuRasterizer::render(
    GpuVersion version,
    uint32_t* device_image
) {
    Impl& s = *impl;
    uint32_t* const image = device_image ? device_image : s.image;
    const int triangle_blocks = blocks_for(
        s.triangle_count,
        TRIANGLE_BLOCK_THREADS
    );
    const int pixel_blocks = blocks_for(
        s.pixel_count,
        PIXEL_BLOCK_THREADS
    );
    const bool have_triangles = s.triangle_count > 0;
    cudaEventRecord(s.start);
    check_cuda("Recording 3");

    if (version == GpuVersion::V3_TILE_BINNING) {
        cudaMemset(
            s.tile_counts,
            0,
            sizeof(unsigned int) * s.tile_count
        );
        check_cuda("Memset 1");
        cudaMemset(
            s.tile_cursors,
            0,
            sizeof(unsigned int) * s.tile_count
        );
        check_cuda("Memset 2");

        if (have_triangles) {
            v3_count_kernel<<<triangle_blocks, TRIANGLE_BLOCK_THREADS>>>(
                s.triangles,
                s.triangle_count,
                s.tiles_x,
                s.tile_counts
            );
            check_cuda("Launching 1");
        }

        thrust::exclusive_scan(
            thrust::device,
            s.tile_counts,
            s.tile_counts + s.tile_count,
            s.tile_offsets
        );
        check_cuda("Scan 1");
        unsigned int last_offset = 0;
        unsigned int last_count = 0;
        cudaMemcpy(
            &last_offset,
            s.tile_offsets + s.tile_count - 1,
            sizeof(unsigned int),
            cudaMemcpyDeviceToHost
        );
        check_cuda("Copy 3");
        cudaMemcpy(
            &last_count,
            s.tile_counts + s.tile_count - 1,
            sizeof(unsigned int),
            cudaMemcpyDeviceToHost
        );
        check_cuda("Copy 4");
        s.tile_list_entries = (uint64_t)last_offset + last_count;

        if (s.tile_list_entries > s.tile_list_capacity) {
            cudaFree(s.tile_list);
            check_cuda("Free 13");
            s.tile_list_capacity = s.tile_list_entries + s.tile_list_entries / 4 + 1024;
            cudaMalloc(
                &s.tile_list,
                sizeof(unsigned int) * s.tile_list_capacity
            );
            check_cuda("Allocation 10");
        }

        if (have_triangles) {
            v3_scatter_kernel<<<triangle_blocks, TRIANGLE_BLOCK_THREADS>>>(
                s.triangles,
                s.triangle_count,
                s.tiles_x,
                s.tile_offsets,
                s.tile_cursors,
                s.tile_list
            );
            check_cuda("Launching 2");
        }
    }

    cudaEventRecord(s.after_binning);
    check_cuda("Recording 4");

    switch (version) {
        case GpuVersion::V1_TWO_PASS:
            cudaMemset(
                s.depth_buffer,
                0xFF,
                sizeof(unsigned int) * s.pixel_count
            );
            check_cuda("Memset 3");
            cudaMemset(
                s.triangle_ids,
                0xFF,
                sizeof(unsigned int) * s.pixel_count
            );
            check_cuda("Memset 4");

            if (have_triangles) {
                v1_depth_pass_kernel<<<triangle_blocks, TRIANGLE_BLOCK_THREADS>>>(
                    s.triangles,
                    s.triangle_count,
                    s.width,
                    s.depth_buffer
                );
                check_cuda("Launching 3");
                v1_triangle_pass_kernel<<<triangle_blocks, TRIANGLE_BLOCK_THREADS>>>(
                    s.triangles,
                    s.triangle_count,
                    s.width,
                    s.depth_buffer,
                    s.triangle_ids
                );
                check_cuda("Launching 4");
            }

            break;
        case GpuVersion::V2_PACKED_ATOMIC:
            cudaMemset(
                s.packed,
                0xFF,
                sizeof(unsigned long long) * s.pixel_count
            );
            check_cuda("Memset 5");

            if (have_triangles) {
                v2_packed_pass_kernel<<<triangle_blocks, TRIANGLE_BLOCK_THREADS>>>(
                    s.triangles,
                    s.triangle_count,
                    s.width,
                    s.packed
                );
                check_cuda("Launching 5");
            }

            break;
        case GpuVersion::V3_TILE_BINNING:
            v3_tile_raster_kernel<<<s.tile_count, TILE_THREADS>>>(
                s.triangles,
                s.tile_cursors,
                s.tile_offsets,
                s.tile_list,
                s.width,
                s.height,
                s.tiles_x,
                s.packed
            );
            check_cuda("Launching 6");
            break;
    }

    cudaEventRecord(s.after_raster);
    check_cuda("Recording 5");

    if (version == GpuVersion::V1_TWO_PASS) {
        resolve_triangle_ids_kernel<<<pixel_blocks, PIXEL_BLOCK_THREADS>>>(
            s.triangle_ids,
            s.colors,
            s.pixel_count,
            image
        );
        check_cuda("Launching 7");
    } else {
        resolve_packed_kernel<<<pixel_blocks, PIXEL_BLOCK_THREADS>>>(
            s.packed,
            s.colors,
            s.pixel_count,
            s.triangle_ids,
            image
        );
        check_cuda("Launching 8");
    }

    cudaEventRecord(s.after_resolve);
    check_cuda("Recording 6");
    cudaEventSynchronize(s.after_resolve);
    check_cuda("Stop 2");
    GpuFrameTiming timing;
    cudaEventElapsedTime(
        &timing.total_ms,
        s.start,
        s.after_resolve
    );
    check_cuda("Duration 2");
    cudaEventElapsedTime(
        &timing.bin_ms,
        s.start,
        s.after_binning
    );
    check_cuda("Duration 3");
    cudaEventElapsedTime(
        &timing.raster_ms,
        s.after_binning,
        s.after_raster
    );
    check_cuda("Duration 4");
    cudaEventElapsedTime(
        &timing.resolve_ms,
        s.after_raster,
        s.after_resolve
    );
    check_cuda("Duration 5");

    return timing;
}

float GpuRasterizer::download(
    std::vector<uint32_t>& triangle_ids,
    std::vector<uint32_t>& image
) {
    Impl& s = *impl;
    triangle_ids.resize(s.pixel_count);
    image.resize(s.pixel_count);
    cudaEventRecord(s.start);
    check_cuda("Recording 7");
    cudaMemcpy(
        image.data(),
        s.image,
        sizeof(uint32_t) * s.pixel_count,
        cudaMemcpyDeviceToHost
    );
    check_cuda("Copy 5");
    cudaEventRecord(s.after_resolve);
    check_cuda("Recording 8");
    cudaEventSynchronize(s.after_resolve);
    check_cuda("Stop 3");
    cudaMemcpy(
        triangle_ids.data(),
        s.triangle_ids,
        sizeof(unsigned int) * s.pixel_count,
        cudaMemcpyDeviceToHost
    );
    check_cuda("Copy 6");
    float ms = 0;
    cudaEventElapsedTime(
        &ms,
        s.start,
        s.after_resolve
    );
    check_cuda("Duration 6");

    return ms;
}

uint64_t GpuRasterizer::last_tile_list_entries() const {
    return impl->tile_list_entries;
}