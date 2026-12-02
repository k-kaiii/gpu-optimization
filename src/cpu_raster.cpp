#include "cpu_raster.h"

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

int openmp_thread_count() {
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
#endif

    return threads;
}

static int64_t chunk_begin(
    int64_t triangle_count,
    int thread,
    int threads
) {
    return triangle_count * thread / threads;
}

void rasterize_cpu_single_thread(
    const Scene& scene,
    std::vector<uint64_t>& packed,
    CpuRasterStats* stats
) {
    const int width = scene.width;
    packed.assign(
        (size_t)scene.width * scene.height,
        EMPTY_PACKED
    );
    uint64_t fragments = 0;

    for (uint32_t id = 0; id < (uint32_t)scene.triangles.size(); ++id) {
        const ScreenTriangle& t = scene.triangles[id];

        for (int y = t.min_y; y <= t.max_y; ++y) {
            uint64_t* row = &packed[(size_t)y * width];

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

                ++fragments;
                uint64_t value = pack_depth_and_triangle(
                    depth,
                    id
                );

                if (value < row[x]) {
                    row[x] = value;
                }
            }
        }
    }

    if (stats) {
        stats->fragments = fragments;
    }
}

void rasterize_cpu_openmp(
    const Scene& scene,
    std::vector<uint64_t>& packed,
    int tile_size
) {
    const int width = scene.width;
    const int height = scene.height;
    const int tiles_x = (width + tile_size - 1) / tile_size;
    const int tiles_y = (height + tile_size - 1) / tile_size;
    packed.assign(
        (size_t)width * height,
        EMPTY_PACKED
    );
    const int tile_count = tiles_x * tiles_y;
    const int64_t triangle_count = (int64_t)scene.triangles.size();
    const int threads = openmp_thread_count();
    std::vector<uint32_t> counts(
        (size_t)threads * tile_count,
        0
    );
    std::vector<uint32_t> tile_start(
        tile_count + 1,
        0
    );
    std::vector<uint32_t> tile_list;

#pragma omp parallel num_threads(threads)
    {
#ifdef _OPENMP
        const int thread = omp_get_thread_num();
#else
        const int thread = 0;
#endif
        uint32_t* my_counts = &counts[(size_t)thread * tile_count];
        const int64_t begin = chunk_begin(
            triangle_count,
            thread,
            threads
        );
        const int64_t end = chunk_begin(
            triangle_count,
            thread + 1,
            threads
        );

        for (int64_t id = begin; id < end; ++id) {
            const ScreenTriangle& t = scene.triangles[id];

            for (int ty = t.min_y / tile_size; ty <= t.max_y / tile_size; ++ty) {
                for (int tx = t.min_x / tile_size; tx <= t.max_x / tile_size; ++tx) {
                    ++my_counts[ty * tiles_x + tx];
                }
            }
        }

#pragma omp barrier
#pragma omp single
        {
            uint32_t running = 0;

            for (int tile = 0; tile < tile_count; ++tile) {
                tile_start[tile] = running;

                for (int k = 0; k < threads; ++k) {
                    uint32_t count = counts[(size_t)k * tile_count + tile];
                    counts[(size_t)k * tile_count + tile] = running;
                    running += count;
                }
            }

            tile_start[tile_count] = running;
            tile_list.resize(running);
        }

        for (int64_t id = begin; id < end; ++id) {
            const ScreenTriangle& t = scene.triangles[id];

            for (int ty = t.min_y / tile_size; ty <= t.max_y / tile_size; ++ty) {
                for (int tx = t.min_x / tile_size; tx <= t.max_x / tile_size; ++tx) {
                    tile_list[my_counts[ty * tiles_x + tx]++] = (uint32_t)id;
                }
            }
        }
    }

#pragma omp parallel for schedule(dynamic, 1)
    for (int tile = 0; tile < tile_count; ++tile) {
        const int tile_x0 = (tile % tiles_x) * tile_size;
        const int tile_y0 = (tile / tiles_x) * tile_size;
        const int tile_x1 = std::min(
            tile_x0 + tile_size,
            width
        ) - 1;
        const int tile_y1 = std::min(
            tile_y0 + tile_size,
            height
        ) - 1;

        for (uint32_t slot = tile_start[tile]; slot < tile_start[tile + 1]; ++slot) {
            const uint32_t id = tile_list[slot];
            const ScreenTriangle& t = scene.triangles[id];
            const int x0 = std::max(
                t.min_x,
                tile_x0
            );
            const int x1 = std::min(
                t.max_x,
                tile_x1
            );
            const int y0 = std::max(
                t.min_y,
                tile_y0
            );
            const int y1 = std::min(
                t.max_y,
                tile_y1
            );

            for (int y = y0; y <= y1; ++y) {
                uint64_t* row = &packed[(size_t)y * width];

                for (int x = x0; x <= x1; ++x) {
                    float depth;

                    if (!sample_triangle(
                        t,
                        x,
                        y,
                        depth
                    )) {
                        continue;
                    }

                    uint64_t value = pack_depth_and_triangle(
                        depth,
                        id
                    );

                    if (value < row[x]) {
                        row[x] = value;
                    }
                }
            }
        }
    }
}

void resolve_packed(
    const std::vector<uint64_t>& packed,
    const std::vector<uint32_t>& colors,
    std::vector<uint32_t>& triangle_ids,
    std::vector<uint32_t>& image,
    bool use_openmp
) {
    triangle_ids.resize(packed.size());
    image.resize(packed.size());
    const int64_t pixel_count = (int64_t)packed.size();

#pragma omp parallel for if (use_openmp)
    for (int64_t i = 0; i < pixel_count; ++i) {
        uint32_t id = (uint32_t)(packed[i] & 0xFFFFFFFFu);
        triangle_ids[i] = id;
        image[i] = id == NO_TRIANGLE ? BACKGROUND_COLOR : colors[id];
    }
}