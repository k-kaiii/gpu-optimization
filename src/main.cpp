#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "cpu_raster.h"
#include "scene.h"
#ifndef ZBUFFER_CPU_ONLY
#include "gpu_raster.h"
#endif
#ifdef ZBUFFER_WINDOW
#include "display.h"
#endif

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif

namespace {

struct Options {
    std::string scene = "sphere";
    std::string mesh_path;
    int triangles = 70000;
    int cubes_per_side = 5;
    int layers = 16;
    int width = 1280, height = 720;
    int gpu_iterations = 20;
    int cpu_iterations = 3;
    int cpu_tile_size = 32;
    float yaw = 30.0f, pitch = 20.0f;
    bool yaw_set = false;
    bool cull = true;
    bool skip_cpu_single = false;
    bool window = false;
    int window_version = 2;
    bool window_spin = true;
    std::string output_directory = "output";
    std::string csv_path = "results.csv";
};

struct ResultRow {
    std::string implementation;
    double frame_ms = 0, bin_ms = 0, raster_ms = 0, resolve_ms = 0;
    uint64_t mismatches = 0;
    bool checked = false;
};

#ifndef ZBUFFER_CPU_ONLY
struct GpuVariant {
    GpuVersion version;
    const char* name;
    const char* file;
};
#endif

void print_usage() {
    printf(
        "Usage: zbuffer_bench [options]\n"
        "  --scene cubes|sphere|layers|mesh   scene to render (default sphere)\n"
        "  --mesh PATH          .obj or ASCII .ply file, implies --scene mesh (Stanford bunny / dragon)\n"
        "  --tris N             sphere: approximate triangle count (default 70000)\n"
        "  --cubes N            cubes: N x N x N interpenetrating cubes (default 5 -> 1500 triangles)\n"
        "  --layers N           layers: N full-screen quads, back to front (default 16)\n"
        "  --res WxH            resolution (default 1280x720)\n"
        "  --iters N            timed GPU frames after warm-up, median reported (default 20)\n"
        "  --cpu-iters N        timed CPU frames, median reported (default 3)\n"
        "  --cpu-tile N         OpenMP tile size in pixels (default 32)\n"
        "  --yaw DEG --pitch DEG  model rotation (layers default to 0 0)\n"
        "  --no-cull            keep back faces\n"
        "  --skip-cpu-single    reference = OpenMP (for huge runs; OpenMP is checked equal to single anyway)\n"
        "  --out DIR            image output directory (default output)\n"
        "  --csv PATH           CSV file to append to (default results.csv, empty string disables)\n"
        "  --window             live view instead of the benchmark (build with -DZBUFFER_WINDOW=ON)\n"
        "  --version 1|2|3      --window: GPU version to start with (default 2; keys 1/2/3 switch)\n"
        "  --no-spin            --window: start with the rotation paused (Space toggles)\n"
    );
}

std::string next_value(
    int argc,
    char** argv,
    int& i
) {
    if (i + 1 >= argc) {
        printf(
            "Error after reading %s with a message it needs a value\n",
            argv[i]
        );
        exit(2);
    }

    ++i;

    return argv[i];
}

bool parse_options(
    int argc,
    char** argv,
    Options& o
) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];

        if (a == "--scene") {
            o.scene = next_value(
                argc,
                argv,
                i
            );
        } else if (a == "--mesh") {
            o.mesh_path = next_value(
                argc,
                argv,
                i
            );
            o.scene = "mesh";
        } else if (a == "--tris") {
            o.triangles = std::stoi(next_value(
                argc,
                argv,
                i
            ));
        } else if (a == "--cubes") {
            o.cubes_per_side = std::stoi(next_value(
                argc,
                argv,
                i
            ));
        } else if (a == "--layers") {
            o.layers = std::stoi(next_value(
                argc,
                argv,
                i
            ));
        } else if (a == "--res") {
            std::string r = next_value(
                argc,
                argv,
                i
            );
            size_t x = r.find('x');

            if (x == std::string::npos) {
                return false;
            }

            o.width = std::stoi(r.substr(
                0,
                x
            ));
            o.height = std::stoi(r.substr(x + 1));
        } else if (a == "--iters") {
            o.gpu_iterations = std::max(
                1,
                std::stoi(next_value(
                    argc,
                    argv,
                    i
                ))
            );
        } else if (a == "--cpu-iters") {
            o.cpu_iterations = std::max(
                1,
                std::stoi(next_value(
                    argc,
                    argv,
                    i
                ))
            );
        } else if (a == "--cpu-tile") {
            o.cpu_tile_size = std::max(
                4,
                std::stoi(next_value(
                    argc,
                    argv,
                    i
                ))
            );
        } else if (a == "--yaw") {
            o.yaw = std::stof(next_value(
                argc,
                argv,
                i
            ));
            o.yaw_set = true;
        } else if (a == "--pitch") {
            o.pitch = std::stof(next_value(
                argc,
                argv,
                i
            ));
            o.yaw_set = true;
        } else if (a == "--no-cull") {
            o.cull = false;
        } else if (a == "--skip-cpu-single") {
            o.skip_cpu_single = true;
        } else if (a == "--out") {
            o.output_directory = next_value(
                argc,
                argv,
                i
            );
        } else if (a == "--csv") {
            o.csv_path = next_value(
                argc,
                argv,
                i
            );
        } else if (a == "--window") {
            o.window = true;
        } else if (a == "--version") {
            o.window_version = std::stoi(next_value(
                argc,
                argv,
                i
            ));

            if (o.window_version < 1 || o.window_version > 3) {
                printf("Error after reading --version with a message it must be 1, 2 or 3\n");

                return false;
            }
        } else if (a == "--no-spin") {
            o.window_spin = false;
        } else if (a == "--help" || a == "-h") {
            print_usage();
            exit(0);
        } else {
            printf(
                "Error after reading the options with a message unknown option %s\n",
                a.c_str()
            );

            return false;
        }
    }

    if (o.scene == "layers" && !o.yaw_set) {
        o.yaw = 0.0f;
        o.pitch = 0.0f;
    }

    return o.width > 0 && o.height > 0;
}

std::string cpu_brand_string() {
    char brand[49] = {0};
#if defined(_MSC_VER)
    int registers[4];
    __cpuid(
        registers,
        0x80000000
    );

    if ((unsigned)registers[0] >= 0x80000004u) {
        for (int i = 0; i < 3; ++i) {
            __cpuid(
                reinterpret_cast<int*>(brand + 16 * i),
                0x80000002 + i
            );
        }
    }

#elif defined(__x86_64__) || defined(__i386__)
    unsigned int r[4];

    if (__get_cpuid(
        0x80000000,
        &r[0],
        &r[1],
        &r[2],
        &r[3]
    ) && r[0] >= 0x80000004u) {
        for (unsigned int i = 0; i < 3; ++i) {
            __get_cpuid(
                0x80000002 + i,
                &r[0],
                &r[1],
                &r[2],
                &r[3]
            );
            memcpy(
                brand + 16 * i,
                r,
                16
            );
        }
    }

#endif
    std::string s = brand;
    s.erase(
        0,
        s.find_first_not_of(' ')
    );

    return s.empty() ? "unknown CPU" : s;
}

double median_of(std::vector<double> values) {
    std::sort(
        values.begin(),
        values.end()
    );
    size_t n = values.size();

    return n % 2 ? values[n / 2] : 0.5 * (values[n / 2 - 1] + values[n / 2]);
}

double milliseconds_between(
    std::chrono::steady_clock::time_point start,
    std::chrono::steady_clock::time_point stop
) {
    return std::chrono::duration<double, std::milli>(stop - start).count();
}

uint64_t count_mismatches(
    const std::vector<uint32_t>& a,
    const std::vector<uint32_t>& b
) {
    uint64_t mismatches = 0;

    for (size_t i = 0; i < a.size(); ++i) {
        mismatches += a[i] != b[i];
    }

    return mismatches;
}

void put32(
    unsigned char* header,
    int offset,
    uint32_t value
) {
    for (int k = 0; k < 4; ++k) {
        header[offset + k] = (value >> (8 * k)) & 0xFF;
    }
}

void write_bmp(
    const std::string& path,
    const std::vector<uint32_t>& rgba,
    int width,
    int height
) {
    const int row_bytes = (width * 3 + 3) & ~3;
    const uint32_t data_size = (uint32_t)row_bytes * height;
    const uint32_t file_size = 54 + data_size;
    unsigned char header[54] = {
        'B',
        'M'
    };
    put32(
        header,
        2,
        file_size
    );
    put32(
        header,
        10,
        54
    );
    put32(
        header,
        14,
        40
    );
    put32(
        header,
        18,
        (uint32_t)width
    );
    put32(
        header,
        22,
        (uint32_t)height
    );
    header[26] = 1;
    header[28] = 24;
    put32(
        header,
        34,
        data_size
    );
    std::ofstream out(
        path,
        std::ios::binary
    );

    if (!out) {
        printf(
            "Error after opening %s with a message the image could not be created\n",
            path.c_str()
        );
        exit(EXIT_FAILURE);
    }

    out.write(
        reinterpret_cast<char*>(header),
        54
    );
    std::vector<unsigned char> row(
        row_bytes,
        0
    );

    for (int y = height - 1; y >= 0; --y) {
        for (int x = 0; x < width; ++x) {
            uint32_t c = rgba[(size_t)y * width + x];
            row[x * 3 + 0] = (c >> 16) & 0xFF;
            row[x * 3 + 1] = (c >> 8) & 0xFF;
            row[x * 3 + 2] = c & 0xFF;
        }

        out.write(
            reinterpret_cast<char*>(row.data()),
            row_bytes
        );
    }
}

std::vector<uint32_t> make_difference_image(
    const std::vector<uint32_t>& reference_image,
    const std::vector<uint32_t>& reference_ids,
    const std::vector<uint32_t>& test_ids
) {
    std::vector<uint32_t> out(reference_image.size());

    for (size_t i = 0; i < out.size(); ++i) {
        if (reference_ids[i] != test_ids[i]) {
            out[i] = 0xFF0000FFu;
            continue;
        }

        uint32_t c = reference_image[i];
        uint32_t gray = (((c & 0xFF) + ((c >> 8) & 0xFF) + ((c >> 16) & 0xFF)) / 3) / 3;
        out[i] = gray | (gray << 8) | (gray << 16) | 0xFF000000u;
    }

    return out;
}

}

int main(
    int argc,
    char** argv
) {
    Options o;

    if (!parse_options(
        argc,
        argv,
        o
    )) {
        print_usage();

        return 2;
    }

    Mesh mesh;
    std::string scene_label;

    if (o.scene == "cubes") {
        mesh = make_cube_grid(
            o.cubes_per_side,
            12345u
        );
        normalize_mesh(mesh);
        scene_label = "cubes" + std::to_string(o.cubes_per_side);
    } else if (o.scene == "sphere") {
        mesh = make_bumpy_sphere(o.triangles);
        normalize_mesh(mesh);
        scene_label = "sphere" + std::to_string(mesh.indices.size() / 3);
    } else if (o.scene == "layers") {
        mesh = make_layer_stack(o.layers);
        scene_label = "layers" + std::to_string(o.layers);
    } else if (o.scene == "mesh") {
        std::string error;

        if (!load_mesh_file(
            o.mesh_path,
            mesh,
            error
        )) {
            printf(
                "Error after loading %s with a message %s\n",
                o.mesh_path.c_str(),
                error.c_str()
            );

            return 1;
        }

        normalize_mesh(mesh);
        scene_label = std::filesystem::path(o.mesh_path).stem().string();
    } else {
        printf(
            "Error after reading --scene with a message unknown scene %s\n",
            o.scene.c_str()
        );

        return 2;
    }

    if (o.window) {
#ifdef ZBUFFER_WINDOW
        DisplayOptions display;
        display.width = o.width;
        display.height = o.height;
        display.yaw_degrees = o.yaw;
        display.pitch_degrees = o.pitch;
        display.cull_back_faces = o.cull;
        display.spin = o.window_spin;
        display.version = static_cast<GpuVersion>(o.window_version);
        display.scene_label = scene_label;
        printf("=== Z-buffer live view ===\n");
        printf(
            "CPU          : %s, %d OpenMP threads\n",
            cpu_brand_string().c_str(),
            openmp_thread_count()
        );

        return run_display_window(
            mesh,
            display
        );
#else
        printf("Error after reading --window with a message this build has no window, configure with -DZBUFFER_WINDOW=ON\n");

        return 2;
#endif
    }

    CameraSettings camera;
    camera.yaw_degrees = o.yaw;
    camera.pitch_degrees = o.pitch;
    camera.cull_back_faces = o.cull;
    Scene scene = build_screen_triangles(
        mesh,
        o.width,
        o.height,
        camera
    );
    const std::string resolution_label = std::to_string(o.width) + "x" + std::to_string(o.height);
    printf("=== Z-buffer rasterization benchmark ===\n");
    printf(
        "CPU          : %s, %d OpenMP threads\n",
        cpu_brand_string().c_str(),
        openmp_thread_count()
    );
#ifndef ZBUFFER_CPU_ONLY
    GpuRasterizer gpu(
        o.width,
        o.height
    );
    printf(
        "GPU          : %s\n",
        gpu.device_description().c_str()
    );
#else
    printf("GPU          : skipped, built with ZBUFFER_CPU_ONLY\n");
#endif
    printf(
        "Scene        : %s at %s\n",
        scene_label.c_str(),
        resolution_label.c_str()
    );
    printf(
        "Triangles    : %zu input, %zu rasterized\n",
        scene.input_triangles,
        scene.triangles.size()
    );
    printf(
        "Rejected     : %zu back faces culled, %zu clipped, %zu off-screen or degenerate\n",
        scene.culled_back_faces,
        scene.rejected_clipping,
        scene.rejected_offscreen_or_degenerate
    );
    std::filesystem::create_directories(o.output_directory);
    const std::string prefix = (std::filesystem::path(o.output_directory) / (scene_label + "_" + resolution_label)).string();
    std::vector<ResultRow> rows;
    std::vector<uint64_t> packed;
    std::vector<uint32_t> reference_ids, reference_image, test_ids, test_image;
    CpuRasterStats stats;
    double cpu_single_ms = 0;

    if (!o.skip_cpu_single) {
        std::vector<double> samples;

        for (int i = 0; i < o.cpu_iterations; ++i) {
            auto start = std::chrono::steady_clock::now();
            rasterize_cpu_single_thread(
                scene,
                packed,
                &stats
            );
            resolve_packed(
                packed,
                scene.colors,
                reference_ids,
                reference_image,
                false
            );
            auto stop = std::chrono::steady_clock::now();
            samples.push_back(milliseconds_between(
                start,
                stop
            ));
        }

        cpu_single_ms = median_of(samples);
        rows.push_back({
            "cpu_single_thread",
            cpu_single_ms,
            0,
            0,
            0,
            0,
            false
        });
    }

    std::vector<double> openmp_samples;

    for (int i = 0; i < o.cpu_iterations; ++i) {
        auto start = std::chrono::steady_clock::now();
        rasterize_cpu_openmp(
            scene,
            packed,
            o.cpu_tile_size
        );
        resolve_packed(
            packed,
            scene.colors,
            test_ids,
            test_image,
            true
        );
        auto stop = std::chrono::steady_clock::now();
        openmp_samples.push_back(milliseconds_between(
            start,
            stop
        ));
    }

    double cpu_openmp_ms = median_of(openmp_samples);

    if (o.skip_cpu_single) {
        reference_ids = test_ids;
        reference_image = test_image;
        rows.push_back({
            "cpu_openmp",
            cpu_openmp_ms,
            0,
            0,
            0,
            0,
            false
        });
    } else {
        rows.push_back({
            "cpu_openmp",
            cpu_openmp_ms,
            0,
            0,
            0,
            count_mismatches(
                reference_ids,
                test_ids
            ),
            true
        });
    }

    write_bmp(
        prefix + "_cpu.bmp",
        reference_image,
        o.width,
        o.height
    );
    uint64_t covered_pixels = 0;

    for (uint32_t id : reference_ids) {
        covered_pixels += id != NO_TRIANGLE;
    }

    if (!o.skip_cpu_single) {
        printf(
            "Fragments    : %llu over %llu covered pixels, average depth complexity %.2f\n",
            (unsigned long long)stats.fragments,
            (unsigned long long)covered_pixels,
            covered_pixels ? (double)stats.fragments / covered_pixels : 0.0
        );
    }

    double upload_ms = 0;
    double download_ms = 0;
    uint64_t tile_list_entries = 0;
#ifndef ZBUFFER_CPU_ONLY
    upload_ms = gpu.upload_scene(scene);
    const GpuVariant variants[] = {
        {
            GpuVersion::V1_TWO_PASS,
            "gpu_v1_two_pass",
            "_v1.bmp"
        },
        {
            GpuVersion::V2_PACKED_ATOMIC,
            "gpu_v2_packed_atomic",
            "_v2.bmp"
        },
        {
            GpuVersion::V3_TILE_BINNING,
            "gpu_v3_tile_binning",
            "_v3.bmp"
        }
    };

    for (const auto& v : variants) {
        for (int i = 0; i < 3; ++i) {
            gpu.render(v.version);
        }

        std::vector<double> total, bin, raster, resolve;

        for (int i = 0; i < o.gpu_iterations; ++i) {
            GpuFrameTiming t = gpu.render(v.version);
            total.push_back(t.total_ms);
            bin.push_back(t.bin_ms);
            raster.push_back(t.raster_ms);
            resolve.push_back(t.resolve_ms);
        }

        download_ms = gpu.download(
            test_ids,
            test_image
        );

        if (v.version == GpuVersion::V3_TILE_BINNING) {
            tile_list_entries = gpu.last_tile_list_entries();
        }

        ResultRow row{
            v.name,
            median_of(total),
            median_of(bin),
            median_of(raster),
            median_of(resolve),
            count_mismatches(
                reference_ids,
                test_ids
            ),
            true
        };
        rows.push_back(row);
        write_bmp(
            prefix + v.file,
            test_image,
            o.width,
            o.height
        );

        if (row.mismatches) {
            write_bmp(
                prefix + "_diff" + std::string(v.file),
                make_difference_image(
                    reference_image,
                    reference_ids,
                    test_ids
                ),
                o.width,
                o.height
            );
        }
    }

#endif
    const double single_baseline = o.skip_cpu_single ? 0.0 : cpu_single_ms;
    printf("\n=== Summary ===\n");
    printf(
        "%-22s %10s %9s %9s %9s %12s %12s %11s\n",
        "implementation",
        "frame ms",
        "bin ms",
        "raster",
        "resolve",
        "vs single",
        "vs OpenMP",
        "mismatches"
    );

    for (const auto& r : rows) {
        char vs_single[32] = "-";
        char vs_openmp[32] = "-";
        char mismatch[32] = "reference";

        if (single_baseline > 0) {
            snprintf(
                vs_single,
                sizeof(vs_single),
                "%.1fx",
                single_baseline / r.frame_ms
            );
        }

        snprintf(
            vs_openmp,
            sizeof(vs_openmp),
            "%.1fx",
            cpu_openmp_ms / r.frame_ms
        );

        if (r.checked) {
            snprintf(
                mismatch,
                sizeof(mismatch),
                "%llu",
                (unsigned long long)r.mismatches
            );
        }

        printf(
            "%-22s %10.3f %9.3f %9.3f %9.3f %12s %12s %11s\n",
            r.implementation.c_str(),
            r.frame_ms,
            r.bin_ms,
            r.raster_ms,
            r.resolve_ms,
            vs_single,
            vs_openmp,
            mismatch
        );
    }

#ifndef ZBUFFER_CPU_ONLY
    printf(
        "upload triangles      : %.3f ms, not in frame time\n",
        upload_ms
    );
    printf(
        "download image        : %.3f ms, not in frame time\n",
        download_ms
    );
    printf(
        "v3 tile list entries  : %llu (%.2f tiles per triangle)\n",
        (unsigned long long)tile_list_entries,
        scene.triangles.empty() ? 0.0 : (double)tile_list_entries / scene.triangles.size()
    );
#endif
    bool all_match = true;

    for (const auto& r : rows) {
        all_match = all_match && (!r.checked || r.mismatches == 0);
    }

    printf(
        "images                : %s_*.bmp\n",
        prefix.c_str()
    );
    printf(
        "result                : %s\n",
        all_match ? "PASS, every implementation matches the CPU reference exactly" : "FAIL, see the _diff_*.bmp images (red = wrong pixel)"
    );

    if (!o.csv_path.empty()) {
        bool write_header = !std::filesystem::exists(o.csv_path) || std::filesystem::file_size(o.csv_path) == 0;
        std::ofstream csv(
            o.csv_path,
            std::ios::app
        );

        if (write_header) {
            csv << "scene,input_triangles,rasterized_triangles,width,height,fragments,implementation,frame_ms,bin_ms,"
                   "raster_ms,resolve_ms,speedup_vs_cpu_single,speedup_vs_cpu_openmp,mismatched_pixels,upload_ms,download_ms\n";
        }

        for (const auto& r : rows) {
            csv << scene_label << ','
                << scene.input_triangles << ','
                << scene.triangles.size() << ','
                << o.width << ','
                << o.height << ','
                << stats.fragments << ','
                << r.implementation << ','
                << r.frame_ms << ','
                << r.bin_ms << ','
                << r.raster_ms << ','
                << r.resolve_ms << ','
                << (single_baseline > 0 ? single_baseline / r.frame_ms : 0.0) << ','
                << cpu_openmp_ms / r.frame_ms << ','
                << (r.checked ? std::to_string(r.mismatches) : "") << ','
                << upload_ms << ','
                << download_ms << '\n';
        }

        csv.close();

        if (!csv) {
            printf(
                "Error after writing %s with a message the file could not be written, close any program that has it open\n",
                o.csv_path.c_str()
            );

            return 1;
        }
    }

    return all_match ? 0 : 1;
}