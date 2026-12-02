#include "scene.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace {

constexpr float PI = 3.14159265358979323846f;

Vector3 subtract(
    Vector3 a,
    Vector3 b
) {
    return {
        a.x - b.x,
        a.y - b.y,
        a.z - b.z
    };
}

Vector3 cross(
    Vector3 a,
    Vector3 b
) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

float dot(
    Vector3 a,
    Vector3 b
) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vector3 normalize(Vector3 v) {
    float length = std::sqrt(dot(
        v,
        v
    ));

    if (length <= 0.0f) {
        return {
            0.0f,
            0.0f,
            0.0f
        };
    }

    return {
        v.x / length,
        v.y / length,
        v.z / length
    };
}

uint32_t color_channel(float c) {
    return (uint32_t)std::lround(std::clamp(
        c,
        0.0f,
        1.0f
    ) * 255.0f);
}

uint32_t pack_color(
    float r,
    float g,
    float b
) {
    return color_channel(r) | (color_channel(g) << 8) | (color_channel(b) << 16) | 0xFF000000u;
}

void unpack_color(
    uint32_t color,
    float& r,
    float& g,
    float& b
) {
    r = (color & 0xFF) / 255.0f;
    g = ((color >> 8) & 0xFF) / 255.0f;
    b = ((color >> 16) & 0xFF) / 255.0f;
}

uint32_t hue_color(
    float hue,
    float saturation = 0.65f,
    float value = 0.95f
) {
    hue = hue - std::floor(hue);
    float h = hue * 6.0f;
    int sector = (int)h;
    float f = h - sector;
    float p = value * (1.0f - saturation);
    float q = value * (1.0f - saturation * f);
    float t = value * (1.0f - saturation * (1.0f - f));
    float red, green, blue;

    switch (sector % 6) {
        case 0:
            red = value;
            green = t;
            blue = p;
            break;
        case 1:
            red = q;
            green = value;
            blue = p;
            break;
        case 2:
            red = p;
            green = value;
            blue = t;
            break;
        case 3:
            red = p;
            green = q;
            blue = value;
            break;
        case 4:
            red = t;
            green = p;
            blue = value;
            break;
        default:
            red = value;
            green = p;
            blue = q;
            break;
    }

    return pack_color(
        red,
        green,
        blue
    );
}

struct Random {
    uint32_t state;
    float next() {
        state = state * 1664525u + 1013904223u;

        return (state >> 8) * (1.0f / 16777216.0f);
    }
};

Vector3 rotate_yaw_pitch(
    Vector3 p,
    float yaw_radians,
    float pitch_radians
) {
    float cy = std::cos(yaw_radians);
    float sy = std::sin(yaw_radians);
    Vector3 r = {
        cy * p.x + sy * p.z,
        p.y,
        -sy * p.x + cy * p.z
    };
    float cp = std::cos(pitch_radians);
    float sp = std::sin(pitch_radians);

    return {
        r.x,
        cp * r.y - sp * r.z,
        sp * r.y + cp * r.z
    };
}

void add_sphere_triangle(
    Mesh& mesh,
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t top_color,
    uint32_t bottom_color
) {
    Vector3 pa = mesh.positions[a];
    Vector3 pb = mesh.positions[b];
    Vector3 pc = mesh.positions[c];
    Vector3 normal = cross(
        subtract(
            pb,
            pa
        ),
        subtract(
            pc,
            pa
        )
    );
    Vector3 centroid = {
        (pa.x + pb.x + pc.x) / 3,
        (pa.y + pb.y + pc.y) / 3,
        (pa.z + pb.z + pc.z) / 3
    };

    if (dot(
        normal,
        centroid
    ) < 0.0f) {
        std::swap(
            b,
            c
        );
    }

    mesh.indices.push_back(a);
    mesh.indices.push_back(b);
    mesh.indices.push_back(c);
    float mix = centroid.y * 0.5f + 0.5f;
    float r1, g1, b1, r2, g2, b2;
    unpack_color(
        top_color,
        r1,
        g1,
        b1
    );
    unpack_color(
        bottom_color,
        r2,
        g2,
        b2
    );
    mesh.triangle_base_colors.push_back(pack_color(
        r2 + (r1 - r2) * mix,
        g2 + (g1 - g2) * mix,
        b2 + (b1 - b2) * mix
    ));
}

}

Mesh make_cube_grid(
    int cubes_per_side,
    uint32_t seed
) {
    static const int FACE_TRIANGLES[12][3] = {
        {
            1,
            3,
            7
        },
        {
            1,
            7,
            5
        },
        {
            0,
            4,
            6
        },
        {
            0,
            6,
            2
        },
        {
            2,
            6,
            7
        },
        {
            2,
            7,
            3
        },
        {
            0,
            1,
            5
        },
        {
            0,
            5,
            4
        },
        {
            4,
            5,
            7
        },
        {
            4,
            7,
            6
        },
        {
            0,
            2,
            3
        },
        {
            0,
            3,
            1
        }
    };
    Mesh mesh;
    Random random{seed};
    const float spacing = 1.0f;
    const float half_size = 0.62f * spacing;
    const float offset = (cubes_per_side - 1) * spacing * 0.5f;

    for (int ix = 0; ix < cubes_per_side; ++ix) {
        for (int iy = 0; iy < cubes_per_side; ++iy) {
            for (int iz = 0; iz < cubes_per_side; ++iz) {
                Vector3 center = {
                    ix * spacing - offset,
                    iy * spacing - offset,
                    iz * spacing - offset
                };
                float yaw = random.next() * 2.0f * PI;
                float pitch = random.next() * 2.0f * PI;
                uint32_t color = hue_color(random.next());
                uint32_t base = (uint32_t)mesh.positions.size();

                for (int corner = 0; corner < 8; ++corner) {
                    Vector3 local = {
                        (corner & 1) ? half_size : -half_size,
                        (corner & 2) ? half_size : -half_size,
                        (corner & 4) ? half_size : -half_size
                    };
                    Vector3 r = rotate_yaw_pitch(
                        local,
                        yaw,
                        pitch
                    );
                    mesh.positions.push_back({
                        center.x + r.x,
                        center.y + r.y,
                        center.z + r.z
                    });
                }

                for (const auto& triangle : FACE_TRIANGLES) {
                    mesh.indices.push_back(base + triangle[0]);
                    mesh.indices.push_back(base + triangle[1]);
                    mesh.indices.push_back(base + triangle[2]);
                    mesh.triangle_base_colors.push_back(color);
                }
            }
        }
    }

    return mesh;
}

Mesh make_bumpy_sphere(int target_triangles) {
    Mesh mesh;
    int slices = std::max(
        8,
        (int)std::lround(std::sqrt((double)target_triangles))
    );
    int stacks = std::max(
        4,
        slices / 2
    );

    for (int i = 0; i <= stacks; ++i) {
        float theta = PI * i / stacks;

        for (int j = 0; j <= slices; ++j) {
            float phi = 2.0f * PI * j / slices;
            float radius = 1.0f + 0.12f * std::sin(6.0f * theta) * std::sin(6.0f * phi);
            mesh.positions.push_back({
                radius * std::sin(theta) * std::cos(phi),
                radius * std::cos(theta),
                radius * std::sin(theta) * std::sin(phi)
            });
        }
    }

    uint32_t top_color = pack_color(
        0.95f,
        0.75f,
        0.35f
    );
    uint32_t bottom_color = pack_color(
        0.35f,
        0.55f,
        0.95f
    );

    for (int i = 0; i < stacks; ++i) {
        for (int j = 0; j < slices; ++j) {
            uint32_t a = i * (slices + 1) + j;
            uint32_t b = a + 1;
            uint32_t c = (i + 1) * (slices + 1) + j;
            uint32_t d = c + 1;
            add_sphere_triangle(
                mesh,
                a,
                c,
                b,
                top_color,
                bottom_color
            );
            add_sphere_triangle(
                mesh,
                b,
                c,
                d,
                top_color,
                bottom_color
            );
        }
    }

    return mesh;
}

Mesh make_layer_stack(int layer_count) {
    Mesh mesh;

    for (int k = 0; k < layer_count; ++k) {
        float t = layer_count == 1 ? 0.5f : (float)k / (layer_count - 1);
        float z = -0.5f + t;
        float shift_x = 0.7f * (t - 0.5f);
        float shift_y = -0.5f * (t - 0.5f);
        float half = 0.85f;
        uint32_t base = (uint32_t)mesh.positions.size();
        mesh.positions.push_back({
            shift_x - half,
            shift_y - half,
            z
        });
        mesh.positions.push_back({
            shift_x + half,
            shift_y - half,
            z
        });
        mesh.positions.push_back({
            shift_x + half,
            shift_y + half,
            z
        });
        mesh.positions.push_back({
            shift_x - half,
            shift_y + half,
            z
        });
        uint32_t color = hue_color(k * 0.61803f);
        mesh.indices.push_back(base);
        mesh.indices.push_back(base + 1);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base);
        mesh.indices.push_back(base + 2);
        mesh.indices.push_back(base + 3);
        mesh.triangle_base_colors.push_back(color);
        mesh.triangle_base_colors.push_back(color);
    }

    return mesh;
}

namespace {

bool load_obj(
    std::istream& in,
    Mesh& mesh,
    std::string& error
) {
    std::string line;

    while (std::getline(
        in,
        line
    )) {
        std::istringstream tokens(line);
        std::string tag;
        tokens >> tag;

        if (tag == "v") {
            Vector3 p{};
            tokens >> p.x >> p.y >> p.z;
            mesh.positions.push_back(p);
        } else if (tag == "f") {
            std::vector<long> face;
            std::string vertex_token;

            while (tokens >> vertex_token) {
                long index = std::stol(vertex_token.substr(
                    0,
                    vertex_token.find('/')
                ));

                if (index < 0) {
                    index = (long)mesh.positions.size() + index;
                } else {
                    index -= 1;
                }

                face.push_back(index);
            }

            for (size_t i = 2; i < face.size(); ++i) {
                mesh.indices.push_back((uint32_t)face[0]);
                mesh.indices.push_back((uint32_t)face[i - 1]);
                mesh.indices.push_back((uint32_t)face[i]);
            }
        }
    }

    if (mesh.indices.empty()) {
        error = "no faces found in the .obj file";

        return false;
    }

    return true;
}

bool load_ascii_ply(
    std::istream& in,
    Mesh& mesh,
    std::string& error
) {
    std::string line;
    size_t vertex_count = 0;
    size_t face_count = 0;
    bool ascii = false;

    while (std::getline(
        in,
        line
    )) {
        std::istringstream tokens(line);
        std::string word;
        tokens >> word;

        if (word == "format") {
            std::string kind;
            tokens >> kind;
            ascii = (kind == "ascii");
        } else if (word == "element") {
            std::string name;
            size_t count;
            tokens >> name >> count;

            if (name == "vertex") {
                vertex_count = count;
            }

            if (name == "face") {
                face_count = count;
            }
        } else if (word == "end_header") {
            break;
        }
    }

    if (!ascii) {
        error = "only ASCII .ply is supported, convert binary .ply to .obj";

        return false;
    }

    for (size_t i = 0; i < vertex_count && std::getline(
        in,
        line
    ); ++i) {
        std::istringstream tokens(line);
        Vector3 p{};
        tokens >> p.x >> p.y >> p.z;
        mesh.positions.push_back(p);
    }

    for (size_t i = 0; i < face_count && std::getline(
        in,
        line
    ); ++i) {
        std::istringstream tokens(line);
        size_t n;
        tokens >> n;
        std::vector<uint32_t> face(n);

        for (auto& index : face) {
            tokens >> index;
        }

        for (size_t k = 2; k < n; ++k) {
            mesh.indices.push_back(face[0]);
            mesh.indices.push_back(face[k - 1]);
            mesh.indices.push_back(face[k]);
        }
    }

    if (mesh.indices.empty()) {
        error = "no faces found in the .ply file";

        return false;
    }

    return true;
}

}

bool load_mesh_file(
    const std::string& path,
    Mesh& mesh,
    std::string& error
) {
    std::ifstream in(path);

    if (!in) {
        error = "cannot open " + path;

        return false;
    }

    std::string extension = path.size() >= 4 ? path.substr(path.size() - 4) : "";
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        ::tolower
    );
    bool ok = extension == ".ply" ? load_ascii_ply(
        in,
        mesh,
        error
    ) : load_obj(
        in,
        mesh,
        error
    );

    if (!ok) {
        return false;
    }

    for (uint32_t index : mesh.indices) {
        if (index >= mesh.positions.size()) {
            error = "face index out of range";

            return false;
        }
    }

    mesh.triangle_base_colors.assign(
        mesh.indices.size() / 3,
        pack_color(
            0.85f,
            0.82f,
            0.75f
        )
    );

    return true;
}

void normalize_mesh(Mesh& mesh) {
    if (mesh.positions.empty()) {
        return;
    }

    Vector3 lo = mesh.positions[0];
    Vector3 hi = mesh.positions[0];

    for (const auto& p : mesh.positions) {
        lo = {
            std::min(
                lo.x,
                p.x
            ),
            std::min(
                lo.y,
                p.y
            ),
            std::min(
                lo.z,
                p.z
            )
        };
        hi = {
            std::max(
                hi.x,
                p.x
            ),
            std::max(
                hi.y,
                p.y
            ),
            std::max(
                hi.z,
                p.z
            )
        };
    }

    Vector3 center = {
        (lo.x + hi.x) * 0.5f,
        (lo.y + hi.y) * 0.5f,
        (lo.z + hi.z) * 0.5f
    };
    float radius = 0.0f;

    for (const auto& p : mesh.positions) {
        Vector3 d = subtract(
            p,
            center
        );
        radius = std::max(
            radius,
            std::sqrt(dot(
                d,
                d
            ))
        );
    }

    float scale = radius > 0.0f ? 1.0f / radius : 1.0f;

    for (auto& p : mesh.positions) {
        p = {
            (p.x - center.x) * scale,
            (p.y - center.y) * scale,
            (p.z - center.z) * scale
        };
    }
}

Scene build_screen_triangles(
    const Mesh& mesh,
    int width,
    int height,
    const CameraSettings& camera
) {
    Scene scene;
    scene.width = width;
    scene.height = height;
    scene.input_triangles = mesh.indices.size() / 3;
    const float near_plane = 0.5f;
    const float far_plane = 10.0f;
    const float focal = 1.0f / std::tan(camera.field_of_view_degrees * 0.5f * PI / 180.0f);
    const float aspect = (float)width / (float)height;
    const float depth_scale = (far_plane + near_plane) / (near_plane - far_plane);
    const float depth_offset = 2.0f * far_plane * near_plane / (near_plane - far_plane);
    const float guard_band = 8192.0f;
    const Vector3 light = normalize({
        0.3f,
        0.5f,
        1.0f
    });
    const float yaw = camera.yaw_degrees * PI / 180.0f;
    const float pitch = camera.pitch_degrees * PI / 180.0f;
    std::vector<Vector3> rotated(mesh.positions.size());

    for (size_t i = 0; i < mesh.positions.size(); ++i) {
        rotated[i] = rotate_yaw_pitch(
            mesh.positions[i],
            yaw,
            pitch
        );
    }

    scene.triangles.reserve(scene.input_triangles);
    scene.colors.reserve(scene.input_triangles);

    for (size_t triangle = 0; triangle < scene.input_triangles; ++triangle) {
        Vector3 world[3];
        int fx[3], fy[3];
        float depth[3];
        bool rejected = false;

        for (int k = 0; k < 3; ++k) {
            world[k] = rotated[mesh.indices[triangle * 3 + k]];
            float view_z = world[k].z - camera.distance;
            float w = -view_z;

            if (w < near_plane) {
                rejected = true;
                break;
            }

            float ndc_x = (focal / aspect) * world[k].x / w;
            float ndc_y = focal * world[k].y / w;
            float ndc_z = (depth_scale * view_z + depth_offset) / w;

            if (ndc_z < -1.0f || ndc_z > 1.0f) {
                rejected = true;
                break;
            }

            float screen_x = (ndc_x * 0.5f + 0.5f) * width;
            float screen_y = (0.5f - ndc_y * 0.5f) * height;

            if (screen_x < -guard_band || screen_x > width + guard_band || screen_y < -guard_band || screen_y > height + guard_band) {
                rejected = true;
                break;
            }

            fx[k] = (int)std::floor(screen_x * SUBPIXEL_ONE + 0.5f);
            fy[k] = (int)std::floor(screen_y * SUBPIXEL_ONE + 0.5f);
            depth[k] = ndc_z * 0.5f + 0.5f;
        }

        if (rejected) {
            ++scene.rejected_clipping;
            continue;
        }

        int64_t area = edge_function(
            fx[0],
            fy[0],
            fx[1],
            fy[1],
            fx[2],
            fy[2]
        );

        if (area > 0 && camera.cull_back_faces) {
            ++scene.culled_back_faces;
            continue;
        }

        if (area == 0) {
            ++scene.rejected_offscreen_or_degenerate;
            continue;
        }

        if (area < 0) {
            std::swap(
                fx[1],
                fx[2]
            );
            std::swap(
                fy[1],
                fy[2]
            );
            std::swap(
                depth[1],
                depth[2]
            );
            area = -area;
        }

        ScreenTriangle t;
        t.x0 = fx[0];
        t.y0 = fy[0];
        t.x1 = fx[1];
        t.y1 = fy[1];
        t.x2 = fx[2];
        t.y2 = fy[2];
        t.z0 = depth[0];
        t.z1 = depth[1];
        t.z2 = depth[2];
        t.inverse_area = (float)(1.0 / (double)area);
        t.min_x = std::max(
            0,
            std::min({
                fx[0],
                fx[1],
                fx[2]
            }) >> SUBPIXEL_BITS
        );
        t.min_y = std::max(
            0,
            std::min({
                fy[0],
                fy[1],
                fy[2]
            }) >> SUBPIXEL_BITS
        );
        t.max_x = std::min(
            width - 1,
            std::max({
                fx[0],
                fx[1],
                fx[2]
            }) >> SUBPIXEL_BITS
        );
        t.max_y = std::min(
            height - 1,
            std::max({
                fy[0],
                fy[1],
                fy[2]
            }) >> SUBPIXEL_BITS
        );

        if (t.min_x > t.max_x || t.min_y > t.max_y) {
            ++scene.rejected_offscreen_or_degenerate;
            continue;
        }

        Vector3 normal = normalize(cross(
            subtract(
                world[1],
                world[0]
            ),
            subtract(
                world[2],
                world[0]
            )
        ));
        float intensity = 0.18f + 0.82f * std::max(
            0.0f,
            dot(
                normal,
                light
            )
        );
        float r, g, b;
        unpack_color(
            mesh.triangle_base_colors[triangle],
            r,
            g,
            b
        );
        scene.triangles.push_back(t);
        scene.colors.push_back(pack_color(
            r * intensity,
            g * intensity,
            b * intensity
        ));
    }

    return scene;
}