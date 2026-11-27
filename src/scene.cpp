// scene.cpp
#include "scene.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <sstream>

namespace {

constexpr float PI = 3.14159265358979323846f;

Vector3 subtract(Vector3 a, Vector3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vector3 cross(Vector3 a, Vector3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float dot(Vector3 a, Vector3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vector3 normalize(Vector3 v) {
    float length = std::sqrt(dot(v, v));
    if (length <= 0.0f) return {0.0f, 0.0f, 0.0f};
    return {v.x / length, v.y / length, v.z / length};
}

uint32_t packColor(float r, float g, float b) {
    auto channel = [](float c) { return (uint32_t)std::lround(std::clamp(c, 0.0f, 1.0f) * 255.0f); };
    return channel(r) | (channel(g) << 8) | (channel(b) << 16) | 0xFF000000u;
}

void unpackColor(uint32_t color, float& r, float& g, float& b) {
    r = (color & 0xFF) / 255.0f;
    g = ((color >> 8) & 0xFF) / 255.0f;
    b = ((color >> 16) & 0xFF) / 255.0f;
}

uint32_t hueColor(float hue, float saturation = 0.65f, float value = 0.95f) {
    hue = hue - std::floor(hue);
    float h = hue * 6.0f;
    int sector = (int)h;
    float f = h - sector;
    float p = value * (1.0f - saturation);
    float q = value * (1.0f - saturation * f);
    float t = value * (1.0f - saturation * (1.0f - f));
    switch (sector % 6) {
        case 0: return packColor(value, t, p);
        case 1: return packColor(q, value, p);
        case 2: return packColor(p, value, t);
        case 3: return packColor(p, q, value);
        case 4: return packColor(t, p, value);
        default: return packColor(value, p, q);
    }
}

struct Random {
    uint32_t state;
    float next() {  // [0, 1)
        state = state * 1664525u + 1013904223u;
        return (state >> 8) * (1.0f / 16777216.0f);
    }
};

Vector3 rotateYawPitch(Vector3 p, float yawRadians, float pitchRadians) {
    float cy = std::cos(yawRadians), sy = std::sin(yawRadians);
    Vector3 r = {cy * p.x + sy * p.z, p.y, -sy * p.x + cy * p.z};
    float cp = std::cos(pitchRadians), sp = std::sin(pitchRadians);
    return {r.x, cp * r.y - sp * r.z, sp * r.y + cp * r.z};
}

}  // namespace

Mesh makeCubeGrid(int cubesPerSide, uint32_t seed) {
    // Corner i: x = bit 0, y = bit 1, z = bit 2 (0 -> -1, 1 -> +1).
    // Faces listed counter-clockwise when seen from outside (normals checked by cross product).
    static const int faceTriangles[12][3] = {
        {1, 3, 7}, {1, 7, 5},   // +X
        {0, 4, 6}, {0, 6, 2},   // -X
        {2, 6, 7}, {2, 7, 3},   // +Y
        {0, 1, 5}, {0, 5, 4},   // -Y
        {4, 5, 7}, {4, 7, 6},   // +Z
        {0, 2, 3}, {0, 3, 1},   // -Z
    };
    Mesh mesh;
    Random random{seed};
    const float spacing = 1.0f;
    const float halfSize = 0.62f * spacing;  // 2 * 0.62 > spacing, so neighbours interpenetrate
    const float offset = (cubesPerSide - 1) * spacing * 0.5f;
    for (int ix = 0; ix < cubesPerSide; ++ix)
        for (int iy = 0; iy < cubesPerSide; ++iy)
            for (int iz = 0; iz < cubesPerSide; ++iz) {
                Vector3 center = {ix * spacing - offset, iy * spacing - offset, iz * spacing - offset};
                float yaw = random.next() * 2.0f * PI;
                float pitch = random.next() * 2.0f * PI;
                uint32_t color = hueColor(random.next());
                uint32_t base = (uint32_t)mesh.positions.size();
                for (int corner = 0; corner < 8; ++corner) {
                    Vector3 local = {(corner & 1) ? halfSize : -halfSize, (corner & 2) ? halfSize : -halfSize,
                                     (corner & 4) ? halfSize : -halfSize};
                    Vector3 r = rotateYawPitch(local, yaw, pitch);
                    mesh.positions.push_back({center.x + r.x, center.y + r.y, center.z + r.z});
                }
                for (const auto& tri : faceTriangles) {
                    mesh.indices.push_back(base + tri[0]);
                    mesh.indices.push_back(base + tri[1]);
                    mesh.indices.push_back(base + tri[2]);
                    mesh.triangleBaseColors.push_back(color);
                }
            }
    return mesh;
}

Mesh makeBumpySphere(int targetTriangles) {
    Mesh mesh;
    int slices = std::max(8, (int)std::lround(std::sqrt((double)targetTriangles)));
    int stacks = std::max(4, slices / 2);
    for (int i = 0; i <= stacks; ++i) {
        float theta = PI * i / stacks;
        for (int j = 0; j <= slices; ++j) {
            float phi = 2.0f * PI * j / slices;
            float radius = 1.0f + 0.12f * std::sin(6.0f * theta) * std::sin(6.0f * phi);
            mesh.positions.push_back({radius * std::sin(theta) * std::cos(phi), radius * std::cos(theta),
                                      radius * std::sin(theta) * std::sin(phi)});
        }
    }
    uint32_t topColor = packColor(0.95f, 0.75f, 0.35f);
    uint32_t bottomColor = packColor(0.35f, 0.55f, 0.95f);
    auto addTriangle = [&](uint32_t a, uint32_t b, uint32_t c) {
        Vector3 pa = mesh.positions[a], pb = mesh.positions[b], pc = mesh.positions[c];
        Vector3 normal = cross(subtract(pb, pa), subtract(pc, pa));
        Vector3 centroid = {(pa.x + pb.x + pc.x) / 3, (pa.y + pb.y + pc.y) / 3, (pa.z + pb.z + pc.z) / 3};
        if (dot(normal, centroid) < 0.0f) std::swap(b, c);  // orient outward (counter-clockwise from outside)
        mesh.indices.insert(mesh.indices.end(), {a, b, c});
        float mix = centroid.y * 0.5f + 0.5f;
        float r1, g1, b1, r2, g2, b2;
        unpackColor(topColor, r1, g1, b1);
        unpackColor(bottomColor, r2, g2, b2);
        mesh.triangleBaseColors.push_back(
            packColor(r2 + (r1 - r2) * mix, g2 + (g1 - g2) * mix, b2 + (b1 - b2) * mix));
    };
    for (int i = 0; i < stacks; ++i)
        for (int j = 0; j < slices; ++j) {
            uint32_t a = i * (slices + 1) + j, b = a + 1;
            uint32_t c = (i + 1) * (slices + 1) + j, d = c + 1;
            addTriangle(a, c, b);  // triangles touching the poles are degenerate and get dropped later
            addTriangle(b, c, d);
        }
    return mesh;
}

Mesh makeLayerStack(int layerCount) {
    Mesh mesh;
    for (int k = 0; k < layerCount; ++k) {
        // Index 0 is farthest away, so in submission order every layer overwrites the previous one.
        float t = layerCount == 1 ? 0.5f : (float)k / (layerCount - 1);
        float z = -0.5f + t;
        float shiftX = 0.7f * (t - 0.5f);   // fan the layers out like a hand of cards so
        float shiftY = -0.5f * (t - 0.5f);  // every layer stays partly visible
        float half = 0.85f;
        uint32_t base = (uint32_t)mesh.positions.size();
        mesh.positions.push_back({shiftX - half, shiftY - half, z});
        mesh.positions.push_back({shiftX + half, shiftY - half, z});
        mesh.positions.push_back({shiftX + half, shiftY + half, z});
        mesh.positions.push_back({shiftX - half, shiftY + half, z});
        uint32_t color = hueColor(k * 0.61803f);
        mesh.indices.insert(mesh.indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
        mesh.triangleBaseColors.push_back(color);
        mesh.triangleBaseColors.push_back(color);
    }
    return mesh;
}

namespace {

bool loadObj(std::istream& in, Mesh& mesh, std::string& error) {
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream tokens(line);
        std::string tag;
        tokens >> tag;
        if (tag == "v") {
            Vector3 p{};
            tokens >> p.x >> p.y >> p.z;
            mesh.positions.push_back(p);
        } else if (tag == "f") {
            std::vector<long> face;
            std::string vertexToken;
            while (tokens >> vertexToken) {
                long index = std::stol(vertexToken.substr(0, vertexToken.find('/')));
                if (index < 0) index = (long)mesh.positions.size() + index; else index -= 1;
                face.push_back(index);
            }
            for (size_t i = 2; i < face.size(); ++i) {  // fan triangulation
                mesh.indices.insert(mesh.indices.end(),
                                    {(uint32_t)face[0], (uint32_t)face[i - 1], (uint32_t)face[i]});
            }
        }
    }
    if (mesh.indices.empty()) { error = "no faces found in .obj file"; return false; }
    return true;
}

bool loadAsciiPly(std::istream& in, Mesh& mesh, std::string& error) {
    std::string line;
    size_t vertexCount = 0, faceCount = 0;
    bool ascii = false;
    while (std::getline(in, line)) {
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
            if (name == "vertex") vertexCount = count;
            if (name == "face") faceCount = count;
        } else if (word == "end_header") {
            break;
        }
    }
    if (!ascii) { error = "only ASCII .ply is supported (convert binary .ply to .obj)"; return false; }
    for (size_t i = 0; i < vertexCount && std::getline(in, line); ++i) {
        std::istringstream tokens(line);
        Vector3 p{};
        tokens >> p.x >> p.y >> p.z;  // x y z are the first three properties in the Stanford files
        mesh.positions.push_back(p);
    }
    for (size_t i = 0; i < faceCount && std::getline(in, line); ++i) {
        std::istringstream tokens(line);
        size_t n;
        tokens >> n;
        std::vector<uint32_t> face(n);
        for (auto& index : face) tokens >> index;
        for (size_t k = 2; k < n; ++k) mesh.indices.insert(mesh.indices.end(), {face[0], face[k - 1], face[k]});
    }
    if (mesh.indices.empty()) { error = "no faces found in .ply file"; return false; }
    return true;
}

}  // namespace

bool loadMeshFile(const std::string& path, Mesh& mesh, std::string& error) {
    std::ifstream in(path);
    if (!in) { error = "cannot open " + path; return false; }
    std::string extension = path.size() >= 4 ? path.substr(path.size() - 4) : "";
    std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
    bool ok = extension == ".ply" ? loadAsciiPly(in, mesh, error) : loadObj(in, mesh, error);
    if (!ok) return false;
    for (uint32_t index : mesh.indices) {
        if (index >= mesh.positions.size()) { error = "face index out of range"; return false; }
    }
    mesh.triangleBaseColors.assign(mesh.indices.size() / 3, packColor(0.85f, 0.82f, 0.75f));
    return true;
}

void normalizeMesh(Mesh& mesh) {
    if (mesh.positions.empty()) return;
    Vector3 lo = mesh.positions[0], hi = mesh.positions[0];
    for (const auto& p : mesh.positions) {
        lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)};
        hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)};
    }
    Vector3 center = {(lo.x + hi.x) * 0.5f, (lo.y + hi.y) * 0.5f, (lo.z + hi.z) * 0.5f};
    float radius = 0.0f;
    for (const auto& p : mesh.positions) {
        Vector3 d = subtract(p, center);
        radius = std::max(radius, std::sqrt(dot(d, d)));
    }
    float scale = radius > 0.0f ? 1.0f / radius : 1.0f;
    for (auto& p : mesh.positions) p = {(p.x - center.x) * scale, (p.y - center.y) * scale, (p.z - center.z) * scale};
}

Scene buildScreenTriangles(const Mesh& mesh, int width, int height, const CameraSettings& camera) {
    Scene scene;
    scene.width = width;
    scene.height = height;
    scene.inputTriangles = mesh.indices.size() / 3;

    const float nearPlane = 0.5f, farPlane = 10.0f;
    const float focal = 1.0f / std::tan(camera.fieldOfViewDegrees * 0.5f * PI / 180.0f);
    const float aspect = (float)width / (float)height;
    const float depthScale = (farPlane + nearPlane) / (nearPlane - farPlane);
    const float depthOffset = 2.0f * farPlane * nearPlane / (nearPlane - farPlane);
    const float guardBand = 8192.0f;  // pixels outside the screen still allowed before rejection
    const Vector3 light = normalize({0.3f, 0.5f, 1.0f});
    const float yaw = camera.yawDegrees * PI / 180.0f;
    const float pitch = camera.pitchDegrees * PI / 180.0f;

    std::vector<Vector3> rotated(mesh.positions.size());
    for (size_t i = 0; i < mesh.positions.size(); ++i) rotated[i] = rotateYawPitch(mesh.positions[i], yaw, pitch);

    scene.triangles.reserve(scene.inputTriangles);
    scene.colors.reserve(scene.inputTriangles);

    for (size_t tri = 0; tri < scene.inputTriangles; ++tri) {
        Vector3 world[3];
        int fx[3], fy[3];
        float depth[3];
        bool rejected = false;
        for (int k = 0; k < 3; ++k) {
            world[k] = rotated[mesh.indices[tri * 3 + k]];
            float viewZ = world[k].z - camera.distance;  // camera on +z looking toward -z
            float w = -viewZ;
            if (w < nearPlane) { rejected = true; break; }
            float ndcX = (focal / aspect) * world[k].x / w;
            float ndcY = focal * world[k].y / w;
            float ndcZ = (depthScale * viewZ + depthOffset) / w;
            if (ndcZ < -1.0f || ndcZ > 1.0f) { rejected = true; break; }
            float screenX = (ndcX * 0.5f + 0.5f) * width;
            float screenY = (0.5f - ndcY * 0.5f) * height;  // y points down
            if (screenX < -guardBand || screenX > width + guardBand || screenY < -guardBand ||
                screenY > height + guardBand) { rejected = true; break; }
            fx[k] = (int)std::floor(screenX * SUBPIXEL_ONE + 0.5f);
            fy[k] = (int)std::floor(screenY * SUBPIXEL_ONE + 0.5f);
            depth[k] = ndcZ * 0.5f + 0.5f;
        }
        if (rejected) { ++scene.rejectedClipping; continue; }

        int64_t area = edgeFunction(fx[0], fy[0], fx[1], fy[1], fx[2], fy[2]);
        // Counter-clockwise in the world becomes negative area here, because screen y points down.
        if (area > 0 && camera.cullBackFaces) { ++scene.culledBackFaces; continue; }
        if (area == 0) { ++scene.rejectedOffscreenOrDegenerate; continue; }
        if (area < 0) {  // make every triangle positive so one inside test works for all of them
            std::swap(fx[1], fx[2]);
            std::swap(fy[1], fy[2]);
            std::swap(depth[1], depth[2]);
            area = -area;
        }

        ScreenTriangle t;
        t.x0 = fx[0]; t.y0 = fy[0]; t.x1 = fx[1]; t.y1 = fy[1]; t.x2 = fx[2]; t.y2 = fy[2];
        t.z0 = depth[0]; t.z1 = depth[1]; t.z2 = depth[2];
        t.inverseArea = (float)(1.0 / (double)area);
        t.minX = std::max(0, std::min({fx[0], fx[1], fx[2]}) >> SUBPIXEL_BITS);
        t.minY = std::max(0, std::min({fy[0], fy[1], fy[2]}) >> SUBPIXEL_BITS);
        t.maxX = std::min(width - 1, std::max({fx[0], fx[1], fx[2]}) >> SUBPIXEL_BITS);
        t.maxY = std::min(height - 1, std::max({fy[0], fy[1], fy[2]}) >> SUBPIXEL_BITS);
        if (t.minX > t.maxX || t.minY > t.maxY) { ++scene.rejectedOffscreenOrDegenerate; continue; }

        // Flat Lambert shading from the rotated face normal.
        Vector3 normal = normalize(cross(subtract(world[1], world[0]), subtract(world[2], world[0])));
        float intensity = 0.18f + 0.82f * std::max(0.0f, dot(normal, light));
        float r, g, b;
        unpackColor(mesh.triangleBaseColors[tri], r, g, b);

        scene.triangles.push_back(t);
        scene.colors.push_back(packColor(r * intensity, g * intensity, b * intensity));
    }
    return scene;
}
