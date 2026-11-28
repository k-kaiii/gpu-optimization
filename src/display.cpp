// display.cpp
// CUDA-OpenGL interop window, as described in the proposal:
//   1. An OpenGL pixel buffer object (PBO) is registered with CUDA once.
//   2. Every frame: map the PBO, the resolve kernel writes the RGBA image into it, unmap.
//   3. glTexSubImage2D copies the PBO into a texture (GPU to GPU), and one quad draws it.
// So the frame never goes back to the CPU. Only the screen-space triangles go up each frame,
// because the front end (transform, cull, snap to fixed point) runs on the CPU for every version.
//
// Keys: 1 / 2 / 3 pick V1 / V2 / V3, Space pauses the rotation, Left / Right turn the model,
// C compares the current frame with the CPU reference, Esc closes the window.
#include "display.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <GLFW/glfw3.h>  // also includes the system OpenGL header (OpenGL 1.1)

#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <vector>

#include "cpu_raster.h"

#ifdef _WIN32
// Laptops with two GPUs: ask the driver to create the OpenGL context on the NVIDIA GPU.
// CUDA can only map buffers that belong to an OpenGL context on the same GPU.
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#define ZB_GL_CALL __stdcall
#else
#define ZB_GL_CALL
#endif

namespace {

// Buffer objects are OpenGL 1.5, newer than what opengl32.dll exports on Windows, so these four
// functions are loaded at run time. That is all this program needs, so no loader library.
constexpr GLenum PIXEL_UNPACK_BUFFER = 0x88EC;
constexpr GLenum STREAM_DRAW = 0x88E0;
using GenBuffersFn = void(ZB_GL_CALL*)(GLsizei, GLuint*);
using DeleteBuffersFn = void(ZB_GL_CALL*)(GLsizei, const GLuint*);
using BindBufferFn = void(ZB_GL_CALL*)(GLenum, GLuint);
using BufferDataFn = void(ZB_GL_CALL*)(GLenum, std::ptrdiff_t, const void*, GLenum);
GenBuffersFn glGenBuffersPtr = nullptr;
DeleteBuffersFn glDeleteBuffersPtr = nullptr;
BindBufferFn glBindBufferPtr = nullptr;
BufferDataFn glBufferDataPtr = nullptr;

bool loadBufferFunctions() {
    glGenBuffersPtr = reinterpret_cast<GenBuffersFn>(glfwGetProcAddress("glGenBuffers"));
    glDeleteBuffersPtr = reinterpret_cast<DeleteBuffersFn>(glfwGetProcAddress("glDeleteBuffers"));
    glBindBufferPtr = reinterpret_cast<BindBufferFn>(glfwGetProcAddress("glBindBuffer"));
    glBufferDataPtr = reinterpret_cast<BufferDataFn>(glfwGetProcAddress("glBufferData"));
    return glGenBuffersPtr && glDeleteBuffersPtr && glBindBufferPtr && glBufferDataPtr;
}

bool cudaOk(cudaError_t error, const char* what) {
    if (error == cudaSuccess) return true;
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(error));
    return false;
}

const char* versionName(GpuVersion v) {
    switch (v) {
        case GpuVersion::V1TwoPass: return "V1 two-pass";
        case GpuVersion::V2PackedAtomic: return "V2 packed atomic";
        case GpuVersion::V3TileBinning: return "V3 tile binning";
    }
    return "?";
}

struct InputState {
    GpuVersion version;
    bool spin;
    bool checkRequested = false;
    float yawStep = 0.0f;  // degrees from the arrow keys, applied once
};

void onKey(GLFWwindow* window, int key, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    auto& input = *static_cast<InputState*>(glfwGetWindowUserPointer(window));
    switch (key) {
        case GLFW_KEY_1: input.version = GpuVersion::V1TwoPass; break;
        case GLFW_KEY_2: input.version = GpuVersion::V2PackedAtomic; break;
        case GLFW_KEY_3: input.version = GpuVersion::V3TileBinning; break;
        case GLFW_KEY_SPACE: if (action == GLFW_PRESS) input.spin = !input.spin; break;
        case GLFW_KEY_LEFT: input.yawStep -= 5.0f; break;
        case GLFW_KEY_RIGHT: input.yawStep += 5.0f; break;
        case GLFW_KEY_C: if (action == GLFW_PRESS) input.checkRequested = true; break;
        case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(window, GLFW_TRUE); break;
        default: break;
    }
}

void onGlfwError(int code, const char* description) { std::fprintf(stderr, "GLFW error %d: %s\n", code, description); }

// Renders the current scene once more into the rasterizer's own buffers, downloads it and
// compares the per-pixel triangle index with the CPU (OpenMP) reference.
void checkAgainstCpu(GpuRasterizer& gpu, const Scene& scene, GpuVersion version) {
    std::vector<uint64_t> packed;
    std::vector<uint32_t> cpuIds, cpuImage, gpuIds, gpuImage;
    rasterizeCpuOpenMP(scene, packed, 32);
    resolvePacked(packed, scene.colors, cpuIds, cpuImage, true);
    gpu.render(version);
    gpu.download(gpuIds, gpuImage);
    uint64_t mismatches = 0;
    for (size_t i = 0; i < cpuIds.size(); ++i) mismatches += cpuIds[i] != gpuIds[i];
    std::printf("Check %s, %zu triangles: %llu mismatched pixels%s\n", versionName(version), scene.triangles.size(),
                (unsigned long long)mismatches, mismatches ? "  <-- WRONG" : "");
}

}  // namespace

int runDisplayWindow(const Mesh& mesh, const DisplayOptions& options) {
    const int width = options.width, height = options.height;
    glfwSetErrorCallback(onGlfwError);
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);  // the rasterizer's buffers have a fixed size
    GLFWwindow* window = glfwCreateWindow(width, height, "zbuffer", nullptr, nullptr);
    if (!window) { glfwTerminate(); return 1; }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);  // no vsync, so the window shows how fast the frame really is
    if (!loadBufferFunctions()) {
        std::fprintf(stderr, "OpenGL 1.5 buffer objects are not available (renderer: %s)\n",
                     reinterpret_cast<const char*>(glGetString(GL_RENDERER)));
        glfwTerminate();
        return 1;
    }
    std::printf("OpenGL: %s, %s\n", reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
                reinterpret_cast<const char*>(glGetString(GL_VERSION)));

    GpuRasterizer gpu(width, height);
    std::printf("GPU   : %s\n", gpu.deviceDescription().c_str());

    // Pixel buffer that CUDA writes into, and the texture it is copied into for drawing.
    GLuint pbo = 0, texture = 0;
    glGenBuffersPtr(1, &pbo);
    glBindBufferPtr(PIXEL_UNPACK_BUFFER, pbo);
    glBufferDataPtr(PIXEL_UNPACK_BUFFER, (std::ptrdiff_t)width * height * 4, nullptr, STREAM_DRAW);
    glBindBufferPtr(PIXEL_UNPACK_BUFFER, 0);
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, width, height, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    cudaGraphicsResource* resource = nullptr;
    if (!cudaOk(cudaGraphicsGLRegisterBuffer(&resource, pbo, cudaGraphicsRegisterFlagsWriteDiscard),
                "Registering the OpenGL buffer with CUDA")) {
        std::fprintf(stderr, "The OpenGL context is probably on another GPU than CUDA device 0. On a laptop, set "
                             "this program to the high-performance NVIDIA GPU in the NVIDIA Control Panel.\n");
        glfwTerminate();
        return 1;
    }

    InputState input{options.version, options.spin};
    glfwSetWindowUserPointer(window, &input);
    glfwSetKeyCallback(window, onKey);
    std::printf("Keys: 1/2/3 = V1/V2/V3, Space = pause rotation, Left/Right = turn, C = compare with CPU, Esc = quit\n");

    CameraSettings camera;
    camera.yawDegrees = options.yawDegrees;
    camera.pitchDegrees = options.pitchDegrees;
    camera.cullBackFaces = options.cullBackFaces;
    Scene scene = buildScreenTriangles(mesh, width, height, camera);
    gpu.uploadScene(scene);

    // Averages for the title bar, refreshed about four times a second.
    double lastTime = glfwGetTime(), titleTime = lastTime;
    double sumGpuMs = 0, sumFrontEndMs = 0, sumUploadMs = 0;
    int frames = 0;
    int exitCode = 0;

    while (!glfwWindowShouldClose(window)) {
        const double now = glfwGetTime();
        const double dt = now - lastTime;
        lastTime = now;

        // Front end on the CPU, only when the view changed.
        if (input.spin || input.yawStep != 0.0f) {
            camera.yawDegrees = std::fmod(camera.yawDegrees + (input.spin ? 30.0f * (float)dt : 0.0f) + input.yawStep, 360.0f);
            input.yawStep = 0.0f;
            const double t0 = glfwGetTime();
            scene = buildScreenTriangles(mesh, width, height, camera);
            sumFrontEndMs += (glfwGetTime() - t0) * 1000.0;
            sumUploadMs += gpu.uploadScene(scene);
        }

        // CUDA writes the frame straight into the OpenGL buffer.
        uint32_t* deviceImage = nullptr;
        size_t mappedBytes = 0;
        if (!cudaOk(cudaGraphicsMapResources(1, &resource), "Mapping the pixel buffer") ||
            !cudaOk(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&deviceImage), &mappedBytes, resource),
                    "Getting the pixel buffer pointer")) {
            exitCode = 1;
            break;
        }
        const GpuFrameTiming timing = gpu.render(input.version, deviceImage);
        cudaOk(cudaGraphicsUnmapResources(1, &resource), "Unmapping the pixel buffer");
        sumGpuMs += timing.totalMs;

        // Buffer -> texture on the GPU (a null pointer means "offset 0 in the bound buffer").
        glBindBufferPtr(PIXEL_UNPACK_BUFFER, pbo);
        glBindTexture(GL_TEXTURE_2D, texture);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, width, height, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindBufferPtr(PIXEL_UNPACK_BUFFER, 0);

        int framebufferWidth = 0, framebufferHeight = 0;
        glfwGetFramebufferSize(window, &framebufferWidth, &framebufferHeight);
        glViewport(0, 0, framebufferWidth, framebufferHeight);
        glEnable(GL_TEXTURE_2D);
        glBegin(GL_QUADS);  // image row 0 is the top of the screen, OpenGL texture row 0 the bottom
        glTexCoord2f(0, 1); glVertex2f(-1, -1);
        glTexCoord2f(1, 1); glVertex2f(1, -1);
        glTexCoord2f(1, 0); glVertex2f(1, 1);
        glTexCoord2f(0, 0); glVertex2f(-1, 1);
        glEnd();
        glfwSwapBuffers(window);
        glfwPollEvents();
        ++frames;

        if (input.checkRequested) {
            input.checkRequested = false;
            checkAgainstCpu(gpu, scene, input.version);
        }

        if (now - titleTime >= 0.25) {
            char title[256];
            std::snprintf(title, sizeof title,
                          "%s | %s | %zu triangles | GPU %.3f ms | CPU front end %.1f ms + upload %.2f ms | %.0f fps%s",
                          options.sceneLabel.c_str(), versionName(input.version), scene.triangles.size(),
                          sumGpuMs / frames, sumFrontEndMs / frames, sumUploadMs / frames, frames / (now - titleTime),
                          input.spin ? "" : " | paused");
            glfwSetWindowTitle(window, title);
            titleTime = now;
            sumGpuMs = sumFrontEndMs = sumUploadMs = 0;
            frames = 0;
        }
    }

    cudaGraphicsUnregisterResource(resource);
    glDeleteTextures(1, &texture);
    glDeleteBuffersPtr(1, &pbo);
    glfwDestroyWindow(window);
    glfwTerminate();
    return exitCode;
}
