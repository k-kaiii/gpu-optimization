#include "display.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stddef.h>
#include <vector>
#include <GLFW/glfw3.h>
#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include "cpu_raster.h"

#ifdef _WIN32
extern "C" {
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}
#define ZB_GL_CALL __stdcall
#else
#define ZB_GL_CALL
#endif

namespace {

constexpr GLenum PIXEL_UNPACK_BUFFER = 0x88EC;
constexpr GLenum STREAM_DRAW = 0x88E0;
using GenBuffersFn = void(ZB_GL_CALL*)(GLsizei, GLuint*);
using DeleteBuffersFn = void(ZB_GL_CALL*)(GLsizei, const GLuint*);
using BindBufferFn = void(ZB_GL_CALL*)(GLenum, GLuint);
using BufferDataFn = void(ZB_GL_CALL*)(GLenum, ptrdiff_t, const void*, GLenum);
GenBuffersFn gl_gen_buffers = nullptr;
DeleteBuffersFn gl_delete_buffers = nullptr;
BindBufferFn gl_bind_buffer = nullptr;
BufferDataFn gl_buffer_data = nullptr;

struct InputState {
    GpuVersion version;
    bool spin;
    bool check_requested = false;
    float yaw_step = 0.0f;
};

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

bool load_buffer_functions() {
    gl_gen_buffers = reinterpret_cast<GenBuffersFn>(glfwGetProcAddress("glGenBuffers"));
    gl_delete_buffers = reinterpret_cast<DeleteBuffersFn>(glfwGetProcAddress("glDeleteBuffers"));
    gl_bind_buffer = reinterpret_cast<BindBufferFn>(glfwGetProcAddress("glBindBuffer"));
    gl_buffer_data = reinterpret_cast<BufferDataFn>(glfwGetProcAddress("glBufferData"));

    return gl_gen_buffers && gl_delete_buffers && gl_bind_buffer && gl_buffer_data;
}

const char* version_name(GpuVersion version) {
    if (version == GpuVersion::V1_TWO_PASS) {
        return "V1 two-pass";
    }

    if (version == GpuVersion::V2_PACKED_ATOMIC) {
        return "V2 packed atomic";
    }

    if (version == GpuVersion::V3_TILE_BINNING) {
        return "V3 tile binning";
    }

    return "?";
}

void on_key(
    GLFWwindow* window,
    int key,
    int,
    int action,
    int
) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) {
        return;
    }

    auto& input = *static_cast<InputState*>(glfwGetWindowUserPointer(window));

    if (key == GLFW_KEY_SPACE && action == GLFW_PRESS) {
        input.spin = !input.spin;
    }

    if (key == GLFW_KEY_C && action == GLFW_PRESS) {
        input.check_requested = true;
    }

    switch (key) {
        case GLFW_KEY_1:
            input.version = GpuVersion::V1_TWO_PASS;
            break;
        case GLFW_KEY_2:
            input.version = GpuVersion::V2_PACKED_ATOMIC;
            break;
        case GLFW_KEY_3:
            input.version = GpuVersion::V3_TILE_BINNING;
            break;
        case GLFW_KEY_LEFT:
            input.yaw_step -= 5.0f;
            break;
        case GLFW_KEY_RIGHT:
            input.yaw_step += 5.0f;
            break;
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(
                window,
                GLFW_TRUE
            );
            break;
        default:
            break;
    }
}

void on_glfw_error(
    int code,
    const char* description
) {
    printf(
        "Error after a GLFW call with a message %d %s\n",
        code,
        description
    );
}

void check_against_cpu(
    GpuRasterizer& gpu,
    const Scene& scene,
    GpuVersion version
) {
    std::vector<uint64_t> packed;
    std::vector<uint32_t> cpu_ids, cpu_image, gpu_ids, gpu_image;
    rasterize_cpu_openmp(
        scene,
        packed,
        32
    );
    resolve_packed(
        packed,
        scene.colors,
        cpu_ids,
        cpu_image,
        true
    );
    gpu.render(version);
    gpu.download(
        gpu_ids,
        gpu_image
    );
    uint64_t mismatches = 0;

    for (size_t i = 0; i < cpu_ids.size(); ++i) {
        mismatches += cpu_ids[i] != gpu_ids[i];
    }

    printf(
        "Check        : %s, %zu triangles, %llu mismatched pixels -> %s\n",
        version_name(version),
        scene.triangles.size(),
        (unsigned long long)mismatches,
        mismatches ? "FAIL" : "PASS"
    );
}

}

int run_display_window(
    const Mesh& mesh,
    const DisplayOptions& options
) {
    const int width = options.width;
    const int height = options.height;
    glfwSetErrorCallback(on_glfw_error);

    if (!glfwInit()) {
        return 1;
    }

    glfwWindowHint(
        GLFW_RESIZABLE,
        GLFW_FALSE
    );
    GLFWwindow* window = glfwCreateWindow(
        width,
        height,
        "zbuffer",
        nullptr,
        nullptr
    );

    if (!window) {
        glfwTerminate();

        return 1;
    }

    glfwMakeContextCurrent(window);
    glfwSwapInterval(0);

    if (!load_buffer_functions()) {
        printf(
            "Error after loading the OpenGL 1.5 buffer functions with a message the renderer %s does not have them\n",
            reinterpret_cast<const char*>(glGetString(GL_RENDERER))
        );
        glfwTerminate();

        return 1;
    }

    printf(
        "OpenGL       : %s, %s\n",
        reinterpret_cast<const char*>(glGetString(GL_RENDERER)),
        reinterpret_cast<const char*>(glGetString(GL_VERSION))
    );
    GpuRasterizer gpu(
        width,
        height
    );
    printf(
        "GPU          : %s\n",
        gpu.device_description().c_str()
    );
    GLuint pbo = 0;
    GLuint texture = 0;
    gl_gen_buffers(
        1,
        &pbo
    );
    gl_bind_buffer(
        PIXEL_UNPACK_BUFFER,
        pbo
    );
    gl_buffer_data(
        PIXEL_UNPACK_BUFFER,
        (ptrdiff_t)width * height * 4,
        nullptr,
        STREAM_DRAW
    );
    gl_bind_buffer(
        PIXEL_UNPACK_BUFFER,
        0
    );
    glGenTextures(
        1,
        &texture
    );
    glBindTexture(
        GL_TEXTURE_2D,
        texture
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MIN_FILTER,
        GL_NEAREST
    );
    glTexParameteri(
        GL_TEXTURE_2D,
        GL_TEXTURE_MAG_FILTER,
        GL_NEAREST
    );
    glTexImage2D(
        GL_TEXTURE_2D,
        0,
        GL_RGBA8,
        width,
        height,
        0,
        GL_RGBA,
        GL_UNSIGNED_BYTE,
        nullptr
    );
    cudaGraphicsResource* resource = nullptr;
    cudaGraphicsGLRegisterBuffer(
        &resource,
        pbo,
        cudaGraphicsRegisterFlagsWriteDiscard
    );
    cudaError_t register_error = cudaGetLastError();

    if (register_error != cudaSuccess) {
        printf(
            "Error after registering the OpenGL buffer with CUDA with a message %s, the OpenGL context is probably on another GPU than CUDA device 0, so on a laptop set this program to the high-performance NVIDIA GPU in the NVIDIA Control Panel\n",
            cudaGetErrorString(register_error)
        );
        glfwTerminate();

        return 1;
    }

    InputState input{
        options.version,
        options.spin
    };
    glfwSetWindowUserPointer(
        window,
        &input
    );
    glfwSetKeyCallback(
        window,
        on_key
    );
    printf("Keys         : 1/2/3 = V1/V2/V3, Space = pause rotation, Left/Right = turn, C = compare with CPU, Esc = quit\n");
    CameraSettings camera;
    camera.yaw_degrees = options.yaw_degrees;
    camera.pitch_degrees = options.pitch_degrees;
    camera.cull_back_faces = options.cull_back_faces;
    Scene scene = build_screen_triangles(
        mesh,
        width,
        height,
        camera
    );
    gpu.upload_scene(scene);
    double last_time = glfwGetTime();
    double title_time = last_time;
    double sum_gpu_ms = 0;
    double sum_front_end_ms = 0;
    double sum_upload_ms = 0;
    int frames = 0;

    while (!glfwWindowShouldClose(window)) {
        const double now = glfwGetTime();
        const double dt = now - last_time;
        last_time = now;

        if (input.spin || input.yaw_step != 0.0f) {
            camera.yaw_degrees = fmodf(
                camera.yaw_degrees + (input.spin ? 30.0f * (float)dt : 0.0f) + input.yaw_step,
                360.0f
            );
            input.yaw_step = 0.0f;
            const double front_end_start = glfwGetTime();
            scene = build_screen_triangles(
                mesh,
                width,
                height,
                camera
            );
            sum_front_end_ms += (glfwGetTime() - front_end_start) * 1000.0;
            sum_upload_ms += gpu.upload_scene(scene);
        }

        uint32_t* device_image = nullptr;
        size_t mapped_bytes = 0;
        cudaGraphicsMapResources(
            1,
            &resource
        );
        check_cuda("Mapping 1");
        cudaGraphicsResourceGetMappedPointer(
            reinterpret_cast<void**>(&device_image),
            &mapped_bytes,
            resource
        );
        check_cuda("Mapped pointer 1");
        const GpuFrameTiming timing = gpu.render(
            input.version,
            device_image
        );
        cudaGraphicsUnmapResources(
            1,
            &resource
        );
        check_cuda("Unmapping 1");
        sum_gpu_ms += timing.total_ms;
        gl_bind_buffer(
            PIXEL_UNPACK_BUFFER,
            pbo
        );
        glBindTexture(
            GL_TEXTURE_2D,
            texture
        );
        glTexSubImage2D(
            GL_TEXTURE_2D,
            0,
            0,
            0,
            width,
            height,
            GL_RGBA,
            GL_UNSIGNED_BYTE,
            nullptr
        );
        gl_bind_buffer(
            PIXEL_UNPACK_BUFFER,
            0
        );
        int framebuffer_width = 0;
        int framebuffer_height = 0;
        glfwGetFramebufferSize(
            window,
            &framebuffer_width,
            &framebuffer_height
        );
        glViewport(
            0,
            0,
            framebuffer_width,
            framebuffer_height
        );
        glEnable(GL_TEXTURE_2D);
        glBegin(GL_QUADS);
        glTexCoord2f(
            0,
            1
        );
        glVertex2f(
            -1,
            -1
        );
        glTexCoord2f(
            1,
            1
        );
        glVertex2f(
            1,
            -1
        );
        glTexCoord2f(
            1,
            0
        );
        glVertex2f(
            1,
            1
        );
        glTexCoord2f(
            0,
            0
        );
        glVertex2f(
            -1,
            1
        );
        glEnd();
        glfwSwapBuffers(window);
        glfwPollEvents();
        ++frames;

        if (input.check_requested) {
            input.check_requested = false;
            check_against_cpu(
                gpu,
                scene,
                input.version
            );
        }

        if (now - title_time >= 0.25) {
            char title[256];
            snprintf(
                title,
                sizeof(title),
                "%s | %s | %zu triangles | GPU %.3f ms | CPU front end %.1f ms + upload %.2f ms | %.0f fps%s",
                options.scene_label.c_str(),
                version_name(input.version),
                scene.triangles.size(),
                sum_gpu_ms / frames,
                sum_front_end_ms / frames,
                sum_upload_ms / frames,
                frames / (now - title_time),
                input.spin ? "" : " | paused"
            );
            glfwSetWindowTitle(
                window,
                title
            );
            title_time = now;
            sum_gpu_ms = 0;
            sum_front_end_ms = 0;
            sum_upload_ms = 0;
            frames = 0;
        }
    }

    cudaGraphicsUnregisterResource(resource);
    check_cuda("Unregistering 1");
    glDeleteTextures(
        1,
        &texture
    );
    gl_delete_buffers(
        1,
        &pbo
    );
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}