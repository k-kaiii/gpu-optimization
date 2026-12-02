cmake_minimum_required(
    VERSION
    3.24
)
option(
    ZBUFFER_CPU_ONLY
    "Build without CUDA (CPU single-thread + OpenMP only)"
    OFF
)
option(
    ZBUFFER_WINDOW
    "Add the --window live view (CUDA-OpenGL interop, needs GLFW)"
    OFF
)

if(ZBUFFER_WINDOW AND ZBUFFER_CPU_ONLY)
    message(
        FATAL_ERROR
        "Error after configuring with a message ZBUFFER_WINDOW needs CUDA, so it cannot be combined with ZBUFFER_CPU_ONLY"
    )
endif()

if(ZBUFFER_CPU_ONLY)
    project(
        zbuffer_bench
        LANGUAGES
        CXX
    )
else()
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(
            CMAKE_CUDA_ARCHITECTURES
            86
        )
    endif()

    project(
        zbuffer_bench
        LANGUAGES
        CXX
        CUDA
    )
endif()

set(
    CMAKE_CXX_STANDARD
    17
)
set(
    CMAKE_CXX_STANDARD_REQUIRED
    ON
)
set(
    CMAKE_CUDA_STANDARD
    17
)
set(
    CMAKE_CUDA_STANDARD_REQUIRED
    ON
)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(
        CMAKE_BUILD_TYPE
        Release
    )
endif()

find_package(
    OpenMP
    REQUIRED
    COMPONENTS
    CXX
)
set(
    SOURCES
    src/main.cpp
    src/scene.cpp
    src/cpu_raster.cpp
)

if(NOT ZBUFFER_CPU_ONLY)
    list(
        APPEND
        SOURCES
        src/gpu_raster.cu
    )
endif()

add_executable(
    zbuffer_bench
    ${SOURCES}
)
target_link_libraries(
    zbuffer_bench
    PRIVATE
    OpenMP::OpenMP_CXX
)

if(ZBUFFER_CPU_ONLY)
    target_compile_definitions(
        zbuffer_bench
        PRIVATE
        ZBUFFER_CPU_ONLY
    )
endif()

if(ZBUFFER_WINDOW)
    find_package(
        OpenGL
        REQUIRED
    )
    find_package(
        CUDAToolkit
        REQUIRED
    )
    find_package(
        glfw3
        3.3
        QUIET
    )

    if(NOT glfw3_FOUND)
        include(FetchContent)
        set(
            GLFW_BUILD_DOCS
            OFF
            CACHE
            BOOL
            ""
            FORCE
        )
        set(
            GLFW_BUILD_TESTS
            OFF
            CACHE
            BOOL
            ""
            FORCE
        )
        set(
            GLFW_BUILD_EXAMPLES
            OFF
            CACHE
            BOOL
            ""
            FORCE
        )
        set(
            GLFW_INSTALL
            OFF
            CACHE
            BOOL
            ""
            FORCE
        )
        FetchContent_Declare(
            glfw
            URL
            https://github.com/glfw/glfw/releases/download/3.4/glfw-3.4.zip
            URL_HASH
            SHA256=b5ec004b2712fd08e8861dc271428f048775200a2df719ccf575143ba749a3e9
            DOWNLOAD_EXTRACT_TIMESTAMP
            TRUE
        )
        FetchContent_MakeAvailable(glfw)
    endif()

    target_sources(
        zbuffer_bench
        PRIVATE
        src/display.cpp
    )
    target_compile_definitions(
        zbuffer_bench
        PRIVATE
        ZBUFFER_WINDOW
    )
    target_link_libraries(
        zbuffer_bench
        PRIVATE
        glfw
        OpenGL::GL
        CUDA::cudart_static
    )
endif()

if(MSVC)
    target_compile_options(
        zbuffer_bench
        PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/O2 /fp:precise>
    )
else()
    target_compile_options(
        zbuffer_bench
        PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:-O3 -ffp-contract=off>
    )
endif()

if(NOT ZBUFFER_CPU_ONLY)
    target_compile_options(
        zbuffer_bench
        PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo>
    )

    if(MSVC)
        target_compile_options(
            zbuffer_bench
            PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
        )
    endif()
endif()