cmake_minimum_required(VERSION 3.26)
project(ame_runtime LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Version shown in the startup overlay: the exact tag when HEAD is at one, else DEV.
find_package(Git QUIET)
set(AME_VERSION "DEV")
if(GIT_FOUND)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" describe --exact-match --tags HEAD
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        OUTPUT_VARIABLE AME_GIT_TAG
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
        RESULT_VARIABLE AME_GIT_TAG_RESULT)
    if(AME_GIT_TAG_RESULT EQUAL 0 AND NOT AME_GIT_TAG STREQUAL "")
        set(AME_VERSION "${AME_GIT_TAG}")
    endif()
endif()

if(NOT (CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64"))
    message(FATAL_ERROR "ame_runtime targets x86_64 hosts exclusively")
endif()

if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    message(FATAL_ERROR "ame_runtime requires Clang (found ${CMAKE_CXX_COMPILER_ID}). Pass -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++")
endif()

option(AME_BUILD_TESTS "Build basic unit tests" ON)
option(VALIDATION_TESTS "Build comprehensive shader and hardware validation test suites" OFF)
option(AME_ENABLE_RDNA2_ORACLE "Build Linux libdrm_amdgpu RDNA2 hardware oracle UMD" ON)
option(AME_SDL3 "Build the SDL3 host window, input and audio output (vendored SDL3); OFF runs `ame` headless" ON)
option(AME_NVTX "NVTX ranges on CPU phases (translation, uploads, submits) for Nsight Systems" OFF)

find_package(Threads REQUIRED)
find_package(Vulkan REQUIRED)

# Vendored SPIRV-Tools (in-process SPIR-V validation) and the SPIRV-Headers revision it pins; see their README.md.
# EXCLUDE_FROM_ALL builds only the libraries something links; SYSTEM keeps their headers out of our warnings.
set(SPIRV-Headers_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SPIRV-Headers")
set(SPIRV_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(SPIRV_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
set(SPIRV_SKIP_EXECUTABLES ON CACHE BOOL "" FORCE)
set(SPIRV_SKIP_TESTS ON CACHE BOOL "" FORCE)
set(SPIRV_BUILD_FUZZER OFF CACHE BOOL "" FORCE)
set(SPIRV_WERROR OFF CACHE BOOL "" FORCE)
set(SKIP_SPIRV_TOOLS_INSTALL ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/SPIRV-Headers EXCLUDE_FROM_ALL SYSTEM)
add_subdirectory(third_party/SPIRV-Tools EXCLUDE_FROM_ALL SYSTEM)

# Vendored zlib (Cloudflare fork), libopus and SDL3, all static; see their README.md. The block keeps PIC and the
# variables they read away from our own targets. Option values are cached, so they are FORCEd like the ones above.
block()
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
    set(BUILD_SHARED_LIBS OFF)

    # zlib's SIMD paths compile the whole library with -msse4.2 -mpclmul (x86-64-v2); CRC32 also checks PCLMUL at run time.
    set(BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(USE_STATIC_RUNTIME OFF CACHE BOOL "" FORCE)
    set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)
    # Its cmake_minimum_required(3.5) is deprecated and predates CMP0077, which lets option() keep the
    # BUILD_SHARED_LIBS set above.
    set(CMAKE_POLICY_VERSION_MINIMUM 3.10)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    add_subdirectory(third_party/zlib EXCLUDE_FROM_ALL SYSTEM)
    unset(CMAKE_POLICY_VERSION_MINIMUM)
    unset(CMAKE_POLICY_DEFAULT_CMP0077)
    target_include_directories(zlib SYSTEM INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/zlib")
    add_library(ZLIB::ZLIB ALIAS zlib)

    # Float API, no custom modes or DNN features; SSE/SSE2 presumed on x86-64, SSE4.1/AVX2 picked at run time.
    set(OPUS_BUILD_SHARED_LIBRARY OFF CACHE BOOL "" FORCE)
    set(OPUS_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(OPUS_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
    set(OPUS_CUSTOM_MODES OFF CACHE BOOL "" FORCE)
    set(OPUS_ENABLE_FLOAT_API ON CACHE BOOL "" FORCE)
    set(OPUS_DRED OFF CACHE BOOL "" FORCE)
    set(OPUS_OSCE OFF CACHE BOOL "" FORCE)
    set(OPUS_INSTALL_PKG_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
    set(OPUS_INSTALL_CMAKE_CONFIG_MODULE OFF CACHE BOOL "" FORCE)
    add_subdirectory(third_party/opus EXCLUDE_FROM_ALL SYSTEM)

    # Static SDL3 for `ame` and test_host_input. The Wayland, X11, PipeWire, PulseAudio, ALSA and libusb backends are
    # still dlopen()ed at run time (SDL_DEPS_SHARED, upstream default).
    set(SDL_SHARED OFF CACHE BOOL "" FORCE)
    set(SDL_STATIC ON CACHE BOOL "" FORCE)
    set(SDL_TEST_LIBRARY OFF CACHE BOOL "" FORCE)
    set(SDL_TESTS OFF CACHE BOOL "" FORCE)
    set(SDL_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(SDL_INSTALL OFF CACHE BOOL "" FORCE)
    set(SDL_UNINSTALL OFF CACHE BOOL "" FORCE)
    set(SDL_CAMERA OFF CACHE BOOL "" FORCE)
    set(SDL_DIALOG OFF CACHE BOOL "" FORCE)
    set(SDL_TRAY OFF CACHE BOOL "" FORCE)
    if(AME_SDL3)
        add_subdirectory(third_party/SDL EXCLUDE_FROM_ALL SYSTEM)
    endif()
endblock()

if(UNIX AND NOT APPLE)
    find_package(PkgConfig REQUIRED)
    if(AME_ENABLE_RDNA2_ORACLE)
        pkg_check_modules(LIBDRM_AMDGPU IMPORTED_TARGET libdrm_amdgpu libdrm)
        if(NOT LIBDRM_AMDGPU_FOUND)
            message(STATUS "libdrm_amdgpu not found; disabling RDNA2 hardware oracle")
            set(AME_ENABLE_RDNA2_ORACLE OFF)
        endif()
    endif()
else()
    set(AME_ENABLE_RDNA2_ORACLE OFF)
endif()

function(ame_configure_warnings target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus /arch:AVX2)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Wno-unused-parameter -march=x86-64-v3)
    endif()
endfunction()

add_library(ame_dragonbox STATIC
    third_party/dragonbox/source/dragonbox_to_chars.cpp
)
target_include_directories(ame_dragonbox PUBLIC third_party/dragonbox/include)

add_library(ame_common STATIC
    src/common/config.cpp
    src/common/log.cpp
    src/common/mem_stats.cpp
    src/common/pe_image.cpp
)
target_include_directories(ame_common PUBLIC src)
target_link_libraries(ame_common PUBLIC ame_dragonbox Threads::Threads)
ame_configure_warnings(ame_common)
# NVTX ranges on the CPU phases (src/common/nvtx.hpp) for Nsight Systems timelines. The headers come with Nsight
# Systems or CUDA (AME_NVTX_INCLUDE_DIR overrides); OFF compiles the ranges out.
if(AME_NVTX)
    file(GLOB AME_NVTX_HINTS LIST_DIRECTORIES true "/opt/nvidia/nsight-systems/*/target-linux-x64/nvtx/include"
         "/usr/local/cuda*/include")
    find_path(AME_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${AME_NVTX_HINTS})
    if(NOT AME_NVTX_INCLUDE_DIR)
        message(FATAL_ERROR "AME_NVTX: nvtx3/nvToolsExt.h not found; set AME_NVTX_INCLUDE_DIR")
    endif()
    target_include_directories(ame_common SYSTEM PUBLIC "${AME_NVTX_INCLUDE_DIR}")
    target_compile_definitions(ame_common PUBLIC AME_NVTX=1)
    target_link_libraries(ame_common PUBLIC ${CMAKE_DL_LIBS})
endif()

if(WIN32)
    set(PLATFORM_SOURCES
        src/platform/host_cpu.cpp
        src/platform/host_display_win32.cpp
        src/platform/host_file_win32.cpp
        src/platform/host_library_win32.cpp
        src/platform/host_sync_portable.cpp
        src/platform/host_sync_win32.cpp
        src/platform/host_vm_win32.cpp
        src/platform/host_write_tracker_win32.cpp
        src/platform/native_exec_win32.cpp
    )
else()
    set(PLATFORM_SOURCES
        src/platform/host_cpu.cpp
        src/platform/host_display_linux.cpp
        src/platform/host_file_posix.cpp
        src/platform/host_library_posix.cpp
        src/platform/host_sync_portable.cpp
        src/platform/host_sync_linux.cpp
        src/platform/host_vm_linux.cpp
        src/platform/host_write_tracker_linux.cpp
        src/platform/native_exec_linux.cpp
    )
endif()

list(APPEND PLATFORM_SOURCES src/platform/host_input.cpp src/platform/host_input_script.cpp
    src/platform/host_write_tracker.cpp)

add_library(ame_platform STATIC ${PLATFORM_SOURCES})
target_link_libraries(ame_platform PUBLIC ame_common Threads::Threads ${CMAKE_DL_LIBS})
if(WIN32)
    # VirtualAlloc2 / MapViewOfFile3 placeholders (host_vm_win32.cpp)
    target_link_libraries(ame_platform PUBLIC onecore)
endif()
ame_configure_warnings(ame_platform)

add_library(ame_nt STATIC
    src/nt/apiset.cpp
    src/nt/handle_table.cpp
    src/nt/guest_clock.cpp
    src/nt/sync_objects.cpp
    src/nt/vfs.cpp
    src/nt/kusd.cpp
    src/nt/ldr.cpp
    src/nt/memory_space.cpp
    src/nt/registry.cpp
    src/nt/syscall_dispatcher.cpp
    src/nt/thread_watch.cpp
    src/nt/title_quirks.cpp
    src/nt/direct_syscall.cpp
    src/nt/syscalls/file.cpp
    src/nt/syscalls/process_thread.cpp
    src/nt/syscalls/registry.cpp
    src/nt/syscalls/sync.cpp
    src/nt/syscalls/system_object.cpp
    src/nt/syscalls/token.cpp
    src/nt/syscalls/vm.cpp
    src/nt/pe_loader.cpp
    src/nt/runtime.cpp
)
target_link_libraries(ame_nt PUBLIC ame_platform)
ame_configure_warnings(ame_nt)
# native_exec_linux's DPC trampoline calls back into ame_nt (ame_dpc_bridge); declare the cycle so binaries that
# only reach ame_platform through ame_xbox (e.g. ame-dev) still link.
target_link_libraries(ame_platform INTERFACE ame_nt)

add_library(ame_xbox STATIC
    src/xbox/appcore.cpp
    src/xbox/audio.cpp
    src/xbox/combase.cpp
    src/xbox/dstorage.cpp
    src/xbox/dstorage_bcpack.cpp
    src/xbox/dstorage_bcpack_tables.cpp
    src/xbox/fidelityfx.cpp
    src/xbox/gameinput.cpp
    src/xbox/mmdevapi.cpp
    src/xbox/shape_xma.cpp
    src/xbox/d3d12/bindless_heap.cpp
    src/xbox/d3d12/bvh_builder.cpp
    src/xbox/d3d12/bvh_check.cpp
    src/xbox/d3d12/command_descriptors.cpp
    src/xbox/d3d12/command_execute.cpp
    src/xbox/d3d12/command_graphics.cpp
    src/xbox/d3d12/command_indirect.cpp
    src/xbox/d3d12/command_list.cpp
    src/xbox/d3d12/command_queries.cpp
    src/xbox/d3d12/command_queue_exec.cpp
    src/xbox/d3d12/descriptor_audit.cpp
    src/xbox/d3d12/descriptors.cpp
    src/xbox/d3d12/device.cpp
    src/xbox/d3d12/frame_dump.cpp
    src/xbox/d3d12/gpu_profile.cpp
    src/xbox/d3d12/graphics_pipeline.cpp
    src/xbox/d3d12/memory_wait.cpp
    src/xbox/d3d12/overlay.cpp
    src/xbox/d3d12/present_color.cpp
    src/xbox/d3d12/root_signature.cpp
    src/xbox/d3d12/shader_dump.cpp
    src/xbox/d3d12/submission_crumbs.cpp
    src/xbox/d3d12/native_rt.cpp
    src/xbox/d3d12/texture_blit.cpp
    src/xbox/d3d12/texture_layout.cpp
    src/xbox/d3d12/translation_cache.cpp
    src/xbox/d3d12/present.cpp
    src/xbox/d3d12/aftermath.cpp
    src/xbox/d3d12/cpu_detile.cpp
    src/xbox/d3d12/renderdoc.cpp
    src/xbox/d3d12/vk_backend.cpp
    src/xbox/d3d12/vk_images.cpp
    src/xbox/d3d12/vk_present.cpp
    src/xbox/graphics_stubs.cpp
    src/xbox/hle_com.cpp
    src/xbox/hle_environment.cpp
    src/xbox/hle_image.cpp
    src/xbox/hle_registry.cpp
    src/xbox/system_dlls.cpp
    src/xbox/user32.cpp
    src/xbox/ws2_32.cpp
    src/xbox/xapu_opus.cpp
    src/xbox/xasync.cpp
    src/xbox/xgameruntime.cpp
    src/xbox/xdisplay.cpp
    src/xbox/xgamesave.cpp
    src/xbox/xpersistentlocalstorage.cpp
    src/xbox/xstore.cpp
    src/xbox/xma2.cpp
    src/xbox/xma2_tables.cpp
    src/xbox/xmem.cpp
)
# d3d12_xs translates title shaders (ame_shader) and runs them on Vulkan.
target_link_libraries(ame_xbox PUBLIC ame_nt PRIVATE ZLIB::ZLIB ame_shader ame_shader_build_id Vulkan::Vulkan)
target_compile_definitions(ame_xbox PRIVATE "AME_VERSION=\"${AME_VERSION}\"")
ame_configure_warnings(ame_xbox)
# XApu DecodeOpus needs libopus (vendored); without it Opus voices decode to nothing.
if(TARGET Opus::opus)
    target_link_libraries(ame_xbox PRIVATE Opus::opus)
    target_compile_definitions(ame_xbox PRIVATE AME_HAVE_OPUS=1)
endif()

add_library(ame_shader STATIC
    src/shader/dxbc.cpp
    src/shader/xbox_container.cpp
    src/shader/gfx10_isa.cpp
    src/shader/resource_tracker.cpp
    src/shader/image_class_inference.cpp
    src/shader/ir.cpp
    src/shader/structurize.cpp
    src/shader/lane_analysis.cpp
    src/shader/spirv_emit.cpp
    src/shader/spirv_emit_f64.cpp
    src/shader/spirv_emit_graphics.cpp
    src/shader/spirv_emit_image.cpp
    src/shader/spirv_emit_lds.cpp
    src/shader/spirv_emit_memory.cpp
    src/shader/spirv_emit_operands.cpp
    src/shader/spirv_emit_salu.cpp
    src/shader/spirv_emit_valu.cpp
    src/shader/spirv_emit_wave.cpp
    src/shader/spirv_module.cpp
    src/shader/spirv_softbvh.cpp
    src/shader/compiler.cpp
    src/shader/graphics.cpp
    src/shader/spirv_optimize.cpp
    src/shader/spirv_ssa.cpp
    src/shader/serialize.cpp
    src/shader/tir.cpp
    src/shader/tir_lower.cpp
    src/shader/tir_lower_graphics.cpp
    src/shader/tir_lower_image.cpp
    src/shader/tir_lower_memory.cpp
    src/shader/tir_lower_operands.cpp
    src/shader/tir_lower_salu.cpp
    src/shader/tir_lower_subgroup.cpp
    src/shader/tir_lower_valu.cpp
    src/shader/tir_passes.cpp
    src/shader/tir_raylog.cpp
    src/shader/tir_raytrace.cpp
    src/shader/tir_spirv.cpp
    src/shader/tir_wave64.cpp
)
# The SPIR-V optimizer runs on every translated module at PSO creation, so it is part of the runtime.
target_link_libraries(ame_shader PUBLIC ame_common ZLIB::ZLIB PRIVATE SPIRV-Headers::SPIRV-Headers SPIRV-Tools-opt)
ame_configure_warnings(ame_shader)

# shader::translatorBuildId(): d3d12_xs's translation cache reuses results only from a translator built from the
# same sources, so the id hashes them (regenerated, and only rewritten, when one of them changes).
file(GLOB AME_TRANSLATOR_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shader/*.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/shader/*.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/shader/*.inc" "${CMAKE_CURRENT_SOURCE_DIR}/src/common/*.hpp")
list(APPEND AME_TRANSLATOR_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SPIRV-Tools/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SPIRV-Tools/CHANGES"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/SPIRV-Headers/README.md"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/xbox/d3d12/translation_cache.hpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/xbox/d3d12/translation_cache.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/translator_build_id.cmake")
set(AME_TRANSLATOR_SOURCE_LIST "${CMAKE_CURRENT_BINARY_DIR}/generated/translator_sources.txt")
list(JOIN AME_TRANSLATOR_SOURCES "\n" AME_TRANSLATOR_SOURCE_LINES)
file(CONFIGURE OUTPUT "${AME_TRANSLATOR_SOURCE_LIST}" CONTENT "${AME_TRANSLATOR_SOURCE_LINES}\n")
set(AME_SHADER_BUILD_ID_CPP "${CMAKE_CURRENT_BINARY_DIR}/generated/translator_build_id.cpp")
add_custom_command(
    OUTPUT "${AME_SHADER_BUILD_ID_CPP}"
    COMMAND "${CMAKE_COMMAND}" "-DROOT=${CMAKE_CURRENT_SOURCE_DIR}" "-DLIST=${AME_TRANSLATOR_SOURCE_LIST}"
            "-DOUT=${AME_SHADER_BUILD_ID_CPP}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/translator_build_id.cmake"
    DEPENDS ${AME_TRANSLATOR_SOURCES} "${AME_TRANSLATOR_SOURCE_LIST}"
    COMMENT "Hashing the shader translator sources"
    VERBATIM)
add_library(ame_shader_build_id STATIC "${AME_SHADER_BUILD_ID_CPP}")
target_include_directories(ame_shader_build_id PUBLIC src)
ame_configure_warnings(ame_shader_build_id)

# In-process SPIR-V validation / (dis)assembly for the dev tools and tests; kept out of the runtime binary.
add_library(ame_shader_validate STATIC src/shader/spirv_validate.cpp)
target_link_libraries(ame_shader_validate PUBLIC ame_common PRIVATE SPIRV-Tools-static)
ame_configure_warnings(ame_shader_validate)

if(AME_ENABLE_RDNA2_ORACLE)
    add_library(ame_rdna2_oracle STATIC
        src/rdna2_oracle/amdgpu_umd.cpp
        src/rdna2_oracle/vk_runner.cpp
        src/rdna2_oracle/validator.cpp
    )
    target_link_libraries(ame_rdna2_oracle PUBLIC ame_shader Vulkan::Vulkan PkgConfig::LIBDRM_AMDGPU)
    ame_configure_warnings(ame_rdna2_oracle)
endif()

# Host window, input and audio output (SDL3 on Linux and Windows). Only the `ame` launcher and its tests link it;
# with AME_SDL3=OFF the null backends keep the launcher headless and silent.
if(AME_SDL3)
    add_library(ame_host_ui STATIC
        src/platform/host_audio_sdl.cpp
        src/platform/host_window_sdl.cpp
        src/platform/host_window_sdl_input.cpp
    )
    target_link_libraries(ame_host_ui PUBLIC ame_platform PRIVATE SDL3::SDL3)
else()
    message(STATUS "AME_SDL3=OFF; `ame` will only run headless (--no-window)")
    add_library(ame_host_ui STATIC src/platform/host_audio_null.cpp src/platform/host_window_null.cpp)
    target_link_libraries(ame_host_ui PUBLIC ame_platform)
endif()
ame_configure_warnings(ame_host_ui)

# 1. Runtime launcher (lean, no dev/oracle tooling)
add_executable(ame src/apps/launcher/main.cpp)
target_link_libraries(ame PRIVATE ame_xbox ame_shader ame_host_ui)
ame_configure_warnings(ame)

# 2. Offline conversion tool (shader/asset translation & caching)
add_executable(ame-convert src/apps/convert/main.cpp)
target_link_libraries(ame-convert PRIVATE ame_shader)
ame_configure_warnings(ame-convert)

# 3. Developer inspection, coverage census, and hardware oracle CLI
add_executable(ame-dev
    src/apps/dev/diff_accel.cpp
    src/apps/dev/diff_graphics.cpp
    src/apps/dev/diff_rt.cpp
    src/apps/dev/diff_runner.cpp
    src/apps/dev/diff_shaders.cpp
    src/apps/dev/rt_scene.cpp
    src/apps/dev/main.cpp
    src/apps/dev/replay_bink.cpp
    src/apps/dev/shader_archive.cpp
    src/apps/dev/time_shaders.cpp
    src/apps/dev/validate_shaders.cpp
)
target_link_libraries(ame-dev PRIVATE ame_xbox ame_shader ame_shader_validate SPIRV-Headers::SPIRV-Headers
                                      SPIRV-Tools-static Vulkan::Vulkan ZLIB::ZLIB)
# bench-shaders forks per driver compile and reads perf counters and /proc.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(ame-dev PRIVATE src/apps/dev/bench_shaders.cpp)
    target_compile_definitions(ame-dev PRIVATE AME_HAS_BENCH_SHADERS=1)
endif()
if(AME_ENABLE_RDNA2_ORACLE)
    target_link_libraries(ame-dev PRIVATE ame_rdna2_oracle)
    target_compile_definitions(ame-dev PRIVATE AME_HAS_RDNA2_ORACLE=1)
endif()
ame_configure_warnings(ame-dev)

if(AME_BUILD_TESTS)
    enable_testing()

    # The d3d12_xs slot header and API-surface doc are generated (tools/d3d12x/); fail when they are stale.
    find_program(PYTHON3_BIN python3)
    if(PYTHON3_BIN)
        add_test(NAME d3d12x_slots_up_to_date
            COMMAND "${PYTHON3_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/d3d12x/gen_vtables.py" emit-cpp
                    --json "${CMAKE_CURRENT_SOURCE_DIR}/tools/d3d12x/data/vtables.json"
                    --check "${CMAKE_CURRENT_SOURCE_DIR}/src/xbox/d3d12/d3d12x_slots.hpp")
        # The present overlay's embedded font bitmap is generated from the vendored PCF (tools/fonts/).
        add_test(NAME overlay_font_up_to_date
            COMMAND "${PYTHON3_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/fonts/pcf_to_bitmap.py" --check)
        # The SPIR-V of d3d12_xs's own compute shaders (the detile and present colour passes) is compiled from GLSL
        # (tools/shaders/).
        add_test(NAME detile_spirv_up_to_date
            COMMAND "${PYTHON3_BIN}" "${CMAKE_CURRENT_SOURCE_DIR}/tools/shaders/compile_spirv.py" --check)
        set_tests_properties(detile_spirv_up_to_date PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # Environment variable parsing (common/env.hpp): flags, numbers, choices and their warnings.
    add_executable(test_env tests/test_env.cpp)
    target_link_libraries(test_env PRIVATE ame_common)
    ame_configure_warnings(test_env)
    add_test(NAME env COMMAND test_env)

    # Settings (common/config.hpp): loading, the startup line, the translation key, overrides, documentation.
    add_executable(test_config tests/test_config.cpp)
    target_link_libraries(test_config PRIVATE ame_common)
    target_compile_definitions(test_config PRIVATE "AME_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"")
    ame_configure_warnings(test_config)
    add_test(NAME config COMMAND test_config)

    if(NOT WIN32)
        # Queued logger (common/log.hpp): order, format, drop accounting, flush on exit and on fatal paths.
        add_executable(test_log tests/test_log.cpp)
        target_link_libraries(test_log PRIVATE ame_common)
        ame_configure_warnings(test_log)
        add_test(NAME log COMMAND test_log)
    endif()

    # Present overlay: PSO compile counters and overlay show / hide timing.
    add_executable(test_d3d12_overlay tests/test_d3d12_overlay.cpp)
    target_link_libraries(test_d3d12_overlay PRIVATE ame_xbox)
    ame_configure_warnings(test_d3d12_overlay)
    add_test(NAME d3d12_overlay COMMAND test_d3d12_overlay)

    # GetFrameStatisticsX entries as GTA 6 reads them.
    add_executable(test_d3d12_frame_statistics tests/test_d3d12_frame_statistics.cpp)
    target_link_libraries(test_d3d12_frame_statistics PRIVATE ame_xbox)
    ame_configure_warnings(test_d3d12_frame_statistics)
    add_test(NAME d3d12_frame_statistics COMMAND test_d3d12_frame_statistics)

    # Buffer V# checks as RDNA2 untyped MUBUF accesses read the descriptor.
    add_executable(test_d3d12_buffer_descriptor tests/test_d3d12_buffer_descriptor.cpp)
    target_link_libraries(test_d3d12_buffer_descriptor PRIVATE ame_xbox)
    ame_configure_warnings(test_d3d12_buffer_descriptor)
    add_test(NAME d3d12_buffer_descriptor COMMAND test_d3d12_buffer_descriptor)

    # Opt-in FidelityFX upscaler HLE stub (AME_UPSCALER=native|noop|passthrough) and D3D12 passthrough blit.
    add_executable(test_fidelityfx tests/test_fidelityfx.cpp)
    target_link_libraries(test_fidelityfx PRIVATE ame_xbox Vulkan::Vulkan)
    target_compile_definitions(test_fidelityfx PRIVATE
        "AME_TEST_SCRATCH_DIR=\"${CMAKE_CURRENT_BINARY_DIR}/test_scratch/fidelityfx\"")
    ame_configure_warnings(test_fidelityfx)
    add_test(NAME fidelityfx COMMAND test_fidelityfx)
    add_test(NAME fidelityfx_amd COMMAND test_fidelityfx)
    add_test(NAME fidelityfx_vvl COMMAND test_fidelityfx)
    add_test(NAME fidelityfx_amd_vvl COMMAND test_fidelityfx)
    set_tests_properties(fidelityfx_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(fidelityfx_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")
    set_tests_properties(fidelityfx_amd_vvl PROPERTIES ENVIRONMENT
        "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # d3d12_xs translation cache: MD5, the translation result encodings, hits / misses / damaged entries.
    add_executable(test_translation_cache tests/test_translation_cache.cpp)
    target_link_libraries(test_translation_cache PRIVATE ame_xbox ame_shader ame_shader_build_id)
    target_compile_definitions(test_translation_cache PRIVATE "AME_SOURCE_DIR=\"${CMAKE_CURRENT_SOURCE_DIR}\"")
    ame_configure_warnings(test_translation_cache)
    add_test(NAME translation_cache COMMAND test_translation_cache)

    # HDR output: colour conversions, swapchain format choice, the XDisplay HDR decision, and present_color.comp
    # plus the presenter's conversion path when a Vulkan device exists.
    add_executable(test_present_color tests/test_present_color.cpp)
    target_link_libraries(test_present_color PRIVATE ame_xbox)
    ame_configure_warnings(test_present_color)
    add_test(NAME present_color COMMAND test_present_color)
    # The presenter part needs VK_EXT_headless_surface presentation, which RADV has and the NVIDIA driver does not.
    add_test(NAME present_color_amd COMMAND test_present_color)
    set_tests_properties(present_color_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Per-title quirks: the table lookup and the watchdog hold (policy, thread match, held tick waits).
    add_executable(test_title_quirks tests/test_title_quirks.cpp)
    target_link_libraries(test_title_quirks PRIVATE ame_nt)
    ame_configure_warnings(test_title_quirks)
    add_test(NAME title_quirks COMMAND test_title_quirks)

    # Guest time: pause arithmetic, monotonic reads under concurrent pauses, NT timeouts shifted by a pause.
    add_executable(test_guest_clock tests/test_guest_clock.cpp)
    target_link_libraries(test_guest_clock PRIVATE ame_nt)
    ame_configure_warnings(test_guest_clock)
    add_test(NAME guest_clock COMMAND test_guest_clock)

    # Page write tracking (platform::write_tracker): private memory, section views and aliases, overlapping watches,
    # remaps, soft-dirty epochs, and the off switch callers fall back from.
    add_executable(test_write_tracker tests/test_write_tracker.cpp)
    target_link_libraries(test_write_tracker PRIVATE ame_platform)
    ame_configure_warnings(test_write_tracker)
    add_test(NAME write_tracker COMMAND test_write_tracker)
    if(NOT WIN32)
        add_test(NAME write_tracker_soft_dirty COMMAND test_write_tracker)
        set_tests_properties(write_tracker_soft_dirty PROPERTIES ENVIRONMENT AME_WRITE_TRACKER=soft-dirty)
    endif()
    add_test(NAME write_tracker_off COMMAND test_write_tracker)
    set_tests_properties(write_tracker_off PROPERTIES ENVIRONMENT AME_WRITE_TRACKER=off)
    add_test(NAME write_tracker_no_fault_gate COMMAND test_write_tracker)
    set_tests_properties(write_tracker_no_fault_gate PROPERTIES ENVIRONMENT AME_HARVEST_FAULT_GATE=0)
    # WriteTracker cost at tens of thousands of watches; prints timings, skips (77) without uffd_wp.
    add_executable(test_write_tracker_bench tests/test_write_tracker_bench.cpp)
    target_link_libraries(test_write_tracker_bench PRIVATE ame_platform)
    ame_configure_warnings(test_write_tracker_bench)
    add_test(NAME write_tracker_bench COMMAND test_write_tracker_bench)
    set_tests_properties(write_tracker_bench PROPERTIES SKIP_RETURN_CODE 77)

    # Multi-threaded CPU block-slab detiler: bit-exact parity with detile.comp across 256B/4KB/64KB swizzle modes.
    add_executable(test_cpu_detile tests/test_cpu_detile.cpp src/xbox/d3d12/cpu_detile.cpp)
    target_include_directories(test_cpu_detile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_cpu_detile PRIVATE Threads::Threads)
    ame_configure_warnings(test_cpu_detile)
    add_test(NAME cpu_detile COMMAND test_cpu_detile)

    # AME_BVH_CHECK's tree and counter checks for XboxBvhBuilder.dll's bottom-up kernels.
    add_executable(test_bvh_check tests/test_bvh_check.cpp src/xbox/d3d12/bvh_check.cpp)
    target_include_directories(test_bvh_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    ame_configure_warnings(test_bvh_check)
    add_test(NAME bvh_check COMMAND test_bvh_check)
    # diff-rt's CPU-written XDXR structures against brute force on the intersection unit model; shadow tables.
    add_executable(test_rt_scene tests/test_rt_scene.cpp src/apps/dev/rt_scene.cpp)
    target_include_directories(test_rt_scene PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_rt_scene PRIVATE Vulkan::Vulkan)
    ame_configure_warnings(test_rt_scene)
    add_test(NAME rt_scene COMMAND test_rt_scene)
    add_executable(test_raw_cells tests/test_raw_cells.cpp)
    target_include_directories(test_raw_cells PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    ame_configure_warnings(test_raw_cells)
    add_test(NAME raw_cells COMMAND test_raw_cells)
    # The best-fit suballocator of VkImageCache's memory blocks, and the block-size simulation.
    add_executable(test_range_allocator tests/test_range_allocator.cpp)
    target_include_directories(test_range_allocator PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    ame_configure_warnings(test_range_allocator)
    add_test(NAME range_allocator COMMAND test_range_allocator)

    # XMA2 decoder: codebooks, transforms, crafted bitstreams, fuzzing and the reference vectors.
    add_executable(test_xma2 tests/test_xma2.cpp)
    target_link_libraries(test_xma2 PRIVATE ame_xbox)
    target_compile_definitions(test_xma2 PRIVATE "AME_XMA2_FIXTURES=\"${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures/xma2\"")
    ame_configure_warnings(test_xma2)
    add_test(NAME xma2 COMMAND test_xma2)
    if(TARGET Opus::opus)
        # XApu DecodeOpus: a libopus round trip through OpusStream, and title AWC Opus streams (AME_OPUS_SAMPLES).
        add_executable(test_xapu_opus tests/test_xapu_opus.cpp)
        target_link_libraries(test_xapu_opus PRIVATE ame_xbox Opus::opus)
        ame_configure_warnings(test_xapu_opus)
        add_test(NAME xapu_opus COMMAND test_xapu_opus)
        set_tests_properties(xapu_opus PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    # MMDevice API / SpatialAudioClient COM lifecycle, ITU stereo downmix, volume/EOS, clipping and clock.
    add_executable(test_mmdevapi tests/test_mmdevapi.cpp)
    target_link_libraries(test_mmdevapi PRIVATE ame_xbox)
    ame_configure_warnings(test_mmdevapi)
    add_test(NAME mmdevapi COMMAND test_mmdevapi)

    add_executable(test_native_exec tests/test_native_exec.cpp)
    target_link_libraries(test_native_exec PRIVATE ame_xbox)
    ame_configure_warnings(test_native_exec)
    add_test(NAME native_exec COMMAND test_native_exec)

    if(NOT WIN32)
        add_executable(test_host_fault_report tests/test_host_fault_report.cpp)
        target_link_libraries(test_host_fault_report PRIVATE ame_xbox)
        ame_configure_warnings(test_host_fault_report)
        add_test(NAME host_fault_report COMMAND test_host_fault_report)
    endif()

    # Input snapshot buffer, SDL event translation (synthetic events, no display) and GameInput mapping.
    add_executable(test_host_input tests/test_host_input.cpp)
    target_link_libraries(test_host_input PRIVATE ame_xbox ame_host_ui)
    if(AME_SDL3)
        target_link_libraries(test_host_input PRIVATE SDL3::SDL3)
        target_compile_definitions(test_host_input PRIVATE AME_HAS_SDL3=1)
    endif()
    ame_configure_warnings(test_host_input)
    add_test(NAME host_input COMMAND test_host_input)

    add_executable(test_ntdll_live tests/test_ntdll_live.cpp)
    target_link_libraries(test_ntdll_live PRIVATE ame_xbox)
    ame_configure_warnings(test_ntdll_live)
    # Feed the vendored GameOS sysroot (if present) so the live boot test runs under ctest instead of skipping.
    set(AME_VENDORED_NTDLL "${CMAKE_CURRENT_SOURCE_DIR}/sysroot/Windows/System32/ntdll.dll")
    if(EXISTS "${AME_VENDORED_NTDLL}")
        add_test(NAME ntdll_live COMMAND test_ntdll_live "${AME_VENDORED_NTDLL}")
    else()
        add_test(NAME ntdll_live COMMAND test_ntdll_live)
    endif()

    # Raw global addresses through d3d12_xs's guest address table on Vulkan; skipped (77) without a usable device.
    add_executable(test_vk_address_table tests/test_vk_address_table.cpp)
    target_link_libraries(test_vk_address_table PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_address_table)
    add_test(NAME vk_address_table COMMAND test_vk_address_table)
    add_test(NAME vk_address_table_tir COMMAND test_vk_address_table)
    set_tests_properties(vk_address_table vk_address_table_tir PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_address_table_tir PROPERTIES ENVIRONMENT "AME_SHADER_IR=1;AME_SHADER_IR_CS=1")

    # Per-page host-pointer imports against sparse rebinds into one long-lived import (prints the costs).
    add_executable(test_vk_import_bench tests/test_vk_import_bench.cpp)
    target_link_libraries(test_vk_import_bench PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_import_bench)
    add_test(NAME vk_import_bench COMMAND test_vk_import_bench)
    add_test(NAME vk_import_bench_amd COMMAND test_vk_import_bench)
    set_tests_properties(vk_import_bench vk_import_bench_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_import_bench_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Vulkan VRAM residency: memory budget, priority, pageable device-local memory, and host-memory overflow fallback.
    add_executable(test_vk_memory_residency tests/test_vk_memory_residency.cpp)
    target_link_libraries(test_vk_memory_residency PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_memory_residency)
    add_test(NAME vk_memory_residency COMMAND test_vk_memory_residency)
    add_test(NAME vk_memory_residency_amd COMMAND test_vk_memory_residency)
    add_test(NAME vk_memory_residency_vvl COMMAND test_vk_memory_residency)
    set_tests_properties(vk_memory_residency vk_memory_residency_amd vk_memory_residency_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_memory_residency_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_memory_residency_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # AME_VK_VALIDATION=threads: the layer's thread-safety checks alone report a command pool shared by two threads.
    add_executable(test_vk_thread_safety tests/test_vk_thread_safety.cpp)
    target_link_libraries(test_vk_thread_safety PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_thread_safety)
    add_test(NAME vk_thread_safety COMMAND test_vk_thread_safety)
    add_test(NAME vk_thread_safety_amd COMMAND test_vk_thread_safety)
    set_tests_properties(vk_thread_safety vk_thread_safety_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_thread_safety_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Dedicated image allocations spilled to host memory from several threads at once, as during the title's load.
    add_executable(test_vk_overflow_alloc_stress tests/test_vk_overflow_alloc_stress.cpp)
    target_link_libraries(test_vk_overflow_alloc_stress PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_overflow_alloc_stress)
    add_test(NAME vk_overflow_alloc_stress COMMAND test_vk_overflow_alloc_stress)
    add_test(NAME vk_overflow_alloc_stress_amd COMMAND test_vk_overflow_alloc_stress)
    set_tests_properties(vk_overflow_alloc_stress vk_overflow_alloc_stress_amd PROPERTIES SKIP_RETURN_CODE 77
        ENVIRONMENT "AME_STRESS_SECONDS=5;AME_VK_ADDRESS_REPORT=1")
    set_tests_properties(vk_overflow_alloc_stress_amd PROPERTIES ENVIRONMENT
        "AME_STRESS_SECONDS=5;AME_VK_ADDRESS_REPORT=1;AME_VK_DEVICE=AMD")

    # RGB9E5 images held as B10G11R11 (forced on any device): which images, conversion on upload and readback.
    add_executable(test_rgb9e5_substitute tests/test_rgb9e5_substitute.cpp)
    target_link_libraries(test_rgb9e5_substitute PRIVATE ame_xbox)
    ame_configure_warnings(test_rgb9e5_substitute)
    add_test(NAME rgb9e5_substitute COMMAND test_rgb9e5_substitute)
    add_test(NAME rgb9e5_substitute_amd COMMAND test_rgb9e5_substitute)
    set_tests_properties(rgb9e5_substitute rgb9e5_substitute_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(rgb9e5_substitute_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # CPU-staged uploads hold guest memory as of their submission: writes after the staging copy are staged again.
    add_executable(test_vk_restage tests/test_vk_restage.cpp)
    target_link_libraries(test_vk_restage PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_restage)
    add_test(NAME vk_restage COMMAND test_vk_restage)
    add_test(NAME vk_restage_amd COMMAND test_vk_restage)
    set_tests_properties(vk_restage vk_restage_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_restage_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # LINEAR textures whose row pitch is wider than their rows upload row for row, staged by the CPU or copied by the GPU.
    add_executable(test_vk_linear_pitch tests/test_vk_linear_pitch.cpp)
    target_link_libraries(test_vk_linear_pitch PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_linear_pitch)
    add_test(NAME vk_linear_pitch COMMAND test_vk_linear_pitch)
    add_test(NAME vk_linear_pitch_amd COMMAND test_vk_linear_pitch)
    set_tests_properties(vk_linear_pitch vk_linear_pitch_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_linear_pitch_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Reported writes (DirectStorage, XMem copies) upload only the levels they touch; other writes every level.
    add_executable(test_vk_partial_reload tests/test_vk_partial_reload.cpp)
    target_link_libraries(test_vk_partial_reload PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_partial_reload)
    add_test(NAME vk_partial_reload COMMAND test_vk_partial_reload)
    add_test(NAME vk_partial_reload_amd COMMAND test_vk_partial_reload)
    set_tests_properties(vk_partial_reload vk_partial_reload_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_partial_reload_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # A streamed texture array whose top level is unmapped loads its mapped levels, slice by slice.
    add_executable(test_vk_partial_array tests/test_vk_partial_array.cpp)
    target_link_libraries(test_vk_partial_array PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_partial_array)
    add_test(NAME vk_partial_array COMMAND test_vk_partial_array)
    add_test(NAME vk_partial_array_amd COMMAND test_vk_partial_array)
    set_tests_properties(vk_partial_array vk_partial_array_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_partial_array_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Unmapped levels of an image in memory another image used before read zero, not that image's bytes.
    add_executable(test_vk_image_stale_memory tests/test_vk_image_stale_memory.cpp)
    target_link_libraries(test_vk_image_stale_memory PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_stale_memory)
    add_test(NAME vk_image_stale_memory COMMAND test_vk_image_stale_memory)
    add_test(NAME vk_image_stale_memory_amd COMMAND test_vk_image_stale_memory)
    set_tests_properties(vk_image_stale_memory vk_image_stale_memory_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_stale_memory_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # At the VRAM budget images take other buckets' device-local block space, and mostly free host blocks drain.
    add_executable(test_vk_image_placement tests/test_vk_image_placement.cpp)
    target_link_libraries(test_vk_image_placement PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_placement)
    add_test(NAME vk_image_placement COMMAND test_vk_image_placement)
    add_test(NAME vk_image_placement_amd COMMAND test_vk_image_placement)
    set_tests_properties(vk_image_placement vk_image_placement_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_placement_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Translations share the guest-write harvest that started after the point their work was submitted at.
    add_executable(test_vk_harvest_points tests/test_vk_harvest_points.cpp)
    target_link_libraries(test_vk_harvest_points PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_harvest_points)
    add_test(NAME vk_harvest_points COMMAND test_vk_harvest_points)
    add_test(NAME vk_harvest_points_amd COMMAND test_vk_harvest_points)
    set_tests_properties(vk_harvest_points vk_harvest_points_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_harvest_points_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Guest-write harvests walking GiBs of watched textures in scattered views: five queue threads taking them under
    # the image cache's lock vs before it, and a modelled frame needing harvests after each translation's start vs
    # after its ExecuteCommandLists. Prints timings; skips (77) without uffd_wp or a Vulkan device.
    add_executable(test_image_harvest_bench tests/test_image_harvest_bench.cpp)
    target_link_libraries(test_image_harvest_bench PRIVATE ame_xbox)
    ame_configure_warnings(test_image_harvest_bench)
    add_test(NAME image_harvest_bench COMMAND test_image_harvest_bench)
    set_tests_properties(image_harvest_bench PROPERTIES SKIP_RETURN_CODE 77)

    # Image ids stay unique across replacements at the same VA, also when the driver reuses a destroyed handle.
    add_executable(test_vk_image_identity tests/test_vk_image_identity.cpp)
    target_link_libraries(test_vk_image_identity PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_identity)
    add_test(NAME vk_image_identity COMMAND test_vk_image_identity)
    add_test(NAME vk_image_identity_amd COMMAND test_vk_image_identity)
    set_tests_properties(vk_image_identity vk_image_identity_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_identity_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Idle sampled images evicted under the VRAM budget and reloaded, never while in flight or bindless-referenced.
    add_executable(test_vk_image_eviction tests/test_vk_image_eviction.cpp)
    target_link_libraries(test_vk_image_eviction PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_eviction)
    add_test(NAME vk_image_eviction COMMAND test_vk_image_eviction)
    add_test(NAME vk_image_eviction_amd COMMAND test_vk_image_eviction)
    add_test(NAME vk_image_eviction_vvl COMMAND test_vk_image_eviction)
    set_tests_properties(vk_image_eviction vk_image_eviction_amd vk_image_eviction_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_eviction_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_image_eviction_vvl PROPERTIES ENVIRONMENT
        "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Images and views made off VkImageCache's lock, publish races, pinned lifetimes, slabs allocated ahead.
    add_executable(test_vk_image_off_lock tests/test_vk_image_off_lock.cpp)
    target_link_libraries(test_vk_image_off_lock PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_off_lock)
    add_test(NAME vk_image_off_lock COMMAND test_vk_image_off_lock)
    add_test(NAME vk_image_off_lock_amd COMMAND test_vk_image_off_lock)
    add_test(NAME vk_image_off_lock_vvl COMMAND test_vk_image_off_lock)
    set_tests_properties(vk_image_off_lock vk_image_off_lock_amd vk_image_off_lock_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_off_lock_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_image_off_lock_vvl PROPERTIES ENVIRONMENT
        "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Image memory under streaming churn: dedicated requirements, driver calls per image, held/live bytes, and
    # ranges of forgotten images in flight never handed out again.
    add_executable(test_vk_image_churn tests/test_vk_image_churn.cpp)
    target_link_libraries(test_vk_image_churn PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_churn)
    add_test(NAME vk_image_churn COMMAND test_vk_image_churn)
    add_test(NAME vk_image_churn_amd COMMAND test_vk_image_churn)
    add_test(NAME vk_image_churn_vvl COMMAND test_vk_image_churn)
    set_tests_properties(vk_image_churn vk_image_churn_amd vk_image_churn_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_churn_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_image_churn_vvl PROPERTIES ENVIRONMENT
        "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Bindless syncs on five threads making their new images in batches off the locks: where the time goes.
    add_executable(test_vk_image_batch_bench tests/test_vk_image_batch_bench.cpp)
    target_link_libraries(test_vk_image_batch_bench PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_batch_bench)
    add_test(NAME vk_image_batch_bench COMMAND test_vk_image_batch_bench)
    add_test(NAME vk_image_batch_bench_amd COMMAND test_vk_image_batch_bench)
    set_tests_properties(vk_image_batch_bench vk_image_batch_bench_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_batch_bench_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # VkImageCache's lock knows its holder: taking it again aborts instead of hanging.
    add_executable(test_image_cache_mutex tests/test_image_cache_mutex.cpp)
    target_link_libraries(test_image_cache_mutex PRIVATE ame_xbox)
    ame_configure_warnings(test_image_cache_mutex)
    add_test(NAME image_cache_mutex COMMAND test_image_cache_mutex)

    # A texture wave uploaded while other threads take the image lock: their waits.
    add_executable(test_vk_image_upload_lock_bench tests/test_vk_image_upload_lock_bench.cpp)
    target_link_libraries(test_vk_image_upload_lock_bench PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_upload_lock_bench)
    add_test(NAME vk_image_upload_lock_bench COMMAND test_vk_image_upload_lock_bench)
    add_test(NAME vk_image_upload_lock_bench_amd COMMAND test_vk_image_upload_lock_bench)
    set_tests_properties(vk_image_upload_lock_bench vk_image_upload_lock_bench_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_upload_lock_bench_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # AME_VK_ADDRESS_REPORT=1 keeps small sampled images in slabs, recorded at the slab address plus their offset.
    add_executable(test_vk_image_slab_addresses tests/test_vk_image_slab_addresses.cpp)
    target_link_libraries(test_vk_image_slab_addresses PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_slab_addresses)
    add_test(NAME vk_image_slab_addresses COMMAND test_vk_image_slab_addresses)
    add_test(NAME vk_image_slab_addresses_amd COMMAND test_vk_image_slab_addresses)
    set_tests_properties(vk_image_slab_addresses vk_image_slab_addresses_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_slab_addresses_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Stencil SRVs of a depth/stencil target: resolve to the target and view its stencil aspect.
    add_executable(test_vk_stencil_view tests/test_vk_stencil_view.cpp)
    target_link_libraries(test_vk_stencil_view PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_stencil_view)
    add_test(NAME vk_stencil_view COMMAND test_vk_stencil_view)
    add_test(NAME vk_stencil_view_amd COMMAND test_vk_stencil_view)
    add_test(NAME vk_stencil_view_vvl COMMAND test_vk_stencil_view)
    set_tests_properties(vk_stencil_view vk_stencil_view_amd vk_stencil_view_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_stencil_view_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_stencil_view_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Compute UAVs of depth/stencil planes store to plane images filled from, and copied back into, the target.
    add_executable(test_vk_depth_planes tests/test_vk_depth_planes.cpp)
    target_link_libraries(test_vk_depth_planes PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_depth_planes)
    add_test(NAME vk_depth_planes COMMAND test_vk_depth_planes)
    add_test(NAME vk_depth_planes_amd COMMAND test_vk_depth_planes)
    add_test(NAME vk_depth_planes_vvl COMMAND test_vk_depth_planes)
    set_tests_properties(vk_depth_planes vk_depth_planes_amd vk_depth_planes_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_depth_planes_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_depth_planes_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # AME_DESCRIPTOR_AUDIT on commands naming images directly: images a held plane fill names stay, and early
    # destruction is reported.
    add_executable(test_vk_image_references tests/test_vk_image_references.cpp)
    target_link_libraries(test_vk_image_references PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_image_references)
    add_test(NAME vk_image_references COMMAND test_vk_image_references)
    add_test(NAME vk_image_references_amd COMMAND test_vk_image_references)
    add_test(NAME vk_image_references_vvl COMMAND test_vk_image_references)
    set_tests_properties(vk_image_references vk_image_references_amd vk_image_references_vvl PROPERTIES
        SKIP_RETURN_CODE 77)
    set_tests_properties(vk_image_references_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_image_references_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Traced dispatches' buffer dumps: copies right before and after a write see the contents of those moments.
    add_executable(test_vk_buffer_readback tests/test_vk_buffer_readback.cpp)
    target_link_libraries(test_vk_buffer_readback PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_buffer_readback)
    add_test(NAME vk_buffer_readback COMMAND test_vk_buffer_readback)
    add_test(NAME vk_buffer_readback_amd COMMAND test_vk_buffer_readback)
    add_test(NAME vk_buffer_readback_vvl COMMAND test_vk_buffer_readback)
    set_tests_properties(vk_buffer_readback vk_buffer_readback_amd vk_buffer_readback_vvl PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_buffer_readback_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
    set_tests_properties(vk_buffer_readback_vvl PROPERTIES ENVIRONMENT
        "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

    # Runtime-format typed buffers as storage buffers (as on NVIDIA) against the static-format path, on the default
    # device and on an AMD one when present; skipped (77) without a usable device.
    add_executable(test_vk_typed_buffers tests/test_vk_typed_buffers.cpp)
    target_link_libraries(test_vk_typed_buffers PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_typed_buffers)
    add_test(NAME vk_typed_buffers COMMAND test_vk_typed_buffers)
    add_test(NAME vk_typed_buffers_amd COMMAND test_vk_typed_buffers)
    set_tests_properties(vk_typed_buffers vk_typed_buffers_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_typed_buffers_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # image_gather4_l / _o against a hardware gather model, portable fallback and VK_AMD_texture_gather_bias_lod.
    add_executable(test_vk_gather_lod tests/test_vk_gather_lod.cpp)
    target_link_libraries(test_vk_gather_lod PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_gather_lod)
    add_test(NAME vk_gather_lod COMMAND test_vk_gather_lod)
    add_test(NAME vk_gather_lod_amd COMMAND test_vk_gather_lod)
    set_tests_properties(vk_gather_lod vk_gather_lod_amd PROPERTIES SKIP_RETURN_CODE 77)
    set_tests_properties(vk_gather_lod_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Contended global_atomic_fmin/fmax: native and compare-exchange lowering against the RDNA2 model.
    add_executable(test_vk_float_atomics tests/test_vk_float_atomics.cpp)
    target_link_libraries(test_vk_float_atomics PRIVATE ame_xbox)
    ame_configure_warnings(test_vk_float_atomics)
    add_test(NAME vk_float_atomics COMMAND test_vk_float_atomics)
    add_test(NAME vk_float_atomics_amd COMMAND test_vk_float_atomics)
    set_tests_properties(vk_float_atomics vk_float_atomics_amd PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    set_tests_properties(vk_float_atomics_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # Byte and short stores into shared dwords: native 8/16-bit stores and the atomic pair, exact on both GPUs.
    add_executable(test_vk_narrow_stores tests/test_vk_narrow_stores.cpp)
    target_link_libraries(test_vk_narrow_stores PRIVATE ame_xbox ame_shader_validate SPIRV-Headers::SPIRV-Headers)
    ame_configure_warnings(test_vk_narrow_stores)
    add_test(NAME vk_narrow_stores COMMAND test_vk_narrow_stores)
    add_test(NAME vk_narrow_stores_amd COMMAND test_vk_narrow_stores)
    set_tests_properties(vk_narrow_stores vk_narrow_stores_amd PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 60)
    set_tests_properties(vk_narrow_stores_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    add_executable(test_vk_ray_query tests/test_vk_ray_query.cpp)
    target_link_libraries(test_vk_ray_query PRIVATE ame_common Vulkan::Vulkan)
    ame_configure_warnings(test_vk_ray_query)
    add_test(NAME vk_ray_query COMMAND test_vk_ray_query)
    add_test(NAME vk_ray_query_amd COMMAND test_vk_ray_query)
    set_tests_properties(vk_ray_query vk_ray_query_amd PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    set_tests_properties(vk_ray_query_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

    # HLE XboxBvhBuilder.dll with AME_RT_NATIVE=1: the hooked exports build native acceleration structures and
    # their shadow tables, traced against brute force. Only on the GPU AME_VK_DEVICE names.
    add_executable(test_native_rt_builder tests/test_native_rt_builder.cpp src/apps/dev/rt_scene.cpp)
    target_link_libraries(test_native_rt_builder PRIVATE ame_xbox Vulkan::Vulkan)
    ame_configure_warnings(test_native_rt_builder)
    add_test(NAME native_rt_builder_amd COMMAND test_native_rt_builder)
    add_test(NAME native_rt_builder_nvidia COMMAND test_native_rt_builder)
    set_tests_properties(native_rt_builder_amd native_rt_builder_nvidia PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
    set_tests_properties(native_rt_builder_amd PROPERTIES ENVIRONMENT "AME_VK_DEVICE=AMD;AME_RT_NATIVE=1")
    set_tests_properties(native_rt_builder_nvidia PROPERTIES ENVIRONMENT "AME_VK_DEVICE=NVIDIA;AME_RT_NATIVE=1")

    # Sync primitive stress test: host backends directly, plus guest kernelbase/ntdll paths when the
    # sysroot is vendored. AME_SYNC_STRESS_ITERS scales it up for soak runs.
    add_executable(test_sync_stress tests/test_sync_stress.cpp)
    target_link_libraries(test_sync_stress PRIVATE ame_xbox)
    ame_configure_warnings(test_sync_stress)
    if(EXISTS "${AME_VENDORED_NTDLL}")
        add_test(NAME sync_stress COMMAND test_sync_stress "${AME_VENDORED_NTDLL}")
        add_test(NAME sync_stress_portable COMMAND test_sync_stress "${AME_VENDORED_NTDLL}")
        set_tests_properties(sync_stress_portable PROPERTIES ENVIRONMENT "AME_SYNC_BACKEND=portable")
    else()
        add_test(NAME sync_stress COMMAND test_sync_stress)
    endif()

    # Cross-compile real freestanding Windows x86_64 PE32+ fixtures using Clang + llvm-dlltool + lld-link
    find_program(LLVM_DLLTOOL_BIN llvm-dlltool)
    find_program(LLD_LINK_BIN lld-link)
    if(LLVM_DLLTOOL_BIN AND LLD_LINK_BIN)
        set(AME_FIXTURE_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests/fixtures")
        set(AME_FIXTURE_DIR "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
        file(MAKE_DIRECTORY "${AME_FIXTURE_DIR}")

        # tests/fixtures/<name>.def -> <fixture dir>/<name>.lib, returned in <out_var>.
        function(ame_fixture_import_lib out_var name)
            set(def "${AME_FIXTURE_SRC_DIR}/${name}.def")
            set(lib "${AME_FIXTURE_DIR}/${name}.lib")
            add_custom_command(
                OUTPUT "${lib}"
                COMMAND "${LLVM_DLLTOOL_BIN}" -m i386:x86-64 -d "${def}" -l "${lib}"
                DEPENDS "${def}"
                COMMENT "Generating ${name}.lib import library for Win64 fixtures"
            )
            set(${out_var} "${lib}" PARENT_SCOPE)
        endfunction()

        # tests/fixtures/<source> -> <fixture dir>/<obj_name> (Win64 COFF), compiled with <compiler> + FLAGS.
        function(ame_fixture_object out_var compiler source obj_name)
            cmake_parse_arguments(PARSE_ARGV 4 ARG "" "" "FLAGS")
            set(src "${AME_FIXTURE_SRC_DIR}/${source}")
            set(obj "${AME_FIXTURE_DIR}/${obj_name}")
            add_custom_command(
                OUTPUT "${obj}"
                COMMAND "${compiler}" --target=x86_64-pc-windows-msvc -ffreestanding -fno-stack-protector -mno-stack-arg-probe -O2 ${ARG_FLAGS} -c "${src}" -o "${obj}"
                DEPENDS "${src}"
                COMMENT "Cross-compiling ${source} to Win64 COFF object"
            )
            set(${out_var} "${obj}" PARENT_SCOPE)
        endfunction()

        # Links INPUTS (objects + import libs) into <fixture dir>/<image_name> with lld-link + FLAGS.
        function(ame_fixture_link out_var image_name)
            cmake_parse_arguments(PARSE_ARGV 2 ARG "" "" "FLAGS;INPUTS")
            set(image "${AME_FIXTURE_DIR}/${image_name}")
            add_custom_command(
                OUTPUT "${image}"
                COMMAND "${LLD_LINK_BIN}" /nologo /nodefaultlib /dynamicbase /highentropyva ${ARG_FLAGS} "/out:${image}" ${ARG_INPUTS}
                DEPENDS ${ARG_INPUTS}
                COMMENT "Linking ${image_name} PE32+ fixture"
            )
            set(${out_var} "${image}" PARENT_SCOPE)
        endfunction()

        ame_fixture_import_lib(XMEM_LIB xmem)
        ame_fixture_import_lib(XGAME_LIB xgameruntime)
        ame_fixture_import_lib(XCRDAPI_LIB xcrdapi)
        ame_fixture_import_lib(GAMEINPUT_LIB gameinput)
        ame_fixture_import_lib(ACPHAL_LIB acphal)
        ame_fixture_import_lib(XAPU_LIB xapu)
        ame_fixture_import_lib(CHAD_LIB chad)
        ame_fixture_object(DUMMY_OBJ "${CMAKE_C_COMPILER}" dummy_win64.c dummy_win64.obj)
        ame_fixture_link(DUMMY_EXE dummy_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${DUMMY_OBJ}" "${XMEM_LIB}" "${XGAME_LIB}" "${XCRDAPI_LIB}" "${GAMEINPUT_LIB}"
                   "${ACPHAL_LIB}" "${XAPU_LIB}" "${CHAD_LIB}")
        add_custom_target(dummy_win64_fixture DEPENDS "${DUMMY_EXE}")

        ame_fixture_import_lib(SEH_NTDLL_LIB ntdll_seh)
        ame_fixture_object(SEH_OBJ "${CMAKE_C_COMPILER}" seh_win64.c seh_win64.obj
            FLAGS -fms-extensions -fasync-exceptions)
        ame_fixture_link(SEH_EXE seh_win64.exe
            FLAGS /subsystem:windows /entry:main_entry
            INPUTS "${SEH_OBJ}" "${SEH_NTDLL_LIB}")
        add_custom_target(seh_win64_fixture DEPENDS "${SEH_EXE}")
        add_dependencies(test_ntdll_live seh_win64_fixture)
        target_compile_definitions(test_ntdll_live PRIVATE "AME_SEH_WIN64_EXE=\"${SEH_EXE}\"")
        add_dependencies(test_sync_stress seh_win64_fixture)
        target_compile_definitions(test_sync_stress PRIVATE "AME_SEH_WIN64_EXE=\"${SEH_EXE}\"")

        # C++ EH fixture DLLs against the real vcruntime140{,_1}.dll. Clang only emits FH3
        # (__CxxFrameHandler3), so the FH4 variant links a prebuilt MSVC object of the same source:
        #   cl /nologo /c /O2 /GS- /EHsc /Zl /W4 /Focxx_eh_win64_fh4.obj cxx_eh_win64.cpp
        ame_fixture_import_lib(VCRT_LIB vcruntime140)
        ame_fixture_import_lib(VCRT1_LIB vcruntime140_1)
        ame_fixture_object(TYPE_INFO_OBJ "${CMAKE_C_COMPILER}" cxx_eh_type_info.c cxx_eh_type_info.obj)
        ame_fixture_object(CXX_EH_FH3_OBJ "${CMAKE_CXX_COMPILER}" cxx_eh_win64.cpp cxx_eh_win64_fh3.obj
            FLAGS -fcxx-exceptions -fexceptions)
        ame_fixture_link(CXX_EH_FH3_DLL cxx_eh_fh3.dll
            FLAGS /dll /noentry
            INPUTS "${CXX_EH_FH3_OBJ}" "${TYPE_INFO_OBJ}" "${VCRT_LIB}")
        ame_fixture_link(CXX_EH_FH4_DLL cxx_eh_fh4.dll
            FLAGS /dll /noentry
            INPUTS "${AME_FIXTURE_SRC_DIR}/cxx_eh_win64_fh4.obj" "${TYPE_INFO_OBJ}" "${VCRT_LIB}" "${VCRT1_LIB}")
        add_custom_target(cxx_eh_win64_fixture DEPENDS "${CXX_EH_FH3_DLL}" "${CXX_EH_FH4_DLL}")
        add_dependencies(test_ntdll_live cxx_eh_win64_fixture)
        target_compile_definitions(test_ntdll_live PRIVATE
            "AME_CXX_EH_FH3_DLL=\"${CXX_EH_FH3_DLL}\""
            "AME_CXX_EH_FH4_DLL=\"${CXX_EH_FH4_DLL}\"")

        # d3d12_xs texture layouts against the real xg_xs.dll on a booted GameOS ntdll (seh_win64.exe as the image).
        add_executable(test_xg_layout tests/test_xg_layout.cpp)
        add_dependencies(test_xg_layout seh_win64_fixture)
        target_link_libraries(test_xg_layout PRIVATE ame_xbox)
        target_compile_definitions(test_xg_layout PRIVATE "AME_SEH_WIN64_EXE=\"${SEH_EXE}\"")
        ame_configure_warnings(test_xg_layout)
        if(EXISTS "${AME_VENDORED_NTDLL}")
            add_test(NAME xg_layout COMMAND test_xg_layout "${AME_VENDORED_NTDLL}")
        else()
            add_test(NAME xg_layout COMMAND test_xg_layout)
        endif()

        # The detile pass (texture_layout swizzle patterns, vk_image_cache GPU detile) against XG's own tiling.
        add_executable(test_xg_detile tests/test_xg_detile.cpp)
        add_dependencies(test_xg_detile seh_win64_fixture)
        target_link_libraries(test_xg_detile PRIVATE ame_xbox Vulkan::Vulkan)
        target_compile_definitions(test_xg_detile PRIVATE "AME_SEH_WIN64_EXE=\"${SEH_EXE}\"")
        ame_configure_warnings(test_xg_detile)
        # The GPU half runs on the default device (the display GPU) and on the Radeon.
        set(AME_XG_DETILE_NTDLL "")
        if(EXISTS "${AME_VENDORED_NTDLL}")
            set(AME_XG_DETILE_NTDLL "${AME_VENDORED_NTDLL}")
        endif()
        add_test(NAME xg_detile COMMAND test_xg_detile ${AME_XG_DETILE_NTDLL})
        add_test(NAME xg_detile_amd COMMAND test_xg_detile ${AME_XG_DETILE_NTDLL})
        set_tests_properties(xg_detile_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        # CPU-written images found by fingerprints where page write tracking is off.
        add_test(NAME xg_detile_hashed COMMAND test_xg_detile ${AME_XG_DETILE_NTDLL})
        set_tests_properties(xg_detile_hashed PROPERTIES ENVIRONMENT AME_WRITE_TRACKER=off)

        # DirectStorage requests (zlib, BCPack through the GDK's BCPack.dll, swizzle, completion) on a booted ntdll.
        add_executable(test_dstorage tests/test_dstorage.cpp)
        add_dependencies(test_dstorage seh_win64_fixture)
        target_link_libraries(test_dstorage PRIVATE ame_xbox ZLIB::ZLIB)
        target_compile_definitions(test_dstorage PRIVATE "AME_SEH_WIN64_EXE=\"${SEH_EXE}\""
            "AME_TEST_SCRATCH_DIR=\"${CMAKE_CURRENT_BINARY_DIR}/test_scratch/dstorage\"")
        ame_configure_warnings(test_dstorage)
        if(EXISTS "${AME_VENDORED_NTDLL}")
            add_test(NAME dstorage COMMAND test_dstorage "${AME_VENDORED_NTDLL}")
        else()
            add_test(NAME dstorage COMMAND test_dstorage)
        endif()

        add_executable(test_pe_exec tests/test_pe_exec.cpp)
        add_dependencies(test_pe_exec dummy_win64_fixture)
        target_link_libraries(test_pe_exec PRIVATE ame_xbox)
        target_compile_definitions(test_pe_exec PRIVATE "AME_DUMMY_WIN64_EXE=\"${DUMMY_EXE}\""
            "AME_TEST_SCRATCH_DIR=\"${CMAKE_CURRENT_BINARY_DIR}/test_scratch/pe_exec\"")
        ame_configure_warnings(test_pe_exec)
        add_test(NAME pe_exec COMMAND test_pe_exec)

        # d3d12_xs GPU page mappings (page pool + CopyPageMappings(Batch)X) on Vulkan, checked from the CPU and the
        # GPU; skipped (77) without a usable Vulkan device. Small (eight 64 KiB pages), so it runs in every preset.
        ame_fixture_import_lib(D3D12XS_LIB d3d12_xs)
        ame_fixture_object(D3D12_PAGE_MAPPING_OBJ "${CMAKE_C_COMPILER}" d3d12_page_mapping_win64.c
            d3d12_page_mapping_win64.obj)
        ame_fixture_link(D3D12_PAGE_MAPPING_EXE d3d12_page_mapping_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${D3D12_PAGE_MAPPING_OBJ}" "${D3D12XS_LIB}" "${XMEM_LIB}")
        add_custom_target(d3d12_page_mapping_win64_fixture DEPENDS "${D3D12_PAGE_MAPPING_EXE}")
        add_executable(test_d3d12_page_mapping tests/test_d3d12_page_mapping.cpp)
        add_dependencies(test_d3d12_page_mapping d3d12_page_mapping_win64_fixture)
        target_link_libraries(test_d3d12_page_mapping PRIVATE ame_xbox)
        target_compile_definitions(test_d3d12_page_mapping PRIVATE
            "AME_D3D12_PAGE_MAPPING_EXE=\"${D3D12_PAGE_MAPPING_EXE}\"")
        ame_configure_warnings(test_d3d12_page_mapping)
        add_test(NAME d3d12_page_mapping COMMAND test_d3d12_page_mapping)
        # RADV imports XMem physical pages as dma-bufs (amdgpu userptr refuses their memfd views).
        add_test(NAME d3d12_page_mapping_amd COMMAND test_d3d12_page_mapping)
        set_tests_properties(d3d12_page_mapping d3d12_page_mapping_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_page_mapping_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # UAV clears (R32_UINT whole/rect, R16_UINT, R32_FLOAT), float clears of integer render targets and UAVs, and
        # texture CopyResource over GPU-written contents, read back with CopyTextureRegion; skipped (77) without Vulkan.
        ame_fixture_object(D3D12_CLEAR_COPY_OBJ "${CMAKE_C_COMPILER}" d3d12_clear_copy_win64.c
            d3d12_clear_copy_win64.obj)
        ame_fixture_link(D3D12_CLEAR_COPY_EXE d3d12_clear_copy_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${D3D12_CLEAR_COPY_OBJ}" "${D3D12XS_LIB}")
        add_custom_target(d3d12_clear_copy_win64_fixture DEPENDS "${D3D12_CLEAR_COPY_EXE}")
        add_executable(test_d3d12_clear_copy tests/test_d3d12_clear_copy.cpp)
        add_dependencies(test_d3d12_clear_copy d3d12_clear_copy_win64_fixture)
        target_link_libraries(test_d3d12_clear_copy PRIVATE ame_xbox)
        target_compile_definitions(test_d3d12_clear_copy PRIVATE
            "AME_D3D12_CLEAR_COPY_EXE=\"${D3D12_CLEAR_COPY_EXE}\"")
        ame_configure_warnings(test_d3d12_clear_copy)
        add_test(NAME d3d12_clear_copy COMMAND test_d3d12_clear_copy)
        add_test(NAME d3d12_clear_copy_amd COMMAND test_d3d12_clear_copy)
        set_tests_properties(d3d12_clear_copy d3d12_clear_copy_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_clear_copy_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # Wait32/64BitValueX across queues (memory_wait.hpp); skipped (77) without Vulkan. The unsatisfied wait is
        # released after a short timeout.
        ame_fixture_object(D3D12_MEMORY_WAIT_OBJ "${CMAKE_C_COMPILER}" d3d12_memory_wait_win64.c
            d3d12_memory_wait_win64.obj)
        ame_fixture_link(D3D12_MEMORY_WAIT_EXE d3d12_memory_wait_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${D3D12_MEMORY_WAIT_OBJ}" "${D3D12XS_LIB}")
        add_custom_target(d3d12_memory_wait_win64_fixture DEPENDS "${D3D12_MEMORY_WAIT_EXE}")
        add_executable(test_d3d12_memory_wait tests/test_d3d12_memory_wait.cpp)
        add_dependencies(test_d3d12_memory_wait d3d12_memory_wait_win64_fixture)
        target_link_libraries(test_d3d12_memory_wait PRIVATE ame_xbox)
        target_compile_definitions(test_d3d12_memory_wait PRIVATE
            "AME_D3D12_MEMORY_WAIT_EXE=\"${D3D12_MEMORY_WAIT_EXE}\"")
        ame_configure_warnings(test_d3d12_memory_wait)
        add_test(NAME d3d12_memory_wait COMMAND test_d3d12_memory_wait)
        add_test(NAME d3d12_memory_wait_amd COMMAND test_d3d12_memory_wait)
        set_tests_properties(d3d12_memory_wait d3d12_memory_wait_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_memory_wait PROPERTIES ENVIRONMENT AME_GPU_WAIT_TIMEOUT_MS=1000)
        set_tests_properties(d3d12_memory_wait_amd PROPERTIES ENVIRONMENT "AME_VK_DEVICE=AMD;AME_GPU_WAIT_TIMEOUT_MS=1000")

        # Write*BitValueTopOfPipeX / BottomOfShaderX / BottomOfPipe2X and Signal2X / WaitX releasing waits on other
        # queues, and a wait that must not pass on stale memory; skipped (77) without Vulkan. No wait timeout: a lost
        # write holds the consumer, and the test timeout reports it.
        ame_fixture_object(D3D12_VALUE_WRITE_OBJ "${CMAKE_C_COMPILER}" d3d12_value_write_win64.c
            d3d12_value_write_win64.obj)
        ame_fixture_link(D3D12_VALUE_WRITE_EXE d3d12_value_write_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${D3D12_VALUE_WRITE_OBJ}" "${D3D12XS_LIB}")
        add_custom_target(d3d12_value_write_win64_fixture DEPENDS "${D3D12_VALUE_WRITE_EXE}")
        add_executable(test_d3d12_value_write tests/test_d3d12_value_write.cpp)
        add_dependencies(test_d3d12_value_write d3d12_value_write_win64_fixture)
        target_link_libraries(test_d3d12_value_write PRIVATE ame_xbox)
        target_compile_definitions(test_d3d12_value_write PRIVATE
            "AME_D3D12_VALUE_WRITE_EXE=\"${D3D12_VALUE_WRITE_EXE}\"")
        ame_configure_warnings(test_d3d12_value_write)
        add_test(NAME d3d12_value_write COMMAND test_d3d12_value_write)
        add_test(NAME d3d12_value_write_amd COMMAND test_d3d12_value_write)
        set_tests_properties(d3d12_value_write d3d12_value_write_amd PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
        set_tests_properties(d3d12_value_write_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # Whole-heap bindless descriptor arrays past slot 256 (SSBO, typed/texel buffer, UAV image, sampled image,
        # sampler, OOB null, CopyDescriptorsSimple, direct guest writes); skipped (77) without Vulkan.
        ame_fixture_object(D3D12_BINDLESS_OBJ "${CMAKE_C_COMPILER}" d3d12_bindless_win64.c
            d3d12_bindless_win64.obj)
        ame_fixture_link(D3D12_BINDLESS_EXE d3d12_bindless_win64.exe
            FLAGS /subsystem:console /entry:main_entry
            INPUTS "${D3D12_BINDLESS_OBJ}" "${D3D12XS_LIB}")
        add_custom_target(d3d12_bindless_win64_fixture DEPENDS "${D3D12_BINDLESS_EXE}")
        add_executable(test_d3d12_bindless tests/test_d3d12_bindless.cpp)
        add_dependencies(test_d3d12_bindless d3d12_bindless_win64_fixture)
        target_link_libraries(test_d3d12_bindless PRIVATE ame_xbox ZLIB::ZLIB)
        target_compile_definitions(test_d3d12_bindless PRIVATE
            "AME_D3D12_BINDLESS_EXE=\"${D3D12_BINDLESS_EXE}\"")
        ame_configure_warnings(test_d3d12_bindless)
        add_test(NAME d3d12_bindless COMMAND test_d3d12_bindless)
        add_test(NAME d3d12_bindless_amd COMMAND test_d3d12_bindless)
        add_test(NAME d3d12_bindless_vvl COMMAND test_d3d12_bindless)
        set_tests_properties(d3d12_bindless d3d12_bindless_amd d3d12_bindless_vvl PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_bindless_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_bindless_vvl PROPERTIES ENVIRONMENT
            "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

        # Mesh shaders end to end (DispatchMesh, ExecuteIndirect(DispatchMesh) fed by bindless s_buffer_load,
        # root SRV > 64 KiB, PerVertexKHR PS, depth-only MS); skipped (77) without Vulkan + VK_EXT_mesh_shader.
        # Compute parameter spill tables (user data past dword 15 behind s[0:1]) across back-to-back dispatches and
        # reused chunks, also with every dispatch ordered after the previous one (AME_SERIALIZE_DISPATCHES).
        add_executable(test_d3d12_spill tests/test_d3d12_spill.cpp)
        target_link_libraries(test_d3d12_spill PRIVATE ame_xbox ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_spill)
        set(SPILL_TESTS d3d12_spill d3d12_spill_serialized d3d12_spill_amd d3d12_spill_amd_serialized)
        foreach(t IN LISTS SPILL_TESTS)
            add_test(NAME ${t} COMMAND test_d3d12_spill)
        endforeach()
        set_tests_properties(${SPILL_TESTS} PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_spill_serialized PROPERTIES ENVIRONMENT AME_SERIALIZE_DISPATCHES=1)
        set_tests_properties(d3d12_spill_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_spill_amd_serialized PROPERTIES ENVIRONMENT
            "AME_VK_DEVICE=AMD;AME_SERIALIZE_DISPATCHES=1")
        # Storage buffers off the device's offset alignment (offset entries): the default device (the RTX) at 16
        # and at 64 bytes, through the emitter and TIR, and the Radeon without and with forced alignments.
        add_executable(test_d3d12_ssbo_offsets tests/test_d3d12_ssbo_offsets.cpp)
        target_link_libraries(test_d3d12_ssbo_offsets PRIVATE ame_xbox ame_shader_validate ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_ssbo_offsets)
        set(SSBO_OFFSET_TESTS d3d12_ssbo_offsets d3d12_ssbo_offsets_tir d3d12_ssbo_offsets_64 d3d12_ssbo_offsets_amd
            d3d12_ssbo_offsets_amd_16 d3d12_ssbo_offsets_amd_64)
        foreach(t IN LISTS SSBO_OFFSET_TESTS)
            add_test(NAME ${t} COMMAND test_d3d12_ssbo_offsets)
        endforeach()
        set_tests_properties(${SSBO_OFFSET_TESTS} PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_ssbo_offsets_tir PROPERTIES ENVIRONMENT "AME_SHADER_IR=1;AME_SHADER_IR_CS=1")
        set_tests_properties(d3d12_ssbo_offsets_64 PROPERTIES ENVIRONMENT AME_VK_MIN_SSBO_ALIGN=64)
        set_tests_properties(d3d12_ssbo_offsets_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_ssbo_offsets_amd_16 PROPERTIES ENVIRONMENT
            "AME_VK_DEVICE=AMD;AME_VK_MIN_SSBO_ALIGN=16")
        set_tests_properties(d3d12_ssbo_offsets_amd_64 PROPERTIES ENVIRONMENT
            "AME_VK_DEVICE=AMD;AME_VK_MIN_SSBO_ALIGN=64;AME_SHADER_IR=1;AME_SHADER_IR_CS=1")

        # 8- and 16-bit UINT/SINT images stored and loaded through the views and shader variants d3d12_xs picks for
        # them, in compute and in a mesh + pixel shader draw, on both GPUs.
        add_executable(test_d3d12_int_images tests/test_d3d12_int_images.cpp)
        target_link_libraries(test_d3d12_int_images PRIVATE ame_xbox ame_shader_validate ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_int_images)
        add_test(NAME d3d12_int_images COMMAND test_d3d12_int_images)
        add_test(NAME d3d12_int_images_amd COMMAND test_d3d12_int_images)
        set_tests_properties(d3d12_int_images d3d12_int_images_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_int_images_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # 64-bit image atomics (DMASK 0x3, cmpswap 0xF) on R32G32 UAVs through R64_UINT views, from the emitter and
        # from TIR, on both GPUs.
        add_executable(test_d3d12_image_atomic64 tests/test_d3d12_image_atomic64.cpp)
        target_link_libraries(test_d3d12_image_atomic64 PRIVATE ame_xbox ame_shader_validate ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_image_atomic64)
        add_test(NAME d3d12_image_atomic64 COMMAND test_d3d12_image_atomic64)
        add_test(NAME d3d12_image_atomic64_ir COMMAND test_d3d12_image_atomic64)
        add_test(NAME d3d12_image_atomic64_amd COMMAND test_d3d12_image_atomic64)
        add_test(NAME d3d12_image_atomic64_amd_ir COMMAND test_d3d12_image_atomic64)
        set_tests_properties(d3d12_image_atomic64 d3d12_image_atomic64_ir d3d12_image_atomic64_amd
            d3d12_image_atomic64_amd_ir PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_image_atomic64_ir PROPERTIES ENVIRONMENT AME_SHADER_IR_CS=1)
        set_tests_properties(d3d12_image_atomic64_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_image_atomic64_amd_ir PROPERTIES ENVIRONMENT "AME_VK_DEVICE=AMD;AME_SHADER_IR_CS=1")

        # SRVs of a depth target that allows unordered access read its depth plane: a read on a COMPUTE queue after
        # a fence wait sees the depth a DIRECT queue cleared, while a plane fill the DIRECT queue recorded is held.
        add_executable(test_d3d12_depth_plane tests/test_d3d12_depth_plane.cpp)
        target_link_libraries(test_d3d12_depth_plane PRIVATE ame_xbox ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_depth_plane)
        add_test(NAME d3d12_depth_plane COMMAND test_d3d12_depth_plane)
        add_test(NAME d3d12_depth_plane_amd COMMAND test_d3d12_depth_plane)
        add_test(NAME d3d12_depth_plane_vvl COMMAND test_d3d12_depth_plane)
        set_tests_properties(d3d12_depth_plane d3d12_depth_plane_amd d3d12_depth_plane_vvl PROPERTIES
            SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_depth_plane_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_depth_plane_vvl PROPERTIES ENVIRONMENT
            "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

        # A bindless heap V# over physical pages mapped and unmapped under it after it was bound (bound short, then
        # null): the slot follows the mappings without the descriptor being written again.
        add_executable(test_d3d12_bindless_remap tests/test_d3d12_bindless_remap.cpp)
        target_link_libraries(test_d3d12_bindless_remap PRIVATE ame_xbox)
        ame_configure_warnings(test_d3d12_bindless_remap)
        add_test(NAME d3d12_bindless_remap COMMAND test_d3d12_bindless_remap)
        add_test(NAME d3d12_bindless_remap_amd COMMAND test_d3d12_bindless_remap)
        set_tests_properties(d3d12_bindless_remap d3d12_bindless_remap_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_bindless_remap_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # A slot whose image is retired (guest memory freed) while work that may read it is in flight, and made again by
        # the next sync: the old slot keeps its bytes until the work is done, the entry leads to a new one.
        add_executable(test_d3d12_bindless_inflight tests/test_d3d12_bindless_inflight.cpp)
        target_link_libraries(test_d3d12_bindless_inflight PRIVATE ame_xbox)
        ame_configure_warnings(test_d3d12_bindless_inflight)
        add_test(NAME d3d12_bindless_inflight COMMAND test_d3d12_bindless_inflight)
        add_test(NAME d3d12_bindless_inflight_amd COMMAND test_d3d12_bindless_inflight)
        add_test(NAME d3d12_bindless_inflight_vvl COMMAND test_d3d12_bindless_inflight)
        set_tests_properties(d3d12_bindless_inflight d3d12_bindless_inflight_amd d3d12_bindless_inflight_vvl
            PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_bindless_inflight_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_bindless_inflight_vvl PROPERTIES ENVIRONMENT
            "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

        add_executable(test_d3d12_image_lock_bench tests/test_d3d12_image_lock_bench.cpp)
        target_link_libraries(test_d3d12_image_lock_bench PRIVATE ame_xbox)
        ame_configure_warnings(test_d3d12_image_lock_bench)
        add_test(NAME d3d12_image_lock_bench COMMAND test_d3d12_image_lock_bench)
        add_test(NAME d3d12_image_lock_bench_amd COMMAND test_d3d12_image_lock_bench)
        set_tests_properties(d3d12_image_lock_bench d3d12_image_lock_bench_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_image_lock_bench_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        # AME_DESCRIPTOR_AUDIT on a streamed texture replaced under work in flight.
        add_executable(test_d3d12_descriptor_audit tests/test_d3d12_descriptor_audit.cpp)
        target_link_libraries(test_d3d12_descriptor_audit PRIVATE ame_xbox)
        ame_configure_warnings(test_d3d12_descriptor_audit)
        add_test(NAME d3d12_descriptor_audit COMMAND test_d3d12_descriptor_audit)
        add_test(NAME d3d12_descriptor_audit_amd COMMAND test_d3d12_descriptor_audit)
        add_test(NAME d3d12_descriptor_audit_amd_vvl COMMAND test_d3d12_descriptor_audit)
        set_tests_properties(d3d12_descriptor_audit d3d12_descriptor_audit_amd d3d12_descriptor_audit_amd_vvl
            PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_descriptor_audit_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_descriptor_audit_amd_vvl PROPERTIES ENVIRONMENT
            "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

        # Bindless resource heap sync cost with many slots (prints the times per sync).
        add_executable(test_d3d12_bindless_sync_bench tests/test_d3d12_bindless_sync_bench.cpp)
        target_link_libraries(test_d3d12_bindless_sync_bench PRIVATE ame_xbox)
        ame_configure_warnings(test_d3d12_bindless_sync_bench)
        add_test(NAME d3d12_bindless_sync_bench COMMAND test_d3d12_bindless_sync_bench)
        add_test(NAME d3d12_bindless_sync_bench_amd COMMAND test_d3d12_bindless_sync_bench)
        set_tests_properties(d3d12_bindless_sync_bench d3d12_bindless_sync_bench_amd PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_bindless_sync_bench_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)

        add_executable(test_d3d12_mesh tests/test_d3d12_mesh.cpp)
        target_link_libraries(test_d3d12_mesh PRIVATE ame_xbox ZLIB::ZLIB)
        ame_configure_warnings(test_d3d12_mesh)
        add_test(NAME d3d12_mesh COMMAND test_d3d12_mesh)
        add_test(NAME d3d12_mesh_amd COMMAND test_d3d12_mesh)
        add_test(NAME d3d12_mesh_vvl COMMAND test_d3d12_mesh)
        add_test(NAME d3d12_mesh_amd_vvl COMMAND test_d3d12_mesh)
        set_tests_properties(d3d12_mesh d3d12_mesh_amd d3d12_mesh_vvl d3d12_mesh_amd_vvl PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(d3d12_mesh_amd PROPERTIES ENVIRONMENT AME_VK_DEVICE=AMD)
        set_tests_properties(d3d12_mesh_vvl PROPERTIES ENVIRONMENT
            "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")
        set_tests_properties(d3d12_mesh_amd_vvl PROPERTIES ENVIRONMENT
            "AME_VK_DEVICE=AMD;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

        # d3d12_xs compute end to end on Vulkan with a real shaders.rpf program; skipped (77) without
        # AME_SHADERS_RPF or a usable Vulkan device.
        if(VALIDATION_TESTS)
            ame_fixture_object(D3D12_COMPUTE_OBJ "${CMAKE_C_COMPILER}" d3d12_compute_win64.c d3d12_compute_win64.obj)
            ame_fixture_link(D3D12_COMPUTE_EXE d3d12_compute_win64.exe
                FLAGS /subsystem:console /entry:main_entry
                INPUTS "${D3D12_COMPUTE_OBJ}" "${D3D12XS_LIB}")
            add_custom_target(d3d12_compute_win64_fixture DEPENDS "${D3D12_COMPUTE_EXE}")
            add_executable(test_d3d12_compute tests/test_d3d12_compute.cpp src/apps/dev/shader_archive.cpp)
            add_dependencies(test_d3d12_compute d3d12_compute_win64_fixture)
            target_link_libraries(test_d3d12_compute PRIVATE ame_xbox ZLIB::ZLIB)
            target_compile_definitions(test_d3d12_compute PRIVATE "AME_D3D12_COMPUTE_EXE=\"${D3D12_COMPUTE_EXE}\"")
            ame_configure_warnings(test_d3d12_compute)
            add_test(NAME d3d12_compute COMMAND test_d3d12_compute)
            set_tests_properties(d3d12_compute PROPERTIES SKIP_RETURN_CODE 77)
            # The same with the SPIR-V optimizer post-pass on (off by default, see spirv_optimize.cpp).
            add_test(NAME d3d12_compute_spirv_opt COMMAND test_d3d12_compute)
            set_tests_properties(d3d12_compute_spirv_opt PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT AME_SPIRV_OPT=1)
            # The default device is the display / discrete GPU; also run on an AMD one (native wave64, texel
            # buffers) when there is one (otherwise this repeats the default device).
            add_test(NAME d3d12_compute_amd COMMAND test_d3d12_compute)
            set_tests_properties(d3d12_compute_amd PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT AME_VK_DEVICE=AMD)

            # d3d12_xs graphics end to end: stream PSO from a real VS + PS, RTV, Clear, scissored Draw, readback.
            ame_fixture_object(D3D12_GRAPHICS_OBJ "${CMAKE_C_COMPILER}" d3d12_graphics_win64.c d3d12_graphics_win64.obj)
            ame_fixture_link(D3D12_GRAPHICS_EXE d3d12_graphics_win64.exe
                FLAGS /subsystem:console /entry:main_entry
                INPUTS "${D3D12_GRAPHICS_OBJ}" "${D3D12XS_LIB}")
            add_custom_target(d3d12_graphics_win64_fixture DEPENDS "${D3D12_GRAPHICS_EXE}")
            add_executable(test_d3d12_graphics tests/test_d3d12_graphics.cpp src/apps/dev/shader_archive.cpp)
            add_dependencies(test_d3d12_graphics d3d12_graphics_win64_fixture)
            target_link_libraries(test_d3d12_graphics PRIVATE ame_xbox ZLIB::ZLIB)
            target_compile_definitions(test_d3d12_graphics PRIVATE "AME_D3D12_GRAPHICS_EXE=\"${D3D12_GRAPHICS_EXE}\""
                "AME_TEST_SCRATCH_DIR=\"${CMAKE_CURRENT_BINARY_DIR}/test_scratch/d3d12_graphics_dump\"")
            ame_configure_warnings(test_d3d12_graphics)
            add_test(NAME d3d12_graphics COMMAND test_d3d12_graphics)
            set_tests_properties(d3d12_graphics PROPERTIES SKIP_RETURN_CODE 77)
            # Per-draw frame dump with a readback cap of 0: each draw's readback is written before the next.
            add_test(NAME d3d12_graphics_dump_draws COMMAND test_d3d12_graphics --dump-draws)
            set_tests_properties(d3d12_graphics_dump_draws PROPERTIES SKIP_RETURN_CODE 77)
            add_test(NAME d3d12_graphics_spirv_opt COMMAND test_d3d12_graphics)
            set_tests_properties(d3d12_graphics_spirv_opt PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT AME_SPIRV_OPT=1)
            add_test(NAME d3d12_graphics_amd COMMAND test_d3d12_graphics)
            set_tests_properties(d3d12_graphics_amd PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT AME_VK_DEVICE=AMD)
            # Under the Khronos validation layer, any error traps (SIGTRAP fails the test): e.g. graphics shader
            # objects created with different set layout arrays, which faulted NVIDIA.
            add_test(NAME d3d12_graphics_vvl COMMAND test_d3d12_graphics)
            set_tests_properties(d3d12_graphics_vvl PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT
                "AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")

            # Nested, binary and memory-wait-spanning queries (query segments, command_queries.cpp). _split cuts
            # the list after every draw, so open queries continue across submissions.
            ame_fixture_object(D3D12_QUERY_OBJ "${CMAKE_C_COMPILER}" d3d12_query_win64.c d3d12_query_win64.obj)
            ame_fixture_link(D3D12_QUERY_EXE d3d12_query_win64.exe
                FLAGS /subsystem:console /entry:main_entry
                INPUTS "${D3D12_QUERY_OBJ}" "${D3D12XS_LIB}")
            add_custom_target(d3d12_query_win64_fixture DEPENDS "${D3D12_QUERY_EXE}")
            add_executable(test_d3d12_query tests/test_d3d12_query.cpp src/apps/dev/shader_archive.cpp)
            add_dependencies(test_d3d12_query d3d12_query_win64_fixture)
            target_link_libraries(test_d3d12_query PRIVATE ame_xbox ZLIB::ZLIB)
            target_compile_definitions(test_d3d12_query PRIVATE "AME_D3D12_QUERY_EXE=\"${D3D12_QUERY_EXE}\"")
            ame_configure_warnings(test_d3d12_query)
            add_test(NAME d3d12_query COMMAND test_d3d12_query)
            add_test(NAME d3d12_query_split COMMAND test_d3d12_query)
            add_test(NAME d3d12_query_amd COMMAND test_d3d12_query)
            add_test(NAME d3d12_query_vvl COMMAND test_d3d12_query)
            set_tests_properties(d3d12_query d3d12_query_split d3d12_query_amd d3d12_query_vvl PROPERTIES
                SKIP_RETURN_CODE 77 TIMEOUT 120)
            set_tests_properties(d3d12_query PROPERTIES ENVIRONMENT AME_GPU_WAIT_TIMEOUT_MS=5000)
            set_tests_properties(d3d12_query_split PROPERTIES ENVIRONMENT "AME_SUBMIT_SPLIT=1;AME_GPU_WAIT_TIMEOUT_MS=5000")
            set_tests_properties(d3d12_query_amd PROPERTIES ENVIRONMENT "AME_VK_DEVICE=AMD;AME_GPU_WAIT_TIMEOUT_MS=5000")
            set_tests_properties(d3d12_query_vvl PROPERTIES ENVIRONMENT
                "AME_GPU_WAIT_TIMEOUT_MS=5000;AME_VK_VALIDATION=1;VK_KHRONOS_VALIDATION_DEBUG_ACTION=VK_DBG_LAYER_ACTION_LOG_MSG,VK_DBG_LAYER_ACTION_BREAK")
        endif()
    endif()

    if(VALIDATION_TESTS)
        add_executable(test_shader tests/test_shader.cpp)
        target_link_libraries(test_shader PRIVATE ame_shader ame_shader_validate SPIRV-Headers::SPIRV-Headers)
        ame_configure_warnings(test_shader)
        add_test(NAME shader_validation COMMAND test_shader)

        add_executable(test_gfx10_opcodes tests/test_gfx10_opcodes.cpp)
        target_link_libraries(test_gfx10_opcodes PRIVATE ame_shader)
        ame_configure_warnings(test_gfx10_opcodes)
        add_test(NAME gfx10_opcode_table COMMAND test_gfx10_opcodes)

        # Whole-archive census per stage; skipped unless AME_SHADERS_RPF points at the title's shaders.rpf.
        set(AME_SHADER_CORPUS_MIN_OK 2689 CACHE STRING "Minimum shaders.rpf compute programs that must validate")
        set(AME_SHADER_CORPUS_MIN_OK_VS 2236 CACHE STRING "Minimum shaders.rpf hardware VS programs that must validate")
        set(AME_SHADER_CORPUS_MIN_OK_PS 12101 CACHE STRING "Minimum shaders.rpf PS programs that must validate")
        set(AME_SHADER_CORPUS_MIN_OK_MS 9282 CACHE STRING "Minimum shaders.rpf NGG mesh programs that must validate")
        set(AME_SHADER_CORPUS_MIN_OK_ES 195 CACHE STRING "Minimum shaders.rpf legacy ES programs that must validate")
        set(AME_SHADER_CORPUS_MIN_OK_GS 195 CACHE STRING "Minimum shaders.rpf legacy GS programs that must validate")
        foreach(stage IN ITEMS cs vs ps ms es gs)
            if(stage STREQUAL "cs")
                set(test_name shader_corpus_validation)
                set(floor "${AME_SHADER_CORPUS_MIN_OK}")
            else()
                set(test_name shader_corpus_validation_${stage})
                string(TOUPPER "${stage}" stage_upper)
                set(floor "${AME_SHADER_CORPUS_MIN_OK_${stage_upper}}")
            endif()
            add_test(NAME ${test_name}
                COMMAND ame-dev validate-shaders --skip-if-missing --stage ${stage} --target radv --min-ok "${floor}" --top 10)
            # Every module also goes through the optimizer post-pass, which must keep it valid.
            set_tests_properties(${test_name} PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT AME_SPIRV_OPT=1)
        endforeach()
        # Compute and mesh again as translated for 32-wide subgroups (dual-bank or half waves); the other stages'
        # modules do not change there.
        add_test(NAME shader_corpus_validation_subgroup32
            COMMAND ame-dev validate-shaders --skip-if-missing --stage cs --target nvidia --min-ok "${AME_SHADER_CORPUS_MIN_OK}" --top 10)
        add_test(NAME shader_corpus_validation_ms_subgroup32
            COMMAND ame-dev validate-shaders --skip-if-missing --stage ms --target nvidia --min-ok "${AME_SHADER_CORPUS_MIN_OK_MS}" --top 10)
        set_tests_properties(shader_corpus_validation_subgroup32 shader_corpus_validation_ms_subgroup32 PROPERTIES
            SKIP_RETURN_CODE 77 ENVIRONMENT AME_SPIRV_OPT=1)
        # The Bink intro's YUV->RGB pass drawn as the runtime draws it, on the AME_VK_DEVICE GPU: its chroma must
        # follow the rows (NVIDIA read one row when sample results were selected on HelperInvocation).
        add_test(NAME replay_bink_chroma COMMAND ame-dev replay-bink)
        set_tests_properties(replay_bink_chroma PROPERTIES SKIP_RETURN_CODE 77)

        if(AME_ENABLE_RDNA2_ORACLE)
            add_executable(test_rdna2_oracle tests/test_rdna2_oracle.cpp tests/test_rdna2_oracle_bvh.cpp)
            target_link_libraries(test_rdna2_oracle PRIVATE ame_rdna2_oracle)
            ame_configure_warnings(test_rdna2_oracle)
            add_test(NAME rdna2_oracle_validation COMMAND test_rdna2_oracle)
            # Bit-exact against the CPU reference with the optimizer on, too.
            add_test(NAME rdna2_oracle_validation_spirv_opt COMMAND test_rdna2_oracle)
            set_tests_properties(rdna2_oracle_validation_spirv_opt PROPERTIES ENVIRONMENT AME_SPIRV_OPT=1)
            # With storage buffer offset entries, as on the RTX (bound at offset 0, so every entry holds 0).
            add_test(NAME rdna2_oracle_validation_ssbo_offsets COMMAND test_rdna2_oracle)
            set_tests_properties(rdna2_oracle_validation_ssbo_offsets PROPERTIES ENVIRONMENT AME_VK_MIN_SSBO_ALIGN=16)
        endif()
    endif()
endif()
