# Keep a single source checkout per dependency across local presets.
set(FETCHCONTENT_BASE_DIR "${PROJECT_SOURCE_DIR}/build/deps" CACHE PATH "Fetched dependencies")
set(FETCHCONTENT_UPDATES_DISCONNECTED ON CACHE BOOL "Reuse checked-out dependency revisions")
if(POLICY CMP0168)
    cmake_policy(SET CMP0168 NEW)
endif()
include(FetchContent)
find_package(Git REQUIRED)

function(engine_dependency name repository tag revision)
    set(shallow TRUE)
    if(tag STREQUAL "")
        set(tag "${revision}")
        set(shallow FALSE)
    endif()
    FetchContent_Declare("${name}"
        GIT_REPOSITORY "${repository}"
        GIT_TAG "${tag}"
        GIT_SHALLOW "${shallow}"
        SOURCE_SUBDIR _engine_fetch_only
        BINARY_DIR "${PROJECT_BINARY_DIR}/deps/${name}"
        SYSTEM EXCLUDE_FROM_ALL)
    FetchContent_GetProperties("${name}" POPULATED populated)
    if(NOT populated)
        string(TOUPPER "${name}" override_name)
        set(local_override "${FETCHCONTENT_SOURCE_DIR_${override_name}}")
        set(cache_dir "${FETCHCONTENT_BASE_DIR}/${name}-src")
        if(NOT local_override AND EXISTS "${cache_dir}/.git")
            execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${cache_dir}" rev-parse HEAD
                OUTPUT_VARIABLE cached_revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
            if(cached_revision STREQUAL revision)
                set(FETCHCONTENT_SOURCE_DIR_${override_name} "${cache_dir}")
            endif()
        endif()
        FetchContent_MakeAvailable("${name}")
        FetchContent_GetProperties("${name}" SOURCE_DIR source_dir BINARY_DIR binary_dir)
        if(NOT local_override)
            execute_process(COMMAND "${GIT_EXECUTABLE}" -C "${source_dir}" rev-parse HEAD
                OUTPUT_VARIABLE checkout OUTPUT_STRIP_TRAILING_WHITESPACE
                COMMAND_ERROR_IS_FATAL ANY)
            if(NOT checkout STREQUAL revision)
                message(FATAL_ERROR "${name} release revision changed. Expected ${revision}, got ${checkout}.")
            endif()
        endif()
        if(NOT ARGN STREQUAL "HEADERS")
            add_subdirectory("${source_dir}" "${binary_dir}" EXCLUDE_FROM_ALL SYSTEM)
        endif()
    endif()
    FetchContent_GetProperties("${name}" SOURCE_DIR source_dir)
    set("${name}_SOURCE_DIR" "${source_dir}" PARENT_SCOPE)
endfunction()

set(VULKAN_HEADERS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(VULKAN_HEADERS_ENABLE_INSTALL OFF CACHE BOOL "" FORCE)
engine_dependency(vulkan_headers https://github.com/KhronosGroup/Vulkan-Headers.git
    vulkan-sdk-1.4.321.0 2cd90f9d20df57eac214c148f3aed885372ddcfe)

set(VOLK_INSTALL OFF CACHE BOOL "" FORCE)
set(VOLK_PULL_IN_VULKAN OFF CACHE BOOL "" FORCE)
engine_dependency(volk https://github.com/zeux/volk.git
    vulkan-sdk-1.4.321.0 a8da8ef3368482b0ee9b0ec0c6079a16a89c6924)
target_link_libraries(volk PUBLIC Vulkan::Headers)

set(VMA_BUILD_DOCUMENTATION OFF CACHE BOOL "" FORCE)
set(VMA_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
engine_dependency(vma https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    v3.3.0 1d8f600fd424278486eade7ed3e877c99f0846b1)

set(GLM_BUILD_LIBRARY OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
engine_dependency(glm https://github.com/g-truc/glm.git
    1.0.1 0af55ccecd98d4e5a8d1fad7de25ba429d60e863)

if(ENGINE_ENABLE_WINDOW)
    set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
    engine_dependency(glfw https://github.com/glfw/glfw.git
        3.4 7b6aead9fb88b3623e3b3725ebb42670cbe4c579)
endif()

set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
engine_dependency(json https://github.com/nlohmann/json.git
    v3.12.0 55f93686c01528224f448c19128836e7df245f72)
engine_dependency(cgltf https://github.com/jkuhlmann/cgltf.git
    v1.15 360db1a95480fe102ae9c69b27c5d101167ff5ba HEADERS)
engine_dependency(stb https://github.com/nothings/stb.git
    "" 6b5799bae8a1fe3792691ef4b72ae26434c3e799 HEADERS)
engine_dependency(tinyexr https://github.com/syoyo/tinyexr.git
    v1.0.12 735ff73ce5959cf005eb99ce517c9bcecab89dfb HEADERS)
set(LIBDEFLATE_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_BUILD_GZIP OFF CACHE BOOL "" FORCE)
# The upstream target bundles its CRC32 implementation with gzip support.
set(LIBDEFLATE_GZIP_SUPPORT ON CACHE BOOL "" FORCE)
set(LIBDEFLATE_USER_SET_RELEASE_FLAGS ON)
set(LIBDEFLATE_DECOMPRESSION_SUPPORT OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_INSTALL OFF CACHE BOOL "" FORCE)
engine_dependency(libdeflate https://github.com/ebiggers/libdeflate.git
    v1.26 92e6a0db9fa848d742f9eb286c92afc60f2c3dda)

engine_dependency(quickjs https://github.com/quickjs-ng/quickjs.git
    v0.11.0 6a9fe9af5ca0bf7c49ae697edef44864272317d1)
set(FT_DISABLE_ZLIB ON CACHE BOOL "" FORCE)
set(FT_DISABLE_BZIP2 ON CACHE BOOL "" FORCE)
set(FT_DISABLE_PNG ON CACHE BOOL "" FORCE)
set(FT_DISABLE_HARFBUZZ ON CACHE BOOL "" FORCE)
set(FT_DISABLE_BROTLI ON CACHE BOOL "" FORCE)
engine_dependency(freetype https://github.com/freetype/freetype.git
    VER-2-13-3 42608f77f20749dd6ddc9e0536788eaad70ea4b5)
if(NOT TARGET Freetype::Freetype)
    add_library(Freetype::Freetype ALIAS freetype)
endif()
set(RMLUI_SAMPLES OFF CACHE BOOL "" FORCE)
set(RMLUI_TESTS OFF CACHE BOOL "" FORCE)
set(RMLUI_PRECOMPILED_HEADERS ON CACHE BOOL "" FORCE)
engine_dependency(rmlui https://github.com/mikke89/RmlUi.git
    6.2 2230d1a6e8e0848ed87a5761e2a5160b2a175ba4)
