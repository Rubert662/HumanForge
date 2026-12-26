cmake_minimum_required(VERSION 3.28)
project(HumanForge VERSION 0.1.0 LANGUAGES C CXX)

option(ENGINE_ENABLE_WINDOW "Build the GLFW window host" ON)
option(ENGINE_ENABLE_VALIDATION "Enable Vulkan validation by default" OFF)
option(ENGINE_WARNINGS_AS_ERRORS "Treat first-party compiler warnings as errors" OFF)
include(cmake/CompilerWarnings.cmake)
include(cmake/Dependencies.cmake)
include(cmake/Shaders.cmake)
add_library(engine_core STATIC EXCLUDE_FROM_ALL src/core/jobs.cpp)
engine_configure_cpp(engine_core)
target_include_directories(engine_core PUBLIC src)

add_library(engine_world STATIC EXCLUDE_FROM_ALL src/world/world.cpp src/world/grass.cpp src/world/scene.cpp src/water/surface.cpp)
engine_configure_cpp(engine_world)
target_include_directories(engine_world PUBLIC src)
target_link_libraries(engine_world PUBLIC glm::glm nlohmann_json::nlohmann_json)

add_library(engine_asset_codecs STATIC EXCLUDE_FROM_ALL src/assets/cgltf_library.cpp src/assets/image_libraries.cpp)
target_compile_features(engine_asset_codecs PRIVATE cxx_std_20)
target_include_directories(engine_asset_codecs SYSTEM PUBLIC
    "${cgltf_SOURCE_DIR}" "${stb_SOURCE_DIR}" "${tinyexr_SOURCE_DIR}")
target_link_libraries(engine_asset_codecs PRIVATE libdeflate::libdeflate_static)

add_library(engine_assets STATIC EXCLUDE_FROM_ALL
    src/assets/animation.cpp src/assets/assets.cpp src/assets/color_lut.cpp src/assets/gltf.cpp
    src/assets/mesh_optimize.cpp src/assets/mesh_simplify.cpp src/assets/probes.cpp src/assets/texture_compress.cpp)
engine_configure_cpp(engine_assets)
target_include_directories(engine_assets PUBLIC src)
target_link_libraries(engine_assets PUBLIC glm::glm engine_core PRIVATE nlohmann_json::nlohmann_json engine_asset_codecs libdeflate::libdeflate_static)


add_library(engine_script STATIC src/script/script.cpp)
engine_configure_cpp(engine_script)
target_include_directories(engine_script PUBLIC src)
target_link_libraries(engine_script PUBLIC nlohmann_json::nlohmann_json PRIVATE qjs)
add_library(engine_ui STATIC EXCLUDE_FROM_ALL src/ui/overlay.cpp)
engine_configure_cpp(engine_ui)
target_include_directories(engine_ui PUBLIC src)
target_link_libraries(engine_ui PUBLIC engine_assets engine_script PRIVATE RmlUi::Core)

add_library(engine_vma STATIC src/render/vulkan/vma.cpp)
target_link_libraries(engine_vma PRIVATE GPUOpen::VulkanMemoryAllocator Vulkan::Headers)
target_compile_features(engine_vma PRIVATE cxx_std_20)

add_library(engine_render STATIC
    src/render/frame/ambient.cpp
    src/render/frame/reflections.cpp
    src/render/frame/volumetrics.cpp
    src/render/frame/live_probes.cpp
    src/render/frame/bloom.cpp
    src/render/frame/grass.cpp
    src/render/frame/occlusion.cpp
    src/render/frame/lights.cpp
    src/render/frame/cloud_noise.cpp
    src/render/frame/skin_detail.cpp
    src/render/frame/fabric_detail.cpp
    src/render/frame/disk_cache.cpp
    src/render/frame/environment.cpp
    src/render/frame/gpu_simulation.cpp
    src/render/frame/mesh_pipeline.cpp
    src/render/frame/post_pipeline.cpp
    src/render/frame/renderer.cpp
    src/render/frame/scene_draws.cpp
    src/render/frame/texture_compressor.cpp
    src/render/frame/shadows.cpp
    src/render/frame/skinning.cpp
    src/render/frame/swapchain.cpp
    src/render/vulkan/device.cpp
    src/render/vulkan/resources.cpp
    src/render/vulkan/texture_table.cpp)
engine_configure_cpp(engine_render)
target_include_directories(engine_render PUBLIC src)
target_link_libraries(engine_render
    PUBLIC volk::volk glm::glm
    PRIVATE engine_core engine_vma GPUOpen::VulkanMemoryAllocator)
add_library(engine_human STATIC EXCLUDE_FROM_ALL src/human/body.cpp src/human/skin.cpp src/human/hair.cpp src/human/person.cpp src/human/garment.cpp src/human/outfit.cpp src/human/gear.cpp src/human/figure.cpp src/human/shapes.cpp src/human/live.cpp)
engine_configure_cpp(engine_human)
target_include_directories(engine_human PUBLIC src)
target_link_libraries(engine_human PUBLIC engine_core engine_assets nlohmann_json::nlohmann_json)
if(ENGINE_ENABLE_WINDOW)
if(ENGINE_ENABLE_WINDOW)
    add_library(engine_platform STATIC src/platform/window.cpp src/platform/frame_pacer.cpp)
    engine_configure_cpp(engine_platform)
    target_include_directories(engine_platform PUBLIC src)
    target_link_libraries(engine_platform PUBLIC volk::volk glm::glm PRIVATE glfw)
    if(WIN32)
        # Display refresh period and vblank timing for frame pacing.
        target_link_libraries(engine_platform PRIVATE dwmapi)
    endif()
endif()
endif()
add_executable(HumanForge src/forge.cpp)
target_compile_features(HumanForge PRIVATE cxx_std_20)
target_link_libraries(HumanForge PRIVATE engine_human engine_platform engine_world engine_ui engine_render)
set_target_properties(HumanForge PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/bin")
engine_add_shaders(HumanForge mesh/basic.vert mesh/basic.frag mesh/glossy.frag mesh/late.frag mesh/motion.vert mesh/motion.frag mesh/depth.vert mesh/depth_masked.vert mesh/prepass.frag mesh/skin.comp mesh/grass.vert mesh/grass_depth.vert mesh/grass_grow.comp mesh/grass.frag
    lighting/shadow.vert lighting/shadow_masked.vert lighting/shadow.frag
    post/fullscreen.vert post/resolve_hdr.frag post/resolve_hdr_water.frag post/filmic.frag post/temporal.frag post/compose.frag post/exposure.comp post/bloom.comp
    occlusion/pyramid.comp occlusion/cull.comp ambient/prepare.comp ambient/gather.comp ambient/smooth.comp
    reflections/prepare.comp reflections/trace.comp reflections/apply.frag
    volume/light.comp volume/gather.comp
    probes/capture.vert probes/capture.frag probes/store.comp probes/relight.comp probes/captures.comp
    atmosphere/sky.comp atmosphere/clouds.comp post/water_field.comp
    particles/update.comp particles/billboard.vert particles/billboard.frag ui/overlay.vert ui/overlay.frag
)
add_custom_target(engine_ui_fonts
    COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:HumanForge>/ui-fonts"
    COMMAND "${CMAKE_COMMAND}" -E copy_if_different
        "${rmlui_SOURCE_DIR}/Samples/assets/LatoLatin-Regular.ttf"
        "${rmlui_SOURCE_DIR}/Samples/assets/LatoLatin-Bold.ttf"
        "${rmlui_SOURCE_DIR}/Samples/assets/LICENSE.txt"
        "$<TARGET_FILE_DIR:HumanForge>/ui-fonts"
    VERBATIM)
add_dependencies(HumanForge engine_ui_fonts)

