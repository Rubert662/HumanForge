find_program(ENGINE_GLSLC NAMES glslc
    HINTS "$ENV{VULKAN_SDK}/Bin"
          "${PROJECT_SOURCE_DIR}/build/tools/bin"
          "${PROJECT_SOURCE_DIR}/build/tools/shaderc-reuse-build/shaderc/glslc"
    REQUIRED)
find_program(ENGINE_SPIRV_VAL NAMES spirv-val
    HINTS "$ENV{VULKAN_SDK}/Bin"
          "${PROJECT_SOURCE_DIR}/build/tools/bin"
          "${PROJECT_SOURCE_DIR}/build/tools/source/validation-layers/external/Release/64/SPIRV-Tools/build/install/bin")
if(ENGINE_ENABLE_VALIDATION AND NOT ENGINE_SPIRV_VAL)
    message(FATAL_ERROR "A verification build requires spirv-val. Set ENGINE_SPIRV_VAL or VULKAN_SDK.")
endif()

function(engine_add_shaders target)
    set(output_dir "${PROJECT_BINARY_DIR}/shaders")
    set(outputs)
    foreach(shader IN LISTS ARGN)
        set(source "${PROJECT_SOURCE_DIR}/shaders/${shader}")
        set(output "${output_dir}/${shader}.spv")
        get_filename_component(directory "${output}" DIRECTORY)
        set(validation_command)
        if(ENGINE_SPIRV_VAL)
            set(validation_command COMMAND "${ENGINE_SPIRV_VAL}" --target-env vulkan1.3 "${output}")
        endif()
        add_custom_command(OUTPUT "${output}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${directory}"
            COMMAND "${ENGINE_GLSLC}" --target-env=vulkan1.3 -O -MD -MF "${output}.d"
                    -I "${PROJECT_SOURCE_DIR}/shaders" "${source}" -o "${output}"
            ${validation_command}
            DEPENDS "${source}"
            DEPFILE "${output}.d"
            VERBATIM)
        list(APPEND outputs "${output}")
    endforeach()
    add_custom_target("${target}_shaders"
        COMMAND "${CMAKE_COMMAND}" -E copy_directory_if_different
                "${output_dir}" "$<TARGET_FILE_DIR:${target}>/shaders"
        DEPENDS ${outputs}
        VERBATIM)
    add_dependencies("${target}" "${target}_shaders")
endfunction()
