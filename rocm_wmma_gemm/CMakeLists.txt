# GPU architectures to build arch-specific libraries for.
# Override with -DWMMA_GPU_TARGETS="gfx1100;gfx1151" to change.
set(WMMA_GPU_TARGETS "gfx1100;gfx1151" CACHE STRING "Semicolon-separated list of GPU targets")

# Accumulator groups to build. Each group compiles into its own per-arch shared library
# and is generated from its own config JSON:
#   acc16  -> 16-bit accumulation (half/half, bf16/bf16), config suffix _f16
#   accf32 -> float accumulation  (float/half, float/bf16), config suffix _f32
#   i8     -> int32 accumulation from int8 inputs (int8_t/uint8_t), config suffix _i8
# To add a group (e.g. int4 inputs), extend ACC_GROUPS in config/generate_config.py,
# add its config JSON, and append the group name + JSON suffix + compile macro here.
set(WMMA_ACC_GROUPS "acc16;accf32;i8")
set(WMMA_ACC_GROUP_acc16_SUFFIX  "f16")
set(WMMA_ACC_GROUP_accf32_SUFFIX "f32")
set(WMMA_ACC_GROUP_i8_SUFFIX     "i8")
set(WMMA_ACC_GROUP_acc16_MACRO   "WMMA_ACC_GROUP_ACC16")
set(WMMA_ACC_GROUP_accf32_MACRO  "WMMA_ACC_GROUP_ACCF32")
set(WMMA_ACC_GROUP_i8_MACRO      "WMMA_ACC_GROUP_I8")

foreach(GPU_TARGET ${WMMA_GPU_TARGETS})
    foreach(ACC_GROUP ${WMMA_ACC_GROUPS})

        set(GROUP_SUFFIX ${WMMA_ACC_GROUP_${ACC_GROUP}_SUFFIX})
        set(GROUP_MACRO  ${WMMA_ACC_GROUP_${ACC_GROUP}_MACRO})

        # Per-(arch, group) generated directories
        set(GEN_INCLUDE ${CMAKE_CURRENT_BINARY_DIR}/include_${GPU_TARGET}_${ACC_GROUP}/rocm_wmma_gemm/kernel)
        set(GEN_KERNEL  ${CMAKE_CURRENT_BINARY_DIR}/src/kernel_inst_${GPU_TARGET}_${ACC_GROUP})

        # Directories are created if missing but NOT wiped: generate_config.py writes each
        # file only when its contents change and prunes stale kernels itself, so unchanged
        # kernels keep their mtime and only genuinely changed configs are recompiled.
        file(MAKE_DIRECTORY ${GEN_INCLUDE})
        file(MAKE_DIRECTORY ${GEN_KERNEL})

        set(GROUP_CONFIG
            ${CMAKE_CURRENT_SOURCE_DIR}/config/gemm_config_${GPU_TARGET}_${GROUP_SUFFIX}.json)
        if(NOT EXISTS ${GROUP_CONFIG})
            message(FATAL_ERROR
                "Missing config for ${GPU_TARGET}/${ACC_GROUP}: ${GROUP_CONFIG}")
        endif()

        set(GENERATE_CMD
            ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/config/generate_config.py
            --config ${GROUP_CONFIG}
            --group ${ACC_GROUP}
            ${GEN_INCLUDE}/config_generated.hpp
            --kernel-dir ${GEN_KERNEL}
        )

        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${GROUP_CONFIG})

        message(STATUS "Generating GEMM configuration for ${GPU_TARGET}/${ACC_GROUP}...")
        execute_process(
            COMMAND ${GENERATE_CMD}
            RESULT_VARIABLE GENERATE_RESULT
            OUTPUT_VARIABLE GENERATE_OUTPUT
            ERROR_VARIABLE  GENERATE_ERROR
        )

        if(NOT GENERATE_RESULT EQUAL 0)
            message(FATAL_ERROR
                "Code generation failed for ${GPU_TARGET}/${ACC_GROUP}: ${GENERATE_ERROR}")
        endif()
        message(STATUS "${GENERATE_OUTPUT}")

        set(KERNEL_SOURCES_CMAKE "${GEN_KERNEL}/kernel_sources.cmake")
        if(EXISTS ${KERNEL_SOURCES_CMAKE})
            include(${KERNEL_SOURCES_CMAKE})
            # KERNEL_INST_SOURCES is set by the generated cmake and would be overwritten by
            # the next iteration; consume it immediately.
            set(GROUP_KERNEL_SOURCES ${KERNEL_INST_SOURCES})
            list(LENGTH GROUP_KERNEL_SOURCES KERNEL_COUNT)
            message(STATUS "${GPU_TARGET}/${ACC_GROUP}: ${KERNEL_COUNT} kernel source files")
        else()
            message(FATAL_ERROR
                "kernel_sources.cmake not generated for ${GPU_TARGET}/${ACC_GROUP}")
        endif()

        set(KERNEL_LOOKUP_SOURCE "${GEN_KERNEL}/kernel_lookup.cpp")

        # Per-(arch, group) shared library: librocm_wmma_gemm_<arch>_<group>.so
        set(GROUP_LIB rocm_wmma_gemm_${GPU_TARGET}_${ACC_GROUP})
        add_library(${GROUP_LIB} SHARED
            src/gemm.cpp
            ${KERNEL_LOOKUP_SOURCE}
            ${GROUP_KERNEL_SOURCES}
        )

        target_include_directories(${GROUP_LIB} PUBLIC
            ${HIP_INCLUDE_DIRS}
            ${CMAKE_CURRENT_SOURCE_DIR}/include
            ${CMAKE_CURRENT_BINARY_DIR}/include_${GPU_TARGET}_${ACC_GROUP}
        )

        target_link_libraries(${GROUP_LIB} PUBLIC ${HIP_LIBRARIES} rmtile::rmtile)

        target_compile_definitions(${GROUP_LIB} PRIVATE ${GROUP_MACRO})

        target_compile_options(${GROUP_LIB} PRIVATE
            --offload-arch=${GPU_TARGET}
            -O3
            -ffast-math
            -mcumode
            -Wall
            -Wextra
        )

        set_target_properties(${GROUP_LIB} PROPERTIES COMPILE_WARNING_AS_ERROR ON)

        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            ${GEN_KERNEL}/kernel_sources.cmake)

    endforeach()
endforeach()

# Header-only interface target for the runtime loader (no arch dependency).
add_library(rocm_wmma_gemm_loader INTERFACE)
target_include_directories(rocm_wmma_gemm_loader INTERFACE
    ${HIP_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(rocm_wmma_gemm_loader INTERFACE ${HIP_LIBRARIES} dl)
# Tell the loader where the arch libraries are at build time.
target_compile_definitions(rocm_wmma_gemm_loader INTERFACE
    ROCM_WMMA_GEMM_LIB_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)

add_executable(tuner config/tuner.cpp)
target_include_directories(tuner PUBLIC
    ${HIP_INCLUDE_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(tuner PUBLIC ${HIP_LIBRARIES} benchmark::benchmark
    rmtile::rmtile)
target_link_directories(tuner PRIVATE ${ROCM_ROOT}/lib)
target_compile_definitions(tuner PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
    RMTILE_INCLUDE_DIR="${RMTILE_INCLUDE_DIR}"
    ROCM_INCLUDE_DIR="${ROCM_ROOT}"
    SALBO_SRC_DIR="${salbo_SOURCE_DIR}/src"
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/config/tune.py
    ${CMAKE_BINARY_DIR}/tune.py
    COPYONLY
)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/config/race.py
    ${CMAKE_BINARY_DIR}/race.py
    COPYONLY
)
