# Create an executable target
add_executable(test_float_accum gemm/test_float_accum.cpp)
add_test(NAME test_float_accum COMMAND test_float_accum)

# Include HIP include directories
target_include_directories(test_float_accum PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

# Link HIP libraries
target_link_libraries(test_float_accum PRIVATE rocm_wmma_gemm_loader GTest::GTest GTest::Main)

# Create an executable target
add_executable(test_same_prec gemm/test_same_prec.cpp)
add_test(NAME test_same_prec COMMAND test_same_prec)

# Include HIP include directories
target_include_directories(test_same_prec PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

# Link HIP libraries
target_link_libraries(test_same_prec PRIVATE rocm_wmma_gemm_loader GTest::GTest GTest::Main)

# Create an executable target
add_executable(test_int_accum gemm/test_int_accum.cpp)
add_test(NAME test_int_accum COMMAND test_int_accum)

# Include HIP include directories
target_include_directories(test_int_accum PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

# Link HIP libraries
target_link_libraries(test_int_accum PRIVATE rocm_wmma_gemm_loader GTest::GTest GTest::Main)

# Create an executable target
add_executable(test_rocblas rocblas/test.cpp)
add_test(NAME test_rocblas COMMAND test_rocblas)

# Include HIP include directories
target_include_directories(test_rocblas PRIVATE ${PROJECT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR})

# Link HIP libraries
target_link_libraries(test_rocblas PRIVATE rocblas_wrapper GTest::GTest GTest::Main)

