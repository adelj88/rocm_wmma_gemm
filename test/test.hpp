/*
 * MIT License
 *
 * Copyright (c) 2024 Adel Johar
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <common/matrix.hpp>

/**
 * @brief Canonical GEMM problem sizes (M, N, K), shared by every accumulator-group test.
 *
 * Expanded by each suite through its own `TYPED_TEST` macro so all three tests exercise one list
 * and cannot drift. The last line has sizes that are no multiple of any tile or vector: ragged
 * edges in every mode, matrices smaller than a tile, and K below one K step.
 */
// clang-format off
#define WMMA_TEST_SIZES(_)                                                                         \
    _(128, 128, 128) _(128, 256, 128) _(128, 128, 256) _(256, 128, 128) _(256, 256, 256)           \
    _(320, 320, 320) _(384, 384, 384) _(320, 512, 512) _(512, 320, 320) _(512, 512, 320)           \
    _(512, 320, 512) _(512, 512, 512) _(1024, 256, 256) _(256, 1024, 256)                          \
    _(1, 1, 1) _(17, 33, 65) _(127, 129, 31) _(333, 197, 77) _(64, 64, 8) _(513, 255, 129)
// clang-format on

/**
 * @brief Initialize matrix with random values
 * @tparam T Matrix element type
 * @tparam L Matrix layout
 * @param input Matrix to initialize
 */
template<class T, m_layout L>
void init_matrix(matrix<T, L>& input)
{
    std::random_device                    rd;
    std::mt19937                          gen(1);
    std::uniform_real_distribution<float> dis(-1.0f, 1.0f);

    for(size_t m = 0; m < input.m(); ++m)
    {
        for(size_t n = 0; n < input.n(); ++n)
        {
            if constexpr(std::is_same<T, __hip_bfloat16>::value)
            {
                input(m, n) = __float2bfloat16(dis(gen));
            }
            else if constexpr(std::is_integral<T>::value)
            {
                // Small magnitudes: exact reference math and no i32 accumulator overflow.
                static_assert(sizeof(T) == 1, "integer init supports the int8 WMMA inputs");
                if constexpr(std::is_signed<T>::value)
                {
                    std::uniform_int_distribution<int> idis(-4, 4);
                    input(m, n) = static_cast<T>(idis(gen));
                }
                else
                {
                    std::uniform_int_distribution<int> idis(0, 8);
                    input(m, n) = static_cast<T>(idis(gen));
                }
            }
            else
            {
                input(m, n) = static_cast<T>(dis(gen));
            }
        }
    }
}

/**
 * @brief CPU reference implementation for the integer (i8 -> i32) WMMA path.
 */
template<m_layout L1, m_layout L2, m_layout L3, class U>
void hgemm_cpu(matrix<int, L1>& C, const matrix<U, L2>& A, const matrix<U, L3>& B)
{
    static_assert(std::is_integral<U>::value && sizeof(U) == 1, "i8 -> i32 reference");
    for(size_t i = 0; i < C.m(); ++i)
    {
        for(size_t j = 0; j < C.n(); ++j)
        {
            int acc = 0;
            for(size_t k = 0; k < A.n(); ++k)
            {
                acc += static_cast<int>(A(i, k)) * static_cast<int>(B(k, j));
            }
            C(i, j) = acc;
        }
    }
}

/**
 * @brief CPU reference implementation
 */
template<m_layout L1, m_layout L2, m_layout L3>
void hgemm_cpu(matrix<_Float16, L1>&       C,
               const matrix<_Float16, L2>& A,
               const matrix<_Float16, L3>& B)
{
    for(size_t i = 0; i < C.m(); ++i)
    {
        for(size_t j = 0; j < C.n(); ++j)
        {
            float acc = 0.0f;
            for(size_t k = 0; k < A.n(); ++k)
            {
                acc += static_cast<float>(A(i, k)) * static_cast<float>(B(k, j));
            }
            C(i, j) = static_cast<_Float16>(acc);
        }
    }
}

template<m_layout L1, m_layout L2, m_layout L3>
void hgemm_cpu(matrix<__hip_bfloat16, L1>&       C,
               const matrix<__hip_bfloat16, L2>& A,
               const matrix<__hip_bfloat16, L3>& B)
{
    for(size_t i = 0; i < C.m(); ++i)
    {
        for(size_t j = 0; j < C.n(); ++j)
        {
            float acc = 0.0f;
            for(size_t k = 0; k < A.n(); ++k)
            {
                acc += __bfloat162float(A(i, k)) * __bfloat162float(B(k, j));
            }
            C(i, j) = __float2bfloat16(acc);
        }
    }
}

template<m_layout L1, m_layout L2, m_layout L3>
void hgemm_cpu(matrix<float, L1>& C, const matrix<_Float16, L2>& A, const matrix<_Float16, L3>& B)
{
    for(size_t i = 0; i < C.m(); ++i)
    {
        for(size_t j = 0; j < C.n(); ++j)
        {
            float acc = 0.0f;
            for(size_t k = 0; k < A.n(); ++k)
            {
                acc += static_cast<float>(A(i, k)) * static_cast<float>(B(k, j));
            }
            C(i, j) = acc;
        }
    }
}

template<m_layout L1, m_layout L2, m_layout L3>
void hgemm_cpu(matrix<float, L1>&                C,
               const matrix<__hip_bfloat16, L2>& A,
               const matrix<__hip_bfloat16, L3>& B)
{
    for(size_t i = 0; i < C.m(); ++i)
    {
        for(size_t j = 0; j < C.n(); ++j)
        {
            float acc = 0.0f;
            for(size_t k = 0; k < A.n(); ++k)
            {
                acc += __bfloat162float(A(i, k)) * __bfloat162float(B(k, j));
            }
            C(i, j) = acc;
        }
    }
}

/**
 * @brief Calculate cosine similarity coefficient
 */
template<class T, m_layout L>
float calculate_cosine_similarity(const matrix<T, L>& gpu_result, const matrix<T, L>& cpu_result)
{
    float dot_product = 0.0f;
    float norm_gpu    = 0.0f;
    float norm_cpu    = 0.0f;

    for(size_t i = 0; i < gpu_result.m(); ++i)
    {
        for(size_t j = 0; j < gpu_result.n(); ++j)
        {
            float gpu_val, cpu_val;
            if constexpr(std::is_same<T, __hip_bfloat16>::value)
            {
                gpu_val = __bfloat162float(gpu_result(i, j));
                cpu_val = __bfloat162float(cpu_result(i, j));
            }
            else
            {
                gpu_val = static_cast<float>(gpu_result(i, j));
                cpu_val = static_cast<float>(cpu_result(i, j));
            }

            dot_product += gpu_val * cpu_val;
            norm_gpu += gpu_val * gpu_val;
            norm_cpu += cpu_val * cpu_val;
        }
    }

    // Handle edge cases
    if(norm_gpu < 1e-10f || norm_cpu < 1e-10f)
    {
        // If either matrix is zero or near-zero, check if both are close to zero
        float max_gpu = 0.0f, max_cpu = 0.0f;
        for(size_t i = 0; i < gpu_result.m(); ++i)
        {
            for(size_t j = 0; j < gpu_result.n(); ++j)
            {
                float gpu_val, cpu_val;
                if constexpr(std::is_same<T, __hip_bfloat16>::value)
                {
                    gpu_val = __bfloat162float(gpu_result(i, j));
                    cpu_val = __bfloat162float(cpu_result(i, j));
                }
                else
                {
                    gpu_val = static_cast<float>(gpu_result(i, j));
                    cpu_val = static_cast<float>(cpu_result(i, j));
                }
                max_gpu = std::max(max_gpu, std::abs(gpu_val));
                max_cpu = std::max(max_cpu, std::abs(cpu_val));
            }
        }

        // If both matrices are near-zero, return perfect similarity
        float tolerance = std::is_same<T, __hip_bfloat16>::value ? 1e-2f : 1e-4f;
        return (max_gpu < tolerance && max_cpu < tolerance) ? 1.0f : 0.0f;
    }

    return dot_product / (std::sqrt(norm_gpu) * std::sqrt(norm_cpu));
}

/**
 * @brief Verify results using cosine similarity (exact equality for integer accumulators)
 */
template<class T, m_layout L>
void verify_results(const matrix<T, L>& gpu_result, const matrix<T, L>& cpu_result)
{
    if constexpr(std::is_same<T, int>::value)
    {
        // Integer accumulation is bit-exact; any mismatch is a real bug.
        for(size_t i = 0; i < gpu_result.m(); ++i)
        {
            for(size_t j = 0; j < gpu_result.n(); ++j)
            {
                ASSERT_EQ(gpu_result(i, j), cpu_result(i, j))
                    << "Mismatch at (" << i << ", " << j << ")";
            }
        }
        return;
    }

    float cosine_similarity = calculate_cosine_similarity(gpu_result, cpu_result);
    float similarity_threshold;
    if constexpr(std::is_same<T, __hip_bfloat16>::value)
    {
        similarity_threshold = 0.97f; // Bfloat16 precision
    }
    else
    {
        similarity_threshold = 0.995f; // Half precision
    }

    ASSERT_GT(cosine_similarity, similarity_threshold)
        << "Cosine similarity " << cosine_similarity << " below threshold " << similarity_threshold;
}
