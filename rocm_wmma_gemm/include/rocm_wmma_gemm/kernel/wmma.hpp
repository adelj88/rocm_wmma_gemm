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

#ifndef ROCM_WMMA_GEMM_WMMA_HPP
#define ROCM_WMMA_GEMM_WMMA_HPP

#include <rmtile/rmtile.hpp>

namespace rocm_wmma_gemm
{

/// This generation's matrix-instruction lanes. A port to RDNA 4 changes this line.
using wmma_lanes = rmtile::wmma_gfx11;

/// Where a lane's operand and results sit, as maps a copy understands.
template<int K_MODE>
using wmma_operand = rmtile::operand<wmma_lanes, K_MODE>;

template<class T>
using wmma_accumulator = rmtile::accumulator<wmma_lanes, T>;

/**
 * @brief Issues one 16x16x16 WMMA: `c = a * b + c`.
 *
 * The element types select the instruction. The 8-bit forms take their operand as four 32-bit
 * words; the register tile keeps it as sixteen bytes, and only the call reinterprets it.
 */
template<class A, class B, class C>
__device__ __forceinline__ void wmma(const A& a, const B& b, C& c)
{
    using in  = typename A::element_type;
    using out = typename C::element_type;

    if constexpr(__is_same(in, _Float16) && __is_same(out, _Float16))
    {
        c.get() = __builtin_amdgcn_wmma_f16_16x16x16_f16_w32(a.get(), b.get(), c.get(), false);
    }
    else if constexpr(__is_same(in, __hip_bfloat16) && __is_same(out, __hip_bfloat16))
    {
        c.get() = __builtin_amdgcn_wmma_bf16_16x16x16_bf16_w32(a.get(), b.get(), c.get(), false);
    }
    else if constexpr(__is_same(in, _Float16) && __is_same(out, float))
    {
        c.get() = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.get(), b.get(), c.get());
    }
    else if constexpr(__is_same(in, __hip_bfloat16) && __is_same(out, float))
    {
        c.get() = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.get(), b.get(), c.get());
    }
    else if constexpr((__is_same(in, signed char) || __is_same(in, unsigned char))
                      && __is_same(out, int))
    {
        // The char spellings are deliberate: hipRTC's `#define std __hip_internal` shim leaves
        // int8_t/uint8_t unqualified at global scope.
        using words              = int __attribute__((ext_vector_type(4)));
        constexpr bool is_signed = __is_same(in, signed char);
        c.get()                  = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(is_signed,
                                                             __builtin_bit_cast(words, a.get()),
                                                             is_signed,
                                                             __builtin_bit_cast(words, b.get()),
                                                             c.get(),
                                                             false);
    }
    else
    {
        static_assert(__is_same(in, void), "no WMMA instruction for this pair of element types");
    }
}

} // namespace rocm_wmma_gemm

#endif // ROCM_WMMA_GEMM_WMMA_HPP
