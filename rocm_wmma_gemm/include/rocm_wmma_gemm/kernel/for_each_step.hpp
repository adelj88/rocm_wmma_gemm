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

#ifndef ROCM_WMMA_GEMM_FOR_EACH_STEP_HPP
#define ROCM_WMMA_GEMM_FOR_EACH_STEP_HPP

#include <rmtile/rmtile.hpp>

namespace rocm_wmma_gemm
{

/**
 * @brief Compile-time traversal of a small two-mode grid, such as the WMMA tiles of a wave.
 *
 * Every position is visited in a chosen order, unrolled. Each step knows where it is, where the
 * previous and next steps are, and its index, all as constants, so a body can read one step
 * ahead or skip a reload when a coordinate did not change.
 *
 * ```cpp
 * for_each_step<rmtile::extents<int, 4, 2>>(snake<0>{}, [&](auto step) {
 *     if constexpr(step.has_next && step.next[0] != step.at[0]) { ... }
 * });
 * ```
 */

/// OUTER slowest; the other mode reverses on every other pass, so consecutive steps are
/// always neighbours.
template<int OUTER>
class snake
{
public:
    template<class SHAPE>
    static constexpr rmtile::coord<2> at(int i)
    {
        constexpr int    inner_mode = 1 - OUTER;
        constexpr int    inner      = SHAPE::static_extent(inner_mode);
        const int        outer      = i / inner;
        const int        along      = i % inner;
        rmtile::coord<2> p{};
        p[OUTER]      = outer;
        p[inner_mode] = (outer % 2 == 0) ? along : inner - 1 - along;
        return p;
    }
};

template<class SHAPE, class ORDER, int I>
struct step
{
    static constexpr int              index    = I;
    static constexpr int              count    = SHAPE::static_extent(0) * SHAPE::static_extent(1);
    static constexpr bool             has_next = I + 1 < count;
    static constexpr bool             has_prev = I > 0;
    static constexpr rmtile::coord<2> at       = ORDER::template at<SHAPE>(I);
    static constexpr rmtile::coord<2> next     = ORDER::template at<SHAPE>(has_next ? I + 1 : I);
    static constexpr rmtile::coord<2> prev     = ORDER::template at<SHAPE>(has_prev ? I - 1 : I);
};

template<class SHAPE, class ORDER, class BODY>
__host__ __device__ __forceinline__ void for_each_step(ORDER, BODY&& body)
{
    static_assert(SHAPE::rank() == 2, "a traversal order is over two modes");
    rmtile::static_for<0, SHAPE::static_extent(0) * SHAPE::static_extent(1)>(
        [&](auto i) { body(step<SHAPE, ORDER, decltype(i)::value>{}); });
}

} // namespace rocm_wmma_gemm

#endif // ROCM_WMMA_GEMM_FOR_EACH_STEP_HPP
