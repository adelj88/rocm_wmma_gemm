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

#ifndef ROCM_WMMA_GEMM_COMMON_HPP
#define ROCM_WMMA_GEMM_COMMON_HPP

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <rocm_wmma_gemm/layout.hpp>

#include <rmtile/rmtile.hpp>
#include <rmtile/work_map.hpp>

namespace rocm_wmma_gemm
{

// Everything from rmtile is named in full at the point of use.

// A caller passes a layout to gemm(), so the enum is this library's own.

/// The mode a matrix stored as `layout` has unit stride along.
constexpr int contig_mode_of(m_layout layout)
{
    return layout == m_layout::row_major ? rmtile::axis::col : rmtile::axis::row;
}

/// rmtile's tag for a matrix stored as L.
template<m_layout L>
using matrix_order
    = rmtile::conditional_t<L == m_layout::row_major, rmtile::layout_right, rmtile::layout_left>;

/** @brief The base dimension size of a WMMA tile (16x16). */
constexpr int wmma_tile = 16;

/** @brief The number of threads in a warp for AMD GPUs (Wave32). */
constexpr int warp_size = 32;

/**
 * @brief Which way a swizzled block map should band, for a given pair of operand layouts.
 *
 * The maps themselves know nothing about operands; this is the one place that connects the two.
 * A row-major left operand paired with a column-major right one reuses rows, so the bands run
 * along the rows; anything with a column-major left operand reuses columns instead. Two
 * row-major operands have no reuse worth banding for and take the plain map.
 *
 * @tparam LAYOUT_A Memory layout of matrix A.
 * @tparam LAYOUT_B Memory layout of matrix B.
 */
template<m_layout LAYOUT_A, m_layout LAYOUT_B>
struct block_band
{
    static constexpr bool swizzled = true;
    static constexpr int  along    = rmtile::axis::col;
};

template<>
struct block_band<m_layout::row_major, m_layout::col_major>
{
    static constexpr bool swizzled = true;
    static constexpr int  along    = rmtile::axis::row;
};

template<>
struct block_band<m_layout::row_major, m_layout::row_major>
{
    static constexpr bool swizzled = false;
    static constexpr int  along    = rmtile::axis::row;
};

/// T when B holds, F otherwise: the kernels also compile under hipRTC, without the standard library.
template<bool B, class T, class F>
struct select_type
{
    using type = T;
};

template<class T, class F>
struct select_type<false, T, F>
{
    using type = F;
};

template<bool B, class T, class F>
using select = typename select_type<B, T, F>::type;

/**
 * @brief The block map this GEMM wants, given its operand layouts.
 *
 * @tparam BLOCK_M Rows in one block tile.
 * @tparam BLOCK_N Columns in one block tile.
 * @tparam LAYOUT_A Memory layout of matrix A.
 * @tparam LAYOUT_B Memory layout of matrix B.
 * @tparam SWIZZLE Band width.
 */
template<int BLOCK_M, int BLOCK_N, m_layout LAYOUT_A, m_layout LAYOUT_B, int SWIZZLE>
using tile_mapper = select<
    block_band<LAYOUT_A, LAYOUT_B>::swizzled,
    rmtile::
        swizzled_workgroup_map<BLOCK_M, BLOCK_N, block_band<LAYOUT_A, LAYOUT_B>::along, SWIZZLE>,
    rmtile::row_major_workgroup_map<BLOCK_M, BLOCK_N>>;

} // namespace rocm_wmma_gemm

#endif // ROCM_WMMA_GEMM_COMMON_HPP
