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

#ifndef ROCM_WMMA_KERNEL_HPP
#define ROCM_WMMA_KERNEL_HPP

#include <rmtile/rmtile.hpp>

#include "common.hpp"
#include "for_each_step.hpp"
#include "wmma.hpp"

namespace rocm_wmma_gemm
{

namespace rti = rmtile;

/**
 * @brief One WMMA of a K-tile's fold, placed by the fold's traversal.
 *
 * The fold walks an OUTER x INNER grid of (wm, wn) pairs as a snake, so consecutive steps are
 * neighbours and share an operand. With several K-slices packed into a block, the outer extent
 * is scaled by the slice count: every slice is one run of the same snake, and which slice a
 * pair belongs to rides in its A or B fragment index.
 *
 * @tparam AT The step's position in the snake: (outer, inner).
 */
template<rti::coord<2> AT, int WARP_TILE_M, int WARP_TILE_N, bool M_MAJOR>
struct combo
{
    static constexpr int wm = M_MAJOR ? AT[0] : AT[1];
    static constexpr int wn = M_MAJOR ? AT[1] : AT[0];

    /// Index into the packed fragment arrays: the fragment within its slice, plus the slice.
    static constexpr int a_index = wm + (M_MAJOR ? 0 : (wn / WARP_TILE_N)) * WARP_TILE_M;
    static constexpr int b_index = wn + (M_MAJOR ? (wm / WARP_TILE_M) : 0) * WARP_TILE_N;
};

/**
 * @brief Computes one output block of C via WMMA.
 *
 * Software-pipelined: the next K-tile streams from global memory into registers in pieces
 * interleaved with the current tile's WMMAs, then lands in the other shared-memory buffer.
 * Fragments are read one WMMA ahead so their latency hides behind the math.
 *
 * @tparam T Data type of output matrix C.
 * @tparam U Data type of input matrices A and B.
 * @tparam LAYOUT_C Memory layout of C.
 * @tparam LAYOUT_A Memory layout of A.
 * @tparam LAYOUT_B Memory layout of B.
 * @tparam warps_m Number of warps mapped to the M dimension.
 * @tparam warps_n Number of warps mapped to the N dimension.
 * @tparam warp_tile_m Number of WMMA tiles per warp in the M dimension.
 * @tparam warp_tile_n Number of WMMA tiles per warp in the N dimension.
 * @tparam k_slices Number of wmma_tile-sized K-slices packed into one block.
 * @tparam single_buffer 1 = single LDS buffer (half LDS, read-sync-write) for higher
 *                       occupancy; 0 = double buffer.
 * @tparam swizzle Swizzle size for the block mapping.
 * @tparam bits Vectorization bit width for memory loads.
 */
template<class T,
         class U,
         m_layout LAYOUT_C,
         m_layout LAYOUT_A,
         m_layout LAYOUT_B,
         int      warps_m,
         int      warps_n,
         int      warp_tile_m,
         int      warp_tile_n,
         int      k_slices,
         int      single_buffer,
         int      swizzle,
         int      bits>
__device__ __forceinline__ void gemm_impl(
    T* __restrict__ C, const U* __restrict__ A, const U* __restrict__ B, int M, int N, int K)
{
    static_assert(warps_m != 0 && warps_n != 0);
    static_assert((warp_tile_m * warp_tile_n) > 1);
    static_assert(k_slices > 0);

    constexpr int threads = warp_size * warps_m * warps_n;
    constexpr int block_m = warps_m * warp_tile_m * wmma_tile;
    constexpr int block_n = warps_n * warp_tile_n * wmma_tile;
    constexpr int block_k = k_slices * wmma_tile;

    // Tiles keep their global layout in shared memory. Where a fragment reads along the padded
    // mode, the padding staggers its rows across banks.
    constexpr int contig_a  = contig_mode_of(LAYOUT_A);
    constexpr int contig_b  = contig_mode_of(LAYOUT_B);
    constexpr int padding_a = (LAYOUT_A == m_layout::row_major) ? 8 : 0;
    constexpr int padding_b = (LAYOUT_B == m_layout::col_major) ? 8 : 0;

    using shape_a = rti::extents<int, block_m, block_k>;
    using shape_b = rti::extents<int, block_k, block_n>;
    using tiling_a
        = rti::tile_map<shape_a, threads, rti::along_t<contig_a>, rti::vector_bits<bits>>;
    using tiling_b
        = rti::tile_map<shape_b, threads, rti::along_t<contig_b>, rti::vector_bits<bits>>;
    using lds_a = rti::layout_padded<shape_a, contig_a, padding_a>;
    using lds_b = rti::layout_padded<shape_b, contig_b, padding_b>;

    // One buffer halves the LDS for occupancy at the cost of a read-sync-write barrier.
    constexpr bool use_single_buffer = (single_buffer != 0);
    struct a_slot : rti::slot<lds_a, U>
    {};
    struct b_slot : rti::slot<lds_b, U>
    {};
    using stage = rti::shared_ring<use_single_buffer ? 1 : 2, a_slot, b_slot>;

    // A WMMA operand is 16 consecutive K: A's column mode, B's row mode.
    using operand_a = wmma_operand<rti::axis::col>;
    using operand_b = wmma_operand<rti::axis::row>;

    const auto me   = rti::this_workgroup<threads>();
    const auto wave = me.wave();

    // Which tile of C this block computes, and which part of it each wave does.
    const int           grid_m = (M + block_m - 1) / block_m;
    const int           grid_n = (N + block_n - 1) / block_n;
    const rti::coord<2> block
        = tile_mapper<block_m, block_n, LAYOUT_A, LAYOUT_B, swizzle>::origin_of(
            me.id(),
            rti::coord<2>{grid_m, grid_n});
    const rti::coord<2> warp{(wave.id() / warps_n) * warp_tile_m * wmma_tile,
                             (wave.id() % warps_n) * warp_tile_n * wmma_tile};

    // The batch runs along the grid's y.
    const int batch  = me.workgroup()[1];
    const int groups = me.grid()[1];

    // K is reduced from the top tile down, so the only partial tile is the first one loaded:
    // its bound check stays out of the steady state, which streams through the interior. Only K
    // is guarded: rows and columns past M and N feed only results that are never stored.
    const int top_k = ((K + block_k - 1) / block_k - 1) * block_k;

    auto load_a = rti::partition(
        rti::global_tile(A, groups, M, K, matrix_order<LAYOUT_A>{}, rti::guarded<2>)
            .slice(rti::along<0>, batch),
        tiling_a{},
        me,
        rti::coord<2>{block[0], top_k},
        rti::coord<2>{0, -block_k});
    auto load_b = rti::partition(
        rti::global_tile(B, groups, K, N, matrix_order<LAYOUT_B>{}, rti::guarded<1>)
            .slice(rti::along<0>, batch),
        tiling_b{},
        me,
        rti::coord<2>{top_k, block[1]},
        rti::coord<2>{-block_k, 0});
    auto stream_a = rti::interior(load_a);
    auto stream_b = rti::interior(load_b);

    __shared__ typename stage::storage lds;
    auto                               ring = stage::bind(lds);

    auto stage_a = rti::partition(ring(a_slot{}), tiling_a{}, me);
    auto stage_b = rti::partition(ring(b_slot{}), tiling_b{}, me);
    auto read_a  = rti::partition(ring(a_slot{}), operand_a{}, wave, rti::coord<2>{warp[0], 0});
    auto read_b  = rti::partition(ring(b_slot{}), operand_b{}, wave, rti::coord<2>{0, warp[1]});

    rti::register_tile<U, tiling_a>            regs_a;
    rti::register_tile<U, tiling_b>            regs_b;
    rti::register_tile<U, operand_a>           a_frag[k_slices * warp_tile_m];
    rti::register_tile<U, operand_b>           b_frag[k_slices * warp_tile_n];
    rti::register_tile<T, wmma_accumulator<T>> c_frag[warp_tile_m][warp_tile_n];

    // The fold snakes over (wm, wn) with the longer side outer; each K-slice is one more run.
    constexpr bool m_major = warp_tile_m >= warp_tile_n;
    constexpr int  inner   = m_major ? warp_tile_n : warp_tile_m;
    constexpr int  outer   = k_slices * (m_major ? warp_tile_m : warp_tile_n);
    using fold_grid        = rti::extents<int, outer, inner>;

    // The next tile's copy is split across the fold: A on even steps, B on odd.
    constexpr int chunks = outer * inner / 2;

    // Fragment `i` of the packed arrays: the fragment within its slice, and the slice.
    auto read_a_frag = [&](auto tile, auto i)
    {
        constexpr int I = decltype(i)::value;
        rti::copy(read_a(tile, rti::shift<I % warp_tile_m, I / warp_tile_m>), a_frag[I]);
    };
    auto read_b_frag = [&](auto tile, auto i)
    {
        constexpr int I = decltype(i)::value;
        rti::copy(read_b(tile, rti::shift<I / warp_tile_n, I % warp_tile_n>), b_frag[I]);
    };

    auto fold = [&]<bool prefetch>(rti::constant<prefetch>, auto tile_a, auto tile_b)
    {
        using first = combo<rti::coord<2>{}, warp_tile_m, warp_tile_n, m_major>;
        if constexpr(m_major)
        {
            read_a_frag(tile_a, rti::idx<first::a_index>{});
            read_b_frag(tile_b, rti::idx<first::b_index>{});
        }
        else
        {
            read_b_frag(tile_b, rti::idx<first::b_index>{});
            read_a_frag(tile_a, rti::idx<first::a_index>{});
        }

        for_each_step<fold_grid>(snake<0>{},
                                 [&](auto step)
                                 {
                                     using at        = decltype(step);
                                     constexpr int i = at::index;

                                     if constexpr(prefetch && i % 2 == 0 && i / 2 < chunks)
                                     {
                                         rti::copy(stream_a, regs_a, rti::piece<i / 2, chunks>);
                                     }
                                     if constexpr(prefetch && i % 2 == 1 && i / 2 < chunks)
                                     {
                                         rti::copy(stream_b, regs_b, rti::piece<i / 2, chunks>);
                                     }

                                     using here = combo<at::at, warp_tile_m, warp_tile_n, m_major>;

                                     // Read the next step's fragments now, so their latency hides behind this WMMA.
                                     if constexpr(at::has_next)
                                     {
                                         using next
                                             = combo<at::next, warp_tile_m, warp_tile_n, m_major>;
                                         if constexpr(m_major)
                                         {
                                             if constexpr(next::wm != here::wm)
                                             {
                                                 read_a_frag(tile_a, rti::idx<next::a_index>{});
                                             }
                                             if constexpr(next::wm % warp_tile_m == 0)
                                             {
                                                 read_b_frag(tile_b, rti::idx<next::b_index>{});
                                             }
                                         }
                                         else
                                         {
                                             if constexpr(next::wn != here::wn)
                                             {
                                                 read_b_frag(tile_b, rti::idx<next::b_index>{});
                                             }
                                             if constexpr(next::wn % warp_tile_n == 0)
                                             {
                                                 read_a_frag(tile_a, rti::idx<next::a_index>{});
                                             }
                                         }
                                     }

                                     __builtin_amdgcn_sched_barrier(0);
                                     __builtin_amdgcn_s_setprio(1);
                                     wmma(a_frag[here::a_index],
                                          b_frag[here::b_index],
                                          c_frag[here::wm % warp_tile_m][here::wn % warp_tile_n]);
                                     __builtin_amdgcn_s_setprio(0);
                                     __builtin_amdgcn_sched_barrier(0);
                                 });
    };

    rti::copy(load_a, regs_a);
    rti::copy(load_b, regs_b);
    rti::wait(load_a);
    rti::wait(load_b);
    rti::copy(regs_a, stage_a(ring(a_slot{})));
    rti::copy(regs_b, stage_b(ring(b_slot{})));
    __syncthreads();

    for(int k_tile = 0; k_tile < K - block_k; k_tile += block_k)
    {
        ++stream_a;
        ++stream_b;
        fold(rti::constant<true>{}, ring(a_slot{}), ring(b_slot{}));
        rti::wait(stream_a);
        rti::wait(stream_b);

        if constexpr(use_single_buffer)
        {
            // The commit overwrites the buffer just read, so the reads retire first.
            __syncthreads();
        }

        rti::copy(regs_a, stage_a(ring.next(a_slot{})));
        rti::copy(regs_b, stage_b(ring.next(b_slot{})));
        ++ring;
        __syncthreads();
    }

    fold(rti::constant<false>{}, ring(a_slot{}), ring(b_slot{}));

    // Straight to C. A column-major C is repacked across the wave first, so each lane's store
    // is one vector; that is the map's choice, not this code's.
    using c_map = rti::accumulator_store<wmma_lanes, T, contig_mode_of(LAYOUT_C)>;
    auto c_out
        = rti::partition(rti::global_tile(C, groups, M, N, matrix_order<LAYOUT_C>{}, rti::guarded<>)
                             .slice(rti::along<0>, batch),
                         c_map{},
                         wave,
                         block + warp);

    rti::static_for<0, warp_tile_m>(
        [&](auto wm)
        {
            rti::static_for<0, warp_tile_n>(
                [&](auto wn)
                {
                    constexpr int m = decltype(wm)::value;
                    constexpr int n = decltype(wn)::value;
                    rti::copy(c_frag[m][n], c_out(rti::shift<m, n>));
                });
        });
}

/**
 * @brief Functor wrapping the GEMM kernel launch.
 *
 * @tparam T Data type of output matrix C.
 * @tparam U Data type of input matrices A and B.
 * @tparam LAYOUT_C Memory layout of C.
 * @tparam LAYOUT_A Memory layout of A.
 * @tparam LAYOUT_B Memory layout of B.
 * @tparam warps_m Number of warps mapped to the M dimension.
 * @tparam warps_n Number of warps mapped to the N dimension.
 * @tparam warp_tile_m Number of WMMA tiles per warp in the M dimension.
 * @tparam warp_tile_n Number of WMMA tiles per warp in the N dimension.
 * @tparam k_slices Number of wmma_tile-sized K-slices packed into one block.
 * @tparam single_buffer 1 = single LDS buffer (half LDS, read-sync-write) for higher
 *                       occupancy; 0 = double buffer.
 * @tparam swizzle Swizzle size for the block mapping.
 * @tparam bits Vectorization bit width for memory loads.
 */
template<class T,
         class U,
         m_layout LAYOUT_C,
         m_layout LAYOUT_A,
         m_layout LAYOUT_B,
         int      warps_m,
         int      warps_n,
         int      warp_tile_m,
         int      warp_tile_n,
         int      k_slices,
         int      single_buffer,
         int      swizzle,
         int      bits>
class kernel_gemm_impl
{
public:
    /**
     * @brief The global entry point for the GEMM kernel.
     *
     * @param C Output matrix C pointer.
     * @param A Input matrix A pointer.
     * @param B Input matrix B pointer.
     * @param M Number of rows in matrices A and C.
     * @param N Number of columns in matrices B and C.
     * @param K Number of columns in A and rows in B.
     */
    __global__ __launch_bounds__(warp_size * warps_m * warps_n) static void run(
        T* __restrict__ C, const U* __restrict__ A, const U* __restrict__ B, int M, int N, int K)
    {
        gemm_impl<T,
                  U,
                  LAYOUT_C,
                  LAYOUT_A,
                  LAYOUT_B,
                  warps_m,
                  warps_n,
                  warp_tile_m,
                  warp_tile_n,
                  k_slices,
                  single_buffer,
                  swizzle,
                  bits>(C, A, B, M, N, K);
    }
};

} // namespace rocm_wmma_gemm

#endif // ROCM_WMMA_KERNEL_HPP
