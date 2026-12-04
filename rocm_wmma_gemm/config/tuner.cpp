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
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#include <benchmark/benchmark.h>
#include <cstdint>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <chrono>
#include <iostream>
#include <memory>
#include <rocm_wmma_gemm/kernel/common.hpp>
#include <sstream>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#define HIP_CHECK(call)                                                                        \
    {                                                                                          \
        hipError_t status = call;                                                              \
        if(status != hipSuccess)                                                               \
        {                                                                                      \
            std::cerr << "HIP error: " #call " failed with error " << static_cast<int>(status) \
                      << ": " << hipGetErrorString(status) << std::endl;                       \
            exit(EXIT_FAILURE);                                                                \
        }                                                                                      \
    }

namespace
{

class gpu_timer
{
public:
    gpu_timer()
    {
        HIP_CHECK(hipEventCreate(&start_));
        HIP_CHECK(hipEventCreate(&stop_));
    }

    ~gpu_timer()
    {
        (void)hipEventDestroy(start_);
        (void)hipEventDestroy(stop_);
    }

    void start(hipStream_t stream)
    {
        HIP_CHECK(hipEventRecord(start_, stream));
    }

    float stop(hipStream_t stream)
    {
        HIP_CHECK(hipEventRecord(stop_, stream));
        HIP_CHECK(hipEventSynchronize(stop_));
        float elapsed = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&elapsed, start_, stop_));
        return elapsed;
    }

private:
    hipEvent_t start_;
    hipEvent_t stop_;
};

struct test_data_base
{
    virtual ~test_data_base()                    = default;
    virtual void        ensure(size_t, size_t, size_t) = 0;
    virtual void*       get_d_A()                = 0;
    virtual void*       get_d_B()                = 0;
    virtual void*       get_d_C()                = 0;
    virtual hipStream_t get_stream()             = 0;
    virtual size_t      get_M()                  = 0;
    virtual size_t      get_N()                  = 0;
    virtual size_t      get_K()                  = 0;
};

template<typename T, typename U>
struct reusable_test_data : public test_data_base
{
    U*          d_A    = nullptr;
    U*          d_B    = nullptr;
    T*          d_C    = nullptr;
    hipStream_t stream = nullptr;
    size_t      cap_A  = 0;
    size_t      cap_B  = 0;
    size_t      cap_C  = 0;
    size_t      M      = 0;
    size_t      N      = 0;
    size_t      K      = 0;

    reusable_test_data()
    {
        HIP_CHECK(hipStreamCreate(&stream));
    }

    ~reusable_test_data() override
    {
        if(d_A)
        {
            (void)hipFree(d_A);
        }
        if(d_B)
        {
            (void)hipFree(d_B);
        }
        if(d_C)
        {
            (void)hipFree(d_C);
        }
        if(stream)
        {
            (void)hipStreamDestroy(stream);
        }
    }

    void fill_host(std::vector<U>& vec, size_t offset)
    {
        if constexpr(std::is_integral_v<U> && !std::is_same_v<U, bool>)
        {
            constexpr int    base_values[] = {1, 2, 3, 5, 7};
            constexpr size_t num_base      = sizeof(base_values) / sizeof(base_values[0]);
            for(size_t i = 0; i < vec.size(); ++i)
            {
                const int v = base_values[(i + offset) % num_base];
                if constexpr(std::is_signed_v<U>)
                {
                    vec[i] = static_cast<U>((v % 2) ? v : -v);
                }
                else
                {
                    vec[i] = static_cast<U>(v);
                }
            }
        }
        else
        {
            constexpr float  values[]   = {0.1f, 0.125f, 0.15f, 0.175f, 0.2f};
            constexpr size_t num_values = sizeof(values) / sizeof(values[0]);
            for(size_t i = 0; i < vec.size(); ++i)
            {
                vec[i] = U(values[(i + offset) % num_values]);
            }
        }
    }

    void ensure(size_t m, size_t n, size_t k) override
    {
        M = m;
        N = n;
        K = k;
        const size_t need_A = m * k;
        const size_t need_B = k * n;
        const size_t need_C = m * n;

        if(need_A > cap_A)
        {
            if(d_A)
            {
                HIP_CHECK(hipFree(d_A));
            }
            std::vector<U> h_A(need_A);
            fill_host(h_A, 0);
            HIP_CHECK(hipMalloc(&d_A, need_A * sizeof(U)));
            HIP_CHECK(hipMemcpy(d_A, h_A.data(), need_A * sizeof(U), hipMemcpyHostToDevice));
            cap_A = need_A;
        }
        if(need_B > cap_B)
        {
            if(d_B)
            {
                HIP_CHECK(hipFree(d_B));
            }
            std::vector<U> h_B(need_B);
            fill_host(h_B, 2);
            HIP_CHECK(hipMalloc(&d_B, need_B * sizeof(U)));
            HIP_CHECK(hipMemcpy(d_B, h_B.data(), need_B * sizeof(U), hipMemcpyHostToDevice));
            cap_B = need_B;
        }
        if(need_C > cap_C)
        {
            if(d_C)
            {
                HIP_CHECK(hipFree(d_C));
            }
            HIP_CHECK(hipMalloc(&d_C, need_C * sizeof(T)));
            cap_C = need_C;
        }
    }

    void* get_d_A() override
    {
        return d_A;
    }
    void* get_d_B() override
    {
        return d_B;
    }
    void* get_d_C() override
    {
        return d_C;
    }
    hipStream_t get_stream() override
    {
        return stream;
    }
    size_t get_M() override
    {
        return M;
    }
    size_t get_N() override
    {
        return N;
    }
    size_t get_K() override
    {
        return K;
    }
};

std::unique_ptr<test_data_base> make_test_data(const std::string& type_str)
{
    if(type_str == "f32_f16")
    {
        return std::make_unique<reusable_test_data<float, _Float16>>();
    }
    if(type_str == "bf16_bf16")
    {
        return std::make_unique<reusable_test_data<__hip_bfloat16, __hip_bfloat16>>();
    }
    if(type_str == "f32_bf16")
    {
        return std::make_unique<reusable_test_data<float, __hip_bfloat16>>();
    }
    if(type_str == "i32_i8")
    {
        return std::make_unique<reusable_test_data<int, int8_t>>();
    }
    if(type_str == "i32_u8")
    {
        return std::make_unique<reusable_test_data<int, uint8_t>>();
    }
    return std::make_unique<reusable_test_data<_Float16, _Float16>>();
}

struct cached_kernel
{
    hipModule_t   module        = nullptr;
    hipFunction_t func          = nullptr;
    int           private_bytes = 0;
};

class capture_reporter : public benchmark::BenchmarkReporter
{
public:
    bool ReportContext(const Context&) override
    {
        return true;
    }

    void ReportRuns(const std::vector<Run>& reports) override
    {
        for(const auto& r : reports)
        {
            if(r.skipped)
            {
                error_occurred = true;
                continue;
            }
            if(!r.report_big_o && !r.report_rms)
            {
                last_ms = r.GetAdjustedRealTime();
                has_run = true;
            }
        }
    }

    double last_ms        = 0.0;
    bool   has_run        = false;
    bool   error_occurred = false;
};

test_data_base* g_data       = nullptr;
hipFunction_t   g_func       = nullptr;
unsigned int    g_grid_x     = 1;
unsigned int    g_block_size = 32;
bool                                  g_has_last_bench = false;
std::chrono::steady_clock::time_point g_last_bench_end{};

void run_kernel_benchmark(benchmark::State& state)
{
    if(!g_data || !g_func)
    {
        state.SkipWithError("Test data or kernel not initialized");
        return;
    }

    int   m   = static_cast<int>(g_data->get_M());
    int   n   = static_cast<int>(g_data->get_N());
    int   k   = static_cast<int>(g_data->get_K());
    void* d_C = g_data->get_d_C();
    void* d_A = g_data->get_d_A();
    void* d_B = g_data->get_d_B();

    void* args[] = {&d_C, &d_A, &d_B, &m, &n, &k};

    // After CPU compile pauses (>=100 ms idle), wake GPU boost clocks (~300 ms steady-state) before timing
    // so the first kernel of each batch is not measured while clocks ramp from idle P-state.
    auto now = std::chrono::steady_clock::now();
    bool need_clock_wake
        = !g_has_last_bench
          || std::chrono::duration_cast<std::chrono::milliseconds>(now - g_last_bench_end).count()
                 >= 100;
    if(need_clock_wake)
    {
        auto wake_start = std::chrono::steady_clock::now();
        for(int chunk = 0; chunk < 2000; ++chunk)
        {
            for(int k = 0; k < 4; ++k)
            {
                hipError_t w_err = hipModuleLaunchKernel(
                    g_func, g_grid_x, 1, 1, g_block_size, 1, 1, 0, g_data->get_stream(), args, nullptr);
                if(w_err != hipSuccess)
                {
                    state.SkipWithError(hipGetErrorString(w_err));
                    return;
                }
            }
            if(hipStreamSynchronize(g_data->get_stream()) != hipSuccess)
            {
                state.SkipWithError("Warmup sync failed");
                return;
            }
            auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - wake_start)
                               .count();
            if(wake_ms >= 300)
            {
                break;
            }
        }
    }
    else
    {
        for(int w = 0; w < 2; ++w)
        {
            hipError_t w_err = hipModuleLaunchKernel(
                g_func, g_grid_x, 1, 1, g_block_size, 1, 1, 0, g_data->get_stream(), args, nullptr);
            if(w_err != hipSuccess)
            {
                state.SkipWithError(hipGetErrorString(w_err));
                return;
            }
        }
        if(hipStreamSynchronize(g_data->get_stream()) != hipSuccess)
        {
            state.SkipWithError("Warmup sync failed");
            return;
        }
    }

    gpu_timer timer;
    for(auto _ : state)
    {
        timer.start(g_data->get_stream());

        hipError_t launch_err = hipModuleLaunchKernel(g_func,
                                                      g_grid_x,
                                                      1,
                                                      1,
                                                      g_block_size,
                                                      1,
                                                      1,
                                                      0,
                                                      g_data->get_stream(),
                                                      args,
                                                      nullptr);
        if(launch_err != hipSuccess)
        {
            state.SkipWithError(hipGetErrorString(launch_err));
            return;
        }
        hipError_t peek_err = hipPeekAtLastError();
        if(peek_err != hipSuccess)
        {
            state.SkipWithError(hipGetErrorString(peek_err));
            return;
        }

        double elapsed_ms = timer.stop(g_data->get_stream());
        state.SetIterationTime(elapsed_ms / 1000.0);
    }
    g_last_bench_end = std::chrono::steady_clock::now();
    g_has_last_bench = true;
    HIP_CHECK(hipDeviceSynchronize());
}

bool load_or_get_kernel(const std::string&                             hsaco_path,
                        const std::string&                             symbol,
                        std::unordered_map<std::string, cached_kernel>& cache,
                        cached_kernel&                                 out)
{
    const std::string key = hsaco_path + "|" + symbol;
    auto              it  = cache.find(key);
    if(it != cache.end())
    {
        out = it->second;
        return true;
    }

    cached_kernel ck{};
    if(hipModuleLoad(&ck.module, hsaco_path.c_str()) != hipSuccess)
    {
        return false;
    }
    if(hipModuleGetFunction(&ck.func, ck.module, symbol.c_str()) != hipSuccess)
    {
        (void)hipModuleUnload(ck.module);
        return false;
    }
    if(hipFuncGetAttribute(&ck.private_bytes, HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, ck.func)
       != hipSuccess)
    {
        (void)hipModuleUnload(ck.module);
        return false;
    }
    cache[key] = ck;
    out        = ck;
    return true;
}

void unload_all(std::unordered_map<std::string, cached_kernel>& cache)
{
    for(auto& kv : cache)
    {
        if(kv.second.module)
        {
            (void)hipModuleUnload(kv.second.module);
        }
    }
    cache.clear();
}

} // namespace

int main(int argc, char* argv[])
{
    if(argc >= 2 && std::string(argv[1]) == "--paths")
    {
        std::cout << "{\"project_source_dir\":\"" << PROJECT_SOURCE_DIR
                  << "\",\"rmtile_include_dir\":\"" << RMTILE_INCLUDE_DIR
                  << "\",\"rocm_include_dir\":\"" << ROCM_INCLUDE_DIR << "\"}" << std::endl;
        return 0;
    }

    if(argc >= 2 && std::string(argv[1]) == "--server")
    {
        std::string type_str = (argc >= 3) ? argv[2] : "f16_f16";
        int         bm_argc  = 1;
        char*       bm_argv[] = {argv[0]};
        benchmark::Initialize(&bm_argc, bm_argv);

        auto                                           data = make_test_data(type_str);
        std::unordered_map<std::string, cached_kernel> cache;
        g_data = data.get();

        std::string line;
        while(std::getline(std::cin, line))
        {
            if(line.empty())
            {
                continue;
            }
            std::istringstream iss(line);
            std::string        cmd;
            iss >> cmd;
            if(cmd == "QUIT")
            {
                break;
            }
            if(cmd != "BENCH")
            {
                std::cout << "ERR unknown_command" << std::endl;
                continue;
            }

            std::string  hsaco_path;
            std::string  symbol;
            size_t       m = 0, n = 0, k = 0;
            unsigned int grid_x = 0, block_size = 0;
            if(!(iss >> hsaco_path >> symbol >> m >> n >> k >> grid_x >> block_size))
            {
                std::cout << "ERR bad_args" << std::endl;
                continue;
            }
            double min_time_s = 0.0;
            iss >> min_time_s;

            cached_kernel ck{};
            if(!load_or_get_kernel(hsaco_path, symbol, cache, ck))
            {
                std::cout << "ERR load_failed" << std::endl;
                continue;
            }
            if(ck.private_bytes > 0)
            {
                std::cout << "SPILL " << ck.private_bytes << std::endl;
                continue;
            }

            data->ensure(m, n, k);
            g_func       = ck.func;
            g_grid_x     = grid_x;
            g_block_size = block_size;

            benchmark::ClearRegisteredBenchmarks();
            auto* bm = benchmark::RegisterBenchmark("dynamic_kernel", run_kernel_benchmark)
                           ->UseManualTime()
                           ->Unit(benchmark::kMillisecond)
                           ->Repetitions(1)
                           ->ReportAggregatesOnly(true);
            if(min_time_s > 0.0)
            {
                bm->MinTime(min_time_s);
            }

            capture_reporter reporter;
            benchmark::RunSpecifiedBenchmarks(&reporter);

            if(reporter.error_occurred || !reporter.has_run || reporter.last_ms <= 0.0)
            {
                std::cout << "ERR bench_failed" << std::endl;
            }
            else
            {
                std::cout << "OK " << reporter.last_ms << std::endl;
            }
        }

        unload_all(cache);
        g_data = nullptr;
        return 0;
    }

    // Single-shot mode: ./tuner --hsaco <path> <symbol> <M> <N> <K> <grid_x> <block_size> [type]
    if((argc == 9 || argc == 10) && std::string(argv[1]) == "--hsaco")
    {
        std::string                                    type_str = (argc == 10) ? argv[9] : "f16_f16";
        auto                                           data     = make_test_data(type_str);
        std::unordered_map<std::string, cached_kernel> cache;
        cached_kernel                                  ck{};
        if(!load_or_get_kernel(argv[2], argv[3], cache, ck))
        {
            std::cerr << "Failed to load hsaco/symbol" << std::endl;
            return 1;
        }
        if(ck.private_bytes > 0)
        {
            std::cerr << "scratch: " << ck.private_bytes << " bytes per lane" << std::endl;
            unload_all(cache);
            return 3;
        }
        data->ensure(std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]));
        g_data       = data.get();
        g_func       = ck.func;
        g_grid_x     = static_cast<unsigned int>(std::stoul(argv[7]));
        g_block_size = static_cast<unsigned int>(std::stoul(argv[8]));

        int   bm_argc = 1;
        char* bm_argv[] = {argv[0]};
        benchmark::Initialize(&bm_argc, bm_argv);
        benchmark::RegisterBenchmark("dynamic_kernel", run_kernel_benchmark)
            ->UseManualTime()
            ->Unit(benchmark::kMillisecond)
            ->Repetitions(1)
            ->ReportAggregatesOnly(true);
        benchmark::RunSpecifiedBenchmarks();
        unload_all(cache);
        return 0;
    }

    std::cerr << "Usage:\n"
              << "  " << argv[0] << " --paths\n"
              << "  " << argv[0] << " --server [type]\n"
              << "  " << argv[0] << " --hsaco <hsaco> <symbol> M N K grid_x block_size [type]\n";
    return 1;
}
