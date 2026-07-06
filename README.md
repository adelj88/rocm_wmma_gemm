# ROCm WMMA GEMM

[![Ask DeepWiki](https://deepwiki.com/badge.svg)](https://deepwiki.com/adelj88/rocm_wmma_gemm)

This repository provides a standalone, high-performance General Matrix Multiplication (GEMM) implementation optimized for AMD GPUs using ROCm's Wave Matrix Multiply-Accumulate (WMMA) intrinsics.

Take note that the library isn't fully tuned, and has been only tuned for some sizes (if you pass inputs that are calculated as close to the tuned sizes, the right configuration will be selected). The current workflow of this library is to tune for the specific sizes of your use-case before building. This may be improved upon in the future if time permits.

## Purpose
This repository aims to:
- Provide a focused, high-performance GEMM kernel utilizing ROCm WMMA intrinsics.
- Explore and implement support for various matrix data layouts (e.g., row-major, column-major, potentially tiled formats).
- Support `FP16`, `BF16` and `float` accumulators
- Tune the GEMM kernel for different M, N, K sizes

## Overview

This implementation leverages ROCm's Wave Matrix Multiply-Accumulate (WMMA) intrinsics to achieve high-performance GEMM operations across diverse matrix configurations and data layouts.

### Performance Analysis Across Matrix Shapes

Testing on AMD RX 7900 GRE (gfx1100) and 8060S (gfx1151) reveals distinct performance patterns for both square and rectangular matrices:

**Square Matrix Performance by Layout:**

![gfx1100 WMMA Square Performance](docs/gfx1100_square.png)

![gfx1151 WMMA Square Performance](docs/gfx1151_square.png)

**Rectangular Matrix Performance by Layout:**

![gfx1100 WMMA Rectangular Performance](docs/gfx1100_rectangle.png)

![gfx1151 WMMA Rectangular Performance](docs/gfx1151_rectangle.png)

**Key Finding**: `rocm_wmma_gemm` remains competitive with rocBLAS across diverse matrix configurations, demonstrating that WMMA intrinsics can be effectively leveraged for high-performance GEMM implementations.

## Building the Project

### Prerequisites
- AMD ROCm installed with HIP support
- CMake version 3.10 or higher
- Python3
  - Python packages (can be installed with pip or conda)
    - ``numpy`` (required for docs/report generation)
    - ``matplotlib`` (required for docs/report generation)
- AMD RDNA3/RDNA3.5 GPU (required for WMMA support)

### Build Steps
1. Clone the repository:
   ```bash
   git clone https://github.com/adelj88/rocm_wmma_gemm.git
   cd rocm_wmma_gemm
   ```
2. Place tuned config files in `rocm_wmma_gemm/config/` before building (see [Automatic Kernel Tuning](#automatic-kernel-tuning)). Config files are named `gemm_config_<arch>_f16.json` (for f16/bf16 types) and optionally `gemm_config_<arch>_f32.json` (for float accumulator types).

3. Build:
   ```bash
   mkdir build && cd build

   # Single architecture
   CXX=/opt/rocm/bin/amdclang++ cmake -DGPU_TARGETS=gfx1151 ..

   # Multiple architectures in one build
   CXX=/opt/rocm/bin/amdclang++ cmake -DGPU_TARGETS="gfx1100;gfx1151" ..

   make
   ```
   Each target arch produces its own shared library (`librocm_wmma_gemm_<arch>.so`). Applications link against `rocm_wmma_gemm_loader` and the correct library is selected at runtime based on the active GPU.

### Usage
```bash
# Assumes you're currently in /build directory

# Unit tests
./test/test_float_accum
./test/test_same_prec

# Benchmarks
./benchmark/bench_bf16_bf16
./benchmark/bench_float_bf16
./benchmark/bench_float_half
./benchmark/bench_half_half

# Pass custom sizes
./benchmark/bench_half_half --shapes 4096,4096,2048:4096,5120,5120
./benchmark/bench_half_half --shapes 2048:4096   # square matrices

# rocBLAS comparison
./test/test_rocblas
./benchmark/bench_rocblas
```

### Automatic Kernel Tuning
Finding the absolute best kernel configuration (like block sizes, warps, k-slices, swizzle, etc.) is tricky. GPU tuning is highly intertwined—changing one parameter often means you have to adjust another for it to stay fast. On top of that, running thousands of kernels to see what works best is slow.

To solve this, `tune.py` uses a **Surrogate-Assisted Evolutionary Algorithm**. In human terms:

- **Smart Predictions Instead of Brute Force**: A Genetic Algorithm proposes new configuration ideas by mixing the best candidates found so far. Before wasting time actually compiling and benchmarking them on the GPU, a Random Forest model (the "surrogate") predicts how fast they will be. Only the ideas the model thinks are genuinely promising are benchmarked.
- **Keeping Things Diverse (Crowding)**: To avoid getting stuck in a "local maximum", the algorithm makes sure to keep a diverse set of good configurations across different structural families, preventing it from converging on just one idea too early.

#### **Config file naming**
Tuned configs are stored per-arch per-type-group:
- `gemm_config_<arch>_f16.json` — covers `f16_f16` and `bf16_bf16` (shared configs, same tile shapes)
- `gemm_config_<arch>_f32.json` — covers `f32_f16` and `f32_bf16` (float accumulator, optional — falls back to f16 configs if absent)

Place these files in `rocm_wmma_gemm/config/` before building.

#### **Running the Tuner**
```bash
cd build

# Tune f16/bf16 configs (default type, output: gemm_config_gfx1151_f16.json)
python3 tune.py --gpu-arch gfx1151

# Tune float accumulator configs (output: gemm_config_gfx1151_f32.json)
python3 tune.py --gpu-arch gfx1151 --type f32_f16

# Tune bf16_bf16 specifically
python3 tune.py --gpu-arch gfx1151 --type bf16_bf16

# Test specific sizes
python3 tune.py --sizes 1024,1024,1024 2048,2048,2048

# Adjust evaluation budget per layout
python3 tune.py --budget 100

# Test specific layouts (e.g., row,col,row and col,col,col)
python3 tune.py --layouts r,c,r c,c,c

# Reproducible results with specific seed
python3 tune.py --seed 123

# Resume tuning using an existing config as a baseline
python3 tune.py --input gemm_config_gfx1151_f16.json

# Force overwrite existing configs (don't use them as a baseline)
python3 tune.py --input gemm_config_gfx1151_f16.json --overwrite

# Custom output file
python3 tune.py --output my_config.json
```

### Configuration Racing
GPUs are incredibly sensitive to heat. When comparing two configurations back-to-back, thermal throttling can easily make the second one look slower just because the GPU warmed up during the first test.

The `race.py` script exists to solve this by **interleaving evaluations**. By bouncing back and forth between two configurations, it handles hardware noise and temperature fluctuations fairly, ensuring that the fastest configuration actually wins.

#### **Racing Modes**
- **File vs File Racing**: Compares two configuration files head-to-head and spits out a new merged file containing only the absolute best performers.
- **Cross-Layout Sanity Check**: For a specific matrix size and layout, it checks whether your row-major configuration is *actually* faster than your column-major one by testing both on both layouts.

#### **Running the Racer**
```bash
cd build

# Race two config files (saves the best to gemm_config_raced.json)
python3 race.py --config1 gemm_config_gfx1151_f16.json --config2 other_config.json

# Race float accumulator configs
python3 race.py --config1 gemm_config_gfx1151_f32.json --config2 other_f32.json --type f32_f16

# Run a cross-layout sanity check
python3 race.py --config1 gemm_config_gfx1151_f16.json --cross-check

# Adjust the number of benchmark rounds to combat noise (default: 5)
python3 race.py --config1 config1.json --config2 config2.json --repeats 10

# Custom output file
python3 race.py --config1 config1.json --config2 config2.json --output winner.json
```

## Performance Results
Below are benchmark results (in TFLOPs) that compares `rocm_wmma_gemm` against `rocblas` for all layouts and different sizes.

- [View detailed gfx1100 square matrix benchmarks](docs/gfx1100_square.md)
- [View detailed gfx1100 rectangular matrix benchmarks](docs/gfx1100_rectangle.md)
- [View detailed gfx1151 square matrix benchmarks](docs/gfx1151_square.md)
- [View detailed gfx1151 rectangular matrix benchmarks](docs/gfx1151_rectangle.md)

To generate graphs, the following can be run:
```bash
cd docs

# Running standard benchmark sizes
bash generate_report.sh --wmma-bin ../build/benchmark/bench_half_half --rocblas-bin ../build/benchmark/bench_rocblas --gpu "AMD Radeon 8060S" --os "Ubuntu 24.04.3 LTS" --rocm-version "7.1.1" --title "Benchmarks" --markdown-output gfx1151_results.md --plot-output gfx1151_results.png

# Running specified benchmark sizes
bash generate_report.sh --wmma-bin ../build/benchmark/bench_half_half --rocblas-bin ../build/benchmark/bench_rocblas --gpu "AMD Radeon 8060S" --os "Ubuntu 24.04.3 LTS" --rocm-version "7.1.1" --title "Benchmarks" --markdown-output gfx1151_results.md --plot-output gfx1151_results.png --shapes 4096,4096,1024:8192,8192,1024
```

## Future Plans
1. Add batched unit tests.
2. Tune and add config files for float accumulator types (`f32_f16`, `f32_bf16`).
3. Add int4/int8 calls; after that test and tune for these new types.
4. Try to optimize row+col layouts for gfx1151 further (gfx1100 performance is fine).
4. Explore Stream-K.
5. RDNA4 support — the 32×8 fragment shape changes the lane→element mapping.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
