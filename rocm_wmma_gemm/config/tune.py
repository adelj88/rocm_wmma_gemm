#!/usr/bin/env python3
"""WMMA kernel configuration tuner powered by SALBO + parallel amdclang++ + persistent Google Benchmark.

Compiles candidate `.hsaco` code objects through the exact production AOT LTO pipeline
(`amdclang++ -x hip -c -fPIC` -> `.hip_fatbin` unbundle, zero hipRTC drift),
caches compiled `.hsaco` objects on disk across matrix sizes, and benchmarks them inside a
single persistent `./tuner --server` process using Google Benchmark.

Dependencies: salbo (numpy, scikit-learn).
"""

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import itertools
import json
import math
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path


def _bootstrap_salbo():
    """Locate salbo from site-packages, SALBO_DIR, FetchContent _deps, or sibling ~/code/salbo."""
    candidates = []
    env_dir = os.environ.get("SALBO_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / "src")
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidates.append(parent / "_deps" / "salbo-src" / "src")
        candidates.append(parent / "build" / "_deps" / "salbo-src" / "src")
        candidates.append(parent / "salbo" / "src")
    candidates.append(Path.home() / "code" / "salbo" / "src")
    for p in candidates:
        if (p / "salbo" / "__init__.py").is_file() and str(p) not in sys.path:
            sys.path.insert(0, str(p))
            break


_bootstrap_salbo()

from salbo import (  # noqa: E402
    AutoSearch,
    BatchSelector,
    ChoiceParam,
    ExpectedImprovement,
    FinitePool,
    Infeasible,
    IntParam,
    LaplaceFeasibility,
    Optimizer,
    RandomForestSurrogate,
    canonical_key,
)


PARAM_ORDER = [
    'warps_m', 'warps_n', 'warp_tile_m', 'warp_tile_n', 'k_slices', 'single_buffer',
    'swizzle', 'bits',
]

MAX_VGPRS = 256

TYPE_PAIR_MAP = {
    'f16_f16':   ('_Float16', '_Float16'),
    'f32_f16':   ('float', '_Float16'),
    'bf16_bf16': ('__hip_bfloat16', '__hip_bfloat16'),
    'f32_bf16':  ('float', '__hip_bfloat16'),
    'i32_i8':    ('int', 'int8_t'),
    'i32_u8':    ('int', 'uint8_t'),
}


class PersistentTunerServer:
    """Manages one persistent `./tuner --server <type_str>` Google Benchmark worker."""

    def __init__(self, tuner_bin, type_str):
        self.tuner_bin = tuner_bin
        self.type_str = type_str
        self._proc = None

    def start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            [self.tuner_bin, "--server", self.type_str],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def bench(self, hsaco_path, symbol, M, N, K, grid_x, block_size, min_time_s=0.15):
        self.start()
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        cmd = f"BENCH {hsaco_path} {symbol} {M} {N} {K} {grid_x} {block_size} {min_time_s}\n"
        try:
            self._proc.stdin.write(cmd)
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
        except Exception:
            self.restart()
            return ("ERR", "pipe_error")
        if not line:
            self.restart()
            return ("ERR", "eof")
        parts = line.strip().split()
        if not parts:
            return ("ERR", "empty")
        if parts[0] == "OK" and len(parts) >= 2:
            return ("OK", float(parts[1]))
        if parts[0] == "SPILL":
            return ("SPILL", int(parts[1]) if len(parts) >= 2 else 1)
        return ("ERR", " ".join(parts[1:]))

    def restart(self):
        self.close()
        self.start()

    def close(self):
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                self._proc.kill()
            self._proc = None


class WMMATuner:
    """SALBO + parallel amdclang++ + persistent Google Benchmark tuner for WMMA."""

    RF_TREES         = 48
    EXACT_POOL_LIMIT = 4000

    def __init__(self, max_shared_memory=65536, gpu_arch="gfx1100",
                 random_seed=42, type_str="f16_f16", tuner_bin="./rocm_wmma_gemm/tuner",
                 compiler=None, jobs=None, batch_size=8, min_time_s=0.15,
                 async_compile=False, cache_dir=None, n_jobs=1):
        self.max_shared_memory = max_shared_memory
        self.gpu_arch = gpu_arch
        self.random_seed = random_seed
        self.type_str = type_str
        self.tuner_bin = tuner_bin
        self.batch_size = max(1, int(batch_size))
        self.min_time_s = float(min_time_s)
        self.async_compile = bool(async_compile)
        self.jobs = int(jobs) if jobs is not None else max(1, min(os.cpu_count() or 4, 16))
        self.n_jobs = n_jobs

        paths_out = subprocess.check_output([self.tuner_bin, "--paths"], text=True).strip()
        paths = json.loads(paths_out)
        self.project_include = str(Path(paths["project_source_dir"]) / "include" / "rocm_wmma_gemm")
        self.rmtile_include = paths["rmtile_include_dir"]
        rocm_root = Path(paths["rocm_include_dir"])
        self.compiler = compiler or str(rocm_root / "bin" / "amdclang++")
        llvm_bin = rocm_root / "lib" / "llvm" / "bin"
        self.llvm_nm = str(llvm_bin / "llvm-nm") if (llvm_bin / "llvm-nm").is_file() else "llvm-nm"
        self.llvm_objcopy = (
            str(llvm_bin / "llvm-objcopy") if (llvm_bin / "llvm-objcopy").is_file() else "llvm-objcopy"
        )
        self.offload_bundler = (
            str(llvm_bin / "clang-offload-bundler")
            if (llvm_bin / "clang-offload-bundler").is_file()
            else "clang-offload-bundler"
        )

        self.cache_dir = Path(cache_dir or f".hsaco_cache_wmma_{gpu_arch}_{type_str}").resolve()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._compiled = {}  # (cfg_tuple, la, lb, lc) -> (hsaco_path, symbol) or None

        self._layout_infeasible = defaultdict(dict)
        self._server = PersistentTunerServer(self.tuner_bin, self.type_str)

        self.param_space = {
            'warps_m':       [1, 2, 4, 8],
            'warps_n':       [1, 2, 4, 8],
            'warp_tile_m':   [1, 2, 3, 4, 5, 6, 7, 8],
            'warp_tile_n':   [1, 2, 3, 4, 5, 6, 7, 8],
            'k_slices':      [1, 2, 4, 8],
            'single_buffer': [0, 1],
            'swizzle':       [4, 8],
            'bits':          [128, 256],
        }

        self.param_names = list(self.param_space.keys())
        self.n_params = len(self.param_names)
        self.IDX = {name: i for i, name in enumerate(self.param_names)}

        assert self.param_names == PARAM_ORDER, (
            f"param_space order {self.param_names} != PARAM_ORDER {PARAM_ORDER}")

        self.valid_configs = self._generate_valid_configs()
        self._print_layout_configs_summary()

    def close(self):
        self._server.close()

    def _print_layout_configs_summary(self):
        for la in (0, 1):
            for lb in (0, 1):
                for lc in (0, 1):
                    cnt = sum(1 for c in self.valid_configs
                              if self._check_constraints(c, la, lb, lc))
                    la_s = "row" if la == 0 else "col"
                    lb_s = "row" if lb == 0 else "col"
                    lc_s = "row" if lc == 0 else "col"
                    print(f"  A={la_s}, B={lb_s}, C={lc_s}: {cnt}")

    # ------------------------------------------------------------------
    # Configuration & constraint helpers
    # ------------------------------------------------------------------

    def _dict_to_tuple(self, d):
        return tuple(int(d[p]) for p in PARAM_ORDER)

    def _tuple_to_dict(self, config):
        return {name: int(config[i]) for i, name in enumerate(PARAM_ORDER)}

    def _acc_vgprs_per_tile(self):
        if self.gpu_arch.startswith("gfx12") and self.type_str in ("f16_f16", "bf16_bf16"):
            return 4
        return 8

    def _generate_valid_configs(self):
        all_values = [self.param_space[p] for p in self.param_names]
        return [combo for combo in itertools.product(*all_values)
                if self._check_constraints(combo)]

    def _check_constraints(self, config, layout_a=None, layout_b=None, layout_c=None):
        if isinstance(config, dict):
            config = self._dict_to_tuple(config)
        wm = config[self.IDX['warps_m']]
        wn = config[self.IDX['warps_n']]
        wtm = config[self.IDX['warp_tile_m']]
        wtn = config[self.IDX['warp_tile_n']]
        bits = config[self.IDX['bits']]
        swizzle = config[self.IDX['swizzle']]
        k_slices = config[self.IDX['k_slices']]
        single_buffer = config[self.IDX['single_buffer']]

        if wm == 0 or wn == 0 or wtm == 0 or wtn == 0 or bits == 0 or swizzle == 0 or k_slices == 0:
            return False
        if wm == 1 and wn == 1:
            return False
        if wtm == 1 and wtn == 1:
            return False
        if wm * wn > 32:
            return False
        if layout_a is not None and layout_b is not None:
            if layout_a == 0 and layout_b == 0 and swizzle != 8:
                return False

        if wtm * wtn * self._acc_vgprs_per_tile() > MAX_VGPRS:
            return False

        lds = self._calc_lds(wm, wn, wtm, wtn, k_slices, layout_a, layout_b)
        buffers = 1 if single_buffer else 2
        if buffers * lds * 2 > self.max_shared_memory:
            return False
        return True

    def _build_pool(self, layout_valid, la, lb, lc):
        params = [
            IntParam('warps_m', self.param_space['warps_m']),
            IntParam('warps_n', self.param_space['warps_n']),
            IntParam('warp_tile_m', self.param_space['warp_tile_m']),
            IntParam('warp_tile_n', self.param_space['warp_tile_n']),
            IntParam('k_slices', self.param_space['k_slices']),
            ChoiceParam('single_buffer', self.param_space['single_buffer']),
            ChoiceParam('swizzle', self.param_space['swizzle']),
            ChoiceParam('bits', self.param_space['bits']),
        ]
        return FinitePool(
            [self._tuple_to_dict(c) for c in layout_valid],
            params=params,
            validator=lambda cfg: self._check_constraints(cfg, la, lb, lc),
        )

    @staticmethod
    def _calc_lds(wm, wn, wtm, wtn, k_slices, layout_a=None, layout_b=None):
        wmma_tile = 16
        block_m = wm * wtm * wmma_tile
        block_n = wn * wtn * wmma_tile
        block_k = k_slices * wmma_tile
        if layout_a is not None and layout_b is not None:
            pad_a = 8 if layout_a == 0 else 0
            pad_b = 8 if layout_b == 1 else 0
        else:
            pad_a, pad_b = 0, 0
        return block_m * (block_k + pad_a) + (block_k + pad_b) * block_n

    # ------------------------------------------------------------------
    # Parallel amdclang++ --offload-device-only compiler + disk cache
    # ------------------------------------------------------------------

    def _extract_symbol(self, hsaco_path):
        out = subprocess.check_output(
            [self.llvm_nm, "--defined-only", str(hsaco_path)],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[1] == "T" and "kernel_gemm_impl" in parts[2]:
                return parts[2]
        return None

    def _compile_one(self, cfg_dict, la, lb, lc):
        cfg_tuple = self._dict_to_tuple(cfg_dict)
        cache_key = (cfg_tuple, la, lb, lc)
        if cache_key in self._compiled:
            return cache_key, self._compiled[cache_key], False

        digest = hashlib.sha1(repr((cache_key, self.gpu_arch, self.type_str)).encode("utf-8")).hexdigest()[:16]
        hip_path = self.cache_dir / f"k_{digest}.hip"
        hsaco_path = self.cache_dir / f"k_{digest}.hsaco"
        sym_path = self.cache_dir / f"k_{digest}.sym"

        if hsaco_path.is_file() and sym_path.is_file():
            sym = sym_path.read_text(encoding="utf-8").strip()
            if sym:
                return cache_key, (str(hsaco_path), sym), False

        t_str, u_str = TYPE_PAIR_MAP.get(self.type_str, ('_Float16', '_Float16'))
        la_s = "m_layout::row_major" if la == 0 else "m_layout::col_major"
        lb_s = "m_layout::row_major" if lb == 0 else "m_layout::col_major"
        lc_s = "m_layout::row_major" if lc == 0 else "m_layout::col_major"
        d = cfg_dict
        src = (
            "#include <cstdint>\n"
            "#include <hip/hip_bf16.h>\n"
            "#include <kernel/kernel.hpp>\n"
            "namespace rocm_wmma_gemm {\n"
            f"template class kernel_gemm_impl<{t_str}, {u_str}, {lc_s}, {la_s}, {lb_s}, "
            f"{d['warps_m']}, {d['warps_n']}, {d['warp_tile_m']}, {d['warp_tile_n']}, "
            f"{d['k_slices']}, {d['single_buffer']}, {d['swizzle']}, {d['bits']}>;\n"
            "}\n"
        )
        hip_path.write_text(src, encoding="utf-8")

        tmp_obj = self.cache_dir / f"k_{digest}.tmp.o"
        tmp_fatbin = self.cache_dir / f"k_{digest}.tmp.fatbin"
        tmp_hsaco = self.cache_dir / f"k_{digest}.tmp.hsaco"
        # Compile with -c (runs full clang-linker-wrapper AOT LTO into .hip_fatbin without
        # host shared-library link overhead), then unbundle the device .hsaco for hipModuleLoad.
        cmd = [
            self.compiler,
            "-x", "hip",
            "-c",
            "-fPIC",
            "-O3",
            "-DNDEBUG",
            "-ffast-math",
            "-mcumode",
            "-std=gnu++20",
            f"--offload-arch={self.gpu_arch}",
            f"-I{self.project_include}",
            f"-I{self.rmtile_include}",
            str(hip_path),
            "-o", str(tmp_obj),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
            if res.returncode != 0 or not tmp_obj.is_file():
                return cache_key, None, True

            r_obj = subprocess.run(
                [self.llvm_objcopy, f"--dump-section=.hip_fatbin={tmp_fatbin}", str(tmp_obj)],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r_obj.returncode != 0 or not tmp_fatbin.is_file():
                return cache_key, None, True

            r_unb = subprocess.run(
                [
                    self.offload_bundler,
                    "--unbundle",
                    "--type=o",
                    f"--targets=hipv4-amdgcn-amd-amdhsa--{self.gpu_arch}",
                    f"--input={tmp_fatbin}",
                    f"--output={tmp_hsaco}",
                ],
                capture_output=True, text=True, timeout=30, check=False,
            )
            if r_unb.returncode != 0 or not tmp_hsaco.is_file():
                return cache_key, None, True

            sym = self._extract_symbol(tmp_hsaco)
            if not sym:
                return cache_key, None, True

            os.replace(tmp_hsaco, hsaco_path)
            sym_path.write_text(sym + "\n", encoding="utf-8")
            return cache_key, (str(hsaco_path), sym), True
        finally:
            tmp_obj.unlink(missing_ok=True)
            tmp_fatbin.unlink(missing_ok=True)
            tmp_hsaco.unlink(missing_ok=True)

    def _compile_batch(self, cfgs, la, lb, lc):
        tasks = []
        seen_keys = set()
        for cfg in cfgs:
            ck = (self._dict_to_tuple(cfg), la, lb, lc)
            if ck not in self._compiled and ck not in seen_keys:
                seen_keys.add(ck)
                tasks.append((cfg, la, lb, lc))

        newly_built = 0
        if tasks:
            with ThreadPoolExecutor(max_workers=min(self.jobs, len(tasks))) as ex:
                futs = [ex.submit(self._compile_one, *t) for t in tasks]
                for f in futs:
                    ck, artifact, was_built = f.result()
                    self._compiled[ck] = artifact
                    if was_built:
                        newly_built += 1
        return newly_built

    def _bench_compiled(self, cfg_dict, M, N, K, la, lb, lc):
        ck = (self._dict_to_tuple(cfg_dict), la, lb, lc)
        artifact = self._compiled.get(ck)
        if artifact is None:
            return ("COMPILE_ERR", None)
        hsaco_path, symbol = artifact
        block_m = cfg_dict['warps_m'] * cfg_dict['warp_tile_m'] * 16
        block_n = cfg_dict['warps_n'] * cfg_dict['warp_tile_n'] * 16
        grid_m = (M + block_m - 1) // block_m
        grid_n = (N + block_n - 1) // block_n
        block_size = 32 * cfg_dict['warps_m'] * cfg_dict['warps_n']
        return self._server.bench(
            hsaco_path, symbol, M, N, K, grid_m * grid_n, block_size, self.min_time_s
        )

    def _warmup(self, M, N, K, la, lb, lc, baseline, rounds=5):
        import numpy as np
        layout_valid = [c for c in self.valid_configs
                        if self._check_constraints(c, la, lb, lc)]
        if not layout_valid:
            return
        pool = self._build_pool(layout_valid, la, lb, lc)
        candidates = []
        if baseline is not None and self._check_constraints(baseline, la, lb, lc):
            candidates.append(self._tuple_to_dict(baseline))
        candidates.extend(pool.sample(8, np.random.default_rng(self.random_seed + 999)))
        self._compile_batch(candidates[:4], la, lb, lc)
        for cfg in candidates[:4]:
            status, _ = self._bench_compiled(cfg, M, N, K, la, lb, lc)
            if status == "OK":
                print(f"  [warmup] {rounds} rounds at {M}x{N}x{K} to ramp GPU clocks...", flush=True)
                for _ in range(rounds - 1):
                    self._bench_compiled(cfg, M, N, K, la, lb, lc)
                return
        print("  [warmup] warning: no non-spilling warmup config found", flush=True)

    # ------------------------------------------------------------------
    # Core search loop (batched SALBO + parallel amdclang++ + persistent GB)
    # ------------------------------------------------------------------

    def tune_layout(self, M, N, K, layout_a, layout_b, layout_c,
                    max_evaluations=300, existing_baseline=None, seed_pool=None):
        t_start = time.time()
        layout_key = (layout_a, layout_b, layout_c)

        layout_valid = [c for c in self.valid_configs
                        if self._check_constraints(c, layout_a, layout_b, layout_c)]
        if not layout_valid:
            return None
        max_evaluations = min(max_evaluations, len(layout_valid))

        pool = self._build_pool(layout_valid, layout_a, layout_b, layout_c)
        fresh_init = min(max(24, max_evaluations // 8), len(layout_valid))
        init_seeds = fresh_init

        opt = Optimizer(
            pool,
            minimize=True,
            surrogate=RandomForestSurrogate(
                n_estimators=self.RF_TREES,
                min_samples_leaf=1,
                log_transform=True,
                n_jobs=self.n_jobs,
            ),
            feasibility=LaplaceFeasibility(
                n_estimators=self.RF_TREES,
                min_samples_leaf=1,
                prior=1.0,
                n_jobs=self.n_jobs,
            ),
            acquisition=ExpectedImprovement(xi=0.01),
            search=AutoSearch(exact_threshold=4000, pool_size=384),
            batch=BatchSelector(strategy="thompson"),
            n_init=init_seeds,
            seed=self.random_seed,
        )


        mode_s = "async" if self.async_compile else "phase-separated"
        print(f"\nTuning {M}x{N}x{K} layout A={layout_a} B={layout_b} C={layout_c}")
        print(f"  {len(layout_valid)} layout-valid configs  |  budget: {max_evaluations} evals"
              f" ({100.0 * max_evaluations / len(layout_valid):.1f}% coverage) | "
              f"batch: {self.batch_size} ({mode_s}) | compile jobs: {self.jobs}")

        total_evals = 0
        timed_evals = 0
        failed_evals = 0
        scratch_count = 0
        init_spills = 0
        total_new_compiles = 0
        t_compile_s = 0.0
        t_gpu_s = 0.0
        best_config = None
        best_time = float('inf')
        observed_times = {}

        def eval_one_and_tell(cfg, warm_start=False):
            nonlocal total_evals, timed_evals, failed_evals, scratch_count
            nonlocal t_gpu_s, best_config, best_time
            cfg_tuple = self._dict_to_tuple(cfg)
            tg0 = time.perf_counter()
            status, val = self._bench_compiled(cfg, M, N, K, layout_a, layout_b, layout_c)
            t_gpu_s += time.perf_counter() - tg0
            if status == "SPILL":
                scratch_count += 1
                self._layout_infeasible[layout_key][cfg_tuple] = "register_spill"
                opt.tell([cfg], [Infeasible("register_spill")], warm_start=warm_start)
            elif status == "OK" and math.isfinite(val) and val > 0.0:
                total_evals += 1
                timed_evals += 1
                observed_times.setdefault(cfg_tuple, []).append(float(val))
                opt.tell([cfg], [val], warm_start=warm_start)
                if val < best_time:
                    best_time = val
                    best_config = cfg_tuple
                    print(f"  New best: {cfg_tuple} -> {val:.3f}ms "
                          f"(eval {total_evals}, spills {scratch_count})", flush=True)
            else:
                total_evals += 1
                failed_evals += 1
                reason = "compile_error" if status == "COMPILE_ERR" else "eval_failed"
                self._layout_infeasible[layout_key][cfg_tuple] = reason
                opt.tell([cfg], [Infeasible(reason)], warm_start=warm_start)

        # 1. Seed existing configs for this layout first (2-in-1: test known kernels before new ones).
        ordered_seeds = []
        seen_seed_keys = set()
        for raw in ([existing_baseline] if existing_baseline is not None else []) + list(seed_pool or []):
            if raw is None:
                continue
            d = self._tuple_to_dict(raw) if not isinstance(raw, dict) else raw
            t = self._dict_to_tuple(d)
            ck = canonical_key(d)
            if (
                ck not in seen_seed_keys
                and self._check_constraints(d, layout_a, layout_b, layout_c)
            ):
                seen_seed_keys.add(ck)
                ordered_seeds.append(d)

        if ordered_seeds:
            seed_batch = ordered_seeds[:max_evaluations]
            tc0 = time.perf_counter()
            total_new_compiles += self._compile_batch(seed_batch, layout_a, layout_b, layout_c)
            t_compile_s += time.perf_counter() - tc0
            for cfg in seed_batch:
                if total_evals >= max_evaluations:
                    break
                eval_one_and_tell(cfg, warm_start=True)

        init_seeds = total_evals + min(fresh_init, max(0, max_evaluations - total_evals))

        # 2. Main SALBO loop.
        #    Default (phase-separated): compile batch across all CPU cores, wait for compilers
        #    to finish so CPU is idle (critical on APUs / unified memory), then benchmark on GPU.
        #    Optional (--async-compile): streaming 1-by-1 overlap for discrete GPUs.
        if not self.async_compile:
            while total_evals < max_evaluations:
                if total_evals >= init_seeds and init_spills == 0:
                    init_spills = scratch_count
                step = min(self.batch_size, max_evaluations - total_evals)
                batch = opt.ask(step)
                if not batch:
                    break
                tc0 = time.perf_counter()
                total_new_compiles += self._compile_batch(batch, layout_a, layout_b, layout_c)
                t_compile_s += time.perf_counter() - tc0
                for cfg in batch:
                    if total_evals >= max_evaluations:
                        break
                    eval_one_and_tell(cfg)
        else:
            with ThreadPoolExecutor(max_workers=self.jobs) as compile_ex:
                in_flight = {}

                def submit_one():
                    proposed = opt.ask(1)
                    if not proposed:
                        return False
                    cfg = proposed[0]
                    fut = compile_ex.submit(self._compile_one, cfg, layout_a, layout_b, layout_c)
                    in_flight[fut] = cfg
                    return True

                def refill():
                    target = min(self.batch_size, max(0, max_evaluations - total_evals))
                    while len(in_flight) < target:
                        if not submit_one():
                            break

                refill()
                while in_flight and total_evals < max_evaluations:
                    if total_evals >= init_seeds and init_spills == 0:
                        init_spills = scratch_count
                    tc0 = time.perf_counter()
                    done, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    t_compile_s += time.perf_counter() - tc0

                    for fut in done:
                        cfg = in_flight.pop(fut)
                        ck, artifact, was_built = fut.result()
                        self._compiled[ck] = artifact
                        if was_built:
                            total_new_compiles += 1
                        if total_evals < max_evaluations:
                            eval_one_and_tell(cfg)
                            refill()

                # Drain any remaining prefetched compiles into disk cache without throwing away work.
                for fut in list(in_flight.keys()):
                    ck, artifact, was_built = fut.result()
                    self._compiled[ck] = artifact
                    if was_built:
                        total_new_compiles += 1

        # 3. Zero-compile cross-sweep of already-compiled feasible kernels for this layout.
        infeas_set = set(self._layout_infeasible[layout_key].keys())
        cached_unseen = []
        for ck, artifact in list(self._compiled.items()):
            if artifact is None or len(ck) != 4:
                continue
            c_tuple, c_la, c_lb, c_lc = ck
            if (c_la, c_lb, c_lc) != layout_key:
                continue
            if c_tuple in observed_times or c_tuple in infeas_set:
                continue
            c_dict = self._tuple_to_dict(c_tuple)
            if self._check_constraints(c_dict, layout_a, layout_b, layout_c):
                cached_unseen.append(c_dict)
        if cached_unseen:
            sweep_limit = 24
            if len(cached_unseen) > sweep_limit and len(opt.feasible_observations) >= opt.min_feasible_for_model:
                import numpy as np
                pred_mean, _, p_feas = opt.predict(cached_unseen)
                rank = np.asarray(pred_mean, dtype=np.float64).reshape(-1) / np.maximum(
                    np.asarray(p_feas, dtype=np.float64).reshape(-1), 1e-6
                )
                order = np.argsort(rank)[:sweep_limit]
                cached_unseen = [cached_unseen[int(i)] for i in order]
            for cfg in cached_unseen:
                eval_one_and_tell(cfg)

        elapsed = time.time() - t_start
        print(f"  SALBO done in {elapsed:.1f}s (compile={t_compile_s:.1f}s for {total_new_compiles} new, "
              f"GPU={t_gpu_s:.1f}s | evals={total_evals}: {timed_evals} timed, {failed_evals} failed; "
              f"spills={scratch_count}: {init_spills} init, {scratch_count - init_spills} model)")

        if best_config is None:
            print("  No valid configurations found!")
            return None

        d = self._tuple_to_dict(best_config)
        lds = self._calc_lds(d['warps_m'], d['warps_n'], d['warp_tile_m'], d['warp_tile_n'],
                             d['k_slices'], layout_a, layout_b)
        mem = (1 if d['single_buffer'] else 2) * lds * 2
        coverage = (total_evals / len(layout_valid)) * 100.0
        print(f"\n  Best: {best_config} -> {best_time:.3f}ms")
        print(f"  Memory: {mem}/{self.max_shared_memory} bytes")
        print(f"  Evals: {total_evals} unique, {scratch_count} scratch")
        print(f"  Coverage: {coverage:.1f}%")

        return {
            'config': d,
            'raw_config': best_config,
            'time_ms': float(best_time),
            'evaluations': total_evals,
            'scratch_evals': scratch_count,
            'elapsed_s': elapsed,
            'memory_used_bytes': mem,
            'space_coverage_percent': coverage,
        }

    def tune_all(self, sizes=None, layouts=None, max_evaluations=300,
                 existing_configs=None, overwrite=False, seed_col_from_row=False,
                 row_best=None, skip_existing=None):
        if sizes is None:
            sizes = [(1024, 1024, 1024), (2048, 2048, 2048),
                     (4096, 4096, 4096), (8192, 8192, 8192),
                     (16384, 17408, 5120), (6144, 5376, 21504),
                     (3072, 7168, 2560), (512, 2048, 4096)]
        if layouts is None:
            layouts = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                       (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

        existing_by_layout = defaultdict(list)
        if not overwrite and existing_configs:
            for ld in existing_configs.values():
                for lk, cfg in ld.items():
                    if cfg not in existing_by_layout[lk]:
                        existing_by_layout[lk].append(cfg)

        effective_layouts = sorted(layouts, key=lambda t: t[2]) if seed_col_from_row else layouts

        results = {}
        for M, N, K in sizes:
            sk = f"{M}x{N}x{K}"
            results[sk] = {}
            best_rows = row_best if row_best is not None else {}

            for la, lb, lc in effective_layouts:
                lk = f"{la}_{lb}_{lc}"
                if skip_existing and lk in skip_existing.get(sk, {}):
                    if seed_col_from_row and lc == 0:
                        best_rows[(la, lb)] = skip_existing[sk][lk]
                    print(f"\nSkipping {sk} layout {lk} (already present, --resume)", flush=True)
                    continue

                baseline = None if overwrite else (existing_configs or {}).get(sk, {}).get(lk)
                if seed_col_from_row and lc == 1 and (la, lb) in best_rows:
                    call_baseline = best_rows[(la, lb)]
                    call_budget = max_evaluations // 2
                else:
                    call_baseline = baseline
                    call_budget = max_evaluations

                self._warmup(M, N, K, la, lb, lc, call_baseline)
                result = self.tune_layout(
                    M, N, K, la, lb, lc,
                    max_evaluations=call_budget,
                    existing_baseline=call_baseline,
                    seed_pool=None if overwrite else existing_by_layout.get(lk),
                )

                if seed_col_from_row and lc == 0 and result is not None:
                    best_rows[(la, lb)] = result['raw_config']

                if result:
                    results[sk][lk] = {
                        "M": M, "N": N, "K": K,
                        "layout": {
                            "A": "row_major" if la == 0 else "col_major",
                            "B": "row_major" if lb == 0 else "col_major",
                            "C": "row_major" if lc == 0 else "col_major",
                        },
                        "config": result['config'],
                        "avg_time_ms": result['time_ms'],
                        "evaluations": result['evaluations'],
                        "memory_used_bytes": result['memory_used_bytes'],
                        "space_coverage_percent": result['space_coverage_percent'],
                    }
        return results


# ======================================================================
# I/O helpers
# ======================================================================

def resolve_input_path(input_arg, gpu_arch, suffix):
    p = Path(input_arg)
    if p.is_dir():
        for pat in (f"gemm_config_{gpu_arch}_{suffix}.json", f"gemm_config_*_{suffix}.json"):
            matches = sorted(p.glob(pat))
            if matches:
                return str(matches[0])
        print(f"Warning: no config for type group '{suffix}' found in '{input_arg}'.")
        return None
    return str(p)


def load_existing_json(path):
    if not path or not Path(path).exists():
        if path:
            print(f"Warning: '{path}' not found.")
        return None
    try:
        with open(path) as f:
            data = json.load(f)
        out = {}
        for e in data.get('configurations', []):
            sk = f"{e['range']['M']}x{e['range']['N']}x{e['range']['K']}"
            l = e['layout']
            lk = (f"{'0' if l['A']=='row_major' else '1'}_"
                  f"{'0' if l['B']=='row_major' else '1'}_"
                  f"{'0' if l['C']=='row_major' else '1'}")
            c = e['config']
            out.setdefault(sk, {})[lk] = tuple(c[p] for p in PARAM_ORDER)
        print(f"Loaded {len(data.get('configurations', []))} configs from '{path}'")
        return out
    except Exception as e:
        print(f"Error loading '{path}': {e}")
        return None


def merge_results(existing, new):
    if existing is None:
        return new
    merged = {}
    for sk, ld in existing.items():
        merged[sk] = {}
        for lk, bl in ld.items():
            M, N, K = map(int, sk.split('x'))
            la, lb, lc = map(int, lk.split('_'))
            merged[sk][lk] = {
                "M": M, "N": N, "K": K,
                "layout": {
                    "A": "row_major" if la == 0 else "col_major",
                    "B": "row_major" if lb == 0 else "col_major",
                    "C": "row_major" if lc == 0 else "col_major",
                },
                "config": {p: int(bl[i]) if isinstance(bl[i], (int, float)) else bl[i]
                           for i, p in enumerate(PARAM_ORDER)},
                "avg_time_ms": None, "evaluations": 0,
                "memory_used_bytes": None, "space_coverage_percent": 0,
            }
    for sk, ld in new.items():
        merged.setdefault(sk, {}).update(ld)
    return merged


def write_output_json(path, merged):
    configs = []
    for sr in merged.values():
        for r in sr.values():
            configs.append({
                "range": {"M": r["M"], "N": r["N"], "K": r["K"]},
                "layout": r["layout"], "config": r["config"],
            })
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump({"configurations": configs}, f, indent=4)
    os.replace(tmp, path)


def parse_matrix_sizes(ss):
    sizes = []
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected M,N,K, got '{s}'")
            sys.exit(1)
        sizes.append(tuple(map(int, parts)))
    return sizes


def parse_layouts(ss):
    lm = {'row_major': 0, 'col_major': 1, 'r': 0, 'c': 1}
    layouts = []
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected A,B,C, got '{s}'")
            sys.exit(1)
        layouts.append(tuple(lm[p.strip().lower()] for p in parts))
    return layouts


def main():
    p = argparse.ArgumentParser(
        description='WMMA kernel tuner (SALBO + amdclang++ + Google Benchmark)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tune.py
  python tune.py --input gemm_config.json --layouts r,r,r c,c,c
  python tune.py --all-types --input ../rocm_wmma_gemm/config --budget 150
  python tune.py --all-types --resume --budget 300 --gpu-arch gfx1151
        """)
    p.add_argument('--input', '-i', help='Input JSON file or directory with existing configs')
    p.add_argument('--sizes', nargs='*', help='Matrix sizes as M,N,K')
    p.add_argument('--layouts', nargs='*', help='Layouts as A,B,C')
    p.add_argument('--budget', type=int, default=300, help='Eval budget per layout (default: 300)')
    p.add_argument('--batch-size', type=int, default=8, help='SALBO batch size for parallel compiles (default: 8)')
    p.add_argument('--min-time', type=float, default=0.15, help='Google Benchmark MinTime in seconds (default: 0.15)')
    p.add_argument('--async-compile', action='store_true',
                   help='Overlap CPU compiles with GPU timing (discrete GPUs only; avoid on APUs)')
    p.add_argument('--jobs', type=int, default=None, help='Parallel amdclang++ jobs (default: min(cpus, 16))')
    p.add_argument('--compiler', default=None, help='Path to amdclang++ (default: <ROCM>/bin/amdclang++)')
    p.add_argument('--cache-dir', default=None, help='Disk cache dir for compiled .hsaco objects')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gpu-arch', default='gfx1100')
    p.add_argument('--max-memory', type=int, default=65536)
    p.add_argument('--output', default=None,
                   help='Output JSON path (default: gemm_config_<arch>_<typegroup>.json)')
    p.add_argument('--type', default='f16_f16',
                   choices=['f16_f16', 'f32_f16', 'bf16_bf16', 'f32_bf16', 'i32_i8', 'i32_u8'])
    p.add_argument('--all-types', action='store_true',
                   help='Tune all type groups (f16, f32, i8); one output file per group')
    p.add_argument('--overwrite', action='store_true',
                   help='Overwrite existing configs without using them as baselines')
    p.add_argument('--resume', action='store_true',
                   help='Skip (size, layout) cells already in each output JSON')
    p.add_argument('--seed-col-from-row', action='store_true',
                   help='Run lc=0 first at full budget, then seed lc=1 at half budget')
    p.add_argument('--tuner', default='./rocm_wmma_gemm/tuner', help='Path to tuner binary')
    p.add_argument('--n-jobs', type=int, default=1, help='RF worker threads (default: 1, avoids contending with amdclang++)')
    args = p.parse_args()

    sizes = parse_matrix_sizes(args.sizes) if args.sizes else [
        (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096), (8192, 8192, 8192),
        (16384, 17408, 5120), (6144, 5376, 21504), (3072, 7168, 2560), (512, 2048, 4096),
    ]
    layouts = parse_layouts(args.layouts) if args.layouts else [
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
        (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
    ]

    TYPE_GROUPS = [('f16', 'f16_f16'), ('f32', 'f32_f16'), ('i8', 'i32_i8')]
    if args.all_types:
        run_groups = TYPE_GROUPS
    else:
        if args.type in ('i32_i8', 'i32_u8'):
            suffix = 'i8'
        elif args.type in ('f32_f16', 'f32_bf16'):
            suffix = 'f32'
        else:
            suffix = 'f16'
        run_groups = [(suffix, args.type)]

    print("\n" + "=" * 80)
    print("WMMA Tuner (SALBO + parallel amdclang++ + persistent Google Benchmark) - type groups: "
          + ", ".join(f"{suffix} ({type_str})" for suffix, type_str in run_groups))
    print(f"  Seed: {args.seed}  GPU: {args.gpu_arch}  budget={args.budget}  batch={args.batch_size}"
          f"  Memory: {args.max_memory}  Resume: {args.resume}")
    print(f"  Sizes: {len(sizes)}  Layouts: {len(layouts)}")
    print("=" * 80)

    def output_path(suffix):
        if args.output and not args.all_types:
            return args.output
        return f'gemm_config_{args.gpu_arch}_{suffix}.json'

    existing = {}
    resumed = {}
    base_for_merge = {}
    for suffix, _ in run_groups:
        in_path = resolve_input_path(args.input, args.gpu_arch, suffix) if args.input else None
        ex = load_existing_json(in_path) if in_path else None
        existing[suffix] = ex
        out_p = output_path(suffix)
        res = load_existing_json(out_p) if (args.resume and Path(out_p).exists()) else None
        resumed[suffix] = res
        merged_base = dict(ex or {})
        if res:
            for sk, ld in res.items():
                merged_base.setdefault(sk, {}).update(ld)
        base_for_merge[suffix] = merged_base or None

    tuners = {
        suffix: WMMATuner(
            args.max_memory, args.gpu_arch, args.seed, type_str, args.tuner,
            compiler=args.compiler, jobs=args.jobs, batch_size=args.batch_size,
            min_time_s=args.min_time, async_compile=args.async_compile,
            cache_dir=args.cache_dir, n_jobs=args.n_jobs,
        )
        for suffix, type_str in run_groups
    }
    results = {suffix: {} for suffix, _ in run_groups}

    def save(suffix):
        write_output_json(output_path(suffix), merge_results(base_for_merge[suffix], results[suffix]))

    ordered_layouts = sorted(layouts, key=lambda t: t[2]) if args.seed_col_from_row else layouts
    try:
        for size in sizes:
            row_best = {suffix: {} for suffix, _ in run_groups}
            for layout in ordered_layouts:
                for suffix, type_str in run_groups:
                    print(f"\n--- type group {suffix} ({type_str}) ---")
                    cell = tuners[suffix].tune_all([size], [layout], max_evaluations=args.budget,
                                                   existing_configs=existing[suffix],
                                                   overwrite=args.overwrite,
                                                   seed_col_from_row=args.seed_col_from_row,
                                                   row_best=row_best[suffix],
                                                   skip_existing=resumed[suffix])
                    for sk, sr in cell.items():
                        results[suffix].setdefault(sk, {}).update(sr)
                    save(suffix)
    finally:
        for t in tuners.values():
            t.close()

    for suffix, _ in run_groups:
        print("\n" + "=" * 80)
        print(f"TUNING RESULTS - {suffix}")
        print("=" * 80)
        total_evals = 0
        for sk, sr in results[suffix].items():
            print(f"\n{sk}:")
            for lk, r in sr.items():
                c = r['config']
                print(f"  {lk}: {c['warps_m']},{c['warps_n']},{c['warp_tile_m']},{c['warp_tile_n']},"
                      f"{c['k_slices']},{c['single_buffer']},{c['swizzle']},{c['bits']}"
                      f" -> {r['avg_time_ms']:.3f}ms ({r['evaluations']} evals)")
                total_evals += r['evaluations']
        n = sum(len(d) for d in results[suffix].values())
        if n:
            print(f"\nTotal evals: {total_evals}  Avg per layout: {total_evals // n}")
        print(f"Saved to: {output_path(suffix)}")


if __name__ == "__main__":
    main()
