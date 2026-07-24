#!/usr/bin/env python3
"""WMMA kernel configuration tuner using a surrogate-assisted EA (SAEA).

This script optimizes GPU kernel configurations (block sizes, warps, k-slices, etc.)
using a canonical surrogate-assisted evolutionary algorithm (Jin 2011): a genetic
algorithm drives the search, while a random-forest surrogate pre-screens offspring so
that expensive real kernel evaluations are spent only on the most promising candidates.

Why SAEA here:
  GPU GEMM tuning is multimodal with interlinked parameters — k_slices, bits, swizzle and
  the tile shape jointly determine performance, and structurally different configs sit in
  distinct, often near-tied performance basins. The EA's local variation (crossover +
  mutation of good individuals) probes the neighbourhood of known-good configs (where a
  smooth global surrogate tends to interpolate over a slightly-better neighbour), while
  the surrogate keeps the search sample-efficient by predicting which offspring are worth
  benchmarking. Diversity-preserving selection (below) keeps several basins represented
  at once, so the search does not collapse onto one region and miss a near-tied optimum
  elsewhere. The combination targets all three weaknesses: pure evolutionary search wastes
  evals on poor offspring, a pure surrogate smooths over narrow optima, and a purely
  elitist population converges prematurely onto a single basin.

Algorithm:
  - Seed an initial, fixed-size population with a deterministic random sample of valid
    configs.
  - Each generation: fit a random forest on all real-evaluated configs; breed a batch of
    valid, unseen offspring via binary tournament selection + uniform crossover + mutation;
    rank the offspring by Expected Improvement under the surrogate; real-evaluate only the
    top few.
  - Diversity-preserving replacement (canonical multimodal-GA recipe): each evaluated
    offspring competes only with the population member most structurally similar to it
    (Hamming distance) — restricted tournament replacement / crowding (Harik 1995) — and
    takes that slot only if faster. Because replacement is local, structurally distinct
    basins each keep a representative instead of the population collapsing onto the single
    best region. A small elite is protected from replacement so the incumbent best is never
    displaced. Binary tournament (k=2) keeps selection pressure low (Blickle & Thiele).
  - One-hot encoding lets the forest model value-combination effects.
  - Offspring are always constraint-valid, so invalid configs are never benchmarked.
  - Budget is the number of kernel evaluations; results are cached so repeats are free.

Parameter-agnostic by construction:
  Adding or removing a tunable requires editing only `param_space`; the encoding,
  crossover, mutation and constraint check all read the parameter set from it. Nothing
  about which parameters matter or how they relate is hard-coded — the surrogate learns
  the interaction structure from data. Determinism is per-(size, layout): each layout
  draws its own reproducible RNG stream (and forest seed), so a standalone run and the
  same layout inside a full sweep produce identical results.

Layout sweep (tune_all):
  Layout sharing & competitive baselines: row-major C configs seed col-major C runs,
  raced against any input baseline to halve the budget when they win.

Dependencies: numpy, scikit-learn, scipy (imported lazily inside tune_layout).
"""

import subprocess
import json
import re
import argparse
import sys
import random
import itertools
import math
import hashlib
from collections import defaultdict
from pathlib import Path


# Canonical tunable-parameter order. Single source of truth shared by the tuner's
# param_space and the JSON read/merge helpers, so a config tuple's element order is
# defined in exactly one place. Adding/removing/reordering a parameter here (and in
# WMMATuner.param_space, which must use the same keys) is the only edit required —
# nothing positional is duplicated elsewhere.
PARAM_ORDER = [
    'warps_m', 'warps_n', 'warp_tile_m', 'warp_tile_n', 'k_slices', 'single_buffer',
    'swizzle', 'bits'
]


class WMMATuner:
    """Surrogate-assisted evolutionary tuner for WMMA kernel configurations."""

    VALID_BLOCK_SIZES = [1, 2, 4, 8, 16, 32, 64]

    def __init__(self, max_shared_memory=65536, gpu_arch="gfx1100",
                 random_seed=42, type_str="f16_f16"):
        self.max_shared_memory = max_shared_memory
        self.gpu_arch = gpu_arch
        self.random_seed = random_seed
        self.type_str = type_str

        # All tunable parameters. Edit this dictionary to add/remove parameters.
        self.param_space = {
            'warps_m':          [1, 2, 4, 8],
            'warps_n':          [1, 2, 4, 8],
            'warp_tile_m':      [1, 2, 3, 4, 8],
            'warp_tile_n':      [1, 2, 3, 4, 8],
            'k_slices':         [1, 2, 4],
            'single_buffer':    [0, 1],
            'swizzle':          [4, 8, 16],
            'bits':             [128, 256],
        }

        self.param_names = list(self.param_space.keys())
        self.n_params = len(self.param_names)
        self.IDX = {name: i for i, name in enumerate(self.param_names)}
        # Sorted allowed values per parameter, used for the one-hot encoding that feeds
        # the surrogate model. Sorted so the encoding is stable across runs.
        self._param_values = [sorted(self.param_space[n]) for n in self.param_names]

        # Guard the single-source-of-truth invariant: config tuples produced here must
        # use the same element order the JSON helpers read/write with.
        assert self.param_names == PARAM_ORDER, (
            f"param_space order {self.param_names} != PARAM_ORDER {PARAM_ORDER}")

        # Pre-generate all valid configurations to sample from later
        self.valid_configs = self._generate_valid_configs()
        self._print_layout_configs_summary()

    def _print_layout_configs_summary(self):
        """Prints the count of valid configurations for each of the 8 layout combinations."""
        layouts = [
            (la, lb, lc)
            for la in [0, 1]
            for lb in [0, 1]
            for lc in [0, 1]
        ]
        print("Valid configurations per layout combination (A, B, C):")
        for la, lb, lc in layouts:
            la_str = "row" if la == 0 else "col"
            lb_str = "row" if lb == 0 else "col"
            lc_str = "row" if lc == 0 else "col"
            cnt = sum(1 for c in self.valid_configs if self._check_constraints(c, la, lb, lc))
            print(f"  A={la_str}, B={lb_str}, C={lc_str}: {cnt}")

    # ------------------------------------------------------------------
    # Configuration & Constraint Helpers
    # ------------------------------------------------------------------

    def _generate_valid_configs(self):
        """Generates the full Cartesian product of parameters and filters invalid ones."""
        all_values =[self.param_space[p] for p in self.param_names]
        configs =[]
        for combo in itertools.product(*all_values):
            if self._check_constraints(combo):
                configs.append(combo)
        return configs

    def _check_constraints(self, config, layout_a=None, layout_b=None, layout_c=None):
        """Hardware constraint checker. Rejects configs that exceed shared memory or warp limits."""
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

        if wtm == 1 and wtn == 1:
            return False

        # Layout-keyed rules only apply when the layout is known. The base pool
        # (_generate_valid_configs calls with layouts=None) must stay permissive so it
        # contains every variant; the per-layout pass prunes from there. The full
        # k_slices x bits space is left to the search rather than being pruned by hand-
        # coded per-layout rules.
        if layout_a is not None and layout_b is not None:
            if layout_a == 0 and layout_b == 0:
                if swizzle != 8:
                    return False

        wmma_tile = 16
        block_m = wm * wtm * wmma_tile
        block_n = wn * wtn * wmma_tile

        # k_slices wmma_tile-sized slices are packed along the contraction dimension.
        block_k = k_slices * wmma_tile

        if layout_a is not None and layout_b is not None:
            pad_a = 8 if layout_a == 0 else 0
            pad_b = 8 if layout_b == 1 else 0
        else:
            pad_a, pad_b = 8, 8

        # Single buffering uses one LDS tile instead of the double-buffered pair, so it
        # both halves the footprint and makes configs valid that would otherwise overflow
        # LDS as double-buffered. (2 bytes/elem for the fp16/bf16 tile.)
        lds = block_m * (block_k + pad_a) + (block_k + pad_b) * block_n
        buffers = 1 if single_buffer else 2
        if buffers * lds * 2 > self.max_shared_memory:
            return False
        if wm * wn > 32:
            return False
        return True

    def _config_to_dict(self, config):
        """Converts an internal tuple config back to a readable dictionary."""
        return {name: config[i] for i, name in enumerate(self.param_names)}

    # ------------------------------------------------------------------
    # Benchmarking Execution
    # ------------------------------------------------------------------

    def _parse_benchmark_output(self, output):
        """Extracts the execution time (in ms) from the C++ tuner stdout."""
        for line in output.strip().split('\n'):
            if 'manual_time_mean' in line and 'repeats:' in line:
                m = re.search(r'(\d+\.?\d*)\s+ms', line)
                if m: return float(m.group(1))
            elif ('dynamic_kernel' in line and 'manual_time' in line
                  and '_mean' not in line):
                m = re.search(r'(\d+\.?\d*)\s+ms', line)
                if m: return float(m.group(1))
        return None

    def _warmup(self, M, N, K, la, lb, lc, config, rounds=5):
        """Ramp the GPU to steady-state clocks/thermals before the first real measurement.

        tune.py spawns one `./tuner` process per evaluation; GPU clocks idle down between
        the build and the run, so the earliest configs of a fresh tune are measured cold and
        read artificially slow/noisy (observed: stable bests only ever appear later, once the
        GPU has been under sustained load). A warmup inside tuner.cpp only warms its own
        process window; ramping here — across several throwaway process launches on the
        largest size — leaves config #1 already at steady state. Timings are discarded.
        """
        print(f"  [warmup] {rounds} rounds at {M}x{N}x{K} to ramp GPU clocks...", flush=True)
        for _ in range(rounds):
            t = self._evaluate_config(M, N, K, la, lb, lc, config)
            if t == float('inf'):
                # config failed to compile/run; not fatal for a warmup, but note it.
                print("  [warmup] warning: warmup config failed to run", flush=True)
                break

    def _evaluate_config(self, M, N, K, la, lb, lc, config):
        """Compiles and runs the kernel configuration on the GPU."""
        d = self._config_to_dict(config)
        try:
            result = subprocess.run([
                "./rocm_wmma_gemm/tuner",
                str(M), str(N), str(K),
                str(d['warps_m']), str(d['warps_n']),
                str(d['warp_tile_m']), str(d['warp_tile_n']),
                str(d['k_slices']),
                str(d['single_buffer']),
                str(d['swizzle']),
                str(d['bits']),
                str(la), str(lb), str(lc), self.gpu_arch, self.type_str
            ], capture_output=True, text=True, timeout=60, check=False)
            if result.returncode != 0:
                return float('inf')
            t = self._parse_benchmark_output(result.stdout)
            return t if t is not None else float('inf')
        except Exception:
            return float('inf')



    # ------------------------------------------------------------------
    # Surrogate-Assisted Evolutionary Algorithm (SAEA)
    # ------------------------------------------------------------------

    def _one_hot(self, config):
        """One-hot encode a config across every parameter's allowed values.

        Categorical encoding (one column per (param, value)) lets the random-forest
        surrogate treat each parameter as a discrete choice and learn interactions
        between specific value combinations, rather than assuming any ordinal or linear
        relationship. Parameter-agnostic: the layout is derived from param_space, so it
        adapts automatically when parameters are added or removed.
        """
        vec = []
        for i, name in enumerate(self.param_names):
            for value in self._param_values[i]:
                vec.append(1.0 if config[i] == value else 0.0)
        return vec

    def _tournament(self, population, fitness, rng, k=2):
        """Tournament selection: sample k individuals, return the best (lowest time).

        k=2 (binary tournament) is the canonical low-selection-pressure choice
        (Blickle & Thiele, "A Comparison of Selection Schemes"): it still steers the
        search toward better individuals while leaving enough of the population's
        diversity intact for multiple basins to survive. Seeds the winner with the first
        sampled individual so the result is always a real config, even when every sampled
        individual has an infinite (failed) fitness — then any of them is a valid parent.
        """
        best_i = rng.randrange(len(population))
        best_t = fitness[best_i]
        for _ in range(k - 1):
            i = rng.randrange(len(population))
            if fitness[i] < best_t:
                best_t = fitness[i]
                best_i = i
        return population[best_i]

    def _crossover(self, parent_a, parent_b, rng):
        """Uniform crossover: each gene is taken from either parent with equal probability."""
        return tuple(parent_a[i] if rng.random() < 0.5 else parent_b[i]
                     for i in range(self.n_params))

    @staticmethod
    def _hamming(a, b):
        """Number of parameters that differ between two configs (structural distance)."""
        return sum(1 for x, y in zip(a, b) if x != y)

    def _mutate(self, config, rng, layout_a, layout_b, layout_c, rate=None):
        """Per-gene mutation to another allowed value, then repair to a valid config.

        Each gene mutates independently with probability `rate` (default 1/n_params, so
        about one gene changes on average). If the result violates constraints, retry with
        fresh mutations; fall back to the input if no valid mutant is found. Reads allowed
        values from param_space, so it stays parameter-agnostic.
        """
        if rate is None:
            rate = 1.0 / self.n_params
        for _ in range(20):
            cand = list(config)
            for i in range(self.n_params):
                if rng.random() < rate:
                    cand[i] = rng.choice(self.param_space[self.param_names[i]])
            cand = tuple(cand)
            if self._check_constraints(cand, layout_a, layout_b, layout_c):
                return cand
        return config

    def tune_layout(self, M, N, K, layout_a, layout_b, layout_c,
                    max_evaluations=300, existing_baseline=None):
        """Tunes a specific matrix size and layout using a surrogate-assisted EA (SAEA).

        Canonical SAEA (Jin 2011): a genetic algorithm explores by tournament selection,
        uniform crossover and mutation, but real (expensive) kernel evaluations are spent
        sparingly. Each generation the GA produces many offspring; a random-forest
        surrogate — refit on all real-evaluated configs so far — predicts their times, and
        only the most promising offspring by Expected Improvement are actually benchmarked.
        This couples the EA's local, neighbourhood-oriented search (good at finding a
        slightly-better config next to a known-good one) with the surrogate's sample
        efficiency (avoiding real evals on offspring predicted to be poor). Offspring are
        always constraint-valid, so invalid configs are never benchmarked.
        """
        import numpy as np
        from sklearn.ensemble import RandomForestRegressor
        from scipy.stats import norm

        print(f"\nTuning {M}x{N}x{K} layout A={layout_a} B={layout_b} C={layout_c}")
        print(f"  Budget: {max_evaluations} evals")

        # Restart the same seed for every layout so that stochastic noise is identical
        # across layouts and runs. Standalone runs and full sweeps remain reproducible.
        rng = random.Random(self.random_seed)
        # A separate NumPy seed makes the forest reproducible.
        np_seed = self.random_seed % (2**32)

        layout_valid = [c for c in self.valid_configs
                        if self._check_constraints(c, layout_a, layout_b, layout_c)]
        print(f"  {len(layout_valid)} layout-valid configs")
        if not layout_valid:
            return None

        # Clamp the budget to the search-space size (no point evaluating more than exist).
        if max_evaluations > len(layout_valid):
            max_evaluations = len(layout_valid)
            print(f"  Clamping budget to {max_evaluations} (total valid configurations)")

        total_evals = 0
        best_config = None
        best_time = float('inf')
        seen = {}
        cache_hits = 0

        def evaluate(config):
            """Evaluates a config, caches the result, and tracks the global best."""
            nonlocal total_evals, cache_hits, best_config, best_time
            if config in seen:
                cache_hits += 1
                return seen[config]

            t = self._evaluate_config(M, N, K, layout_a, layout_b, layout_c, config)
            seen[config] = t
            total_evals += 1

            if t < best_time:
                best_time = t
                best_config = config
                print(f"  New best: {config} -> {t:.3f}ms (eval {total_evals})")

            return t

        valid_set = set(layout_valid)

        # --- Initial population: a deterministic random sample of valid configs. ---
        pop_size = min(max(12, max_evaluations // 12), len(layout_valid))
        pop = []
        pop_fit = []
        if existing_baseline is not None and existing_baseline in valid_set:
            pop.append(existing_baseline)
            pop_fit.append(evaluate(existing_baseline))
        pool = list(layout_valid)
        rng.shuffle(pool)
        for c in pool:
            if len(pop) >= pop_size or total_evals >= max_evaluations:
                break
            if c in seen:
                continue
            pop.append(c)
            pop_fit.append(evaluate(c))

        # --- SAEA generational loop. ---
        # Each generation: build a surrogate on all real evaluations, breed a large batch
        # of valid offspring, rank them by Expected Improvement under the surrogate, and
        # spend real evaluations only on the most promising few. Each survivor enters the
        # fixed-size population via crowding replacement (below), which preserves basin
        # diversity instead of collapsing onto the single best region.
        offspring_per_gen = 48   # candidates the GA proposes and the surrogate screens
        eval_per_gen = 8         # real evaluations spent on the best-screened offspring
        while total_evals < max_evaluations:
            # Fit the surrogate on all real evaluations so far. Failed evals (inf) are
            # replaced with a finite penalty above the worst real time so the forest learns
            # those regions are bad without a non-finite target.
            eval_cfgs = list(seen.keys())
            y = np.array([seen[c] for c in eval_cfgs], dtype=np.float64)
            finite = y[np.isfinite(y)]
            penalty = (float(finite.max()) * 10.0 if finite.size and finite.max() > 0
                       else (float(finite.max()) + 1.0 if finite.size else 1.0e30))
            y = np.where(np.isfinite(y), y, penalty)
            x_train = np.array([self._one_hot(c) for c in eval_cfgs], dtype=np.float64)
            forest = RandomForestRegressor(
                n_estimators=64, max_features=0.7, bootstrap=True,
                random_state=np_seed, n_jobs=-1)
            forest.fit(x_train, y)

            # Breed valid, unseen offspring via tournament selection + crossover + mutation.
            offspring = []
            off_set = set()
            attempts = 0
            while len(offspring) < offspring_per_gen and attempts < offspring_per_gen * 20:
                attempts += 1
                pa = self._tournament(pop, pop_fit, rng)
                pb = self._tournament(pop, pop_fit, rng)
                child = self._crossover(pa, pb, rng)
                child = self._mutate(child, rng, layout_a, layout_b, layout_c)
                if child not in valid_set or child in seen or child in off_set:
                    continue
                offspring.append(child)
                off_set.add(child)

            if not offspring:
                break  # search space around the population is exhausted

            # Surrogate pre-screening: rank offspring by Expected Improvement (or, before
            # any finite result exists, by lowest predicted time) and evaluate the best.
            x_off = np.array([self._one_hot(c) for c in offspring], dtype=np.float64)
            per_tree = np.stack([est.predict(x_off) for est in forest.estimators_])
            mu = per_tree.mean(axis=0)
            sd = per_tree.std(axis=0) + 1e-9
            if math.isfinite(best_time):
                z = (best_time - mu) / sd
                acq = (best_time - mu) * norm.cdf(z) + sd * norm.pdf(z)
                order = np.argsort(-acq)
            else:
                order = np.argsort(mu)

            # Crowding replacement (Harik 1995, restricted tournament replacement): each
            # evaluated offspring competes only with the population member most structurally
            # similar to it, taking that slot if it is faster. Because replacement is local,
            # structurally distinct configs (different k_slices / bits / swizzle regimes)
            # each retain a slot, so multiple performance basins stay represented instead of
            # the population collapsing onto a single best region. A small elite is held out
            # of replacement so the incumbent best is never displaced.
            elite_keep = 2
            for o in order[:eval_per_gen]:
                if total_evals >= max_evaluations:
                    break
                child = offspring[int(o)]
                t = evaluate(child)

                # Rank current members by fitness to identify the protected elites.
                ranked = sorted(range(len(pop)), key=lambda i: pop_fit[i])
                elites = set(ranked[:elite_keep])

                # Find the most similar non-elite member; replace it if the child is faster.
                nearest = -1
                nearest_dist = self.n_params + 1
                for i in range(len(pop)):
                    if i in elites:
                        continue
                    d = self._hamming(child, pop[i])
                    if d < nearest_dist:
                        nearest_dist = d
                        nearest = i
                if nearest >= 0 and t < pop_fit[nearest]:
                    pop[nearest] = child
                    pop_fit[nearest] = t

        print(f"  SAEA done (Evaluated {total_evals} configs)")

        # ==============================================================
        # Report
        # ==============================================================
        if best_config is None:
            print("  No valid configurations found!")
            return None

        d = self._config_to_dict(best_config)
        wmma_tile = 16
        bm = d['warps_m'] * d['warp_tile_m'] * wmma_tile
        bn = d['warps_n'] * d['warp_tile_n'] * wmma_tile
        lds = (bm * wmma_tile) + (wmma_tile * bn)
        mem = 2 * lds * 2

        unique = len(seen)
        coverage = (unique / len(layout_valid)) * 100
        print(f"\n  Best: {best_config} -> {best_time:.3f}ms")
        print(f"  Memory: {mem}/{self.max_shared_memory} bytes")
        print(f"  Evals: {unique} unique, {cache_hits} cache hits")
        print(f"  Coverage: {coverage:.1f}%")

        return {
            'config': self._config_to_dict(best_config),
            'raw_config': best_config,
            'time_ms': float(best_time),
            'evaluations': total_evals,
            'memory_used_bytes': mem,
            'space_coverage_percent': coverage,
        }



    def tune_all(self, sizes=None, layouts=None, max_evaluations=300,
                 existing_configs=None, overwrite=False):
        """Iterates over all requested matrix sizes and layouts to tune them."""
        if sizes is None:
            sizes =[
                (1024, 1024, 1024), (2048, 2048, 2048),
                (4096, 4096, 4096), (8192, 8192, 8192)]
        if layouts is None:
            layouts =[
                (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

        results = {}
        for M, N, K in sizes:
            sk = f"{M}x{N}x{K}"
            results[sk] = {}

            # Sort layouts so row-major C (lc=0) is always evaluated before col-major C (lc=1)
            sorted_layouts = sorted(layouts, key=lambda x: (x[0], x[1], x[2]))

            # Dictionary to cache the best config for a given (la, lb) pair
            shared_baselines = {}

            for la, lb, lc in sorted_layouts:
                lk = f"{la}_{lb}_{lc}"
                baseline = None if overwrite else (existing_configs or {}).get(sk, {}).get(lk)

                # --- Layout Sharing & Competitive Baselines ---
                current_budget = max_evaluations
                if lc == 1 and (la, lb) in shared_baselines:
                    shared_cfg = shared_baselines[(la, lb)]

                    if baseline is None:
                        baseline = shared_cfg
                        current_budget = max(10, max_evaluations // 2)
                        print(f"\n  [Optimization] Inherited row-major config for col-major C. Budget halved to {current_budget}.")
                    elif baseline == shared_cfg:
                        # FIX: If the input file config is exactly the same as the shared config, skip the race!
                        current_budget = max(10, max_evaluations // 2)
                        print(f"\n  [Optimization] Input baseline matches shared row-major config perfectly! Budget halved to {current_budget}.")
                    else:
                        print(f"\n  [Optimization] Racing input baseline vs shared row-major config for C=1...")
                        t_input = self._evaluate_config(M, N, K, la, lb, lc, baseline)
                        t_shared = self._evaluate_config(M, N, K, la, lb, lc, shared_cfg)

                        if t_shared <= t_input:
                            baseline = shared_cfg
                            current_budget = max(10, max_evaluations // 2)
                            print(f"  [Optimization] Shared config won ({t_shared:.3f}ms < {t_input:.3f}ms). Budget halved to {current_budget}.")
                        else:
                            print(f"  [Optimization] Input baseline won ({t_input:.3f}ms <= {t_shared:.3f}ms). Keeping full budget.")
                # ----------------------------------------------

                # Warm the GPU to steady-state clocks right before the search so the tune
                # runs on a level playing field (early configs otherwise measured cold and
                # penalized). Placed after the race — that comparison is relative (both
                # configs measured back-to-back under the same state), so it is fair cold;
                # the long search is what needs warm clocks. Warm with the config actually
                # being tuned (baseline), else a valid fallback. Timings discarded.
                warm_cfg = baseline
                if warm_cfg is None:
                    lv = [c for c in self.valid_configs
                          if self._check_constraints(c, la, lb, lc)]
                    warm_cfg = lv[0] if lv else None
                if warm_cfg is not None:
                    self._warmup(M, N, K, la, lb, lc, warm_cfg)

                result = self.tune_layout(
                    M, N, K, la, lb, lc, current_budget, baseline)

                if result:
                    # Cache the row-major result to share with the col-major run
                    if lc == 0:
                        shared_baselines[(la, lb)] = result['raw_config']

                    results[sk][lk] = {
                        "M": M, "N": N, "K": K,
                        "layout": {
                            "A": "row_major" if la == 0 else "col_major",
                            "B": "row_major" if lb == 0 else "col_major",
                            "C": "row_major" if lc == 0 else "col_major"},
                        "config": result['config'],
                        "avg_time_ms": result['time_ms'],
                        "evaluations": result['evaluations'],
                        "memory_used_bytes": result['memory_used_bytes'],
                        "space_coverage_percent": result['space_coverage_percent']
                    }
        return results


# ======================================================================
# I/O helpers
# ======================================================================

def load_existing_json(path):
    if not Path(path).exists():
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
        print(f"Loaded {len(data.get('configurations',[]))} configs from '{path}'")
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
                    "C": "row_major" if lc == 0 else "col_major"},
                "config": {p: int(bl[i]) if isinstance(bl[i], (int, float)) else bl[i]
                           for i, p in enumerate(PARAM_ORDER)},
                "avg_time_ms": None, "evaluations": 0,
                "memory_used_bytes": None, "space_coverage_percent": 0}
    for sk, ld in new.items():
        merged.setdefault(sk, {}).update(ld)
    return merged


def parse_matrix_sizes(ss):
    sizes =[]
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected M,N,K, got '{s}'")
            sys.exit(1)
        sizes.append(tuple(map(int, parts)))
    return sizes


def parse_layouts(ss):
    lm = {'row_major': 0, 'col_major': 1, 'r': 0, 'c': 1}
    layouts =[]
    for s in ss:
        parts = s.split(',')
        if len(parts) != 3:
            print(f"Error: expected A,B,C, got '{s}'")
            sys.exit(1)
        layouts.append(tuple(lm[p.strip().lower()] for p in parts))
    return layouts


def main():
    p = argparse.ArgumentParser(
        description='WMMA kernel tuner (surrogate-assisted EA)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python tune.py
  python tune.py --input gemm_config.json --layouts r,r,r c,c,c
  python tune.py --input gemm_config.json --sizes 4096,4096,4096
  python tune.py --budget 200
  python tune.py --seed 123
  python tune.py --gpu-arch gfx1103
        """)
    p.add_argument('--input', '-i', help='Input JSON with existing configs')
    p.add_argument('--sizes', nargs='*', help='Matrix sizes as M,N,K')
    p.add_argument('--layouts', nargs='*', help='Layouts as A,B,C')
    p.add_argument('--budget', type=int, default=300,
                   help='Eval budget per layout (default: 300)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--gpu-arch', default='gfx1100')
    p.add_argument('--max-memory', type=int, default=65536)
    p.add_argument('--output', default=None,
                   help='Output JSON path (default: gemm_config_<arch>_<typegroup>.json)')
    p.add_argument('--type', default='f16_f16',
                   choices=['f16_f16', 'f32_f16', 'bf16_bf16', 'f32_bf16'],
                   help='Type pair to tune (default: f16_f16)')
    p.add_argument('--overwrite', action='store_true',
                   help='Overwrite existing configs without using them as baselines')
    args = p.parse_args()

    # Derive type group suffix for default output filename
    type_group_suffix = 'f32' if args.type in ('f32_f16', 'f32_bf16') else 'f16'
    if args.output is None:
        args.output = f'gemm_config_{args.gpu_arch}_{type_group_suffix}.json'

    existing = load_existing_json(args.input) if args.input else None

    sizes = parse_matrix_sizes(args.sizes) if args.sizes else[
        (1024, 1024, 1024), (2048, 2048, 2048), (4096, 4096, 4096),
        (8192, 8192, 8192), (4096, 4096, 1024), (8192, 8192, 1024),
        (4096, 2048, 64), (8192, 4096, 128), (4096, 16384, 4096),
        (4096, 4096, 16384), (2048, 5120, 5120), (4096, 5120, 5120),
        (32768, 4096, 4096), (65536, 2048, 2048)]

    layouts = parse_layouts(args.layouts) if args.layouts else[
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
        (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]

    print("WMMA Tuner (surrogate-assisted EA)")
    print(f"  Seed: {args.seed}  GPU: {args.gpu_arch}  "
          f"Budget: {args.budget}  Memory: {args.max_memory}")
    print(f"  Sizes: {len(sizes)}  Layouts: {len(layouts)}")

    tuner = WMMATuner(args.max_memory, args.gpu_arch, args.seed, args.type)
    results = tuner.tune_all(sizes, layouts, args.budget, existing, args.overwrite)
    merged = merge_results(existing, results)

    configs =[]
    for sr in merged.values():
        for r in sr.values():
            configs.append({
                "range": {"M": r["M"], "N": r["N"], "K": r["K"]},
                "layout": r["layout"], "config": r["config"]})

    with open(args.output, "w") as f:
        json.dump({"configurations": configs}, f, indent=4)

    print("\n" + "=" * 80)
    print("TUNING RESULTS")
    print("=" * 80)
    total_evals = 0
    for sk, sr in results.items():
        print(f"\n{sk}:")
        for lk, r in sr.items():
            c = r['config']
            print(f"  {lk}: {c['warps_m']},{c['warps_n']},"
                  f"{c['warp_tile_m']},{c['warp_tile_n']},"
                  f"{c['k_slices']},{c['single_buffer']},{c['swizzle']},{c['bits']}"
                  f" -> {r['avg_time_ms']:.3f}ms "
                  f"({r['evaluations']} evals)")
            total_evals += r['evaluations']
    n = sum(len(d) for d in results.values()) if results else 0
    if n:
        print(f"\nTotal evals: {total_evals}  Avg: {total_evals // n}")
    print(f"Saved to: {args.output}")


if __name__ == "__main__":
    main()
