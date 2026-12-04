#!/usr/bin/env python3
"""WMMA config racing tool (AOT amdclang++ .hsaco + persistent Google Benchmark).

Races two configurations against each other with interleaved Google Benchmark runs:
1. File vs File racing: compares two config files and keeps the faster config per cell.
2. Cross-Layout Sanity Check: checks whether row-major C and col-major C configs beat
   each other on the opposite C layout for the same A/B layout.
"""

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from tune import PARAM_ORDER, WMMATuner


def run_head_to_head(tuner, M, N, K, la, lb, lc, cfg1, cfg2, rounds=5):
    """Compiles cfg1 & cfg2 once in parallel, then races them interleaved on the GPU."""
    d1 = cfg1 if isinstance(cfg1, dict) else dict(zip(PARAM_ORDER, cfg1))
    d2 = cfg2 if isinstance(cfg2, dict) else dict(zip(PARAM_ORDER, cfg2))
    tuner._compile_batch([d1, d2], la, lb, lc)

    def bench_one(d):
        status, val = tuner._bench_compiled(d, M, N, K, la, lb, lc)
        if status == "OK" and math.isfinite(val) and val > 0.0:
            return val
        return float('inf')

    wins1 = 0.0
    wins2 = 0.0
    t1_runs = []
    t2_runs = []

    for i in range(rounds):
        if i % 2 == 0:
            t1 = bench_one(d1)
            t2 = bench_one(d2)
        else:
            t2 = bench_one(d2)
            t1 = bench_one(d1)

        if math.isfinite(t1):
            t1_runs.append(t1)
        if math.isfinite(t2):
            t2_runs.append(t2)

        if t1 < t2:
            wins1 += 1.0
        elif t2 < t1:
            wins2 += 1.0
        else:
            wins1 += 0.5
            wins2 += 0.5

    m1 = statistics.median(t1_runs) if t1_runs else float('inf')
    m2 = statistics.median(t2_runs) if t2_runs else float('inf')
    winner = 1 if wins1 >= wins2 else 2
    return winner, wins1, wins2, m1, m2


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
            out.setdefault(sk, {})[lk] = tuple(
                int(c[p]) if isinstance(c[p], (int, float)) else c[p] for p in PARAM_ORDER
            )
        return out
    except Exception as e:
        print(f"Error loading '{path}': {e}")
        return None


def tuple_to_dict(config_tuple):
    return dict(zip(PARAM_ORDER, config_tuple))


def save_json(merged_data, output_path):
    configs = []
    for sk, sr in merged_data.items():
        M, N, K = map(int, sk.split('x'))
        for lk, cfg_tuple in sr.items():
            la, lb, lc = map(int, lk.split('_'))
            configs.append({
                "range": {"M": M, "N": N, "K": K},
                "layout": {
                    "A": "row_major" if la == 0 else "col_major",
                    "B": "row_major" if lb == 0 else "col_major",
                    "C": "row_major" if lc == 0 else "col_major",
                },
                "config": tuple_to_dict(cfg_tuple),
            })
    with open(output_path, "w") as f:
        json.dump({"configurations": configs}, f, indent=4)
    print(f"\nSaved final configurations to {output_path}")


def main():
    p = argparse.ArgumentParser(description='WMMA Config Racing Tool (AOT amdclang++ + Google Benchmark)')
    p.add_argument('--config1', required=True, help='Path to the first config JSON file')
    p.add_argument('--config2', help='Path to the second config JSON file (optional)')
    p.add_argument('--cross-check', action='store_true',
                   help='Race row-major C and col-major C configs against each other for the same A/B layouts')
    p.add_argument('--gpu-arch', default='gfx1100', help='GPU architecture (default: gfx1100)')
    p.add_argument('--repeats', type=int, default=5, help='Number of interleaved rounds (default: 5)')
    p.add_argument('--min-time', type=float, default=0.25, help='Google Benchmark MinTime in seconds (default: 0.25)')
    p.add_argument('--tuner', default='./rocm_wmma_gemm/tuner', help='Path to tuner binary')
    p.add_argument('--cache-dir', default=None, help='Disk cache dir for compiled .hsaco objects')
    p.add_argument('--output', default='gemm_config_raced.json', help='Output JSON file')
    p.add_argument('--type', default='f16_f16',
                   choices=['f16_f16', 'f32_f16', 'bf16_bf16', 'f32_bf16', 'i32_i8', 'i32_u8'],
                   help='Type pair to benchmark (default: f16_f16)')
    args = p.parse_args()

    data1 = load_existing_json(args.config1)
    if not data1:
        print("Failed to load config1. Exiting.")
        sys.exit(1)
    data2 = load_existing_json(args.config2) if args.config2 else None

    final_merged = {sk: dict(layouts) for sk, layouts in data1.items()}
    tuner = WMMATuner(
        gpu_arch=args.gpu_arch,
        type_str=args.type,
        tuner_bin=args.tuner,
        min_time_s=args.min_time,
        cache_dir=args.cache_dir,
        jobs=2,
    )

    try:
        if data2:
            print(f"\n--- Racing {args.config1} vs {args.config2} ---")
            for sk, layouts2 in data2.items():
                if sk not in final_merged:
                    final_merged[sk] = dict(layouts2)
                    continue
                M, N, K = map(int, sk.split('x'))
                for lk, cfg2 in layouts2.items():
                    if lk not in final_merged[sk]:
                        final_merged[sk][lk] = cfg2
                        continue
                    cfg1 = final_merged[sk][lk]
                    if cfg1 == cfg2:
                        continue
                    la, lb, lc = map(int, lk.split('_'))
                    print(f"\n[{sk} | A={la} B={lb} C={lc}] Configurations differ. Racing for {args.repeats} rounds...")
                    winner, wins1, wins2, m1, m2 = run_head_to_head(
                        tuner, M, N, K, la, lb, lc, cfg1, cfg2, args.repeats
                    )
                    if m1 == float('inf') and m2 == float('inf'):
                        print("  Both configs failed!")
                        continue
                    if winner == 1:
                        print(f"  Config 1 Won! (Score: {wins1}-{wins2}) Median: {m1:.3f}ms vs {m2:.3f}ms")
                    else:
                        print(f"  Config 2 Won! (Score: {wins2}-{wins1}) Median: {m2:.3f}ms vs {m1:.3f}ms - Overwriting...")
                        final_merged[sk][lk] = cfg2

        if args.cross_check:
            print("\n--- Cross-Layout Sanity Check (Row vs Col C) ---")
            for sk, layouts in list(final_merged.items()):
                M, N, K = map(int, sk.split('x'))
                la_lb_pairs = sorted({f"{la}_{lb}" for lk in layouts for la, lb, _ in [map(int, lk.split('_'))]})
                for la_lb in la_lb_pairs:
                    lk0, lk1 = f"{la_lb}_0", f"{la_lb}_1"
                    if lk0 in layouts and lk1 in layouts:
                        cfg0, cfg1 = final_merged[sk][lk0], final_merged[sk][lk1]
                        if cfg0 == cfg1:
                            continue
                        la, lb = map(int, la_lb.split('_'))
                        print(f"\n[{sk} | A={la} B={lb}] Configs differ between C=0 and C=1. Cross-racing...")

                        print("  Racing on layout C=0 (Row-Major Output):")
                        winner, wins0, wins1, m0, m1 = run_head_to_head(
                            tuner, M, N, K, la, lb, 0, cfg0, cfg1, args.repeats
                        )
                        if winner == 1:
                            print(f"    Original Row-Major config won (Score: {wins0}-{wins1}) Median: {m0:.3f}ms vs {m1:.3f}ms")
                        else:
                            print(f"    Col-Major config won on Row-Major layout! (Score: {wins1}-{wins0}) Median: {m1:.3f}ms vs {m0:.3f}ms - Updating C=0")
                            final_merged[sk][lk0] = cfg1

                        print("  Racing on layout C=1 (Col-Major Output):")
                        winner, wins0, wins1, m0, m1 = run_head_to_head(
                            tuner, M, N, K, la, lb, 1, cfg0, cfg1, args.repeats
                        )
                        if winner == 2:
                            print(f"    Original Col-Major config won (Score: {wins1}-{wins0}) Median: {m1:.3f}ms vs {m0:.3f}ms")
                        else:
                            print(f"    Row-Major config won on Col-Major layout! (Score: {wins0}-{wins1}) Median: {m0:.3f}ms vs {m1:.3f}ms - Updating C=1")
                            final_merged[sk][lk1] = cfg0
    finally:
        tuner.close()

    save_json(final_merged, args.output)


if __name__ == "__main__":
    main()
