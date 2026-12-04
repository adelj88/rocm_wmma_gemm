"""Module contract and end-to-end workflow tests for `rocm_wmma_gemm` `tune.py` (CPU-only)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
_SALBO_SRC = os.environ.get("SALBO_SRC")
if _SALBO_SRC and _SALBO_SRC not in sys.path:
    sys.path.insert(0, _SALBO_SRC)

import tune as wmma_tune  # noqa: E402


def _make_stub_tuner_bin(tmp_path: Path) -> str:
    stub = tmp_path / "stub_tuner.py"
    if not stub.exists():
        payload = json.dumps(
            {
                "project_source_dir": str(tmp_path),
                "rmtile_include_dir": str(tmp_path),
                "rocm_include_dir": str(tmp_path),
            }
        )
        stub.write_text(f"#!{sys.executable}\nprint({payload!r})\n", encoding="utf-8")
        stub.chmod(0o755)
    return str(stub)


def _make_tuner(tmp_path: Path, seed: int = 42, batch_size: int = 8) -> wmma_tune.WMMATuner:
    tuner = wmma_tune.WMMATuner(
        tuner_bin=_make_stub_tuner_bin(tmp_path),
        gpu_arch="gfx1151",
        max_shared_memory=65536,
        random_seed=seed,
        batch_size=batch_size,
        jobs=1,
        n_jobs=1,
        cache_dir=str(tmp_path / f"cache_{seed}"),
    )
    tuner._warmup = lambda *args, **kwargs: None  # type: ignore[method-assign]
    return tuner


def _layout_valid(tuner: wmma_tune.WMMATuner, la: int, lb: int, lc: int) -> list[tuple]:
    return [
        c
        for c in tuner.valid_configs
        if tuner._check_constraints(tuner._tuple_to_dict(c), la, lb, lc)
    ]


def _synthetic_wmma_oracle(cfg: dict, rng: np.random.Generator) -> tuple[str, float]:
    wm, wn = int(cfg["warps_m"]), int(cfg["warps_n"])
    wtm, wtn = int(cfg["warp_tile_m"]), int(cfg["warp_tile_n"])
    ks = int(cfg["k_slices"])
    sb = int(cfg["single_buffer"])
    swz = int(cfg["swizzle"])
    bits = int(cfg["bits"])

    if wtm * wtn >= 32 or (ks >= 8 and max(wtm, wtn) >= 6):
        return ("SPILL", float("inf"))
    if sb == 1 and ks == 8 and bits == 128:
        return ("COMPILE_ERR", float("inf"))

    bm = 16 * wm * wtm
    bn = 16 * wn * wtn
    d_global = (np.log2(bm) - 8.0) ** 2 + (np.log2(bn) - 7.0) ** 2 + 0.15 * abs(np.log2(wm / wn) - 1.0)
    d_local = (np.log2(bm) - 6.0) ** 2 + (np.log2(bn) - 6.0) ** 2
    base = min(1.00 + 0.22 * d_global, 1.42 + 0.35 * d_local)
    base += 0.08 * abs(np.log2(max(ks, 1)) - 2.0)
    base += 0.05 if sb == 1 else 0.0
    base += 0.04 if swz != 8 else 0.0
    base += 0.05 if bits != 128 else 0.0
    return ("OK", float(base * (1.0 + 0.015 * rng.normal())))


def test_module_constraints_lds_and_io_roundtrip_with_failures(tmp_path: Path) -> None:
    tuner = _make_tuner(tmp_path)
    for la, lb, lc in [(0, 0, 0), (0, 1, 0), (1, 0, 1), (1, 1, 1)]:
        valid = _layout_valid(tuner, la, lb, lc)
        assert len(valid) > 100
        for raw in valid[:60]:
            d = tuner._tuple_to_dict(raw)
            assert tuner._check_constraints(d, la, lb, lc)
            lds = tuner._calc_lds(
                d["warps_m"], d["warps_n"], d["warp_tile_m"], d["warp_tile_n"], d["k_slices"], la, lb
            )
            mem = (1 if d["single_buffer"] else 2) * lds * 2
            assert 0 < mem <= tuner.max_shared_memory

    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        (tmp_path / "scratch_gfx1151_f16_f16.json").write_text("[[[1,1,1,1,1,1,1,1], [0,0,0]]]")
        t2 = _make_tuner(tmp_path)
        assert not any(t2._layout_infeasible.values())
    finally:
        os.chdir(old_cwd)


def test_workflow_from_scratch_3seed_convergence(tmp_path: Path) -> None:
    times = []
    for seed in (0, 7, 42):
        tuner = _make_tuner(tmp_path, seed=seed, batch_size=8)
        rng = np.random.default_rng(1000 + seed)
        tuner._compile_batch = lambda cfgs, *a, **kw: len(cfgs)  # type: ignore[method-assign]
        tuner._bench_compiled = lambda cfg, *a, **kw: _synthetic_wmma_oracle(cfg, rng)  # type: ignore[method-assign]
        res = tuner.tune_layout(2048, 2048, 2048, 0, 1, 0, max_evaluations=120)
        assert res is not None and res["time_ms"] < 1.25
        times.append(res["time_ms"])
    assert max(times) - min(times) < 0.25


def test_workflow_input_warm_start_escapes_mediocre_basin(tmp_path: Path) -> None:
    tuner = _make_tuner(tmp_path, seed=42, batch_size=8)
    rng = np.random.default_rng(2042)
    tuner._compile_batch = lambda cfgs, *a, **kw: len(cfgs)  # type: ignore[method-assign]
    tuner._bench_compiled = lambda cfg, *a, **kw: _synthetic_wmma_oracle(cfg, rng)  # type: ignore[method-assign]
    mediocre = {
        "warps_m": 2, "warps_n": 2, "warp_tile_m": 2, "warp_tile_n": 2,
        "k_slices": 2, "single_buffer": 1, "swizzle": 4, "bits": 64,
    }
    res = tuner.tune_layout(2048, 2048, 2048, 0, 1, 0, max_evaluations=120, existing_baseline=mediocre)
    assert res is not None and res["time_ms"] < 1.25


def test_workflow_tune_all_multi_shape_reuses_compiled_cache_and_seeds(tmp_path: Path) -> None:
    tuner = _make_tuner(tmp_path, seed=7, batch_size=8)
    rng = np.random.default_rng(3007)
    tuner._compile_batch = lambda cfgs, *a, **kw: len(cfgs)  # type: ignore[method-assign]
    tuner._bench_compiled = lambda cfg, *a, **kw: _synthetic_wmma_oracle(cfg, rng)  # type: ignore[method-assign]
    results = tuner.tune_all([(1024, 1024, 1024), (2048, 2048, 2048)], [(0, 1, 0)], max_evaluations=60)
    assert "1024x1024x1024" in results and "2048x2048x2048" in results
    assert results["2048x2048x2048"]["0_1_0"]["avg_time_ms"] < 1.35
