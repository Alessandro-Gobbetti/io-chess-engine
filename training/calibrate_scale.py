#!/usr/bin/env python3
"""
@file calibrate_scale.py
@brief Empirically fit the logistic eval scale K (eval_scale) on a .binpack file.

Minimizes binary cross-entropy between sigmoid(score_cp / K) and actual game
outcome y = (result + 1) / 2 on non-searchtree positions (ply < 9000), and prints
the exact matching WDLConverter::WDL_SCALE constant for the C++ engine.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from binpack_dataset import BinpackBatchLoader, BinpackSource


def _bce_and_brier(scores: np.ndarray, y: np.ndarray, k: float) -> tuple[float, float]:
    z = np.clip(scores / k, -40.0, 40.0)
    s = 1.0 / (1.0 + np.exp(-z))
    s_c = np.clip(s, 1e-7, 1.0 - 1e-7)
    bce = float(-(y * np.log(s_c) + (1.0 - y) * np.log(1.0 - s_c)).mean())
    brier = float(((s - y) ** 2).mean())
    return bce, brier


def fit_eval_scale(scores: np.ndarray, y: np.ndarray, lo: float = 100.0, hi: float = 800.0) -> tuple[float, float, float]:
    # Golden-section search on strictly unimodal 1D BCE(K).
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - phi * (b - a)
    d = a + phi * (b - a)
    fc, _ = _bce_and_brier(scores, y, c)
    fd, _ = _bce_and_brier(scores, y, d)
    for _ in range(40):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - phi * (b - a)
            fc, _ = _bce_and_brier(scores, y, c)
        else:
            a, c, fc = c, d, fd
            d = a + phi * (b - a)
            fd, _ = _bce_and_brier(scores, y, d)
    best_k = 0.5 * (a + b)
    bce, brier = _bce_and_brier(scores, y, best_k)
    return best_k, bce, brier


def main() -> None:
    ap = argparse.ArgumentParser(description="Calibrate eval_scale K on test80 .binpack")
    ap.add_argument("binpack", nargs="+", help="One or more test80 .binpack files")
    ap.add_argument("--max-positions", type=int, default=2_000_000)
    ap.add_argument("--batch-size", type=int, default=16384)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--min-ply", type=int, default=16)
    ap.add_argument("--max-abs-score", type=int, default=3000)
    args = ap.parse_args()

    loader = BinpackBatchLoader(
        sources=[BinpackSource(files=args.binpack, weight=1.0, source_id=0)],
        batch_size=args.batch_size,
        shuffle_buffer_size=min(200_000, args.max_positions),
        num_threads=args.threads,
        min_ply=args.min_ply,
        max_abs_score=args.max_abs_score,
        quiet_only=True,
        skip_in_check=True,
        random_skip_prob=0.5,
        val_mod=0,
        loop=False,
        prefetch=1,
    )

    scores_list = []
    y_list = []
    total = 0
    try:
        while total < args.max_positions:
            b = loader.next_batch()
            if b is None:
                break
            mask = b["is_score_only"].numpy() == 0
            if not mask.any():
                continue
            sc = b["score_cp"].numpy()[mask].astype(np.float64)
            res = b["result"].numpy()[mask].astype(np.float64)
            y = 0.5 * (res + 1.0)
            scores_list.append(sc)
            y_list.append(y)
            total += sc.shape[0]
    finally:
        loader.close()

    if total == 0:
        raise SystemExit("No eligible test80 positions (ply < 9000) found.")

    scores = np.concatenate(scores_list)[: args.max_positions]
    y = np.concatenate(y_list)[: args.max_positions]
    best_k, bce, brier = fit_eval_scale(scores, y)
    print(f"Samples used:       {scores.shape[0]:,}")
    print(f"Optimal eval_scale: K = {best_k:.2f} cp")
    print(f"BCE loss:           {bce:.6f}")
    print(f"Brier score:        {brier:.6f}")
    print(f"C++ WDL_SCALE:      {best_k:.6f}f  (1 / {1.0 / best_k:.8f})")
    print(f"Mean |score|:       {np.abs(scores).mean():.1f} cp")
    print(f"Result W/D/L rates: {(y == 1.0).mean():.3f} / {(y == 0.5).mean():.3f} / {(y == 0.0).mean():.3f}")


if __name__ == "__main__":
    main()
