"""
simulate_ticks.py
Synthetic L1 tick generator for top-10 FX universe.
Generates CSV files or yields streaming ticks for detector.

Usage:
    python simulate_ticks.py --out_dir data --seconds 60 --freq 10
"""

import argparse
import os
import numpy as np
import pandas as pd
from itertools import permutations, combinations
import time

RNG = np.random.default_rng(42)

TOP10 = ["USD", "EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD", "CNH", "SEK"]

def generate_base_rates():
    """
    Create a plausible base reference rates matrix (mid rates).
    We'll define mid rates relative to USD.
    """
    # base mid rates vs USD (approx)
    base_vs_usd = {
        "USD": 1.0,
        "EUR": 1.08,
        "JPY": 0.0071,
        "GBP": 1.26,
        "AUD": 0.66,
        "CAD": 0.74,
        "CHF": 1.12,
        "NZD": 0.59,
        "CNH": 0.14,
        "SEK": 0.088
    }
    return base_vs_usd

def all_cross_pairs(top10):
    """Return list of pair tuples (base, quote) for all ordered pairs except same-currency."""
    pairs = []
    for a, b in permutations(top10, 2):
        pairs.append((a, b))
    return pairs

def simulate_ticks(out_dir="data", seconds=60, freq=10, spread_pct=0.00005):
    """
    Simulate L1 ticks for seconds seconds at freq ticks per second.
    Writes a single CSV with columns:
    timestamp, pair, bid, ask
    pair format: BASE/QUOTE e.g. EUR/USD
    """
    os.makedirs(out_dir, exist_ok=True)
    base_vs_usd = generate_base_rates()
    pairs = all_cross_pairs(TOP10)
    n_ticks = int(seconds * freq)
    rows = []
    t0 = int(time.time())
    for t_idx in range(n_ticks):
        ts = t0 + t_idx / freq
        # small mid-rate noise per tick
        for (b, q) in pairs:
            # mid price = (b_vs_usd) / (q_vs_usd)
            mid = base_vs_usd[b] / base_vs_usd[q]
            # random micro noise (lognormal-ish)
            noise = np.exp(RNG.normal(scale=0.0003))
            mid_p = mid * noise
            # spread proportional to mid and spread_pct
            sp = max(1e-8, mid_p * spread_pct * (1 + RNG.normal(scale=0.3)))
            bid = mid_p - sp/2
            ask = mid_p + sp/2
            rows.append({"timestamp": ts, "pair": f"{b}/{q}", "bid": bid, "ask": ask})
    df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, "ticks.csv")
    df.to_csv(out_csv, index=False)
    print(f"[simulate_ticks] Wrote {len(df)} ticks to {out_csv}")
    return out_csv

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", default="data")
    parser.add_argument("--seconds", type=int, default=60, help="Duration of simulation")
    parser.add_argument("--freq", type=int, default=5, help="Ticks per second")
    args = parser.parse_args()
    simulate_ticks(out_dir=args.out_dir, seconds=args.seconds, freq=args.freq)