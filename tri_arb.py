"""
tri_arb.py
Streaming triangular-arbitrage detector + profiler + execution simulator.

Main features:
- Loads tick CSV or accepts streaming ticks (generator)
- Maintains L1 book dict: {pair: (bid, ask)}
- Detects 3-currency cycles (A->B->C->A) and computes net arbitrage profit after costs
- Two detection modes: naive (nested loops) and vectorized (numpy over adjacency matrix)
- Execution simulator that accounts for spreads, slippage and transaction fees
- Simple profiling decorator

Usage example:
    python tri_arb.py --ticks data/ticks.csv --mode vectorized --profile
"""

import argparse
import time
import itertools
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, Tuple, List
import pickle
import sys
import math

# ---------- Configurable parameters ----------
TRANSACTION_FEE_PCT = 0.00005   # 0.005% per trade (example)
SLIPPAGE_PCT = 0.0001           # 0.01% slippage
MIN_PROFIT_PCT = 0.0002         # minimum gross cycle profit to consider (0.02%)
# --------------------------------------------

TOP10 = ["USD", "EUR", "JPY", "GBP", "AUD", "CAD", "CHF", "NZD", "CNH", "SEK"]

def timestamp():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())

def profile(func):
    """Simple profiler decorator (prints elapsed time)."""
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        res = func(*args, **kwargs)
        t1 = time.perf_counter()
        print(f"[profile] {func.__name__} took {(t1-t0):.6f}s")
        return res
    return wrapper

class L1Book:
    """
    Maintain L1 book for many currency pairs.
    book is mapping pair_str -> (bid, ask)
    pair_str like 'EUR/USD'
    """
    def __init__(self):
        self.book: Dict[str, Tuple[float,float]] = {}

    def update(self, pair: str, bid: float, ask: float):
        self.book[pair] = (bid, ask)

    def get_rate(self, base: str, quote: str) -> Tuple[float, float]:
        """Return bid, ask for base/quote pair. If not present, try inverted (quote/base)."""
        pair = f"{base}/{quote}"
        if pair in self.book:
            return self.book[pair]
        inv = f"{quote}/{base}"
        if inv in self.book:
            bid_inv, ask_inv = self.book[inv]
            # invert: bid(base/quote) = 1/ask_inv, ask = 1/bid_inv
            return (1.0/ask_inv, 1.0/bid_inv)
        raise KeyError(f"Pair {pair} not found in book")

    def available_pairs(self):
        return list(self.book.keys())

def compute_cycle_profit(book: L1Book, cycle: Tuple[str,str,str]) -> float:
    """
    Given cycle of currencies (A,B,C) compute gross cycle multiplier using
    conservative execution prices: sell at bid, buy at ask.
    We'll start with 1 unit of A, convert A->B (use A/B bid if selling A),
    then B->C, then C->A. Return net multiplier - 1 (profit pct).
    """
    A, B, C = cycle
    try:
        # A -> B : if you sell A to buy B, you hit the ask of A/B (you buy B using A), but we want conservative:
        # Actually to go from A to B keeping base currency semantics:
        # If we convert A -> B using pair A/B, to buy B you pay ask(A/B) units of A per 1 B -> so B_received = amount_A / ask(A/B)
        bidAB, askAB = book.get_rate(A,B)
        bidBC, askBC = book.get_rate(B,C)
        bidCA, askCA = book.get_rate(C,A)
    except KeyError:
        return -math.inf

    amount_A = 1.0
    # A -> B: buy B with A at askAB
    B_received = amount_A / askAB
    # B -> C: buy C with B at askBC
    C_received = B_received / askBC
    # C -> A: sell C for A at bidCA (receive A)
    A_final = C_received * bidCA

    # apply friction: transaction fees and slippage approximated multiplicatively per trade
    friction = (1 - TRANSACTION_FEE_PCT - SLIPPAGE_PCT) ** 3  # 3 trades
    A_final_after = A_final * friction
    profit_pct = (A_final_after / amount_A) - 1.0
    return profit_pct

def find_cycles_naive(book: L1Book, currencies: List[str], min_profit=MIN_PROFIT_PCT):
    """Naive triple loop cycle detection."""
    found = []
    for A, B, C in itertools.permutations(currencies, 3):
        if A == B or B == C or A == C:
            continue
        profit = compute_cycle_profit(book, (A,B,C))
        if profit > min_profit:
            found.append({"cycle": (A,B,C), "profit": profit})
    return found

def build_adj_matrix(book: L1Book, currencies: List[str]):
    """
    Build adjacency matrices for bid and ask prices as NxN matrices where
    price_matrix[i,j] is the rate base_i/quote_j (mid conservative: use mid)
    For vectorized detection we will use ask matrices for conversions.
    """
    idx = {c:i for i,c in enumerate(currencies)}
    n = len(currencies)
    bid_mat = np.full((n,n), np.nan)
    ask_mat = np.full((n,n), np.nan)
    for i, a in enumerate(currencies):
        for j, b in enumerate(currencies):
            if a == b:
                bid_mat[i,j] = 1.0
                ask_mat[i,j] = 1.0
                continue
            try:
                bid, ask = book.get_rate(a,b)
                bid_mat[i,j] = bid
                ask_mat[i,j] = ask
            except KeyError:
                bid_mat[i,j] = np.nan
                ask_mat[i,j] = np.nan
    return bid_mat, ask_mat, idx

@profile
def find_cycles_vectorized(book: L1Book, currencies: List[str], min_profit=MIN_PROFIT_PCT):
    """
    Vectorized detection: compute cycle products A->B->C->A using ask/bid matrices.
    For conversion we used ask prices when buying, bid when selling, but for simplicity
    we'll conservatively use ask for both buys and bid for sells via elementwise ops.
    """
    bid_mat, ask_mat, idx = build_adj_matrix(book, currencies)
    n = len(currencies)
    results = []
    # We'll compute via loops over first currency A and vector multiply for B,C
    # This keeps complexity O(n^2) instead of O(n^3) heavy math; still we will enumerate pairs
    for i in range(n):
        # A->B uses ask_mat[i, :] (cost in A per 1 unit of B)
        ask_AB = ask_mat[i, :]  # shape (n,)
        # B->C uses ask_mat (we need ask BC for each B->C)
        # C->A uses bid_mat[:, i] as bid for C/A
        bid_CA = bid_mat[:, i]  # shape (n,)
        # For B and C loop vectorized: compute for all B and C combinations via outer operations
        # B_received = 1 / ask_AB[b]
        # C_received = B_received / ask_BC[b,c] => 1 / (ask_AB[b] * ask_BC[b,c])
        # A_final = C_received * bid_CA[c] => bid_CA[c] / (ask_AB[b] * ask_BC[b,c])
        # We'll compute matrix of shape (n,n) for b,c
        # Skip invalid indices where ask_AB or ask_BC are nan
        valid_b = ~np.isnan(ask_AB)
        if not np.any(valid_b):
            continue
        ask_AB_valid = ask_AB[valid_b]  # subset of b indices
        b_indices = np.where(valid_b)[0]
        # ask_BC_sub is ask_mat[b_indices, :] shape (nb, n)
        ask_BC_sub = ask_mat[b_indices, :]
        # compute denominator ask_AB * ask_BC for each b,c
        denom = (ask_AB_valid[:, None] * ask_BC_sub)  # shape (nb, n)
        # A_final matrix for those b,c:
        # handle divide by nan or zeros
        with np.errstate(invalid='ignore', divide='ignore'):
            A_final = (bid_CA[None, :] / denom)  # shape (nb, n)
        # apply friction factor
        friction = (1 - TRANSACTION_FEE_PCT - SLIPPAGE_PCT) ** 3
        A_final_after = A_final * friction
        profit_matrix = A_final_after - 1.0  # since start with 1 A
        # Extract positive profits above min_profit
        nb = profit_matrix.shape[0]
        for ib in range(nb):
            for c in range(n):
                prof = profit_matrix[ib, c]
                if np.isfinite(prof) and prof > min_profit:
                    B = currencies[b_indices[ib]]
                    C = currencies[c]
                    A = currencies[i]
                    results.append({"cycle": (A, B, C), "profit": float(prof)})
    return results

class ExecutionSimulator:
    """
    Simulate execution for a detected cycle.
    This is a simplistic size-agnostic simulator: it checks prices and returns
    executed PnL assuming given starting amount and immediate fills at displayed price.
    For more realism, add liquidity / order book depth and partial fills.
    """
    def __init__(self, book: L1Book, starting_amount=100000.0):
        self.book = book
        self.start = starting_amount

    def simulate(self, cycle: Tuple[str,str,str]) -> dict:
        A,B,C = cycle
        try:
            bidAB, askAB = self.book.get_rate(A,B)
            bidBC, askBC = self.book.get_rate(B,C)
            bidCA, askCA = self.book.get_rate(C,A)
        except KeyError:
            return {"executed": False, "reason": "missing_pair"}

        amt = self.start
        # A -> B: buy B using A at askAB => B = amt / askAB
        B_amt = amt / askAB
        # B -> C
        C_amt = B_amt / askBC
        # C -> A: sell C at bidCA
        A_final = C_amt * bidCA
        # friction
        friction = (1 - TRANSACTION_FEE_PCT - SLIPPAGE_PCT) ** 3
        A_final_after = A_final * friction
        pnl = A_final_after - amt
        return {"executed": True, "start": amt, "end": A_final_after, "pnl": pnl, "pnl_pct": pnl/amt}

def stream_ticks_from_csv(csv_path):
    """Simple generator yielding ticks sorted by timestamp."""
    df = pd.read_csv(csv_path)
    df_sorted = df.sort_values("timestamp")
    for _, row in df_sorted.iterrows():
        yield {"timestamp": row["timestamp"], "pair": row["pair"], "bid": row["bid"], "ask": row["ask"]}

def main(args):
    book = L1Book()
    currencies = TOP10  # could be subset
    ticks = stream_ticks_from_csv(args.ticks)
    found_log = []
    sim = ExecutionSimulator(book)

    # choose detection function
    detect_fn = find_cycles_vectorized if args.mode == "vectorized" else find_cycles_naive

    last_profile = {"count":0, "t":time.perf_counter()}
    for i, tick in enumerate(ticks):
        book.update(tick["pair"], tick["bid"], tick["ask"])

        # run detection periodically to emulate a streaming detector (every N ticks)
        if i % args.interval == 0:
            results = detect_fn(book, currencies, min_profit=args.min_profit)
            # optionally sort by profit desc
            results_sorted = sorted(results, key=lambda x: -x["profit"])[:args.top_k]
            for r in results_sorted:
                cycle = r["cycle"]
                profit = r["profit"]
                exec_res = sim.simulate(cycle)
                entry = {
                    "timestamp": tick["timestamp"],
                    "cycle": cycle,
                    "profit_est": profit,
                    "exec_sim": exec_res
                }
                found_log.append(entry)
                print(f"[{timestamp()}] Detected {cycle} est_profit={profit:.6f} sim_pnl_pct={exec_res.get('pnl_pct')}")
        # profiling/early stop
        if args.max_events and i > args.max_events:
            break

    # Save results
    out = {"found": found_log}
    with open(args.outfile, "wb") as f:
        pickle.dump(out, f)
    print(f"[main] Detection finished, saved {len(found_log)} events to {args.outfile}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticks", required=True, help="CSV ticks produced by simulate_ticks.py")
    parser.add_argument("--mode", choices=["naive", "vectorized"], default="vectorized")
    parser.add_argument("--interval", type=int, default=50, help="Run detector every N ticks")
    parser.add_argument("--min_profit", type=float, default=MIN_PROFIT_PCT)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_events", type=int, default=None)
    parser.add_argument("--outfile", default="tri_arb_results.pkl")
    args = parser.parse_args()
    main(args)