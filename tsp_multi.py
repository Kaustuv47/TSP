"""
Multi-Objective Traveling Salesman Problem
==========================================
Two parameters per city-pair:
  • distance  (e.g. kilometres)
  • fuel      (e.g. litres consumed)

The combined cost is a weighted sum:
    cost(u, v) = w_dist * distance(u,v) + w_fuel * fuel(u,v)

Step 1 : Feed two flat lists (distances, fuels) of equal length L.
Step 2 : Convert each into a symmetric N×N matrix (same logic as main.py).
Step 3 : Merge into a single combined-cost matrix.
Step 4 : Solve TSP with Brute-Force (N ≤ 8) or Held-Karp DP (N ≤ 20).
Step 5 : Report total distance, total fuel, and combined cost of the tour.

Usage example
-------------
  python3 tsp_multi.py

Or import and call:
  from tsp_multi import solve_tsp_multi
"""

import math
import itertools
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers (same logic as main.py, kept self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _num_cities(flat: list[float]) -> int:
    """Recover N from a flat upper-triangle list of length L = N*(N-1)/2."""
    L = len(flat)
    disc = 1 + 8 * L
    sq = math.isqrt(disc)
    if sq * sq != disc:
        raise ValueError(
            f"Flat list length {L} is not a valid upper-triangle size "
            f"(expected L = N*(N-1)/2 for some integer N)."
        )
    N = (1 + sq) // 2
    if N * (N - 1) // 2 != L:
        raise ValueError(f"Length {L} does not map to any valid N.")
    return N


def _flat_to_matrix(flat: list[float]) -> list[list[float]]:
    """Convert a flat upper-triangle list into a symmetric N×N matrix."""
    N = _num_cities(flat)
    INF = float('inf')
    mat = [[0.0 if i == j else INF for j in range(N)] for i in range(N)]
    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            mat[i][j] = flat[idx]
            mat[j][i] = flat[idx]
            idx += 1
    return mat


def _combined_matrix(
    dist_mat: list[list[float]],
    fuel_mat: list[list[float]],
    w_dist: float,
    w_fuel: float,
) -> list[list[float]]:
    """
    Produce a single cost matrix:
        cost[i][j] = w_dist * dist[i][j] + w_fuel * fuel[i][j]
    """
    N = len(dist_mat)
    return [
        [w_dist * dist_mat[i][j] + w_fuel * fuel_mat[i][j] for j in range(N)]
        for i in range(N)
    ]


# ─────────────────────────────────────────────────────────────────────────────
# Pretty printers
# ─────────────────────────────────────────────────────────────────────────────

def _print_matrix(mat: list[list[float]], title: str) -> None:
    N = len(mat)
    col_w = 9
    sep = "─" * (col_w * (N + 1) + 2)
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)
    print("     " + "".join(f"  C{j:<5}" for j in range(N)))
    for i in range(N):
        row = f"  C{i}  "
        for j in range(N):
            v = mat[i][j]
            if v == float('inf'):
                row += f"{'∞':>{col_w}}"
            elif v == 0:
                row += f"{'0':>{col_w}}"
            else:
                row += f"{v:>{col_w}.2f}"
        print(row)
    print(f"{sep}\n")


def _print_both_matrices(
    dist_mat: list[list[float]],
    fuel_mat: list[list[float]],
    combined: list[list[float]],
    w_dist: float,
    w_fuel: float,
) -> None:
    _print_matrix(dist_mat,  "Distance Matrix (km)")
    _print_matrix(fuel_mat,  "Fuel Matrix (litres)")
    _print_matrix(combined,  f"Combined Cost Matrix  [{w_dist}×dist + {w_fuel}×fuel]")


# ─────────────────────────────────────────────────────────────────────────────
# TSP Solvers (operate on ANY cost matrix)
# ─────────────────────────────────────────────────────────────────────────────

def _brute_force(cost: list[list[float]], start: int = 0) -> tuple[float, list[int]]:
    """Exact brute-force TSP. O(N!)."""
    N = len(cost)
    others = [c for c in range(N) if c != start]
    best, path = float('inf'), []
    for perm in itertools.permutations(others):
        tour = [start] + list(perm) + [start]
        c = sum(cost[tour[i]][tour[i + 1]] for i in range(len(tour) - 1))
        if c < best:
            best, path = c, tour[:]
    return best, path


def _held_karp(cost: list[list[float]], start: int = 0) -> tuple[float, list[int]]:
    """Exact Held-Karp bitmask DP TSP. O(N² · 2ᴺ)."""
    N = len(cost)
    FULL = (1 << N) - 1
    INF = float('inf')
    dp = [[INF] * N for _ in range(1 << N)]
    par = [[-1] * N for _ in range(1 << N)]
    dp[1 << start][start] = 0.0

    for mask in range(1 << N):
        for u in range(N):
            if dp[mask][u] == INF or not (mask >> u & 1):
                continue
            for v in range(N):
                if mask >> v & 1:
                    continue
                nm = mask | (1 << v)
                nc = dp[mask][u] + cost[u][v]
                if nc < dp[nm][v]:
                    dp[nm][v] = nc
                    par[nm][v] = u

    best, last = INF, -1
    for v in range(N):
        if v == start:
            continue
        t = dp[FULL][v] + cost[v][start]
        if t < best:
            best, last = t, v

    # Reconstruct
    path, mask, cur = [], FULL, last
    while cur != -1:
        path.append(cur)
        prev = par[mask][cur]
        mask ^= (1 << cur)
        cur = prev
    path.reverse()
    path.append(start)
    return best, path


# ─────────────────────────────────────────────────────────────────────────────
# Tour statistics on original matrices
# ─────────────────────────────────────────────────────────────────────────────

def _tour_stats(
    path: list[int],
    dist_mat: list[list[float]],
    fuel_mat: list[list[float]],
) -> tuple[float, float]:
    """Return (total_distance, total_fuel) for a tour on the original matrices."""
    total_dist = sum(dist_mat[path[i]][path[i + 1]] for i in range(len(path) - 1))
    total_fuel = sum(fuel_mat[path[i]][path[i + 1]] for i in range(len(path) - 1))
    return total_dist, total_fuel


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def solve_tsp_multi(
    distances: list[float],
    fuels: list[float],
    w_dist: float = 1.0,
    w_fuel: float = 1.0,
    city_names: Optional[list[str]] = None,
    method: str = "auto",
) -> tuple[float, float, float, list[int]]:
    """
    End-to-end multi-objective TSP solver.

    Parameters
    ----------
    distances   : flat upper-triangle list of distances  (length L)
    fuels       : flat upper-triangle list of fuel costs (length L)
    w_dist      : weight for distance in combined cost   (default 1.0)
    w_fuel      : weight for fuel in combined cost       (default 1.0)
    city_names  : optional list of N city label strings
    method      : 'auto' | 'brute' | 'hk'

    Returns
    -------
    (total_distance, total_fuel, combined_cost, path_indices)
    """

    # ── Validate inputs ──────────────────────────────────────────────────────
    if len(distances) != len(fuels):
        raise ValueError(
            f"distances and fuels must have the same length, "
            f"got {len(distances)} vs {len(fuels)}."
        )

    print("=" * 65)
    print("  MULTI-OBJECTIVE TSP  (Distance + Fuel)")
    print("=" * 65)

    # ── Step 1: flat lists → matrices ────────────────────────────────────────
    print(f"\n📥  distances flat list ({len(distances)} values): {distances}")
    print(f"📥  fuels     flat list ({len(fuels)} values):     {fuels}")

    dist_mat = _flat_to_matrix(distances)
    fuel_mat = _flat_to_matrix(fuels)
    N = len(dist_mat)

    if city_names is None:
        city_names = [f"C{i}" for i in range(N)]

    print(f"\n✅  Detected {N} cities → each matrix is {N}×{N}")

    # ── Step 2: combined cost matrix ─────────────────────────────────────────
    print(f"\n⚙️   Weights:  w_dist = {w_dist},  w_fuel = {w_fuel}")
    print(f"    Formula:  cost(i,j) = {w_dist}×dist(i,j) + {w_fuel}×fuel(i,j)")

    combined = _combined_matrix(dist_mat, fuel_mat, w_dist, w_fuel)
    _print_both_matrices(dist_mat, fuel_mat, combined, w_dist, w_fuel)

    # ── Step 3: choose solver ────────────────────────────────────────────────
    if method == "auto":
        chosen = "brute" if N <= 8 else "hk"
    else:
        chosen = method

    algo_name = "Brute-Force (exhaustive)" if chosen == "brute" else "Held-Karp (DP)"
    print(f"🔍  Solver: {algo_name}")

    if chosen == "brute":
        combined_cost, path = _brute_force(combined)
    else:
        combined_cost, path = _held_karp(combined)

    # ── Step 4: compute per-metric totals ────────────────────────────────────
    total_dist, total_fuel = _tour_stats(path, dist_mat, fuel_mat)
    named_path = " → ".join(city_names[c] for c in path)

    print(f"\n{'─' * 65}")
    print(f"  ✨ OPTIMAL TOUR  (minimising combined cost)")
    print(f"{'─' * 65}")
    print(f"  Path            :  {named_path}")
    print(f"  Total Distance  :  {total_dist:.2f} km")
    print(f"  Total Fuel      :  {total_fuel:.2f} L")
    print(f"  Combined Cost   :  {combined_cost:.2f}  "
          f"({w_dist}×{total_dist:.2f} + {w_fuel}×{total_fuel:.2f})")
    print(f"{'─' * 65}\n")

    return total_dist, total_fuel, combined_cost, path


# ─────────────────────────────────────────────────────────────────────────────
# Step-by-step trace utility
# ─────────────────────────────────────────────────────────────────────────────

def explain_conversion(distances: list[float], fuels: list[float],
                       w_dist: float = 1.0, w_fuel: float = 1.0) -> None:
    """
    Print a detailed walkthrough of how the flat lists become matrices
    and how the combined cost is computed for every cell.
    """
    L = len(distances)
    N = _num_cities(distances)

    print("━" * 65)
    print("  STEP-BY-STEP CONVERSION WALKTHROUGH")
    print("━" * 65)
    print(f"""
  distances : {distances}
  fuels     : {fuels}
  Length L  : {L}

  ── Recover N ───────────────────────────────────────────────
  N*(N-1)/2 = L
  N = (1 + √(1 + 8×{L})) / 2
    = (1 + √{1 + 8*L}) / 2
    = (1 + {int(math.sqrt(1 + 8*L))}) / 2
    = {N}

  ── Flat index → (row, col) → matrices ──────────────────────
  idx   dist   fuel   → (i, j)   combined ({w_dist}×d + {w_fuel}×f)
  ───   ────   ────     ──────   ────────────────────────────""")

    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            d = distances[idx]
            f = fuels[idx]
            c = w_dist * d + w_fuel * f
            print(f"  [{idx:>2}]  {d:>6.2f}  {f:>6.2f}   → ({i},{j})  "
                  f"{w_dist}×{d:.2f} + {w_fuel}×{f:.2f} = {c:.2f}")
            idx += 1

    print()


# ─────────────────────────────────────────────────────────────────────────────
# Demo / main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ─────────────────────────────────────────────────────────────────
    # Example 1 – 4 Cities, equal weights
    #
    #  Cities:  A, B, C, D
    #
    #  Distances (km)          Fuel (litres)
    #       A    B    C    D        A    B    C    D
    #  A [  0,  10,  15,  20 ] [ 0,  3,  5,  7 ]
    #  B [ 10,   0,  35,  25 ] [ 3,  0,  9,  6 ]
    #  C [ 15,  35,   0,  30 ] [ 5,  9,  0,  8 ]
    #  D [ 20,  25,  30,   0 ] [ 7,  6,  8,  0 ]
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "━" * 65)
    print("  EXAMPLE 1 – 4 Cities, equal weights (w_dist=1, w_fuel=1)")
    print("━" * 65)

    dist4   = [10, 15, 20, 35, 25, 30]
    fuel4   = [ 3,  5,  7,  9,  6,  8]
    names4  = ["A", "B", "C", "D"]

    solve_tsp_multi(dist4, fuel4, w_dist=1.0, w_fuel=1.0, city_names=names4)

    # ─────────────────────────────────────────────────────────────────
    # Example 2 – 4 Cities, fuel-heavy weights
    #   Prioritise minimising fuel: w_fuel = 3.0, w_dist = 1.0
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "━" * 65)
    print("  EXAMPLE 2 – Same 4 Cities, fuel-heavy weights (w_dist=1, w_fuel=3)")
    print("━" * 65)

    solve_tsp_multi(dist4, fuel4, w_dist=1.0, w_fuel=3.0, city_names=names4)

    # ─────────────────────────────────────────────────────────────────
    # Example 3 – 5 Cities, balanced weights
    # ─────────────────────────────────────────────────────────────────
    print("\n" + "━" * 65)
    print("  EXAMPLE 3 – 5 Cities, balanced weights (w_dist=1, w_fuel=2)")
    print("━" * 65)

    dist5  = [2,  9, 10,  6,
                  4,  8,  7,
                      5,  3,
                          1]
    fuel5  = [1,  4,  2,  3,
                  2,  5,  1,
                      3,  4,
                          2]
    names5 = ["P1", "P2", "P3", "P4", "P5"]

    solve_tsp_multi(dist5, fuel5, w_dist=1.0, w_fuel=2.0, city_names=names5)

    # ─────────────────────────────────────────────────────────────────
    # Step-by-step conversion walkthrough (Example 1)
    # ─────────────────────────────────────────────────────────────────
    explain_conversion(dist4, fuel4, w_dist=1.0, w_fuel=1.0)
