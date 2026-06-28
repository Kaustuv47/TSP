"""
Traveling Salesman Problem (TSP)
=================================
Input  : A flat list of distances (upper-triangle, row-by-row).
Step 1 : Convert the flat list into a symmetric N×N distance matrix.
Step 2 : Solve TSP with:
          • Brute-Force  – exact, O(N!) – practical for N ≤ 10
          • Held-Karp DP – exact, O(N² 2ᴺ) – practical for N ≤ 20

Usage example
-------------
  python main.py

Or import and call directly:
  from main import flat_to_matrix, tsp_held_karp
"""

import math
import itertools
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# STEP 1 – Convert a flat distance list to a symmetric N×N matrix
# ──────────────────────────────────────────────────────────────────────────────

def num_cities_from_flat(distances: list[float]) -> int:
    """
    Given a flat upper-triangle list (excluding diagonal), recover N.

    For N cities the upper triangle has N*(N-1)/2 entries.
    Solve:  N*(N-1)/2 = L  →  N² - N - 2L = 0
    """
    L = len(distances)
    # Quadratic formula: N = (1 + sqrt(1 + 8L)) / 2
    discriminant = 1 + 8 * L
    sqrt_disc = math.isqrt(discriminant)
    if sqrt_disc * sqrt_disc != discriminant:
        raise ValueError(
            f"Length {L} is not a valid upper-triangle size. "
            f"Expected L = N*(N-1)/2 for some integer N."
        )
    N = (1 + sqrt_disc) // 2
    if N * (N - 1) // 2 != L:
        raise ValueError(
            f"Length {L} does not correspond to an upper-triangle of any N."
        )
    return N


def flat_to_matrix(distances: list[float]) -> list[list[float]]:
    """
    Convert a flat upper-triangle list into a symmetric N×N distance matrix.

    The flat list is assumed to be ordered row-by-row, top-right triangle,
    e.g. for N=4 cities (0,1,2,3):
        index 0 → d(0,1)
        index 1 → d(0,2)
        index 2 → d(0,3)
        index 3 → d(1,2)
        index 4 → d(1,3)
        index 5 → d(2,3)

    Parameters
    ----------
    distances : list of floats, length = N*(N-1)/2

    Returns
    -------
    matrix : N×N list of lists (symmetric, zeros on diagonal)
    """
    N = num_cities_from_flat(distances)
    INF = float('inf')

    # Initialise with zeros on diagonal, INF elsewhere
    matrix = [[0.0 if i == j else INF for j in range(N)] for i in range(N)]

    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            d = distances[idx]
            matrix[i][j] = d
            matrix[j][i] = d      # symmetric
            idx += 1

    return matrix


def print_matrix(matrix: list[list[float]], title: str = "Distance Matrix") -> None:
    """Pretty-print an N×N distance matrix."""
    N = len(matrix)
    col_w = 8

    print(f"\n{'─' * (col_w * (N + 1) + 2)}")
    print(f"  {title}")
    print(f"{'─' * (col_w * (N + 1) + 2)}")

    # Header row
    header = "     " + "".join(f"  C{j:<4}" for j in range(N))
    print(header)

    for i in range(N):
        row = f"  C{i}  "
        for j in range(N):
            val = matrix[i][j]
            if val == float('inf'):
                row += f"{'∞':>{col_w}}"
            elif val == 0:
                row += f"{'0':>{col_w}}"
            else:
                row += f"{val:>{col_w}.1f}"
        print(row)

    print(f"{'─' * (col_w * (N + 1) + 2)}\n")


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2a – Brute-Force TSP  (exact, O(N!), use for N ≤ 10)
# ──────────────────────────────────────────────────────────────────────────────

def tsp_brute_force(
    matrix: list[list[float]],
    start: int = 0
) -> tuple[float, list[int]]:
    """
    Solve TSP by exhaustive permutation search.

    Parameters
    ----------
    matrix : N×N distance matrix
    start  : starting city (default 0)

    Returns
    -------
    (best_cost, best_path)
        best_path includes the return to start at the end,
        e.g. [0, 2, 1, 3, 0]
    """
    N = len(matrix)
    cities = [c for c in range(N) if c != start]

    best_cost = float('inf')
    best_path: list[int] = []

    for perm in itertools.permutations(cities):
        path = [start] + list(perm) + [start]
        cost = sum(matrix[path[i]][path[i + 1]] for i in range(len(path) - 1))
        if cost < best_cost:
            best_cost = cost
            best_path = path[:]

    return best_cost, best_path


# ──────────────────────────────────────────────────────────────────────────────
# STEP 2b – Held-Karp DP TSP  (exact, O(N² 2ᴺ), use for N ≤ 20)
# ──────────────────────────────────────────────────────────────────────────────

def tsp_held_karp(
    matrix: list[list[float]],
    start: int = 0
) -> tuple[float, list[int]]:
    """
    Solve TSP exactly using the Held-Karp dynamic programming algorithm.

    State: dp[visited_bitmask][current_city] = min cost to reach current_city
           having visited exactly the cities in visited_bitmask, starting from
           `start`.

    Parameters
    ----------
    matrix : N×N distance matrix
    start  : starting city (default 0)

    Returns
    -------
    (best_cost, best_path)
        best_path includes the return to start at the end,
        e.g. [0, 2, 1, 3, 0]
    """
    N = len(matrix)
    FULL_MASK = (1 << N) - 1
    INF = float('inf')

    # dp[mask][v] = min cost of a path starting at `start`,
    #               visiting exactly the cities in `mask`, ending at v.
    dp: list[list[float]] = [[INF] * N for _ in range(1 << N)]
    parent: list[list[int]] = [[-1] * N for _ in range(1 << N)]

    # Base case: start at `start`, only `start` visited
    dp[1 << start][start] = 0.0

    # Fill DP table
    for mask in range(1 << N):
        for u in range(N):
            if dp[mask][u] == INF:
                continue
            if not (mask >> u & 1):          # u must be in mask
                continue
            for v in range(N):
                if mask >> v & 1:            # v already visited
                    continue
                new_mask = mask | (1 << v)
                new_cost = dp[mask][u] + matrix[u][v]
                if new_cost < dp[new_mask][v]:
                    dp[new_mask][v] = new_cost
                    parent[new_mask][v] = u

    # Find best last city before returning to start
    best_cost = INF
    last_city = -1
    for v in range(N):
        if v == start:
            continue
        if not (FULL_MASK >> v & 1):
            continue
        total = dp[FULL_MASK][v] + matrix[v][start]
        if total < best_cost:
            best_cost = total
            last_city = v

    # Reconstruct path by tracing parents
    path = []
    mask = FULL_MASK
    cur = last_city
    while cur != -1:
        path.append(cur)
        prev = parent[mask][cur]
        mask ^= (1 << cur)
        cur = prev
    path.reverse()
    path.append(start)   # return to start

    return best_cost, path


# ──────────────────────────────────────────────────────────────────────────────
# Shared utilities
# ──────────────────────────────────────────────────────────────────────────────

def path_to_string(path: list[int], prefix: str = "C") -> str:
    """Format a city path as  C0 → C2 → C1 → C3 → C0"""
    return " → ".join(f"{prefix}{c}" for c in path)


def solve_tsp(
    distances: list[float],
    city_names: Optional[list[str]] = None,
    method: str = "auto",
) -> tuple[float, list[int]]:
    """
    End-to-end TSP solver.

    Parameters
    ----------
    distances   : flat upper-triangle distance list
    city_names  : optional list of city names for display
    method      : 'brute'  → always use brute-force
                  'hk'     → always use Held-Karp
                  'auto'   → brute-force if N≤8, else Held-Karp

    Returns
    -------
    (optimal_cost, optimal_path_indices)
    """
    # ── Step 1: flat list → matrix ──
    print("=" * 60)
    print("  TRAVELING SALESMAN PROBLEM")
    print("=" * 60)

    print(f"\n📥  Input distances (flat list, {len(distances)} values):")
    print(f"    {distances}")

    matrix = flat_to_matrix(distances)
    N = len(matrix)

    if city_names is None:
        city_names = [f"C{i}" for i in range(N)]

    print(f"\n✅  Detected {N} cities → matrix is {N}×{N}")
    print_matrix(matrix, title=f"Distance Matrix ({N}×{N})")

    # ── Step 2: choose solver ──
    if method == "auto":
        chosen = "brute" if N <= 8 else "hk"
    else:
        chosen = method

    algo_name = "Brute-Force (exhaustive)" if chosen == "brute" else "Held-Karp (DP)"
    print(f"🔍  Solver: {algo_name}")

    if chosen == "brute":
        cost, path = tsp_brute_force(matrix)
    else:
        cost, path = tsp_held_karp(matrix)

    # ── Display result ──
    named_path = " → ".join(city_names[c] for c in path)
    print(f"\n{'─' * 60}")
    print(f"  ✨ OPTIMAL TOUR")
    print(f"{'─' * 60}")
    print(f"  Path  :  {named_path}")
    print(f"  Cost  :  {cost:.2f}")
    print(f"{'─' * 60}\n")

    return cost, path


# ──────────────────────────────────────────────────────────────────────────────
# Demo / main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # ────────────────────────────────────────────────────────
    # Example 1 – 4 cities
    #
    #  Cities: A, B, C, D  (indices 0, 1, 2, 3)
    #
    #  Flat upper-triangle order:
    #    d(A,B), d(A,C), d(A,D),
    #            d(B,C), d(B,D),
    #                    d(C,D)
    #
    #  Matrix (symmetric):
    #       A    B    C    D
    #  A [  0,  10,  15,  20 ]
    #  B [ 10,   0,  35,  25 ]
    #  C [ 15,  35,   0,  30 ]
    #  D [ 20,  25,  30,   0 ]
    # ────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("  EXAMPLE 1 – 4 Cities")
    print("━" * 60)

    distances_4 = [10, 15, 20, 35, 25, 30]
    city_names_4 = ["A", "B", "C", "D"]

    cost4, path4 = solve_tsp(distances_4, city_names=city_names_4)

    # ────────────────────────────────────────────────────────
    # Example 2 – 5 cities (10 pairwise distances)
    #
    #  Flat order for N=5:
    #    d(0,1), d(0,2), d(0,3), d(0,4),
    #            d(1,2), d(1,3), d(1,4),
    #                    d(2,3), d(2,4),
    #                            d(3,4)
    # ────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("  EXAMPLE 2 – 5 Cities")
    print("━" * 60)

    distances_5 = [2, 9, 10, 6,
                      4, 8, 7,
                         5, 3,
                            1]
    city_names_5 = ["P1", "P2", "P3", "P4", "P5"]

    cost5, path5 = solve_tsp(distances_5, city_names=city_names_5)

    # ────────────────────────────────────────────────────────
    # Example 3 – 6 cities  (Held-Karp because N > 8? No, still brute for N=6)
    #             Manually force Held-Karp to demonstrate
    # ────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("  EXAMPLE 3 – 6 Cities (forcing Held-Karp solver)")
    print("━" * 60)

    distances_6 = [
        12, 29, 22,  9, 17,
            18, 33, 24, 11,
                10, 31, 25,
                    20, 14,
                        16
    ]
    city_names_6 = ["NY", "LA", "CH", "HO", "PH", "SF"]

    cost6, path6 = solve_tsp(distances_6, city_names=city_names_6, method="hk")

    # ────────────────────────────────────────────────────────
    # STEP-BY-STEP EXPLANATION (printed inline)
    # ────────────────────────────────────────────────────────
    print("\n" + "━" * 60)
    print("  HOW THE CONVERSION WORKS (Step-by-step)")
    print("━" * 60)

    demo = [10, 15, 20, 35, 25, 30]
    N_demo = num_cities_from_flat(demo)
    mat = flat_to_matrix(demo)

    print(f"""
  Flat list   : {demo}
  Length L    : {len(demo)}

  Formula     : N*(N-1)/2 = L
                N = (1 + √(1 + 8L)) / 2
                N = (1 + √(1 + {8*len(demo)})) / 2
                N = (1 + √{1 + 8*len(demo)}) / 2
                N = (1 + {int(math.sqrt(1 + 8*len(demo)))}) / 2
                N = {N_demo}

  Mapping flat index → (row, col):
""")

    idx = 0
    for i in range(N_demo):
        for j in range(i + 1, N_demo):
            print(f"    flat[{idx}] = {demo[idx]:5.1f}  →  matrix[{i}][{j}] = matrix[{j}][{i}]")
            idx += 1

    print()
    print_matrix(mat, title="Reconstructed Matrix")
