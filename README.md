# 🗺️ Traveling Salesman Problem (TSP) — Python

A clean, dependency-free Python implementation of the **Traveling Salesman Problem** that accepts a single flat list of distances, converts it to a distance matrix, and finds the **optimal tour** using two exact algorithms.

---

## 📋 Table of Contents

1. [Problem Overview](#-problem-overview)
2. [How to Run](#-how-to-run)
3. [Step 1 — Input Format (Flat Distance List)](#-step-1--input-format-flat-distance-list)
4. [Step 2 — Convert Flat List to Distance Matrix](#-step-2--convert-flat-list-to-distance-matrix)
5. [Step 3 — Solve TSP](#-step-3--solve-tsp)
   - [Algorithm A: Brute-Force](#algorithm-a-brute-force)
   - [Algorithm B: Held-Karp Dynamic Programming](#algorithm-b-held-karp-dynamic-programming)
6. [API Reference](#-api-reference)
7. [Examples](#-examples)
8. [Algorithm Comparison](#-algorithm-comparison)
9. [Project Structure](#-project-structure)

---

## 🧩 Problem Overview

The **Traveling Salesman Problem** asks:

> *Given a set of cities and the distance between every pair, what is the shortest possible route that visits every city exactly once and returns to the starting city?*

TSP is **NP-hard** — no known polynomial-time exact algorithm exists for the general case. This project implements two **exact** solutions:

| Solver       | Complexity         | Cities (N) |
|--------------|--------------------|------------|
| Brute-Force  | O(N!)              | ≤ 8        |
| Held-Karp DP | O(N² · 2ᴺ)        | ≤ 20       |

The solver is **auto-selected** based on N, or you can force a specific one.

---

## 🚀 How to Run

**Requirements:** Python 3.10+ (no external packages needed)

```bash
# Clone or navigate to the project directory
cd /path/to/TSP

# Run the demo
python3 main.py
```

---

## 📥 Step 1 — Input Format (Flat Distance List)

Instead of defining a full N×N matrix manually, you provide only the **upper-triangle** distances as a flat list — ordered **row by row**, left to right.

### Why upper-triangle?

A distance matrix is **symmetric** (`d(A,B) == d(B,A)`) and has **zeros on the diagonal** (`d(A,A) == 0`). So you only need to specify the values **above** the diagonal — that's `N*(N-1)/2` values.

### Example — 4 Cities (A, B, C, D)

The full distance matrix looks like:

```
     A    B    C    D
A [  0,  10,  15,  20 ]
B [ 10,   0,  35,  25 ]
C [ 15,  35,   0,  30 ]
D [ 20,  25,  30,   0 ]
```

Reading the upper triangle **row by row**:

```
Row A:  d(A,B)=10,  d(A,C)=15,  d(A,D)=20
Row B:              d(B,C)=35,  d(B,D)=25
Row C:                          d(C,D)=30
```

So the flat list is simply:

```python
distances = [10, 15, 20, 35, 25, 30]
#            AB   AC   AD   BC   BD   CD
```

### Flat List Length by Number of Cities

| Cities (N) | Distances needed (L = N*(N-1)/2) |
|:----------:|:---------------------------------:|
| 3          | 3                                 |
| 4          | 6                                 |
| 5          | 10                                |
| 6          | 15                                |
| 7          | 21                                |
| 10         | 45                                |
| 20         | 190                               |

---

## 🔢 Step 2 — Convert Flat List to Distance Matrix

### 2a. Auto-detect the number of cities

Given the flat list length `L`, the number of cities `N` is recovered by solving:

```
N * (N-1) / 2 = L
→ N² - N - 2L = 0
→ N = (1 + √(1 + 8L)) / 2
```

**Example:**

```
L = 6
N = (1 + √(1 + 48)) / 2
  = (1 + √49) / 2
  = (1 + 7) / 2
  = 4   ✅
```

### 2b. Map flat index → matrix position

Each flat element maps to a symmetric pair of matrix cells:

```
flat[0] = 10  →  matrix[0][1] = matrix[1][0]
flat[1] = 15  →  matrix[0][2] = matrix[2][0]
flat[2] = 20  →  matrix[0][3] = matrix[3][0]
flat[3] = 35  →  matrix[1][2] = matrix[2][1]
flat[4] = 25  →  matrix[1][3] = matrix[3][1]
flat[5] = 30  →  matrix[2][3] = matrix[3][2]
```

### 2c. Code (`flat_to_matrix`)

```python
def flat_to_matrix(distances: list[float]) -> list[list[float]]:
    N = num_cities_from_flat(distances)  # auto-detect city count
    matrix = [[0.0 if i == j else float('inf')
               for j in range(N)] for i in range(N)]
    idx = 0
    for i in range(N):
        for j in range(i + 1, N):
            d = distances[idx]
            matrix[i][j] = d
            matrix[j][i] = d      # symmetric mirror
            idx += 1
    return matrix
```

### 2d. Resulting Matrix

```
     C0    C1    C2    C3
C0 [  0,   10,   15,   20 ]
C1 [ 10,    0,   35,   25 ]
C2 [ 15,   35,    0,   30 ]
C3 [ 20,   25,   30,    0 ]
```

---

## 🔍 Step 3 — Solve TSP

### Algorithm A: Brute-Force

**Complexity:** `O(N!)`
**Best for:** N ≤ 8

#### How it works:

1. Fix the **starting city** (e.g., city 0).
2. Generate **every possible permutation** of the remaining cities.
3. For each permutation, compute the **total tour cost** (including the return leg).
4. Return the permutation with the **minimum cost**.

#### Example trace (4 cities, start = A):

```
Permutation [A, B, C, D, A] → 10 + 35 + 30 + 20 = 95
Permutation [A, B, D, C, A] → 10 + 25 + 30 + 15 = 80  ✅ best
Permutation [A, C, B, D, A] → 15 + 35 + 25 + 20 = 95
Permutation [A, C, D, B, A] → 15 + 30 + 25 + 10 = 80
Permutation [A, D, B, C, A] → 20 + 25 + 35 + 15 = 95
Permutation [A, D, C, B, A] → 20 + 30 + 35 + 10 = 95

Optimal tour:  A → B → D → C → A
Optimal cost:  80
```

#### Code:

```python
def tsp_brute_force(matrix, start=0):
    N = len(matrix)
    cities = [c for c in range(N) if c != start]
    best_cost = float('inf')
    best_path = []
    for perm in itertools.permutations(cities):
        path = [start] + list(perm) + [start]
        cost = sum(matrix[path[i]][path[i+1]] for i in range(len(path)-1))
        if cost < best_cost:
            best_cost = cost
            best_path = path[:]
    return best_cost, best_path
```

---

### Algorithm B: Held-Karp Dynamic Programming

**Complexity:** `O(N² · 2ᴺ)`
**Best for:** N ≤ 20

The Held-Karp algorithm avoids redundant recomputation by using **bitmask DP** to store the minimum cost of reaching each city after visiting an exact subset of cities.

#### Key idea — DP State:

```
dp[mask][v] = minimum cost to travel from city 0,
              visiting exactly the cities in `mask`,
              ending at city v
```

- `mask` is a **bitmask** where bit `i` is set if city `i` has been visited.
- We start with `dp[1 << start][start] = 0`.

#### Step-by-step:

**Step B1 — Initialization:**
```
dp[0001][0] = 0     (only city 0 visited, cost = 0)
all others  = ∞
```

**Step B2 — Transition:**

For each visited set `mask` and each city `u` in `mask`, try extending to a new unvisited city `v`:

```
new_mask = mask | (1 << v)
dp[new_mask][v] = min(dp[new_mask][v],  dp[mask][u] + dist[u][v])
```

**Step B3 — Final answer:**

Once all cities are visited (`mask = 1111...1`), find the cheapest way to return to `start`:

```
best_cost = min over all v:  dp[FULL_MASK][v] + dist[v][start]
```

**Step B4 — Path reconstruction:**

Trace back through a `parent` table (stored alongside `dp`) to recover the actual city sequence.

#### Code skeleton:

```python
def tsp_held_karp(matrix, start=0):
    N = len(matrix)
    FULL_MASK = (1 << N) - 1
    dp      = [[inf] * N for _ in range(1 << N)]
    parent  = [[-1]  * N for _ in range(1 << N)]

    dp[1 << start][start] = 0

    for mask in range(1 << N):
        for u in range(N):
            if dp[mask][u] == inf or not (mask >> u & 1):
                continue
            for v in range(N):
                if mask >> v & 1:
                    continue
                new_mask = mask | (1 << v)
                new_cost = dp[mask][u] + matrix[u][v]
                if new_cost < dp[new_mask][v]:
                    dp[new_mask][v] = new_cost
                    parent[new_mask][v] = u

    # Find best terminal city and reconstruct path
    ...
    return best_cost, path
```

---

## 📚 API Reference

### `flat_to_matrix(distances)`

Converts a flat upper-triangle list into a symmetric N×N matrix.

| Parameter   | Type          | Description                         |
|-------------|---------------|-------------------------------------|
| `distances` | `list[float]` | Flat list of length `N*(N-1)/2`     |

**Returns:** `list[list[float]]` — symmetric N×N matrix

---

### `num_cities_from_flat(distances)`

Detects N from the length of a flat distance list.

| Parameter   | Type          | Description |
|-------------|---------------|-------------|
| `distances` | `list[float]` | Flat list   |

**Returns:** `int` — number of cities N

---

### `tsp_brute_force(matrix, start=0)`

Exact solver via exhaustive permutation search.

| Parameter | Type                | Description         |
|-----------|---------------------|---------------------|
| `matrix`  | `list[list[float]]` | N×N distance matrix |
| `start`   | `int`               | Starting city index |

**Returns:** `(float, list[int])` — (optimal cost, path indices)

---

### `tsp_held_karp(matrix, start=0)`

Exact solver via bitmask dynamic programming.

| Parameter | Type                | Description         |
|-----------|---------------------|---------------------|
| `matrix`  | `list[list[float]]` | N×N distance matrix |
| `start`   | `int`               | Starting city index |

**Returns:** `(float, list[int])` — (optimal cost, path indices)

---

### `solve_tsp(distances, city_names=None, method='auto')`

End-to-end pipeline: flat list → matrix → solve → print results.

| Parameter    | Type          | Description                                    |
|--------------|---------------|------------------------------------------------|
| `distances`  | `list[float]` | Flat distance list                             |
| `city_names` | `list[str]`   | Optional city labels (default: `C0, C1, ...`) |
| `method`     | `str`         | `'auto'`, `'brute'`, or `'hk'`                |

**Returns:** `(float, list[int])` — (optimal cost, path indices)

---

## 💡 Examples

### Minimal usage

```python
from main import solve_tsp

distances = [10, 15, 20, 35, 25, 30]   # 4 cities
cost, path = solve_tsp(distances)
# Output: C0 → C1 → C3 → C2 → C0  |  cost = 80
```

### With custom city names

```python
distances = [10, 15, 20, 35, 25, 30]
cost, path = solve_tsp(distances, city_names=["A", "B", "C", "D"])
# Output: A → B → D → C → A  |  cost = 80
```

### Force Held-Karp solver

```python
distances = [2, 9, 10, 6, 4, 8, 7, 5, 3, 1]  # 5 cities
cost, path = solve_tsp(distances, method="hk")
```

### Use functions directly

```python
from main import flat_to_matrix, tsp_held_karp

distances = [12, 29, 22, 9, 17, 18, 33, 24, 11, 10, 31, 25, 20, 14, 16]
matrix = flat_to_matrix(distances)   # Step 1: convert
cost, path = tsp_held_karp(matrix)   # Step 2: solve
print(f"Cost: {cost}, Path: {path}")
```

---

## ⚖️ Algorithm Comparison

| Property             | Brute-Force           | Held-Karp DP          |
|----------------------|-----------------------|-----------------------|
| **Exact solution**   | ✅ Yes                | ✅ Yes                |
| **Time complexity**  | O(N!)                 | O(N² · 2ᴺ)           |
| **Space complexity** | O(N)                  | O(N · 2ᴺ)            |
| **Practical N**      | ≤ 8–10               | ≤ 18–20              |
| **Auto-selected at** | N ≤ 8                | N > 8                |
| **Path recovery**    | Direct                | Via parent table      |

### Runtime estimates

| N   | Brute-Force (N!)     | Held-Karp (N²·2ᴺ)   |
|-----|----------------------|----------------------|
| 5   | 120 ops              | 800 ops              |
| 8   | 40,320 ops           | 16,384 ops           |
| 10  | 3,628,800 ops        | 102,400 ops          |
| 15  | 1.3 × 10¹² ops      | ~7.4M ops            |
| 20  | 2.4 × 10¹⁸ ops      | ~419M ops            |

---

## 📁 Project Structure

```
TSP/
├── main.py        # Full implementation + demo
└── README.md      # This file
```

### `main.py` layout

```
main.py
│
├── num_cities_from_flat()   — infer N from flat list length
├── flat_to_matrix()         — Step 1: flat list → N×N matrix
├── print_matrix()           — pretty-print a distance matrix
│
├── tsp_brute_force()        — Step 2a: exact O(N!) solver
├── tsp_held_karp()          — Step 2b: exact O(N²·2ᴺ) solver
│
├── path_to_string()         — format path for display
├── solve_tsp()              — end-to-end pipeline
│
└── __main__                 — 3 worked examples + step-by-step trace
```

---

## 📐 Mathematical Summary

**Flat list length:**
$$L = \frac{N(N-1)}{2}$$

**Recover N from L:**
$$N = \frac{1 + \sqrt{1 + 8L}}{2}$$

**TSP objective (minimize total tour cost):**
$$\min \sum_{i=0}^{N-1} d\bigl(\pi(i),\; \pi((i+1) \bmod N)\bigr)$$

**Held-Karp recurrence:**
$$dp[S \cup \{v\}][v] = \min_{u \in S}\bigl(dp[S][u] + d(u,v)\bigr)$$

---

*Built with pure Python 3.10+ — no external dependencies.*
