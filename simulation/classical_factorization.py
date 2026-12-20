"""
classical_factorization.py

Classical integer-factorization algorithms, used as the baseline against
which the quantum (Shor's algorithm) implementation is compared.

Includes:
    - trial_division(N): O(sqrt(N)) baseline algorithm
    - pollard_rho(N): probabilistic O(N^(1/4))-ish algorithm, the strongest
      "pen and paper" classical algorithm suitable for the small N values
      that a quantum simulator can also handle
    - time_factorization(): wraps either algorithm and returns wall-clock time
"""

import math
import random
import time


def trial_division(N: int):
    """Return (p, q) such that p * q == N, using trial division.

    Complexity: O(sqrt(N)) modular operations.
    """
    if N < 2:
        raise ValueError("N must be >= 2")
    if N % 2 == 0:
        return 2, N // 2
    limit = int(math.isqrt(N)) + 1
    for d in range(3, limit + 1, 2):
        if N % d == 0:
            return d, N // d
    return None  # N is prime


def pollard_rho(N: int, max_restarts: int = 20):
    """Return (p, q) such that p * q == N, using Pollard's rho algorithm.

    Complexity: expected O(N^(1/4)) modular operations, i.e. it scales
    much better than trial division as N grows, and is the standard
    classical competitor to Shor's algorithm in the literature.
    """
    if N < 2:
        raise ValueError("N must be >= 2")
    if N % 2 == 0:
        return 2, N // 2

    def f(x, c, n):
        return (x * x + c) % n

    for _ in range(max_restarts):
        x = random.randint(2, N - 1)
        y = x
        c = random.randint(1, N - 1)
        d = 1
        while d == 1:
            x = f(x, c, N)
            y = f(f(y, c, N), c, N)
            d = math.gcd(abs(x - y), N)
        if d != N:
            return d, N // d
        # d == N means failure this restart; try again with new x, c
    return None  # gave up; caller can fall back to trial division


def trial_division_steps(N: int):
    """Like trial_division, but also counts the modulo tests performed.

    Returns ((p, q) or None, steps).
    """
    steps = 1
    if N % 2 == 0:
        return (2, N // 2), steps
    limit = int(math.isqrt(N)) + 1
    for d in range(3, limit + 1, 2):
        steps += 1
        if N % d == 0:
            return (d, N // d), steps
    return None, steps


def pollard_rho_steps(N: int, rng=None, max_restarts: int = 20):
    """Like pollard_rho, but counts loop iterations (one gcd each).

    Uses its own random generator so it does not disturb global seeding.
    Returns ((p, q) or None, steps).
    """
    rng = rng or random.Random()
    if N % 2 == 0:
        return (2, N // 2), 1
    steps = 0
    for _ in range(max_restarts):
        x = rng.randint(2, N - 1)
        y = x
        c = rng.randint(1, N - 1)
        d = 1
        while d == 1:
            x = (x * x + c) % N
            y = (y * y + c) % N
            y = (y * y + c) % N
            d = math.gcd(abs(x - y), N)
            steps += 1
        if d != N:
            return (d, N // d), steps
    return None, steps


def mean_pollard_rho_steps(N: int, runs: int = 25, seed: int = 0) -> float:
    """Average Pollard-rho iteration count over several random runs."""
    rng = random.Random(seed)
    return sum(pollard_rho_steps(N, rng)[1] for _ in range(runs)) / runs


def time_factorization(algorithm, N: int, **kwargs):
    """Run `algorithm(N, **kwargs)`, returning (result, elapsed_seconds)."""
    start = time.perf_counter()
    result = algorithm(N, **kwargs)
    elapsed = time.perf_counter() - start
    return result, elapsed


if __name__ == "__main__":
    test_values = [15, 21, 33, 35, 51, 55, 91, 143]
    print(f"{'N':>6} | {'trial division':^22} | {'pollard rho':^22}")
    print("-" * 56)
    for N in test_values:
        (td_res, td_t) = time_factorization(trial_division, N)
        (pr_res, pr_t) = time_factorization(pollard_rho, N)
        print(f"{N:>6} | {str(td_res):>12} {td_t*1e6:>7.1f} us | "
              f"{str(pr_res):>12} {pr_t*1e6:>7.1f} us")
