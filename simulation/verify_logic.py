"""
Standalone NumPy verification of the QPE/order-finding logic in
shor_qiskit.py, WITHOUT depending on qiskit (since qiskit can't be
installed in this offline sandbox). This exactly replicates the state
evolution qiskit would perform, to validate correctness before handing
the qiskit version to the user.
"""
import numpy as np
from math import gcd, ceil, log2
from fractions import Fraction
import random

def mod_mult_permutation(a, N, n_target):
    dim = 2 ** n_target
    perm = np.zeros((dim, dim))
    for y in range(dim):
        if y < N:
            perm[(a * y) % N, y] = 1
        else:
            perm[y, y] = 1
    return perm

def qft_matrix(n):
    dim = 2 ** n
    omega = np.exp(2j * np.pi / dim)
    return np.array([[omega**(j*k) for k in range(dim)] for j in range(dim)]) / np.sqrt(dim)

def simulate_order_finding(a, N, n_count, n_target, seed=None):
    if seed is not None:
        np.random.seed(seed)
    dim_count = 2 ** n_count
    dim_target = 2 ** n_target
    # initial state: counting register |0...0>, target register |1>
    state = np.zeros(dim_count * dim_target, dtype=complex)
    state[0 * dim_target + 1] = 1.0

    # Hadamards on counting register -> uniform superposition over counting reg
    # (apply as a dim_count x dim_count matrix acting on the counting index only,
    # never materializing the full kron with the target register's identity)
    H = (1/np.sqrt(2)) * np.array([[1,1],[1,-1]])
    Hn = np.array([[1.0]])
    for _ in range(n_count):
        Hn = np.kron(Hn, H)
    state = state.reshape(dim_count, dim_target)
    state = Hn @ state
    state = state.reshape(dim_count * dim_target)

    # controlled-U^(2^j) for each counting qubit j (j=0 is most significant here,
    # matching qiskit's little-endian qubit ordering where qubit index 0 is q0)
    base = mod_mult_permutation(a, N, n_target)
    state = state.reshape(dim_count, dim_target)
    for j in range(n_count):
        power = 2 ** j
        U = np.linalg.matrix_power(base, power)
        # qubit j controls application of U to the target register,
        # for all counting-register basis states where bit j is 1
        new_state = state.copy()
        for c in range(dim_count):
            bit = (c >> j) & 1
            if bit == 1:
                new_state[c] = U @ state[c]
        state = new_state
    state = state.reshape(dim_count * dim_target)

    # inverse QFT on counting register (again, act on the counting index only)
    QFTinv = np.conj(qft_matrix(n_count)).T
    state = state.reshape(dim_count, dim_target)
    state = QFTinv @ state
    state = state.reshape(dim_count * dim_target)

    probs = np.abs(state) ** 2
    probs = probs.reshape(dim_count, dim_target).sum(axis=1)  # marginal over target reg
    return probs

def shor_test(N, trials=10, seed=0):
    rng = random.Random(seed)
    n_target = max(1, ceil(log2(N)))
    n_count = 2 * n_target
    for attempt in range(trials):
        a = rng.randint(2, N-1)
        g = gcd(a, N)
        if g > 1:
            return (g, N//g), a, "classical shortcut"
        probs = simulate_order_finding(a, N, n_count, n_target)
        # pick the most probable measurement outcome
        measured = int(np.argmax(probs))
        if measured == 0:
            continue
        phase = measured / (2**n_count)
        frac = Fraction(phase).limit_denominator(N)
        r = frac.denominator
        if r % 2 != 0:
            continue
        cand = pow(a, r//2, N)
        if cand == N - 1:
            continue
        for guess in (gcd(cand-1, N), gcd(cand+1, N)):
            if guess not in (1, N) and N % guess == 0:
                return (guess, N//guess), a, f"r={r}"
    return None, None, "failed"

for N in [15, 21, 33, 35, 51]:
    result = shor_test(N)
    print(f"N={N:>4}  result={result}")

print("\n--- Direct order-finding checks (forcing coprime a, bypassing shortcut) ---")
test_cases = [(15, 7), (15, 2), (15, 11), (21, 2), (21, 4), (35, 3), (33, 2)]
for N, a in test_cases:
    n_target = max(1, ceil(log2(N)))
    n_count = 2 * n_target
    probs = simulate_order_finding(a, N, n_count, n_target)
    measured = int(np.argmax(probs))
    phase = measured / (2**n_count)
    frac = Fraction(phase).limit_denominator(N)
    r_estimated = frac.denominator
    # true order by brute force
    true_r = 1
    val = a % N
    while val != 1:
        val = (val * a) % N
        true_r += 1
    match = "OK" if r_estimated == true_r or true_r % r_estimated == 0 else "MISMATCH"
    print(f"N={N:>3} a={a:>2}  true_order={true_r:>2}  qpe_estimate={r_estimated:>2}  [{match}]  top_prob={probs[measured]:.3f}")
