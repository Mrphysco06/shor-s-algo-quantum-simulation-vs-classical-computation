"""
shor_qiskit.py

A from-scratch implementation of Shor's algorithm using Qiskit.

Qiskit's built-in `Shor` class (formerly in `qiskit.algorithms`) was
deprecated in 2022 and removed entirely, so this builds the algorithm
directly from Qiskit's circuit primitives.

The quantum part is *order finding* via quantum phase estimation (QPE):
find the smallest r with a^r mod N == 1. The classical post-processing
(continued fractions, gcd(a^(r/2) +/- 1, N)) is the textbook one.

Two ways of running the QPE are provided (`method=`):

  "semiclassical"  (DEFAULT, fast)
      One-control-qubit ("iterative" / Griffiths-Niu) phase estimation.
      A single control qubit is reused n_count times with mid-circuit
      measurement, reset and classically-controlled phase corrections.
      Needs only 1 + n_target qubits (e.g. 9 qubits for N = 187 instead
      of 24). Gives exactly the same outcome distribution as textbook QPE.
      Requires a Qiskit/Aer version with dynamic-circuit support
      (qiskit >= 1.0, qiskit-aer >= 0.13). If the simulator rejects the
      circuit, the code warns and falls back to "standard".

  "standard"       (textbook, slow for N > ~91)
      n_count counting qubits + n_target target qubits, inverse QFT.
      Simulating it needs a statevector with 2^(n_count + n_target)
      amplitudes, so it is only practical for small N.

Both methods build the controlled modular multiplication directly as one
dense UnitaryGate acting on [control, target...] (no `.control()` call and
no decomposition into basic gates), so Aer applies it natively instead of
Qiskit spending hours synthesizing it into CX gates.

Requires: qiskit, qiskit-aer  (pip install qiskit qiskit-aer)
"""

import multiprocessing as mp
import random
import time
import warnings
from dataclasses import dataclass
from fractions import Fraction
from math import ceil, gcd, log2, pi
from queue import Empty
from typing import Optional, Tuple

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator


# --------------------------------------------------------------------------
# Building blocks
# --------------------------------------------------------------------------

def _controlled_mult_matrix(m: int, N: int, n_target: int) -> np.ndarray:
    """Dense matrix of controlled-(|y> -> |m*y mod N>) on 1 + n_target qubits.

    Qubit order follows Qiskit's little-endian convention for a gate applied
    to qargs [control, t0, t1, ...]: matrix index = control + 2*y, so the
    control is the least-significant bit. For y >= N (unused part of the
    register) the operation is the identity, which keeps the matrix unitary.
    """
    dim = 2 ** n_target
    y = np.arange(dim)
    image = np.where(y < N, (m * y) % N, y)
    M = np.zeros((2 * dim, 2 * dim), dtype=complex)
    M[2 * y, 2 * y] = 1                 # control = 0 -> identity
    M[2 * image + 1, 2 * y + 1] = 1     # control = 1 -> multiply by m mod N
    return M


def controlled_a_pow2j_mod_N(a: int, power: int, N: int, n_target: int) -> UnitaryGate:
    """1-control gate implementing |y> -> |a^power * y mod N>.

    `power` is the exponent (2**j). a^power mod N is computed as an integer
    first, so no huge matrix_power is needed.
    """
    m = pow(a, power, N)
    return UnitaryGate(_controlled_mult_matrix(m, N, n_target),
                       label=f"{a}^{power} mod {N}")


def _inverse_qft(qc: QuantumCircuit, n: int) -> None:
    """Textbook inverse QFT on qubits 0..n-1 (little-endian), in place.

    Written out with swap/cp/h so it does not depend on the QFT class,
    which is deprecated in recent Qiskit releases.
    """
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)
    for j in range(n):
        for m in range(j):
            qc.cp(-pi / 2 ** (j - m), m, j)
        qc.h(j)


# --------------------------------------------------------------------------
# Circuit construction
# --------------------------------------------------------------------------

def build_order_finding_circuit(a: int, N: int, n_count: int, n_target: int) -> QuantumCircuit:
    """STANDARD textbook QPE circuit (n_count + n_target qubits)."""
    qc = QuantumCircuit(n_count + n_target, n_count)
    targets = list(range(n_count, n_count + n_target))

    qc.x(n_count)                       # target register starts in |1>
    for q in range(n_count):
        qc.h(q)

    for j in range(n_count):
        gate = controlled_a_pow2j_mod_N(a, 2 ** j, N, n_target)
        qc.append(gate, [j] + targets)

    _inverse_qft(qc, n_count)
    qc.measure(range(n_count), range(n_count))
    return qc


def build_semiclassical_circuit(a: int, N: int, n_count: int, n_target: int) -> QuantumCircuit:
    """ONE-CONTROL-QUBIT iterative QPE (1 + n_target qubits).

    Round i (i = 0 .. n_count-1) uses exponent 2^(n_count-1-i) and measures
    bit c[i] of the phase estimate, starting with the least-significant bit.
    Before measuring, the phase contributed by already-measured lower bits
    is undone with classically-controlled P gates. The final integer
    sum(c[i] * 2^i) is the same quantity the standard circuit measures.
    """
    qc = QuantumCircuit(1 + n_target, n_count)
    targets = list(range(1, 1 + n_target))

    qc.x(1)                             # target register starts in |1>
    for i in range(n_count):
        k = n_count - 1 - i
        if i > 0:
            qc.reset(0)                 # reuse the control qubit
        qc.h(0)
        qc.append(controlled_a_pow2j_mod_N(a, 2 ** k, N, n_target), [0] + targets)
        for j in range(i):              # feed-forward phase correction
            with qc.if_test((qc.clbits[j], 1)):
                qc.p(-pi / 2 ** (i - j), 0)
        qc.h(0)
        qc.measure(0, i)
    return qc


# --------------------------------------------------------------------------
# Full algorithm (classical pre/post-processing as in the textbook)
# --------------------------------------------------------------------------

@dataclass
class ShorResult:
    N: int
    factors: Optional[Tuple[int, int]]
    a_used: Optional[int]
    attempts: int
    qubits_used: int            # qubits actually simulated
    elapsed_seconds: float
    textbook_qubits: int = 0    # n_count + n_target, what standard QPE needs
    method: str = ""
    timed_out: bool = False
    error: Optional[str] = None


def _qubit_counts(N: int, method: str, n_count: Optional[int] = None):
    n_target = max(1, ceil(log2(N)))
    if n_count is None:
        n_count = 2 * n_target
    textbook = n_count + n_target
    simulated = 1 + n_target if method == "semiclassical" else textbook
    return n_target, n_count, simulated, textbook


def _sample_outcomes(a, N, n_count, n_target, method, simulator, shots):
    """Run the chosen circuit and return {measured_integer: count}."""
    if method == "semiclassical":
        qc = build_semiclassical_circuit(a, N, n_count, n_target)
    else:
        qc = build_order_finding_circuit(a, N, n_count, n_target)
    # optimization_level=0: do NOT let Qiskit try to resynthesize the big
    # unitaries; Aer supports the 'unitary' instruction natively.
    qc_t = transpile(qc, simulator, optimization_level=0)
    counts = simulator.run(qc_t, shots=shots).result().get_counts()
    return {int(bits, 2): c for bits, c in counts.items()}


def _recover_order(a: int, N: int, measured: int, n_count: int,
                   max_multiple: int = 8) -> Optional[int]:
    """Continued-fractions step: turn a measurement into the order r.

    The denominator of measured/2^n_count may be a proper divisor of the
    true order (when gcd(s, r) > 1), so small multiples are tried and the
    result is verified with a^r mod N == 1.
    """
    if measured == 0:
        return None
    r0 = Fraction(measured, 2 ** n_count).limit_denominator(N).denominator
    if r0 == 1:
        return None
    for k in range(1, max_multiple + 1):
        r = r0 * k
        if r < N and pow(a, r, N) == 1:
            return r
    return None


def shor_factor(N: int, max_attempts: int = 20, n_count: Optional[int] = None,
                shots: int = 1, seed: Optional[int] = None,
                method: str = "semiclassical",
                allow_gcd_shortcut: bool = False) -> ShorResult:
    """Attempt to factor N using Shor's algorithm, simulated with Qiskit Aer.

    allow_gcd_shortcut=False (default): a is always drawn coprime to N, so
    every attempt really runs the quantum order-finding circuit. This is
    what a classical-vs-quantum comparison needs.
    allow_gcd_shortcut=True: textbook step 1 -- if the random a happens to
    share a factor with N, return that factor immediately (no circuit run).
    """
    if method not in ("semiclassical", "standard"):
        raise ValueError("method must be 'semiclassical' or 'standard'")
    start = time.perf_counter()
    if seed is not None:
        random.seed(seed)

    n_target, n_count, simulated, textbook = _qubit_counts(N, method, n_count)

    if N % 2 == 0:
        return ShorResult(N, (2, N // 2), None, 0, 0, time.perf_counter() - start,
                          textbook, method)

    simulator = AerSimulator()

    for attempt in range(1, max_attempts + 1):
        a = random.randint(2, N - 1)
        g = gcd(a, N)
        if g > 1:
            if allow_gcd_shortcut:
                # Lucky classical short-circuit: a already shares a factor with N
                return ShorResult(N, (g, N // g), a, attempt, simulated,
                                  time.perf_counter() - start, textbook, method)
            while gcd(a, N) > 1:        # redraw until a is coprime to N
                a = random.randint(2, N - 1)

        try:
            outcomes = _sample_outcomes(a, N, n_count, n_target, method, simulator, shots)
        except Exception as exc:
            if method != "semiclassical":
                raise
            warnings.warn(f"Semi-classical (dynamic) circuit failed on this Qiskit/Aer "
                          f"version ({exc!r}); falling back to the standard circuit.")
            method = "standard"
            simulated = textbook
            outcomes = _sample_outcomes(a, N, n_count, n_target, method, simulator, shots)

        for measured, _ in sorted(outcomes.items(), key=lambda kv: -kv[1]):
            r = _recover_order(a, N, measured, n_count)
            if r is None or r % 2 != 0:
                continue                 # need an even order to proceed
            candidate = pow(a, r // 2, N)
            if candidate == N - 1:
                continue                 # trivial square root, no information
            for guess in (gcd(candidate - 1, N), gcd(candidate + 1, N)):
                if guess not in (1, N) and N % guess == 0:
                    return ShorResult(N, (guess, N // guess), a, attempt, simulated,
                                      time.perf_counter() - start, textbook, method)

    return ShorResult(N, None, None, max_attempts, simulated,
                      time.perf_counter() - start, textbook, method)


# --------------------------------------------------------------------------
# Per-N timeout wrapper (runs the simulation in a child process so it can be
# killed if it takes too long, instead of hanging the whole comparison)
# --------------------------------------------------------------------------

def _worker(queue, N, kwargs):
    try:
        queue.put(("ok", shor_factor(N, **kwargs)))
    except BaseException as exc:  # report any failure back to the parent
        queue.put(("err", repr(exc)))


def shor_factor_with_timeout(N: int, timeout_s: Optional[float] = 300, **kwargs) -> ShorResult:
    """Like shor_factor, but gives up after `timeout_s` seconds.

    timeout_s=None or 0 runs in-process with no limit (handy for debugging).
    On timeout the returned ShorResult has timed_out=True and factors=None.
    """
    if not timeout_s:
        return shor_factor(N, **kwargs)

    method = kwargs.get("method", "semiclassical")
    _, _, simulated, textbook = _qubit_counts(N, method, kwargs.get("n_count"))
    ctx = mp.get_context("spawn")       # works on Windows, macOS and Linux
    queue = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(queue, N, kwargs), daemon=True)
    start = time.perf_counter()
    proc.start()
    try:
        status, payload = queue.get(timeout=timeout_s)
    except Empty:
        proc.terminate()
        proc.join()
        return ShorResult(N, None, None, 0, simulated, time.perf_counter() - start,
                          textbook, method, timed_out=True)
    proc.join()
    if status == "err":
        return ShorResult(N, None, None, 0, simulated, time.perf_counter() - start,
                          textbook, method, error=payload)
    return payload


if __name__ == "__main__":
    for N in [15, 21, 35, 33, 51]:
        res = shor_factor(N, seed=42)
        print(f"N={N:>4}  factors={res.factors}  a={res.a_used}  "
              f"attempts={res.attempts}  qubits={res.qubits_used} "
              f"(textbook {res.textbook_qubits})  method={res.method}  "
              f"time={res.elapsed_seconds*1000:.1f} ms")
