# RSA-relevant factorization: classical vs. Shor's algorithm (Qiskit)

## Setup

```bash
pip install qiskit qiskit-aer
```

The default (fast) mode uses dynamic circuits (mid-circuit measurement,
reset, `if_test`), so use qiskit >= 1.0 and qiskit-aer >= 0.13. If your
Aer is older, the code warns and falls back to the standard circuit.

## Files

- `classical_factorization.py` - trial division (O(sqrt N)) and Pollard's rho (~O(N^1/4)).
- `shor_qiskit.py` - Shor's algorithm (order finding by quantum phase estimation) on `AerSimulator`.
- `compare_and_report.py` - runs both on the same numbers, prints a table, writes a CSV.
- `repeat_runs.py` - repeats Shor with many seeds: success rate per attempt, time per attempt, time growth per bit, plot.
- `scaling_report.py` - steps-vs-qubits scaling table, CSV and plot (pure Python, no Qiskit needed).
- `verify_logic.py` - Qiskit-free NumPy check of the textbook QPE math.

## Run it

```bash
python shor_qiskit.py                      # quick smoke test first (a few seconds)
python compare_and_report.py               # default list, 300 s limit per N
python compare_and_report.py --values 15 21 35 91 --timeout 120
python compare_and_report.py --method standard --values 15 21 33   # textbook circuit
python compare_and_report.py --timeout 0   # no time limit
```

The CSV is rewritten after every N, so Ctrl+C never loses finished rows.

## What changed (why the old version ran for hours)

1. **No more `gate.control(1)` + default `transpile`.** The controlled
   modular multiplication is now one dense `UnitaryGate` on
   `[control, target...]`, and `transpile(..., optimization_level=0)` keeps
   it as a single native Aer instruction. Before, Qiskit tried to
   decompose 6-9 qubit unitaries into CX gates (tens of thousands of gates
   each, 16 times per attempt).
2. **Semi-classical (one-control-qubit) phase estimation is the default.**
   `1 + n_target` qubits instead of `3 * n_target` (N=187: 9 instead of 24).
   Same outcome distribution as textbook QPE. `--method standard` still
   runs the textbook version.
3. **Per-N timeout** (`--timeout`). The simulation runs in a child
   process that is killed on timeout; the row shows `TIMEOUT`.
4. **Progress + incremental CSV**, so you can see what is running.
5. **Quantum circuit is always run.** `a` is drawn coprime to N, so the
   gcd shortcut can no longer skip the simulation (`--allow-shortcut`
   restores it). `attempts` now counts real circuit runs.
6. Smaller robustness fixes: a^(2^j) mod N is computed as an integer (no
   `matrix_power`), the inverse QFT is written out with `h`/`cp`/`swap`
   (the `QFT` class is deprecated in new Qiskit), and order recovery tries
   small multiples of the continued-fraction denominator and verifies
   a^r = 1 mod N, so fewer attempts are wasted.

## The comparison that matters: `scaling_report.py`

```bash
python scaling_report.py        # writes scaling_comparison.csv and scaling_plot.png
```

It uses balanced semiprimes (p ~ q, like RSA moduli). Classical step counts
(trial division modulo tests, Pollard-rho iterations) are MEASURED up to 44
bits and extrapolated by formula to 2048 bits, with a heuristic GNFS
estimate (the best known classical method). Shor's side is qubits (3n for
this implementation) and the n^3 gate-count scale. Two honest caveats:
at small N, Pollard rho needs fewer steps than Shor needs qubits (crossover
around 28 bits), and the GNFS estimate is only meaningful for large n. The
claim the data supports is about growth rates: classical steps grow
exponentially (GNFS sub-exponentially) in bit length, Shor's resources
grow polynomially.

## Repeated runs: `repeat_runs.py`

```bash
python repeat_runs.py                                   # 9 numbers up to 9 bits, 10 seeds each
python repeat_runs.py --values 667 899 --runs 3         # 10-bit numbers: slow, close other programs
```

Writes `shor_repeated_runs.csv` (one row per run), `shor_repeated_summary.csv`
(one row per N) and `shor_sim_time_plot.png`. The success rate is
successes / total attempts, since each run stops at its first success. The
time-growth figure is a least-squares fit over a handful of bit lengths, so
quote it as a rough estimate.

## Framing for your write-up

The simulated "quantum" run is classical computation, so its wall-clock
time says nothing about real quantum hardware. Compare **resources vs.
bit length** instead: Shor needs O(n) qubits (`shor_qubits_textbook`
column; `shor_qubits_simulated` is the smaller semi-classical count) and
polynomially many gates, while trial division / Pollard's rho need
exponentially many steps in n. Plot those against bit length on a log-y axis.
