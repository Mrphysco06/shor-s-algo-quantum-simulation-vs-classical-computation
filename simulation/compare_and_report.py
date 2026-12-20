"""
compare_and_report.py

Runs classical factorization (trial division, Pollard's rho) and
Shor's algorithm (simulated via Qiskit) on the same set of small
composite numbers, and reports:

    1. Wall-clock time for each method (note: the quantum run is a
       *simulation* executing on this same classical CPU, so its time
       reflects "cost of simulating a quantum computer," not real
       quantum hardware performance)
    2. Qubits used by Shor's algorithm (simulated, and what the textbook
       circuit would need) and the number of QPE attempts
    3. The qubit-vs-steps contrast: classical algorithms need more
       arithmetic steps (~sqrt(N) or ~N^0.25) as N grows, while Shor's
       algorithm needs more *qubits* (linear in the BIT LENGTH of N).

Usage:
    python compare_and_report.py
    python compare_and_report.py --values 15 21 35 91 --timeout 120
    python compare_and_report.py --method standard --values 15 21 33
    python compare_and_report.py --timeout 0          # no time limit

Results are written to the CSV after every N, so nothing is lost if you
stop the run with Ctrl+C.
"""

import argparse
import csv
from math import ceil, log2

from classical_factorization import (mean_pollard_rho_steps, pollard_rho, time_factorization,
                                     trial_division, trial_division_steps)
from shor_qiskit import shor_factor_with_timeout

TEST_VALUES = [15, 21, 33, 35, 51, 55, 91, 143, 187]
DEFAULT_TIMEOUT_S = 300


def _shor_cell(res):
    if res.timed_out:
        return "TIMEOUT"
    if res.error:
        return "ERROR"
    return res.factors


def run_one(N, timeout_s, shor_seed, method, allow_shortcut=False):
    (td_res, td_t) = time_factorization(trial_division, N)
    (pr_res, pr_t) = time_factorization(pollard_rho, N)
    td_steps = trial_division_steps(N)[1]
    pr_steps = mean_pollard_rho_steps(N)
    shor_res = shor_factor_with_timeout(N, timeout_s=timeout_s, seed=shor_seed,
                                        method=method,
                                        allow_gcd_shortcut=allow_shortcut)
    return {
        "N": N,
        "bit_length": ceil(log2(N)),
        "trial_division_result": td_res,
        "trial_division_steps": td_steps,
        "trial_division_time_s": td_t,
        "pollard_rho_result": pr_res,
        "pollard_rho_steps_avg": round(pr_steps, 1),
        "pollard_rho_time_s": pr_t,
        "shor_result": _shor_cell(shor_res),
        "shor_method": shor_res.method,
        "shor_qubits_simulated": shor_res.qubits_used,
        "shor_qubits_textbook": shor_res.textbook_qubits,
        "shor_attempts": shor_res.attempts,
        "shor_time_s": shor_res.elapsed_seconds,
        "shor_note": shor_res.error or ("timed out" if shor_res.timed_out else ""),
    }


def save_csv(rows, path="factorization_comparison.csv"):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def print_row(r):
    print(
        f"{r['N']:>5} {r['bit_length']:>4} | "
        f"{str(r['trial_division_result']):>10} {r['trial_division_steps']:>6} st | "
        f"{str(r['pollard_rho_result']):>10} {r['pollard_rho_steps_avg']:>7.1f} st | "
        f"{str(r['shor_result']):>10} {r['shor_qubits_textbook']:>3} qubits "
        f"({r['shor_qubits_simulated']}q simulated) {r['shor_attempts']:>2}try "
        f"{r['shor_time_s']*1e3:>8.1f} ms",
        flush=True,
    )


def print_header():
    header = (f"{'N':>5} {'bits':>4} | {'trial division':^19} | "
              f"{'pollard rho (avg)':^21} | {'Shor (qiskit sim)':^52}")
    print(header)
    print("-" * len(header), flush=True)


def print_footer():
    print()
    print("Note: Shor's algorithm here is SIMULATED on a classical CPU via Qiskit Aer,")
    print("so its wall-clock time reflects simulation cost, not real quantum hardware.")
    print("The meaningful comparison for a research write-up is qubit count (grows")
    print("~linearly with bit-length of N) vs. classical steps (grows ~exponentially")
    print("with bit-length of N) -- see the scaling discussion in the README.")
    print("'st' = steps: modulo tests (trial division) / iterations (Pollard rho).")
    print("Run scaling_report.py for the steps-vs-qubits scaling table and plot.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--values", type=int, nargs="+", default=TEST_VALUES,
                        help="composite numbers to factor")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                        help="seconds allowed per N for Shor's simulation (0 = no limit)")
    parser.add_argument("--method", choices=["semiclassical", "standard"],
                        default="semiclassical", help="QPE variant for Shor's algorithm")
    parser.add_argument("--allow-shortcut", action="store_true",
                        help="let Shor return early when random a shares a factor with N "
                             "(skips the quantum circuit; off by default)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", default="factorization_comparison.csv")
    args = parser.parse_args()

    rows = []
    print_header()
    try:
        for N in args.values:
            row = run_one(N, args.timeout, args.seed, args.method, args.allow_shortcut)
            rows.append(row)
            print_row(row)
            save_csv(rows, args.csv)      # incremental save
    except KeyboardInterrupt:
        print("\nInterrupted -- partial results kept.")
    print_footer()
    if rows:
        print(f"\nSaved results to {args.csv}")


if __name__ == "__main__":
    main()
