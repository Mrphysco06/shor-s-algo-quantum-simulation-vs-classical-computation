"""
scaling_report.py   (pure Python -- does NOT need Qiskit)

The comparison that actually matters for the research question: how do the
RESOURCES each approach needs grow as the number to factor gets longer?

  * Classical: number of steps (MEASURED on balanced semiprimes p*q with
    p ~ q, like real RSA moduli, up to --max-measured bits; beyond that
    ESTIMATED from the known formulas).
  * Shor: number of qubits. This implementation's textbook circuit uses
    exactly 3n (2n counting + n target); the semi-classical simulation
    needs n+1.  n^3 is shown as the asymptotic gate-count SCALE only.

Estimated columns (marked 'est'):
  trial division   ~ sqrt(N)/2 modulo tests
  Pollard rho      ~ 0.65 * N^(1/4) iterations (constant fitted to the measured runs)
  GNFS             exp(1.923 (ln N)^(1/3) (ln ln N)^(2/3))  (heuristic, ignores
                   the o(1) term; GNFS is the best known classical algorithm
                   for RSA-size numbers)

Usage:
    python scaling_report.py
    python scaling_report.py --max-measured 36 --csv scaling_comparison.csv
"""

import argparse
import csv
import random
from math import isqrt, log, log10

from classical_factorization import mean_pollard_rho_steps, trial_division_steps

MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)  # exact for n < 3.3e24


def is_prime(n):
    if n < 2:
        return False
    for p in MR_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in MR_BASES:
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(n):
    n += 1
    while not is_prime(n):
        n += 1
    return n


def balanced_semiprime(bits):
    """N = p*q with p, q close to each other and N exactly `bits` bits long."""
    p = next_prime(isqrt(3 * 2 ** (bits - 2)) - 1)
    q = next_prime(p + 1)
    N = p * q
    assert N.bit_length() == bits, (bits, N)
    return N


def est_log10_trial(bits):
    return 0.5 * (bits * log10(2) + log10(0.75)) - log10(2)


def est_log10_rho(bits):
    return log10(0.65) + 0.25 * (bits * log10(2) + log10(0.75))


def est_log10_gnfs(bits):
    ln_n = bits * log(2)
    exponent = (64 / 9) ** (1 / 3) * ln_n ** (1 / 3) * log(ln_n) ** (2 / 3)
    return exponent / log(10)


def fmt(log10_value):
    """Human-readable count from a log10 value."""
    if log10_value < 6:
        return f"{10 ** log10_value:,.0f}"
    return f"1e{log10_value:.1f}"


def build_rows(measured_bits, estimated_bits):
    rows = []
    for bits in measured_bits:
        N = balanced_semiprime(bits)
        td = trial_division_steps(N)[1]
        pr = mean_pollard_rho_steps(N, runs=25)
        rows.append(dict(bits=bits, N=N, source="measured",
                         trial_steps=td, rho_steps=pr,
                         log10_trial=log10(td), log10_rho=log10(pr)))
    for bits in estimated_bits:
        rows.append(dict(bits=bits, N="", source="est",
                         trial_steps="", rho_steps="",
                         log10_trial=est_log10_trial(bits),
                         log10_rho=est_log10_rho(bits)))
    for r in rows:
        b = r["bits"]
        r["log10_gnfs_est"] = est_log10_gnfs(b)
        r["shor_qubits_textbook"] = 3 * b
        r["shor_qubits_semiclassical"] = b + 1
        r["shor_gate_scale_n3"] = b ** 3
    return rows


def cell(r, steps_key, log_key):
    """Exact integer for measured rows, scientific notation for estimates."""
    if r["source"] == "measured":
        return f"{r[steps_key]:,.0f}"
    return fmt(r[log_key])


def print_table(rows):
    head = (f"{'bits':>5} {'source':>8} {'N used':>17} | {'trial division':>15} {'pollard rho':>13} "
            f"{'GNFS (est)':>11} | {'Shor qubits':>11} {'n^3 gates':>11}")
    print(head)
    print("-" * len(head))
    for r in rows:
        n_txt = f"{r['N']:,}" if r["N"] != "" else "-"
        print(f"{r['bits']:>5} {r['source']:>8} {n_txt:>17} | "
              f"{cell(r, 'trial_steps', 'log10_trial'):>15} "
              f"{cell(r, 'rho_steps', 'log10_rho'):>13} "
              f"{fmt(r['log10_gnfs_est']):>11} | "
              f"{r['shor_qubits_textbook']:>11,} {r['shor_gate_scale_n3']:>11,}")
    print("\nmeasured rows: exact step counts for the N shown. est rows: formulas, shown as 1e<exponent>.")
    print("Classical columns = steps (modulo tests / iterations / GNFS operations).")
    print("Shor column = qubits for the textbook circuit (3n); 'n^3' is gate-count scale only.")


def save_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved {path}")


def save_plot(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipping plot (pip install matplotlib)")
        return
    bits = [r["bits"] for r in rows]
    meas = [r for r in rows if r["source"] == "measured"]
    mb = [r["bits"] for r in meas]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: the range we actually measured
    ax1.plot(mb, [r["log10_trial"] for r in meas], "o-", color="tab:red", label="trial division steps (measured)")
    ax1.plot(mb, [r["log10_rho"] for r in meas], "s-", color="tab:orange", label="Pollard rho steps (measured)")
    ax1.plot(mb, [log10(r["shor_qubits_textbook"]) for r in meas], "^-", color="tab:blue", label="Shor qubits, 3n")
    ax1.plot(mb, [log10(r["shor_gate_scale_n3"]) for r in meas], "--", color="tab:cyan", label="Shor gates, ~n^3 scale")
    ax1.set_title("Measured range (small N)")
    ax1.set_xlabel("bit length of N")
    ax1.set_ylabel("log10(count)")
    ax1.grid(alpha=.3)
    ax1.legend(fontsize=8)

    # Right: extrapolated to RSA sizes (trial division is off the chart)
    ymax = max(r["log10_rho"] for r in rows) + 10
    ax2.plot(bits, [r["log10_rho"] for r in rows], "-", color="tab:orange", label="Pollard rho (measured + formula)")
    ax2.plot(bits, [r["log10_gnfs_est"] for r in rows], "-", color="tab:purple", label="GNFS (estimate, best classical)")
    ax2.plot(bits, [log10(r["shor_qubits_textbook"]) for r in rows], "-o", color="tab:blue", label="Shor qubits, 3n")
    ax2.plot(bits, [log10(r["shor_gate_scale_n3"]) for r in rows], "--", color="tab:cyan", label="Shor gates, ~n^3 scale")
    ax2.set_ylim(0, ymax)
    ax2.set_title("Extrapolated to RSA sizes (trial division off-chart)")
    ax2.set_xlabel("bit length of N")
    ax2.set_ylabel("log10(count)")
    ax2.grid(alpha=.3)
    ax2.legend(fontsize=8)

    fig.suptitle("Classical steps vs. Shor resources as N grows (log scale: units differ - steps vs qubits/gates)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-measured", type=int, default=44,
                    help="largest bit length to MEASURE classical steps for (default 44)")
    ap.add_argument("--csv", default="scaling_comparison.csv")
    ap.add_argument("--plot", default="scaling_plot.png")
    args = ap.parse_args()

    random.seed(0)
    measured = list(range(8, args.max_measured + 1, 4))
    estimated = [b for b in (64, 128, 256, 512, 1024, 2048) if b > args.max_measured]
    rows = build_rows(measured, estimated)
    print_table(rows)
    save_csv(rows, args.csv)
    save_plot(rows, args.plot)


if __name__ == "__main__":
    main()
