"""
repeat_runs.py   (needs Qiskit, like compare_and_report.py)

Runs Shor's algorithm several times per N with DIFFERENT random seeds, so
the results stop depending on one lucky/unlucky seed. It reports:

  * success rate per attempt  = successful runs / total circuit attempts
    (each run stops at its first success, so this is the right estimate
    of the chance that ONE attempt works)
  * mean attempts needed per factoring
  * simulation time PER ATTEMPT (total time / attempts), with spread
  * an estimate of how much the simulation time grows per extra bit,
    fitted to the measured data

Usage:
    python repeat_runs.py                                  # 9 numbers, 10 runs each
    python repeat_runs.py --runs 20
    python repeat_runs.py --values 15 35 143 323 667 --runs 3 --timeout 600
    python repeat_runs.py --timeout 0                      # no limit, no child process

Outputs:
    shor_repeated_runs.csv      one row per run
    shor_repeated_summary.csv   one row per N
    shor_sim_time_plot.png      simulation time vs bits + success rate per N

10-bit numbers (667, 899) take 30-45 s per attempt, so use few runs for
them (e.g. --runs 3) and keep other programs closed to save RAM.
"""

import argparse
import csv
import statistics
from math import ceil, log2

import numpy as np

from shor_qiskit import shor_factor_with_timeout

DEFAULT_VALUES = [15, 21, 35, 55, 77, 143, 221, 323, 437]


def run_repeats(N, runs, timeout_s, method, base_seed):
    records = []
    for k in range(runs):
        seed = base_seed + k
        res = shor_factor_with_timeout(N, timeout_s=timeout_s, seed=seed, method=method)
        ok = bool(res.factors) and res.factors[0] * res.factors[1] == N
        failed_run = res.timed_out or bool(res.error)
        rec = dict(N=N, bits=ceil(log2(N)), seed=seed, success=ok,
                   attempts=res.attempts, time_s=res.elapsed_seconds,
                   textbook_qubits=res.textbook_qubits,
                   excluded=failed_run,
                   note=("timed out" if res.timed_out else (res.error or "")))
        records.append(rec)
        status = "TIMEOUT/ERROR" if failed_run else ("ok" if ok else "no factor found")
        print(f"  N={N:<5} seed={seed:<4} {status:<15} attempts={res.attempts:<2} "
              f"time={res.elapsed_seconds:8.2f} s", flush=True)
    return records


def summarize(records):
    """Per-N statistics from the per-run records (timeouts/errors excluded)."""
    by_n = {}
    for r in records:
        by_n.setdefault(r["N"], []).append(r)
    rows = []
    for N, rs in sorted(by_n.items()):
        good = [r for r in rs if not r["excluded"] and r["attempts"] > 0]
        if not good:
            rows.append(dict(N=N, bits=rs[0]["bits"], runs=len(rs), runs_used=0))
            continue
        total_attempts = sum(r["attempts"] for r in good)
        successes = sum(r["success"] for r in good)
        per_attempt = [r["time_s"] / r["attempts"] for r in good]
        rows.append(dict(
            N=N, bits=good[0]["bits"], runs=len(rs), runs_used=len(good),
            textbook_qubits=good[0]["textbook_qubits"],
            successes=successes, total_attempts=total_attempts,
            success_rate_per_attempt=successes / total_attempts,
            mean_attempts_per_run=total_attempts / len(good),
            time_per_attempt_s=sum(r["time_s"] for r in good) / total_attempts,
            time_per_attempt_std_s=statistics.pstdev(per_attempt) if len(per_attempt) > 1 else 0.0,
        ))
    return rows


def fit_growth(summary):
    """Least-squares fit of log2(time per attempt) vs bits.

    Uses bit lengths >= 7 when at least three such lengths exist (smaller
    sizes are dominated by fixed overhead), otherwise all bit lengths.
    Returns (growth factor per extra bit, bit range used) or None.
    """
    usable = [s for s in summary if s.get("runs_used")]
    per_bits = {}
    for s in usable:
        per_bits.setdefault(s["bits"], []).append(s["time_per_attempt_s"])
    xs_all = sorted(per_bits)
    xs = [b for b in xs_all if b >= 7]
    if len(xs) < 3:
        xs = xs_all
    if len(xs) < 2:
        return None
    ys = [log2(statistics.mean(per_bits[b])) for b in xs]
    slope = np.polyfit(xs, ys, 1)[0]
    return 2 ** slope, (xs[0], xs[-1])


def write_csv(rows, path):
    if not rows:
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def print_summary(summary, growth):
    head = (f"{'N':>5} {'bits':>4} {'runs':>5} {'success/attempt':>16} "
            f"{'mean attempts':>14} {'time/attempt':>14} {'+/- std':>10}")
    print("\n" + head)
    print("-" * len(head))
    for s in summary:
        if not s.get("runs_used"):
            print(f"{s['N']:>5} {s['bits']:>4} {s['runs']:>5}   (all runs timed out / failed)")
            continue
        print(f"{s['N']:>5} {s['bits']:>4} {s['runs_used']:>5} "
              f"{s['success_rate_per_attempt']*100:>15.0f}% "
              f"{s['mean_attempts_per_run']:>14.2f} "
              f"{s['time_per_attempt_s']:>12.3f} s {s['time_per_attempt_std_s']:>8.3f} s")
    used = [s for s in summary if s.get("runs_used")]
    if used:
        succ = sum(s["successes"] for s in used)
        att = sum(s["total_attempts"] for s in used)
        print(f"\nOverall: {succ} successful factorings in {att} attempts "
              f"-> {succ/att*100:.0f}% success per attempt")
    if growth:
        factor, (lo, hi) = growth
        print(f"Fitted simulation-time growth: about x{factor:.1f} per extra bit "
              f"(fit over {lo}-{hi} bits; rough, few data points)")


def save_plot(records, summary, growth, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed -> skipping plot (pip install matplotlib)")
        return
    used = [s for s in summary if s.get("runs_used")]
    if not used:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left: individual runs (time per attempt) + per-N mean, log y
    good = [r for r in records if not r["excluded"] and r["attempts"] > 0]
    ax1.scatter([r["bits"] for r in good], [r["time_s"] / r["attempts"] for r in good],
                s=14, alpha=.35, color="tab:blue", label="individual runs")
    ax1.plot([s["bits"] for s in used], [s["time_per_attempt_s"] for s in used],
             "o", color="tab:red", label="mean per N")
    from matplotlib.ticker import MaxNLocator
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.set_yscale("log")
    ax1.set_xlabel("bit length of N")
    ax1.set_ylabel("simulation time per attempt (s, log scale)")
    title = "Simulation time per attempt vs bit length"
    if growth:
        title += f"\n(fit: about x{growth[0]:.1f} per extra bit)"
    ax1.set_title(title)
    ax1.grid(alpha=.3, which="both")
    ax1.legend(fontsize=8)

    # Right: success rate per attempt for each N
    labels = [str(s["N"]) for s in used]
    rates = [s["success_rate_per_attempt"] * 100 for s in used]
    ax2.bar(labels, rates, color="tab:green")
    succ = sum(s["successes"] for s in used)
    att = sum(s["total_attempts"] for s in used)
    ax2.axhline(succ / att * 100, color="k", ls="--", lw=1,
                label=f"overall {succ/att*100:.0f}%")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("N")
    ax2.set_ylabel("success rate per attempt (%)")
    ax2.set_title("Chance that one attempt factors N")
    ax2.legend(fontsize=8)

    fig.suptitle("Repeated Shor simulations (Qiskit Aer, classical CPU)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", type=int, nargs="+", default=DEFAULT_VALUES)
    ap.add_argument("--runs", type=int, default=10, help="runs (different seeds) per N")
    ap.add_argument("--timeout", type=float, default=300,
                    help="seconds allowed per run (0 = no limit)")
    ap.add_argument("--method", choices=["semiclassical", "standard"], default="semiclassical")
    ap.add_argument("--base-seed", type=int, default=1000)
    ap.add_argument("--runs-csv", default="shor_repeated_runs.csv")
    ap.add_argument("--summary-csv", default="shor_repeated_summary.csv")
    ap.add_argument("--plot", default="shor_sim_time_plot.png")
    args = ap.parse_args()

    records = []
    try:
        for N in args.values:
            print(f"N={N} ({ceil(log2(N))} bits): {args.runs} runs", flush=True)
            records += run_repeats(N, args.runs, args.timeout, args.method, args.base_seed)
            write_csv(records, args.runs_csv)       # incremental save
    except KeyboardInterrupt:
        print("\nInterrupted -- summarizing the runs finished so far.")

    summary = summarize(records)
    growth = fit_growth(summary)
    print_summary(summary, growth)
    write_csv(records, args.runs_csv)
    write_csv(summary, args.summary_csv)
    print(f"\nSaved {args.runs_csv} and {args.summary_csv}")
    save_plot(records, summary, growth, args.plot)


if __name__ == "__main__":
    main()
