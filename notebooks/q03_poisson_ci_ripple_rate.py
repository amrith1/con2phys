"""
95% confidence interval for the true Poisson rate (ripple density, events/min)
from observed counts and recording duration.

Model: count ~ Poisson(λ × T), with T in minutes, so λ = rate (events/min).
MLE: λ̂ = count / T. Exact 95% CI for λ: [low_n / T, high_n / T]
where (low_n, high_n) is the exact 95% CI for the count (scipy.stats.poisson).
"""

from scipy.stats import poisson, chi2

# Observed counts and duration (from ripple_question notebook)
# Area: (n_events, duration_min)
data = {
    1: (12264, 1305.4),
    2: (8518, 1305.4),
    3: (11533, 1305.4),
}


def poisson_rate_ci_95(n_events, duration_min):
    """
    Return (rate, rate_lo, rate_hi) in events per minute.
    rate = n_events / duration_min; 95% CI from exact Poisson interval for count.
    """
    if duration_min <= 0:
        return float("nan"), float("nan"), float("nan")
    rate = n_events / duration_min
    if n_events == 0:
        # One-sided upper bound for λ: 95% upper = (χ²(0.95, 2)/2) / T (min)
        rate_lo = 0.0
        rate_hi = (chi2.ppf(0.95, 2) / 2) / duration_min
    else:
        low_n, high_n = poisson.interval(0.95, n_events)
        rate_lo = low_n / duration_min
        rate_hi = high_n / duration_min
    return rate, rate_lo, rate_hi


def main():
    print("Ripple density (events per minute) by brain area")
    print("95% CI for the true Poisson rate (exact interval for count, then / duration)\n")
    print("  Area |  Mean (events/min) | 95% CI (events/min)  | n_events | duration (min)")
    print("  -----|--------------------|------------------------|----------|----------------")
    for area in (1, 2, 3):
        n, T = data[area]
        rate, rate_lo, rate_hi = poisson_rate_ci_95(n, T)
        print(f"  {area}    | {rate:6.2f}               | [{rate_lo:5.2f}, {rate_hi:5.2f}]           | {n:6} | {T:.1f}")
    print()
    print("Interpretation: We treat the observed count as Poisson(λ × T).")
    print("The 95% CI above is for the true rate λ (events per minute).")


if __name__ == "__main__":
    main()
