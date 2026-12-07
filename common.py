"""Shared helpers for the CON2PHYS answers: data loading, statistics over mice, and the per-mouse figure.

Data location: set the environment variable CON2PHYS_DATA to the folder that holds the mouse folders
1 ... 18 (the Python version of the dataset), or put/link that folder at ./data .
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CON2PHYS_DATA", ROOT / "data"))
CACHE = ROOT / "cache"          # intermediate files shared between questions; not tracked by git
MICE = list(range(1, 19))
AREAS = (1, 2, 3)
FS_LFP = 500.0                  # Hz
FS_WF = 30000.0                 # Hz, waveforms
SEED = 42
N_JOBS = int(os.environ.get("CON2PHYS_JOBS", 8))     # parallel workers used by the heavier notebooks
COLORS = ["#2a78a8", "#a8326b", "#e8890c"]
AREA_LABELS = ["Area 1", "Area 2", "Area 3"]


# ---------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------
def load_units(mouse: int) -> pd.DataFrame:
    """One row per unit: cluster_id, area (1-3), wf_row (row of that unit in waveforms.npy)."""
    d = np.load(DATA / str(mouse) / "brain_area.npy", allow_pickle=True).item()
    df = pd.DataFrame({"cluster_id": np.asarray(d["cluster_id"]).ravel().astype(int),
                       "area": np.asarray(d["brain_area"]).ravel().astype(int)})
    df["wf_row"] = np.arange(len(df))
    df.insert(0, "mouse", mouse)
    return df


def load_spikes(mouse: int):
    """Return (units table, {cluster_id: sorted spike times in s})."""
    units = load_units(mouse)
    spikes = np.load(DATA / str(mouse) / "spikes.npy").ravel()
    clusters = np.load(DATA / str(mouse) / "clusters.npy").ravel()
    order = np.argsort(clusters, kind="stable")
    cs, ss = clusters[order], spikes[order]
    bounds = np.flatnonzero(np.diff(cs)) + 1
    trains = {int(cs[a]): np.sort(ss[a:b]) for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(cs)])}
    for cid in units.cluster_id:
        trains.setdefault(int(cid), np.array([]))
    return units, trains


def load_waveforms(mouse: int) -> np.ndarray:
    return np.load(DATA / str(mouse) / "waveforms.npy")


def load_trials(mouse: int) -> pd.DataFrame:
    df = pd.read_csv(DATA / str(mouse) / "trial_data.csv")
    return df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])


def load_lfp(mouse: int, area: int, mmap: bool = False) -> np.ndarray:
    """[channels, samples], volts, channels ordered deep -> superficial, 500 Hz."""
    return np.load(DATA / str(mouse) / f"lfp_{area}.npy", mmap_mode="r" if mmap else None)


def recording_duration(mouse: int) -> float:
    """Recording length in seconds, from the LFP sample count."""
    return np.load(DATA / str(mouse) / "lfp_1.npy", mmap_mode="r").shape[1] / FS_LFP


# ---------------------------------------------------------------------------------------------
# statistics over mice
# ---------------------------------------------------------------------------------------------
def t_table(wide: pd.DataFrame, back=None) -> pd.DataFrame:
    """Mean over mice and 95% CI from Student's t (mean +- t * sd / sqrt(N)) for each column of `wide`
    (rows = mice). `back` optionally converts the mean and CI back from a transformed scale."""
    back = back or (lambda v: v)
    rows = []
    for g in wide:
        x = wide[g].dropna(); n = len(x); t = stats.t.ppf(0.975, n - 1); se = x.std(ddof=1) / np.sqrt(n)
        rows.append({"group": g, "n_mice": n, "mean": back(x.mean()), "ci_lo": back(x.mean() - t * se), "ci_hi": back(x.mean() + t * se)})
    return pd.DataFrame(rows)


def paired_t(wide: pd.DataFrame) -> pd.DataFrame:
    """Paired t-test on the within-mouse difference for every pair of columns."""
    c = list(wide.columns); rows = []
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            b = wide[[c[i], c[j]]].dropna(); d = b[c[i]] - b[c[j]]; n = len(d)
            t = stats.t.ppf(0.975, n - 1); se = d.std(ddof=1) / np.sqrt(n)
            rows.append({"difference": f"{c[i]} - {c[j]}", "n_mice": n, "mean": d.mean(), "ci_lo": d.mean() - t * se,
                         "ci_hi": d.mean() + t * se, "p": stats.ttest_rel(b[c[i]], b[c[j]]).pvalue,
                         "n_mice_first_larger": int((d > 0).sum())})
    return pd.DataFrame(rows)


def boot_table(wide: pd.DataFrame, n_boot: int = 10000, seed: int = SEED) -> pd.DataFrame:
    """Mean over mice and percentile-bootstrap 95% CI (resampling mice)."""
    rows = []
    for g in wide:
        x = wide[g].dropna().values; rng = np.random.default_rng(seed)
        means = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        rows.append({"group": g, "n_mice": len(x), "mean": x.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def paired_boot(wide: pd.DataFrame, n_boot: int = 10000, seed: int = SEED) -> pd.DataFrame:
    """Paired bootstrap over mice of the mean within-mouse difference for every pair of columns."""
    c = list(wide.columns); rows = []
    for i in range(len(c)):
        for j in range(i + 1, len(c)):
            d = (wide[c[i]] - wide[c[j]]).dropna().values; rng = np.random.default_rng(seed)
            means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
            lo, hi = np.percentile(means, [2.5, 97.5])
            p = 2 * min((means <= 0).mean(), (means >= 0).mean())
            rows.append({"difference": f"{c[i]} - {c[j]}", "n_mice": len(d), "mean": d.mean(), "ci_lo": lo, "ci_hi": hi,
                         "p": min(1.0, max(p, 1 / n_boot)), "n_mice_first_larger": int((d > 0).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------------------------
def per_mouse_figure(wide, table, ylabel, path, labels=None, logy=False, zero_line=False):
    """One grey line per mouse across the groups; diamonds and bars = mean and 95% CI from `table`."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4.6, 3.8))
    if zero_line:
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
    for _, r in wide.iterrows():
        ax.plot(range(wide.shape[1]), r.values, color="0.78", lw=0.8, marker="o", ms=3, zorder=1)
    for i, r in table.reset_index(drop=True).iterrows():
        ax.errorbar(i, r["mean"], yerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], fmt="D", color=COLORS[i], ms=8,
                    capsize=5, lw=2, zorder=3)
    ax.set_xticks(range(wide.shape[1])); ax.set_xticklabels(labels or AREA_LABELS); ax.set_xlim(-0.4, wide.shape[1] - 0.6)
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")
    ax.spines[["top", "right"]].set_visible(False); plt.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def report(question, wide, ylabel, labels=None, ci="t", logy=False, back=None, zero_line=False):
    """Write results/<question>/per_mouse.csv, table.csv, comparisons.csv and figure.png, and show them.
    `wide`: rows = mice, columns = the three groups being compared.
    ci="t": mean with a t-interval, paired t-tests. ci="bootstrap": bootstrap over mice for both.
    `back`: optional function converting values back from a transformed scale (e.g. from log10)."""
    out = ROOT / "results" / question; out.mkdir(parents=True, exist_ok=True)
    if ci == "t":
        table, comp = t_table(wide, back), paired_t(wide)
    else:
        table, comp = boot_table(wide), paired_boot(wide)
    shown = wide.apply(back) if back else wide
    shown.to_csv(out / "per_mouse.csv"); table.to_csv(out / "table.csv", index=False); comp.to_csv(out / "comparisons.csv", index=False)
    per_mouse_figure(shown, table, ylabel, out / "figure.png", labels, logy, zero_line)
    try:                                   # inside a notebook: show the tables and the figure
        from IPython.display import Image, display
        display(table.round(4)); display(comp.round(4)); display(Image(str(out / "figure.png"), width=420))
    except Exception:
        print(table.to_string(index=False)); print(comp.to_string(index=False))
    return table, comp


# ---------------------------------------------------------------------------------------------
# intermediate results shared by more than one question
# ---------------------------------------------------------------------------------------------
def welch_psd(mouse: int, area: int):
    """Welch power spectral density of every LFP channel of one area (uV^2/Hz), 2 s Hann windows, 50% overlap,
    computed with neurodsp.spectral.compute_spectrum. Returns (f, psd averaged with the mean, psd averaged with
    the median). Cached in cache/psd/. Used by Q2 (mean) and Q9 (median)."""
    from neurodsp.spectral import compute_spectrum
    out = CACHE / "psd" / f"psd_m{mouse}_a{area}.npz"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        x = load_lfp(mouse, area).astype(np.float64) * 1e6        # volts -> microvolts
        kw = dict(method="welch", window="hann", nperseg=1000, noverlap=500)
        f, p_mean = compute_spectrum(x, FS_LFP, avg_type="mean", **kw)
        _, p_med = compute_spectrum(x, FS_LFP, avg_type="median", **kw)
        np.savez(out, f=f, psd_mean=p_mean, psd_median=p_med)
    z = np.load(out)
    return z["f"], z["psd_mean"], z["psd_median"]


def run_team_script(script: str, out_name: str, extra_args=()):
    """Run one of the brainhack team's scripts (team_scripts/) on all 18 mice, unmodified, into cache/<out_name>/.
    Skipped if the combined output already exists. Returns the output folder."""
    out = CACHE / out_name
    if not any(out.glob("all_mice_*.csv")):
        out.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(ROOT / "team_scripts" / script), "--dataset-root", str(DATA), "--output-dir", str(out),
               "--mouse-ids", *[str(m) for m in MICE], "--no-plots", *extra_args]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out
