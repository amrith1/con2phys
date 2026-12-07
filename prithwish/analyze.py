import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, repeat
from pathlib import Path

import numpy as np
from scipy.signal import welch

DATA = Path("/nfs/pool0/con2phys_shared/dataset_py")
AREAS = (1, 2, 3)
MICE = tuple(range(1, 19))
FS = 500
SEED = 20261201


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def channel_spectra(path):
    signal = np.load(path, mmap_mode="r")
    length = 2000
    hop = length // 2
    windows = 1 + (signal.shape[1] - length) // hop
    spectra = []
    for channel in signal:
        total = np.zeros(length // 2 + 1)
        used = 0
        for start in range(0, windows, 512):
            count = min(512, windows - start)
            left = start * hop
            right = left + (count - 1) * hop + length
            block = channel[left:right]
            if not (np.isfinite(block.min()) and np.isfinite(block.max())):
                continue
            _, psd = welch(block, fs=FS, window="hann", nperseg=length,
                              noverlap=length - hop, detrend="constant",
                              scaling="density", average="mean")
            total += count * psd
            used += count
        if used:
            spectra.append((total / used, used))
        else:
            spectra.append((np.full_like(total, np.nan), used))
    return np.fft.rfftfreq(length, 1 / FS), spectra, windows, signal.shape[1]


def lfp_mouse(data, mouse):
    rows = []
    for area in AREAS:
        freq, spectra, windows, samples = channel_spectra(data / str(mouse) / f"lfp_{area}.npy")
        band = (freq >= 1) & (freq <= 100)
        lines = (abs(freq - 50) <= 1) | (abs(freq - 60) <= 1)
        for channel, (psd, used) in enumerate(spectra):
            clean = psd.copy()
            clean[lines] = np.interp(freq[lines], freq[~lines], psd[~lines])
            rows.append(dict(mouse=mouse, area=area, channel=channel, samples=samples,
                             windows=windows, windows_used=used,
                             power_uV2=np.trapezoid(psd[band], freq[band]) * 1e12,
                             power_line_interpolated_uV2=np.trapezoid(clean[band], freq[band]) * 1e12))
    print(f"Q2 mouse {mouse} complete", flush=True)
    return rows


def q2(data, workers):
    if workers == 1:
        return [row for mouse in MICE for row in lfp_mouse(data, mouse)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [row for group in pool.map(lfp_mouse, repeat(data), MICE) for row in group]

def read_trials(folder, duration):
    with (folder / "trial_data.csv").open(encoding="utf-8-sig") as file:
        trials = list(csv.DictReader(file))
    times = np.array([[float(row[key] or "nan") for key in ("trial_start", "stim_start", "outcome", "trial_end")]
                      for row in trials])
    trial_start, stim, outcome, trial_end = times.T
    valid = np.isfinite(stim) & np.isfinite(outcome) & (stim >= 0) & (outcome <= duration) & (outcome > stim)
    ordered = (trial_start <= stim) & (outcome <= trial_end)
    # Nine intervals exceed 1,300 s, with a gap above the next longest (~60 s).
    primary = valid & ordered & (outcome - stim <= 120)
    return times[primary, 1:3], times[valid, 1:3], len(trials)


def spike_counts(spike_times, trials, width):
    n_bins = np.floor((trials[:, 1] - trials[:, 0]) / width).astype(int)
    # Build edges inside each trial so no bin contains spikes from beyond outcome.
    left = np.concatenate([start + width * np.arange(n)
                           for (start, _), n in zip(trials, n_bins)])
    right = left + width
    counts = np.column_stack([np.searchsorted(times, right) - np.searchsorted(times, left)
                              for times in spike_times])
    return counts, np.count_nonzero(n_bins)


def matched_dimension(cov, n_units, rng):
    total = len(cov)
    if total == n_units:
        subsets = np.arange(total)[None, :]
    else:
        subsets = np.array([rng.choice(total, n_units, replace=False) for _ in range(1000)])
    subcov = cov[subsets[:, :, None], subsets[:, None, :]]
    return np.mean(np.trace(subcov, axis1=1, axis2=2)**2 / np.square(subcov).sum(axis=(1, 2)))


def q13(data):
    rows = []
    rng = np.random.default_rng(SEED)
    for mouse in MICE:
        folder = data / str(mouse)
        mapping = np.load(folder / "brain_area.npy", allow_pickle=True).item()
        ids, areas = mapping["cluster_id"], mapping["brain_area"]
        spikes = np.load(folder / "spikes.npy").ravel()
        clusters = np.load(folder / "clusters.npy").ravel()
        assert spikes.shape == clusters.shape
        assert len(np.unique(ids)) == len(ids)
        assert np.isin(clusters, ids).all()
        assert np.isfinite(spikes).all()
        spike_times = [np.sort(spikes[clusters == unit]) for unit in ids]
        duration = min(np.load(folder / f"lfp_{area}.npy", mmap_mode="r").shape[1]
                       for area in AREAS) / FS
        filtered, permissive, total_trials = read_trials(folder, duration)
        for window, width in [("filtered", 0.05), ("filtered", 0.1),
                              ("filtered", 0.2), ("permissive", 0.1)]:
            trials = filtered if window == "filtered" else permissive
            counts, used_trials = spike_counts(spike_times, trials, width)
            assert len(counts) > 1
            active = counts.var(axis=0) > 0
            cov = np.cov(counts[:, active], rowvar=False)
            match = min(np.count_nonzero(active & (areas == area)) for area in AREAS)
            assert match >= 5
            for area in AREAS:
                members = areas[active] == area
                subcov = cov[np.ix_(members, members)]
                sd = np.sqrt(subcov.diagonal())
                corr = subcov / np.outer(sd, sd)
                for metric, matrix, size in [
                    ("covariance_5", subcov, 5),
                    ("correlation_5", corr, 5),
                    ("covariance_10", subcov, 10),
                    ("covariance_all", subcov, len(subcov)),
                ]:
                    # Keep the 10-unit comparison paired across all three areas.
                    if metric == "covariance_10" and match < 10:
                        continue
                    rows.append(dict(mouse=mouse, area=area, window=window, bin_ms=round(width * 1000),
                                     total_trials=total_trials, valid_trials=len(trials),
                                     trials_with_bins=used_trials, bins=len(counts),
                                     mapped_units=np.count_nonzero(areas == area),
                                     active_units=len(subcov), sampled_units=size, metric=metric,
                                     dimension=matched_dimension(matrix, size, rng)))
        print(f"Q13 mouse {mouse} complete", flush=True)
    return rows


def summarize(name, matrix, rows):
    rng = np.random.default_rng(SEED)
    n = len(matrix)
    resamples = matrix[rng.integers(n, size=(50_000, n))].mean(axis=1)
    for a, b in [(i, None) for i in range(3)] + list(combinations(range(3), 2)):
        values = matrix[:, a] if b is None else matrix[:, a] - matrix[:, b]
        boot = resamples[:, a] if b is None else resamples[:, a] - resamples[:, b]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append(dict(analysis=name, estimate=f"Area {a + 1}" if b is None else f"Area {a + 1} - Area {b + 1}",
                         mice=n, mean=values.mean(), ci_low=lo, ci_high=hi,
                         mice_positive=np.count_nonzero(values > 0)))


def summarize_lfp(results, output):
    mouse_rows = []
    summaries = []
    for metric, aggregate in [("power_uV2", np.nanmean), ("power_uV2", np.nanmedian),
                              ("power_line_interpolated_uV2", np.nanmean)]:
        name = f"{metric}_{aggregate.__name__}"
        matrix = []
        for mouse in MICE:
            matrix.append([])
            for area in AREAS:
                group = [r for r in results if (r["mouse"], r["area"]) == (mouse, area)]
                value = aggregate([r[metric] for r in group])
                matrix[-1].append(value)
                mouse_rows.append(dict(mouse=mouse, area=area, analysis=name,
                                       channels=len(group), mean=value))
        matrix = np.asarray(matrix)
        assert np.isfinite(matrix).all()
        summarize(name, matrix, summaries)
        if name == "power_uV2_nanmean":
            summarize("power_uV2_nanmean_without_mouse_12", matrix[np.array(MICE) != 12], summaries)
    write_csv(output / "q2_mouse.csv", mouse_rows)
    write_csv(output / "q2_summary.csv", summaries)


def summarize_dimension(results, output):
    rows = []
    analyses = sorted({(r["window"], r["bin_ms"], r["metric"]) for r in results})
    for window, width, metric in analyses:
        group = [r for r in results if (r["window"], r["bin_ms"], r["metric"]) == (window, width, metric)]
        values = {(r["mouse"], r["area"]): r["dimension"] for r in group}
        mice = sorted({r["mouse"] for r in group})
        matrix = np.asarray([[values[mouse, area] for area in AREAS] for mouse in mice])
        assert np.isfinite(matrix).all()
        summarize(f"{window}_{metric}_{width}ms", matrix, rows)
    write_csv(output / "q13_summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description="Run CON2PHYS questionnaire analyses.")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--question", choices=["2", "13", "both"], default="both")
    parser.add_argument("--lfp-workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.question in ("2", "both"):
        results = q2(args.data, args.lfp_workers)
        write_csv(args.output / "q2_channels.csv", results)
        summarize_lfp(results, args.output)
    if args.question in ("13", "both"):
        results = q13(args.data)
        write_csv(args.output / "q13_mouse.csv", results)
        summarize_dimension(results, args.output)


if __name__ == "__main__":
    main()
