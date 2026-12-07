"""Compute stimulus-to-trial-end LZ76 for CON²PHYS Q15."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np
from pydivsufsort import lempel_ziv_complexity
from scipy.fft import irfft, next_fast_len, rfft
from scipy.signal import hilbert

from analyze import AREAS, DATA, FS, MICE, SEED, summarize, write_csv

SHUFFLES = 3
PHASE_SURROGATES = 3
METHODS = ("envelope_8", "envelope_4", "median_8", "fixed_1s_8", "joint_phase_8")


def trial_windows(folder, n_samples):
    with (folder / "trial_data.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    times = np.array([[float(row[key] or "nan") for key in ("stim_start", "trial_end")]
                      for row in rows])
    start, stop = times.T
    lengths = stop - start
    valid = (
        np.isfinite(times).all(axis=1)
        & (start >= 0)
        & (stop <= n_samples / FS)
        & (lengths >= 0.5)
        & (lengths <= 10)
    )
    # ceil maps timestamps to the first sampled instant at or after an event.
    return np.ceil(times[valid] * FS).astype(int), len(rows)


def binary_sequence(envelope, threshold=np.mean):
    above = envelope > threshold(envelope, axis=-1, keepdims=True)
    return np.ascontiguousarray(above.T).view(np.uint8).ravel()


def shuffle_ratio(sequence, rng):
    base = lempel_ziv_complexity(sequence)
    shuffled = [lempel_ziv_complexity(rng.permutation(sequence)) for _ in range(SHUFFLES)]
    return base / np.mean(shuffled)


def phase_ratio(raw, rng):
    n = raw.shape[-1]
    spectrum = rfft(raw, axis=-1)
    indices = slice(1, -1) if n % 2 == 0 else slice(1, None)
    base = lempel_ziv_complexity(binary_sequence(np.abs(hilbert(raw, axis=-1))))
    scores = []
    for _ in range(PHASE_SURROGATES):
        # One rotation per frequency, shared across channels, preserves the cross-spectrum.
        rotations = np.ones(spectrum.shape[-1], dtype=np.complex64)
        rotations[indices] = np.exp(1j * rng.uniform(0, 2 * np.pi, size=len(rotations[indices])))
        surrogate = irfft(spectrum * rotations, n=n, axis=-1)
        scores.append(lempel_ziv_complexity(binary_sequence(np.abs(hilbert(surrogate, axis=-1)))))
    return base / np.mean(scores)


def analyze_mouse(data, mouse):
    folder = data / str(mouse)
    lfp = [np.load(folder / f"lfp_{area}.npy", mmap_mode="r") for area in AREAS]
    durations = {recording.shape[1] for recording in lfp}
    assert len(durations) == 1
    n_samples = durations.pop()
    trials, total = trial_windows(folder, n_samples)
    assert len(trials)
    rows = []
    for area, recording in zip(AREAS, lfp):
        rng = np.random.default_rng([SEED, 15, mouse, area])
        channels = np.linspace(0, recording.shape[0] - 1, 8).round().astype(int)
        raw = np.asarray(recording[channels], dtype=np.float32)
        # Transform the continuous trace to avoid applying a new Hilbert edge at each trial.
        n_fft = next_fast_len(n_samples)
        envelope = np.empty_like(raw)
        for i, channel in enumerate(raw):
            envelope[i] = np.abs(hilbert(channel, N=n_fft)[:n_samples])
        assert np.isfinite(envelope).all()
        scores = {method: [] for method in METHODS}
        for start, stop in trials:
            window = envelope[:, start:stop]
            scores["envelope_8"].append(shuffle_ratio(binary_sequence(window), rng))
            scores["envelope_4"].append(shuffle_ratio(binary_sequence(window[[0, 2, 5, 7]]), rng))
            scores["median_8"].append(shuffle_ratio(binary_sequence(window, np.median), rng))
            if stop - start >= FS:
                scores["fixed_1s_8"].append(
                    shuffle_ratio(binary_sequence(window[:, :FS]), rng)
                )
            scores["joint_phase_8"].append(phase_ratio(raw[:, start:stop], rng))
        for method, values in scores.items():
            rows.append(dict(
                mouse=mouse, area=area, analysis=method, total_trials=total,
                used_trials=len(values), score=np.mean(values),
            ))
    print(f"Q15 mouse {mouse} complete ({len(trials)}/{total} trials)", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for group in pool.map(analyze_mouse, repeat(args.data), MICE) for row in group]
    write_csv(args.output / "q15_mouse.csv", rows)
    summaries = []
    for method in METHODS:
        scores = {(row["mouse"], row["area"]): row["score"]
                  for row in rows if row["analysis"] == method}
        matrix = np.array([[scores[mouse, area] for area in AREAS] for mouse in MICE])
        assert np.isfinite(matrix).all()
        summarize(method, matrix, summaries)
    write_csv(args.output / "q15_summary.csv", summaries)


if __name__ == "__main__":
    main()
