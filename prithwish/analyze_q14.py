"""Full-recording weighted functional modularity for CON²PHYS Q14."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import bct
import numpy as np

from analyze import AREAS, DATA, FS, MICE, SEED, summarize, write_csv

SUBSETS = 50
RESTARTS = 10
MIN_RATE = 0.1


def full_recording_counts(spikes, unit_indices, n_units, samples, bin_ms):
    samples_per_bin = FS * bin_ms // 1000
    n_bins = (samples + samples_per_bin - 1) // samples_per_bin
    bin_indices = np.minimum(
        np.floor(spikes * (1000 / bin_ms)).astype(int), n_bins - 1
    )
    return np.bincount(bin_indices * n_units + unit_indices, minlength=n_bins * n_units).reshape(n_bins, n_units)


def best_modularity(weights, signed, rng):
    objective = "negative_asym" if signed else "modularity"
    graph = weights if signed else np.maximum(weights, 0)
    # With no positive edges, the 2010 objective is undefined. Detect explicitly.
    if not np.any(graph > 0):
        raise ValueError("A sampled network has no positive edges")
    return max(
        bct.community_louvain(graph, gamma=1, B=objective, seed=int(seed))[1]
        for seed in rng.integers(0, 2**32, size=RESTARTS)
    )


def analyze_mouse(data, mouse):
    folder = data / str(mouse)
    mapping = np.load(folder / "brain_area.npy", allow_pickle=True).item()
    ids, areas = mapping["cluster_id"], mapping["brain_area"]
    spikes = np.load(folder / "spikes.npy").ravel()
    clusters = np.load(folder / "clusters.npy").ravel()
    assert spikes.shape == clusters.shape and np.isfinite(spikes).all()
    assert len(np.unique(ids)) == len(ids)
    durations = {np.load(folder / f"lfp_{area}.npy", mmap_mode="r").shape[1] for area in AREAS}
    assert len(durations) == 1
    samples = durations.pop()
    seconds = samples / FS
    in_recording = (spikes >= 0) & (spikes < seconds)
    spikes, clusters = spikes[in_recording], clusters[in_recording]
    sorted_ids, count_by_id = np.unique(clusters, return_counts=True)
    assert np.isin(sorted_ids, ids).all()
    counts = dict(zip(sorted_ids, count_by_id))
    included = np.array([counts.get(unit, 0) / seconds >= MIN_RATE for unit in ids])
    ids, areas = ids[included], areas[included]
    # Map out-of-threshold clusters to a sentinel so the same spike selection is reused at each bin width.
    dense_lookup = np.full(int(sorted_ids[-1] - sorted_ids[0]) + 1, -1, dtype=int)
    for index, unit in enumerate(ids):
        dense_lookup[unit - sorted_ids[0]] = index
    unit_indices = dense_lookup[clusters - sorted_ids[0]]
    retained = unit_indices >= 0
    all_counts = {
        width: full_recording_counts(spikes[retained], unit_indices[retained], len(ids),
                                     samples, width)
        for width in (50, 100, 200)
    }

    area_units = [np.flatnonzero(areas == area) for area in AREAS]
    n_matched = min(map(len, area_units))
    assert n_matched >= 3
    subset_rng = np.random.default_rng([SEED, mouse])
    samples_by_area = [
        [units] if len(units) == n_matched else
        [np.sort(subset_rng.choice(units, n_matched, replace=False)) for _ in range(SUBSETS)]
        for units in area_units
    ]

    rows = []
    for width, counts in all_counts.items():
        corr = np.corrcoef(counts, rowvar=False)
        assert np.isfinite(corr).all()
        np.fill_diagonal(corr, 0)
        for signed in ((False, True) if width == 100 else (False,)):
            method = "signed" if signed else "positive"
            for area, units, subsets in zip(AREAS, area_units, samples_by_area):
                rng = np.random.default_rng([SEED, mouse, area, width, int(signed)])
                values = [
                    best_modularity(corr[np.ix_(subset, subset)], signed, rng)
                    for subset in subsets
                ]
                rows.append(dict(
                    mouse=mouse, area=area, analysis=f"{method}_{width}ms",
                    recording_seconds=seconds, bins=len(counts), eligible_units=len(units),
                    matched_units=n_matched, subsets=len(subsets), restarts=RESTARTS,
                    excluded_spikes_outside_recording=np.count_nonzero(~in_recording),
                    modularity=np.mean(values),
                ))
    print(f"Q14 mouse {mouse} complete ({n_matched} matched units)", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "results")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        mouse_rows = [row for group in pool.map(analyze_mouse, repeat(args.data), MICE) for row in group]
    write_csv(args.output / "q14_mouse.csv", mouse_rows)

    summary = []
    for name in sorted({row["analysis"] for row in mouse_rows}):
        values = {(row["mouse"], row["area"]): row["modularity"]
                  for row in mouse_rows if row["analysis"] == name}
        matrix = np.array([[values[mouse, area] for area in AREAS] for mouse in MICE])
        assert np.isfinite(matrix).all()
        summarize(name, matrix, summary)
    write_csv(args.output / "q14_summary.csv", summary)


if __name__ == "__main__":
    main()
