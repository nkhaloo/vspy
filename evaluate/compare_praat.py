"""Benchmark VSPY against standalone Praat on the previous UCLA vowel selection.

Run python -m evaluate.compare_praat --outdir evaluate/nasality/new_result
from the repository root with the Praat executable on PATH.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

from evaluate.compare import compute_general_metrics
from vspy.features.get_nasality import NASALITY_COLUMNS, get_nasality
from vspy.features.get_spectral_moments import get_spectral_moments

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "test/spectral_moments_vowel_results/praat_segments.csv"
NASALITY_WAV_DIR = ROOT / "evaluate/nasality/nasality_wavs"
ANNOTATION_COLUMNS = [
    "dataset", "filename", "tier", "tier_index", "interval", "label",
    "start_s", "end_s", "duration_s", "sample_rate",
]
MOMENTS = ("cog", "sdev", "skew", "kurt")
PICKER = 'directory$ = chooseDirectory$ ("Choose the directory containing sound files and textgrids")'


def run_praat(script, *arguments):
    result = subprocess.run(
        ["praat", "--run", str(script), *map(str, arguments)],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode:
        raise ValueError(result.stderr.strip())


def benchmark(job):
    wav, intervals = job
    errors = []
    result = {}
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        (stage / "audio.wav").symlink_to(wav)
        sound = parselmouth.Sound(str(wav))
        duration = sound.get_total_duration()
        sample_rate = sound.sampling_frequency
        frame_count = int(duration * 1000)
        if frame_count < 1:
            raise ValueError(f"Audio has no 1 ms frames: {wav}")
        grid = parselmouth.TextGrid(0, max(duration, intervals.end_s.max()), ["vowel"], [])
        for edge in sorted(set(intervals.start_s) | set(intervals.end_s)):
            if 0 < edge < grid.xmax:
                call(grid, "Insert boundary", 1, edge)

        def save_grid(labels):
            for row in intervals.itertuples():
                index = call(grid, "Get interval at time", 1, (row.start_s + row.end_s) / 2)
                call(grid, "Set interval text", 1, index, labels.get(row.interval, ""))
            grid.save_as_text_file(str(stage / "audio.TextGrid"))

        def spectral(rows):
            save_grid({row.interval: "vowel" for row in rows.itertuples()})
            (stage / "moments.txt").unlink(missing_ok=True)
            run_praat(ROOT / "spectral moments", directory + "/", "vowel", "moments",
                      1, sample_rate, 6, .015, 300)
            ref = pd.read_csv(stage / "moments.txt", sep="\t", quoting=3)
            if len(ref) != len(rows) or not np.allclose(ref.start, rows.start_s, atol=1e-6, rtol=0):
                raise ValueError("Praat spectral rows do not match the expected interval starts")
            return ref

        def nasal(rows):
            save_grid({row.interval: str(row.interval) for row in rows.itertuples()})
            run_praat(stage / "nasality.praat", 1, 1, ".wav", 950, 5,
                      "Full-Auto (No Human Intervention)", "no", "no", 0)
            ref = pd.read_csv(stage / "_nasalitylogv5.txt", sep="\t", quoting=3,
                              keep_default_na=False, na_values=["--undefined--"])
            ref = ref.rename(columns={"a1p1_compensated": "a1p1_Compensated", "vowel": "interval"})
            expected = np.array([np.linspace(r.start_s, r.end_s, 5) for r in rows.itertuples()])
            if (not np.array_equal(ref.interval, np.repeat(rows.interval, 5))
                    or not np.array_equal(ref.timepoint, np.tile(np.arange(1, 6), len(rows)))
                    or not np.allclose(ref.point_time, expected.ravel(), atol=5.1e-7, rtol=0)):
                raise ValueError("Praat nasality rows do not match the expected interval and timepoint")
            return ref

        resources = stage / "resources"
        resources.mkdir()
        # Full-auto uses the strings file as an empty progress seed.
        # The high-vowel list is loaded but unused with usevowels=0.
        for name in ("stringsfile", "highvowels"):
            (resources / f"{name}.txt").write_text("placeholder\n")
        source = (ROOT / "nasality praat script.txt").read_text()
        if source.count(PICKER) != 1:
            raise ValueError("Expected exactly one interactive directory picker")
        (stage / "nasality.praat").write_text(source.replace(PICKER, f'directory$ = "{directory}"'))

        for kind, runner in (("spectral", spectral), ("nasality", nasal)):
            try:
                batches = [(intervals, runner(intervals))]
            except (ValueError, subprocess.TimeoutExpired) as exc:
                batches = []
                if len(intervals) == 1:
                    errors.append((kind, intervals.interval.iloc[0], str(exc)))
                else:
                    for index, row in intervals.iterrows():
                        try:
                            one = intervals.loc[[index]]
                            batches.append((one, runner(one)))
                        except (ValueError, subprocess.TimeoutExpired) as single_error:
                            errors.append((kind, row.interval, str(single_error)))

            records = []
            if kind == "spectral" and batches:
                moments = get_spectral_moments(wav, datalen=frame_count).to_numpy()
                frame_times = np.arange(frame_count) / 1000
            for rows, reference in batches:
                for i, row in enumerate(rows.itertuples(index=False)):
                    annotation = row._asdict()
                    if kind == "spectral":
                        duration_s = row.end_s - row.start_s
                        for scope, trim in (("full", 0), ("middle80", .1)):
                            lo, hi = np.searchsorted(frame_times, [
                                row.start_s + trim * duration_s, row.end_s - trim * duration_s,
                            ])
                            values = pd.DataFrame(moments[lo:hi]).mean().to_numpy()
                            record = dict(annotation, scope=scope)
                            for name, value in zip(MOMENTS, values):
                                record[f"vspy_{name}"] = value
                                record[f"praat_{name}"] = reference.iloc[i][name]
                            records.append(record)
                    else:
                        # Evaluate separately so adjacent intervals retain independent durations
                        # when their endpoints round to the same VSPY frame.
                        actual = get_nasality(
                            wav, datalen=frame_count,
                            intervals=[(row.start_s * 1000, row.end_s * 1000, row.label)],
                        )
                        for _, ref in reference.iloc[i * 5:(i + 1) * 5].iterrows():
                            time = np.linspace(row.start_s, row.end_s, 5)[int(ref.timepoint) - 1]
                            frame = min(int(round(time / .001)), frame_count - 1)
                            record = dict(annotation, timepoint=ref.timepoint,
                                          point_time=ref.point_time, t_ms=frame,
                                          errorflag=ref.errorflag)
                            for name in NASALITY_COLUMNS:
                                record[f"vspy_{name}"] = actual.at[frame, name]
                                record[f"praat_{name}"] = ref[name]
                            records.append(record)
            result[kind] = records
    return result, errors


def summarize(table, features):
    records = []
    for feature in features:
        left, right = table[f"vspy_{feature}"], table[f"praat_{feature}"]
        if feature == "p0_id":
            valid = left.isin(["H1", "H2"]) & right.isin(["H1", "H2"])
            records.append(dict(feature=feature, n_total=len(table), n_valid=int(valid.sum()),
                                coverage=valid.mean(), accuracy=left[valid].eq(right[valid]).mean()))
        else:
            a, b = (pd.to_numeric(values, errors="coerce").to_numpy(float) for values in (left, right))
            with np.errstate(invalid="ignore", divide="ignore"):
                metrics = compute_general_metrics(a, b, len(table))
            records.append(dict(feature=feature, **metrics))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--sanity-only", action="store_true")
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=False)

    # Use only annotations from the prior result and rerun both Praat references.
    intervals = pd.read_csv(MANIFEST, usecols=ANNOTATION_COLUMNS, keep_default_na=False)
    if args.sanity_only:
        intervals = intervals.loc[intervals.dataset.eq("sanity")]
    sanity = {p.name: p for p in (ROOT / "test/sanity test").rglob("*.wav")}
    jobs = []
    for (dataset, filename, _), rows in intervals.groupby(["dataset", "filename", "tier_index"]):
        if dataset == "sanity":
            wav = sanity[filename]
        else:
            wav = NASALITY_WAV_DIR / filename
            if not wav.is_file():
                wav = ROOT / "test/wav" / filename
        jobs.append((wav, rows.sort_values("start_s")))

    paired = {"spectral": [], "nasality": []}
    errors = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        for index, (job, (result, failures)) in enumerate(zip(jobs, pool.map(benchmark, jobs)), 1):
            for kind, records in result.items():
                paired[kind].extend(records)
            errors.extend((job[0].name, *failure) for failure in failures)
            if index % 250 == 0 or index == len(jobs):
                print(f"Processed {index}/{len(jobs)} recordings/tiers", flush=True)

    pd.DataFrame(errors, columns=["filename", "analysis", "interval", "error"]).to_csv(
        args.outdir / "errors.csv", index=False,
    )
    for kind, records in paired.items():
        table = pd.DataFrame(records)
        table.to_csv(args.outdir / f"{kind}_pairs.csv", index=False)
        if kind == "spectral":
            groups = list(table.groupby("scope"))
            features = MOMENTS
        else:
            groups = [("all_praat_rows", table), ("unflagged_praat_rows", table.loc[table.errorflag.eq("None")])]
            features = NASALITY_COLUMNS
        metrics = [dict(subset=subset, **row) for subset, group in groups for row in summarize(group, features)]
        pd.DataFrame(metrics).to_csv(args.outdir / f"{kind}_metrics.csv", index=False)


if __name__ == "__main__":
    main()
