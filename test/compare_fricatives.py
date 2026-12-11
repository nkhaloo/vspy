"""Benchmark locally annotated fricatives against the original Praat script."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from test.compare_spectral_moments import MOMENTS, ROOT, process_file

# Preserve corpus transcription distinctions unless a label is a known variant.
SEGMENT_LABELS = frozenset('s z sr zj x X x1 x! x_ v h hl'.split())
LABELS = {
    'segment': SEGMENT_LABELS,
    'segments': SEGMENT_LABELS,
    'seg': SEGMENT_LABELS | {'f', 'fh', 'sh', 'xh', 'hlh'},
    'phones': frozenset({'s', 'f', 'S'}),
    'vot': SEGMENT_LABELS,
}


def collect_jobs(stage):
    audio = {path.stem: path for path in (ROOT / 'test/wav').iterdir()
             if path.suffix.lower() == '.wav'}
    for grid in sorted((ROOT / 'test/textgrid').iterdir()):
        if grid.suffix.lower() == '.textgrid' and grid.stem in audio:
            yield audio[grid.stem], grid, 'corpus', stage, False
    for grid in sorted((ROOT / 'test/sanity test').rglob('*.TextGrid')):
        wav = grid.with_suffix('.wav')
        if wav.exists():
            yield wav, grid, 'sanity', stage, False


def summarize(comparison):
    for label, group in comparison.groupby('label'):
        for scope in ('full', 'middle80', 'dicanio'):
            for moment in MOMENTS:
                columns = [f'vspy_{scope}_{moment}', f'praat_{moment}']
                pairs = group[columns].replace([np.inf, -np.inf], np.nan).dropna()
                a, b = (pairs[column].to_numpy() for column in columns)
                ccc = np.nan
                if len(pairs) >= 2:
                    da, db = a - a.mean(), b - b.mean()
                    denominator = np.mean(da**2 + db**2) + (a.mean() - b.mean())**2
                    if denominator:
                        ccc = 2 * np.mean(da * db) / denominator
                yield dict(label=label, scope=scope, moment=moment, ccc=ccc,
                           paired_intervals=len(pairs), intervals=len(group),
                           recordings=group.filename.nunique(),
                           frame_positions=(None if scope == 'dicanio' else group[f'{scope}_frame_count'].sum()),
                           valid_frames=(None if scope == 'dicanio' else group[f'{scope}_valid_frames'].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--outdir', type=Path, required=True)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=False)
    rows, errors = [], []
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        (stage / 'frames').mkdir()
        (stage / 'praat_raw').mkdir()
        jobs = list(collect_jobs(stage))
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            process = partial(process_file, fricative_labels=LABELS)
            for index, (results, failures, _) in enumerate(pool.map(process, jobs), 1):
                rows.extend(results)
                errors.extend(failures)
                if index % 1000 == 0 or index == len(jobs):
                    print(f'Scanned {index:,}/{len(jobs):,} files, found {len(rows):,} paired rows', flush=True)
    comparison = pd.DataFrame(rows)
    comparison['original_label'] = comparison['label']
    comparison['label'] = comparison['label'].str.strip()
    # The final sound in greatness_t_b is written S. The five other
    # annotated greatness recordings write the same final sound as s.
    uppercase_s = comparison['filename'].eq('greatness_t_b.wav') & comparison['label'].eq('S')
    comparison.loc[uppercase_s, 'label'] = 's'
    comparison = comparison.drop_duplicates(['dataset', 'filename', 'label', 'start_s', 'end_s'])
    comparison.to_csv(args.outdir / 'intervals.csv', index=False)
    pd.DataFrame(summarize(comparison)).to_csv(args.outdir / 'ccc.csv', index=False)
    (args.outdir / 'errors.json').write_text(json.dumps(errors, indent=2))
    print(f'{len(comparison):,} unique intervals, {len(errors)} issues')


if __name__ == '__main__':
    main()
