"""Compare middle-third frame means with DiCanio's adapted Praat script."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from test.compare_fricatives import LABELS, MOMENTS, ROOT, collect_jobs, process_file


def main():
    source = subprocess.check_output(
        ['git', 'show', 'e5569b39:spectral moments'], cwd=ROOT, text=True)
    trim = 'threshold = 0.1*(intvl_end-intvl_start)'
    if source.count(trim) != 1:
        raise ValueError('Unexpected DiCanio script')
    names = {p.stem for p in (ROOT / 'test/straight_results/files').glob('*.csv')}
    rows = []
    with TemporaryDirectory() as directory:
        stage = Path(directory)
        for folder in ('frames', 'praat_raw'):
            (stage / folder).mkdir()
        script = stage / 'third.praat'
        script.write_text(source.replace(trim, 'threshold = durval / 3'))
        for job in collect_jobs(stage):
            if job[2] != 'corpus' or job[0].stem not in names:
                continue
            results, errors, _ = process_file(job, LABELS, script)
            if errors:
                raise ValueError(errors)
            rows.extend(results)

    tokens = pd.DataFrame(rows)
    tokens['label'] = tokens.label.str.strip().str.lower()
    print(tokens.label.value_counts(), tokens.middle_third_frame_count.describe())
    if tokens.filename.nunique() != 52 or tokens.label.value_counts().to_dict() != {'s': 40, 'f': 12}:
        raise ValueError('Unexpected Garellek token set')
    scores = {}
    columns = ['filename', 'label', 'start_s', 'end_s', 'middle_third_frame_count']
    for moment in MOMENTS:
        a, b = 'praat_' + moment, 'vspy_middle_third_' + moment
        columns.extend([a, b])
        if not np.isfinite(tokens[[a, b]]).all().all():
            raise ValueError(f'Missing values for {moment}')
        scores[moment] = tokens[a].corr(tokens[b])
    print(scores)
    out = ROOT / 'evaluate/results'
    tokens[columns].to_csv(out / 'garellek_fricative_tokens.csv', index=False)
    pd.Series(scores, name='pearson_r').rename_axis('feature').round(6).to_csv(
        out / 'garellek_fricatives.csv')


if __name__ == '__main__':
    main()
