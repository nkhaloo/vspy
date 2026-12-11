"""Regenerate all three README charts from the saved Pearson correlations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent


def correlations(name):
    return pd.read_csv(ROOT / 'results' / f'{name}.csv', index_col='feature')['pearson_r']


def plot_fricatives():
    values = correlations('garellek_fricatives').rename({
        'cog': 'Center of gravity', 'sdev': 'Standard deviation',
        'skew': 'Skewness', 'kurt': 'Excess kurtosis',
    })
    plot(values, 'garellek_fricative_moments.png', '#208575')


def plot(values, filename, color, *, group_gap=0):
    fig, ax = plt.subplots(figsize=(8, max(2.7, .225 * len(values) + .8)),
                           layout='constrained')
    ax.set_axisbelow(True)
    ax.grid(axis='x', color='#eaeaea')
    positions = []
    offset = 0
    for i in range(len(values)):
        if group_gap and i and color[i] != color[i - 1]:
            offset += group_gap
        positions.append(i + offset)
    ax.barh(positions, values, color=color, height=.75)
    ax.set_yticks(positions, values.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel('Pearson’s R')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    fig.savefig(ROOT / 'figures' / filename, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fricatives', action='store_true',
                        help='Recompute and plot only the middle-third fricative comparison')
    if parser.parse_args().fricatives:
        from evaluate.garellek_fricatives import main as compare
        compare()
        plot_fricatives()
        return

    voicesauce_blue = '#23649f'
    main_values = correlations('buckeye_sarde')
    garellek = correlations('garellek')
    plot(main_values, 'pearson_r.png', voicesauce_blue)
    # Match the original VoiceSauce, Styler and DiCanio palette.
    nasality = garellek.loc['amp_p0':'vwl_duration'].index
    moments = {'cog', 'sdev', 'skew', 'kurt'}
    colors = ['#278273' if name in moments else
              '#bb5728' if name in nasality else '#28649c'
              for name in garellek.index]
    plot(garellek, 'garellek_voicesauce_vowels.png', colors, group_gap=.85)
    plot_fricatives()


if __name__ == '__main__':
    main()
