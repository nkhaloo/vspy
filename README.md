# vspy
VoiceSauce Python (VSPY) is a Python implementation of UCLA's
[VoiceSauce](https://www.phonetics.ucla.edu/voicesauce/). It also includes
nasality measurements adapted from Dr. Will Styler's [Nasality AutoMeasurement
Praat script](https://github.com/stylerw/styler_praat_scripts/blob/master/nasality_automeasure/NasalityAutomeasure.praat)
and spectral-moment measurements adapted from Dr. Christian DiCanio's [spectral
moments Praat script](https://www.acsu.buffalo.edu/~cdicanio/scripts/Time_averaging_for_fricatives_4.0.praat).

## Features

With just an audio source and an output path, `vspy()` runs the full feature
set, including VoiceSauce measures, spectral moments, and nasality:

- Pitch: `f0_straight`, `f0_praat`, `f0_snack`, `f0` (SHR pitch), and `shr`.
- Praat formants and bandwidths: `F1_praat` through `F4_praat` and `B1_praat` through `B4_praat`.
- Snack formants and bandwidths: `F1_snack` through `F4_snack` and `B1_snack` through `B4_snack`.
- Harmonic amplitudes: `H1`, `H2`, and `H4`.
- Formant-region amplitudes: `A1`, `A2`, and `A3`.
- Spectral-band measurements: `H2K`, `F2K`, and `H5K`.
- Formant-corrected amplitudes: `H1c`, `H2c`, `H4c`, `A1c`, `A2c`, `A3c`, and `H2Kc`.
- Uncorrected amplitudes also use the VoiceSauce names `H1u`, `H2u`, `H4u`, `A1u`, `A2u`, `A3u`, `H2Ku`, and `H5Ku`.
- Spectral tilts use both `u` and `c` suffixes on the VoiceSauce names `H1H2`, `H2H4`, `H1A1`, `H1A2`, `H1A3`, `H42K`, and `H2KH5K`. The legacy unsuffixed tilt names, including `H4H2K`, also carry the corrected values.
- Cepstral peak prominence: `CPP`.
- Harmonics-to-noise ratios: `HNR05`, `HNR15`, `HNR25`, and `HNR35`.
- Energy: `Energy`.
- Strength of excitation: `epoch` and `SoE`.
- Spectral moments: `spectral_cog`, `spectral_sdev`, `spectral_skew`, and `spectral_kurt`.
- Nasality: `amp_p0`, `freq_p0`, `p0_id`, `p0prominence`, `a1p0_h1`, `a1p0_h2`, `a1p0_h3`, `a1p0`, `a1p0_compensated`, `freq_p1`, `amp_p1`, `a1p1`, `a1p1_Compensated`, `a3p0`, and `vwl_duration`.

The default hop is 1 ms. Without a TextGrid, spectral moments use centered
25 ms windows. With a TextGrid, VSPY uses DiCanio’s interval method at the
original sample rate. It averages six 15 ms power spectra from the middle 80%
of each labeled interval before calculating the four moments. The interval’s
values are repeated across its output frames. When tiers share measurement
columns through `tier`, the first requested tier takes priority for
overlapping intervals. Silence labels are skipped.

Nasality and framewise spectral-moment windows expand to the hop length for
hops longer than 25 ms.

## Installation

Python 3.9 or newer is required.

```bash
pip install -e .
```

Dependencies are NumPy, SciPy, pandas, PyArrow, SoundFile, praat-parselmouth,
librosa, and pydub.

## Sample code

Import package
```python
from vspy import vspy
```
Run on a single audio file
```python
df = vspy(
    # every vspy call needs a path to where your WAV files are
    source = "/path/to/audio.wav",
    # and a path to where the output should be saved
    output_file="/path/to/results/voice_features.csv",
)
```

Run a folder of WAV files:
```python
df = vspy(
    source = "/path/to/wavs/",
    output_file="/path/to/results/voice_features.csv",
)
```

Run on a folder of WAV files and corresponding textgrids
```python
df = vspy(
    source="/path/to/audio_files/",
    # textgrid directory
    textgrid_dir="/path/to/textgrid_files/",
    # one tier name, or a list of tier names
    tier=["word", "vowel"],
    output_file="/path/to/results/voice_features.csv",
)
```

Run different measurements on each TextGrid tier in one call. Use extractor
names to select a group of measurements or column names to select individual
ones.

```python
df = vspy(
    source="audio/",
    output_file="features.csv",
    textgrid_dir="textgrids/",
    tier_features={
        "vowels": ["nasality", "F1_praat", "F2_praat"],
        "fricatives": ["spectral_moments"],
    },
)
```

Output columns include `vowels__F1_praat` and `fricatives__spectral_cog`.
Each tier keeps its own measurements where tiers overlap, and its columns
are blank outside its labeled intervals. The tier label columns are also
included.

You can request the same measurement on both tiers and compare the results
using their separate output columns.

```python
df = vspy(
    "audio/", "cog.csv",
    textgrid_dir="textgrids/",
    tier_features={"vowels": "spectral_cog", "fricatives": "spectral_cog"},
)
```

Really big files can also be saved as a parquet 
```python
df = vspy(
    source="/path/to/audio_files/",
    output_file="/path/to/results/voice_features.parquet",
)
```

### Tunable parameters

- `features=None`: run every registered extractor. Supply a list of extractor
  names to run a subset.
- `frameshift_ms=1`: time in milliseconds between analysis frames. TextGrid
  labels follow each frame's `t_ms`: interval starts are included and ends
  are excluded.
- `textgrid_dir=None`: directory containing matching `.TextGrid` files.
- `tier=None`: TextGrid tier used to label and select intervals. Pass one tier
  name or a list such as `["word", "vowel"]`. Each selected tier gets its own
  output column, and frames labeled on any selected tier are retained.
- `tier_features=None`: mapping from tier names to extractor or measurement
  names. Use with `textgrid_dir` in place of `tier` and `features`.
- `f0_source="straight"`: pitch track used by dependent measurements. Available
  sources are `"straight"`, `"praat"`, `"snack"`, and `"shr"`.
- `formant_source="snack"`: selects the formant frequencies used for A1–A3 peak searches and spectral tilt corrections. Set it to `"praat"` to use Praat for both.
  Available sources are `"praat"` and `"snack"`.
- `nasality_p1search=950.0`: center frequency in Hz of the P1 search region.
- `nasality_tpnum=5`: number of nasality measurement points per file or
  selected TextGrid interval.
- `nasality_scoot=0.0`: distance in seconds that the first and last nasality
  measurement points move inward from interval boundaries.

## Evaluation

### VoiceSauce comparison

We compared aligned non-silence frames from 90 excerpts drawn from a subset
of the [Buckeye Corpus of Conversational Speech](https://buckeyecorpus.osu.edu/),
10 recordings from a UC San Diego internal Arabic dataset (SARDE), and 154
recordings in the [restored VoiceSauce benchmark](test/straight_results/report.md).
We extracted acoustic measurements at 1 ms hops and compared **3,548,273
aligned frames**, representing **3,548,273 ms** of analyzed audio (about
59 minutes). This includes 3,042,591 ms from Buckeye, 436,384 ms from SARDE,
and 69,298 ms from the restored benchmark. Across these three datasets,
Pearson's R ranged from 0.924 to 1.000 for the evaluated VoiceSauce measurements.

### Praat script comparisons

The nasality and spectral-moment comparisons shown here used only annotated
vowels. We selected 7,482 intervals from explicitly named `vowel` or `vowels`
TextGrid tiers across 3,716 recordings, including the sanity-check recordings.
We excluded blank labels, silence, and intervals marked bad.

- **Nasality.** We compared five measurement points per vowel with Styler's
  Praat script v5.9 (2017), for a total of 37,410 points. Across all Praat
  rows, A1–P0 and A1–P1 each reached about 0.97 for both Pearson's R and Lin's
  concordance correlation coefficient (CCC). P0 prominence had the lowest
  agreement (R = 0.480, CCC = 0.451). The categorical P0 identifier matched
  97.9% of paired values. [Styler's script](https://github.com/stylerw/styler_praat_scripts/blob/master/nasality_automeasure/README.md)
- **Spectral moments.** In the vowel comparison against DiCanio's Praat
  script v4.0 (2021), Pearson's R ranged from 0.801 to 0.899 for VSPY's
  full-interval summaries and from 0.836 to 0.927 for its middle-80%
  summaries. [DiCanio's script](https://www.acsu.buffalo.edu/~cdicanio/scripts.html)

The CSV preserves dataset and subset results. Numeric correlations use finite
pairs after median-absolute-deviation outlier filtering. The plot averages
Pearson's R equally across the three VoiceSauce datasets and uses all Praat
rows for nasality and full intervals for spectral moments.

[Download the Pearson's R and CCC results](evaluate/results/metrics.csv)

![Horizontal bars showing Pearson correlations for VoiceSauce, Styler, and DiCanio measurements](evaluate/figures/pearson_r.png)
