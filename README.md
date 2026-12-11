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
We compared VSPY with VoiceSauce at 1 ms intervals on 90 excerpts from the
[Buckeye Corpus of Conversational Speech](https://buckeyecorpus.osu.edu/, a well as a UCSD-internal database collected by Ben Lang (PhD, UCSD) that contains 10 Arabic recordings, extracted from Sarde After Dinner Podcast. The comparison covers **3,478,975
aligned non-silence frames**, including 3,042,591 from Buckeye and 436,384
from the Sarde corpus.

Giving Buckeye and Sarde equal weight, mean Pearson correlations ranged
from 0.933 to 1.000 across 58 VoiceSauce measurements.

 **Orange** bars show Styler’s nasality measures and **teal** bars
show DiCanio’s full-interval spectral moments on the same datasets. 

![Pearson correlations for VoiceSauce, nasality, and spectral moments](evaluate/figures/pearson_r_original.png)

### VoiceSauce and vowel measurements on Garellek (2015)

We compared the same 58 VoiceSauce measurements across **69,298 aligned
frames** from 154 English word recordings [Garellek (2015)](https://doi.org/10.1121/1.4906155). Pearson’s R
for these VoiceSauce measures ranged from 0.925 to 1.000. We also compared 14 numeric measures from Styler’s nasality script at five points
per vowel, followed by four spectral moments from DiCanio’s script using
full-vowel averages. 

![Garellek correlations for VoiceSauce, vowel nasality, and vowel spectral moments](evaluate/figures/garellek_voicesauce_vowels.png)



### Fricative spectral moments on Garellek (2015)

The same recordings from Garelleck (2015) contain **52 annotated fricatives** (40 /s/ and 12 /f/). We used vspy to calculate spectral moments over the middle 80% of the fricative token, which we compared to Dicanio's script. 

![Middle-third Pearson correlations for 52 Garellek fricatives](evaluate/figures/garellek_fricative_moments.png)



 

