import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from vspy import vspy
from vspy.align.textgrid import label_frames


@pytest.mark.parametrize("shift", [1, 5, 10, 0.5, 2.5])
def test_labels_follow_frame_times(shift):
    intervals = [(-5, 0.25, "a"), (2.25, 10, "b"), (10, 15, "c"),
                 (19, 100, "d")]
    times = np.arange(20) * shift
    expected = [next((label for start, end, label in intervals
                      if start <= time < end), None) for time in times]
    assert label_frames(intervals, 20, shift).tolist() == expected


def test_default_shift_preserves_one_millisecond_labels():
    assert label_frames([(1, 3, "a")], 4).tolist() == [None, "a", "a", None]
    assert label_frames([], 0).tolist() == []


@pytest.mark.parametrize("shift", [0, -1, np.nan, np.inf])
def test_invalid_shift_is_rejected(shift):
    with pytest.raises(ValueError, match="finite and positive"):
        label_frames([], 10, shift)


def test_tier_features_keep_overlapping_measurements_independent(tmp_path):
    sample_rate = 16000
    time = np.arange(4800) / sample_rate
    frequency = np.where(time < 0.15, 1000, 3500)
    audio = tmp_path / "sample.wav"
    sf.write(audio, 0.3 * np.sin(2 * np.pi * frequency * time), sample_rate)
    audio.with_suffix(".TextGrid").write_text(
        'File type = "ooTextFile"\nObject class = "TextGrid"\n'
        'xmin = 0\nxmax = 0.3\ntiers? <exists>\nsize = 2\nitem []:\n'
        '    item [1]:\n        class = "IntervalTier"\n        name = "vowels"\n'
        '        xmin = 0\n        xmax = 0.3\n        intervals: size = 2\n'
        '        intervals [1]:\n            xmin = 0\n            xmax = 0.2\n'
        '            text = "a"\n'
        '        intervals [2]:\n            xmin = 0.2\n            xmax = 0.3\n'
        '            text = ""\n'
        '    item [2]:\n        class = "IntervalTier"\n        name = "fricatives"\n'
        '        xmin = 0\n        xmax = 0.3\n        intervals: size = 2\n'
        '        intervals [1]:\n            xmin = 0\n            xmax = 0.1\n'
        '            text = ""\n'
        '        intervals [2]:\n            xmin = 0.1\n            xmax = 0.3\n'
        '            text = "s"\n'
    )
    output = tmp_path / "features.csv"

    result = vspy(audio, output, textgrid_dir=tmp_path, tier_features={
        "vowels": ["spectral_cog", "f0_praat"],
        "fricatives": "spectral_moments",
    })

    assert set(result.columns) == {
        "t_ms", "filename", "vowels", "fricatives",
        "vowels__spectral_cog", "vowels__f0_praat",
        "fricatives__spectral_cog", "fricatives__spectral_sdev",
        "fricatives__spectral_skew", "fricatives__spectral_kurt",
    }
    assert len(result) == 300
    frames = result.set_index("t_ms")
    assert frames.loc[99, "vowels"] == "a"
    assert pd.isna(frames.loc[99, "fricatives__spectral_cog"])
    assert frames.loc[150, "vowels"] == "a"
    assert frames.loc[150, "fricatives"] == "s"
    assert frames.loc[150, "vowels__spectral_cog"] < frames.loc[150, "fricatives__spectral_cog"]
    assert pd.isna(frames.loc[200, "vowels__spectral_cog"])
    assert pd.isna(frames.loc[200, "vowels__f0_praat"])
    assert pd.read_csv(output).columns.tolist() == result.columns.tolist()
