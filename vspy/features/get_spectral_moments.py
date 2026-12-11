"""Spectral moments on moving frames or DiCanio-style annotated intervals."""

from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call

from vspy.io import read_wav


COLUMNS = ("spectral_cog", "spectral_sdev", "spectral_skew", "spectral_kurt")


def get_interval_spectral_moments(sound, start_s, end_s, window_ms=15,
                                  high_pass_cutoff=300):
    """Measure one token with DiCanio v4.0 time averaging at the native rate."""
    fs = sound.sampling_frequency
    if not np.isfinite(window_ms) or window_ms <= 0:
        raise ValueError("window_ms must be finite and positive")
    if not np.isfinite(high_pass_cutoff) or not 0 < high_pass_cutoff < fs / 2:
        raise ValueError("Interval high_pass_cutoff must be between zero and Nyquist")
    window_s = window_ms / 1000
    bin_count = int(np.floor(fs / 2 * window_s + 1.5))
    if bin_count < 2:
        raise ValueError("window_ms must span at least two samples")
    # The reference uses a one-based column index computed from a nominal
    # bin spacing, then reads the actual frequencies from the final spectrum.
    first_bin = int(np.ceil(high_pass_cutoff / (fs / 2 / (bin_count - 1)))) - 1
    trim_s = 0.1 * (end_s - start_s)
    missing = np.full(len(COLUMNS), np.nan)
    if not np.isfinite(trim_s) or trim_s <= 0:
        return missing

    try:
        segment = sound.extract_part(start_s + trim_s, end_s - trim_s,
                                     parselmouth.WindowShape.RECTANGULAR)
        filtered = call(segment, "Filter (stop Hann band)", 0, high_pass_cutoff, 1)
        step_s = ((filtered.duration - window_s) * 6 / 5) / 6
        margin_s = (window_s - step_s) / 2
        power = np.zeros(bin_count - first_bin)
        for index in range(1, 7):
            right = step_s * index + margin_s
            left = right - (window_s + 0.0001)
            window = filtered.extract_part(left, right, parselmouth.WindowShape.HANNING,
                                           preserve_times=True)
            spectrum = window.to_spectrum(fast=False)
            if spectrum.nx < bin_count:
                return missing
            bins = spectrum.values[:, first_bin:bin_count]
            power += np.sum(bins ** 2, axis=0)
    except parselmouth.PraatError:
        return missing

    total = power.sum()
    if not np.isfinite(total) or total <= 0:
        return missing
    frequencies = spectrum.xs()[first_bin:bin_count]
    weights = power / total
    cog = np.sum(frequencies * weights)
    delta = frequencies - cog
    variance = np.sum(delta ** 2 * weights)
    if variance <= 0:
        return np.array([cog, 0., np.nan, np.nan])
    return np.array([cog, np.sqrt(variance),
                     np.sum(delta ** 3 * weights) / variance ** 1.5,
                     np.sum(delta ** 4 * weights) / variance ** 2 - 3])


def get_spectral_moments(wavfile, frameshift_ms=1, datalen=None,
                         window_ms=None, high_pass_cutoff=300, intervals=None):
    """Return COG/SD in Hz and dimensionless skewness/excess kurtosis.

    With intervals in (start_ms, end_ms, label) form, each interval receives
    its DiCanio moments from six 15 ms spectra over the middle 80%. The result
    is repeated over frames in the interval. Earlier intervals take priority
    for overlapping frames. Without intervals, use centered 25 ms frames.
    Incomplete windows and zero-power spectra produce NaNs. Frequencies below
    high_pass_cutoff are excluded. No resampling or voicing mask is applied.
    """
    if not np.isfinite(frameshift_ms) or frameshift_ms <= 0:
        raise ValueError("frameshift_ms must be finite and positive")
    if intervals is not None:
        sound = load_spectral_sound(wavfile)
        if datalen is None:
            datalen = int(sound.duration * 1000 / frameshift_ms)
        times_ms = np.arange(datalen) * frameshift_ms
        values = np.full((datalen, len(COLUMNS)), np.nan)
        assigned = np.zeros(datalen, dtype=bool)
        for start_ms, end_ms, label in intervals:
            if label.strip().casefold() in {"", "sil", "[sil]", "silence"}:
                continue
            start, end = np.searchsorted(times_ms, [start_ms, end_ms])
            available = ~assigned[start:end]
            if available.any():
                interval_frames = values[start:end]
                interval_frames[available] = get_interval_spectral_moments(
                    sound, start_ms / 1000, end_ms / 1000,
                    15 if window_ms is None else window_ms, high_pass_cutoff)
                assigned[start:end] = True
        return pd.DataFrame(values, columns=COLUMNS)
    if window_ms is None:
        window_ms = 25
    if not np.isfinite(window_ms) or window_ms <= 0:
        raise ValueError("window_ms must be finite and positive")
    y, fs = read_wav(wavfile)
    if not np.isfinite(high_pass_cutoff) or not 0 <= high_pass_cutoff < fs / 2:
        raise ValueError("high_pass_cutoff must be between zero and Nyquist")
    if datalen is None:
        datalen = int(len(y) / fs * 1000 / frameshift_ms)
    # A large hop expands the window so adjacent frames remain contiguous
    # rather than leaving unanalyzed gaps between them.
    effective_window_ms = max(window_ms, frameshift_ms)
    size = int(np.floor(effective_window_ms * fs / 1000 + 0.5))
    if size < 3:
        raise ValueError("window_ms must span at least three samples")
    frequencies = np.fft.rfftfreq(size, 1 / fs)
    keep = frequencies >= high_pass_cutoff
    frequencies = frequencies[keep]
    window = np.hanning(size)
    values = np.full((datalen, 4), np.nan)
    for k in range(datalen):
        center = int(np.floor(k * frameshift_ms * fs / 1000 + 0.5))
        start = center - size // 2
        if start < 0 or start + size > len(y):
            continue
        power = np.abs(np.fft.rfft(y[start:start + size] * window))[keep] ** 2
        total = power.sum()
        if not np.isfinite(total) or total <= 0:
            continue
        weights = power / total
        cog = np.sum(frequencies * weights)
        delta = frequencies - cog
        variance = np.sum(delta ** 2 * weights)
        values[k, :2] = cog, np.sqrt(variance)
        if variance > 0:
            values[k, 2] = np.sum(delta ** 3 * weights) / variance ** 1.5
            values[k, 3] = np.sum(delta ** 4 * weights) / variance ** 2 - 3
    return pd.DataFrame(values, columns=COLUMNS)


def load_spectral_sound(wavfile):
    """Read WAV with Praat's sample handling, with VSPY decoding for MP3."""
    if Path(wavfile).suffix.lower() == ".mp3":
        y, fs = read_wav(wavfile)
        return parselmouth.Sound(y, sampling_frequency=fs)
    return parselmouth.Sound(str(wavfile))
