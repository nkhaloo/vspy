"""Low-frequency gating and a recording-level long-term average power spectrum."""

import numpy as np
from scipy.signal import resample_poly


_SAMPLE_RATE = 16000
_WINDOW = 400  # 25 ms
_HOP = 160     # 10 ms
_EDGE_MS = 50  # Exclude boundary frames as in the F0 calibration.
FREQUENCIES_HZ = np.fft.rfftfreq(_WINDOW, 1 / _SAMPLE_RATE)


def gated_ltas(y, fs, *, low_band_hz=500.0, threshold_db=-15.0):
    """Compute a mono recording's mean linear power at FREQUENCIES_HZ.

    Keep frames whose low-band power falls no more than 15 dB below the
    recording's 95th percentile by default. These settings were selected
    on Buckeye using Snack/Praat voicing agreement as a reference.
    """
    if not np.isfinite(fs) or fs < 10000 or int(fs) != fs:
        raise ValueError("LTAS requires an integer sample rate of at least 10000 Hz")
    if not np.isfinite(low_band_hz) or not _SAMPLE_RATE / _WINDOW <= low_band_hz <= 2000:
        raise ValueError("low_band_hz must be between 40 and 2000 Hz")
    if not np.isfinite(threshold_db):
        raise ValueError("threshold_db must be finite")
    if np.iscomplexobj(y) or np.ndim(y) != 1:
        raise ValueError("Expected a one-dimensional real waveform")
    y = np.asarray(y, dtype=float)
    if not y.size or not np.isfinite(y).all():
        return np.full_like(FREQUENCIES_HZ, np.nan)
    if fs != _SAMPLE_RATE:
        y = resample_poly(y, _SAMPLE_RATE, int(fs))

    # Match the 1 ms reference grid used for calibration, independent of
    # the output table's frame shift. Centers start at 50 ms, then 60 ms, ...
    samples_per_ms = _SAMPLE_RATE // 1000
    last_ms = len(y) // samples_per_ms - 1
    first = _EDGE_MS * samples_per_ms - _WINDOW // 2
    stop = (last_ms - _EDGE_MS) * samples_per_ms - _WINDOW // 2
    if stop <= first:
        return np.full_like(FREQUENCIES_HZ, np.nan)
    frames = np.lib.stride_tricks.sliding_window_view(y, _WINDOW)[first:stop:_HOP]
    low_band = (FREQUENCIES_HZ > 0) & (FREQUENCIES_HZ <= low_band_hz)
    window = np.hanning(_WINDOW)

    # Bound temporary FFT memory even for long recordings.
    def power_spectra(block):
        return np.abs(np.fft.rfft(block * window, axis=1)) ** 2

    batch_size = 4096
    low_power = np.empty(len(frames))
    for start in range(0, len(frames), batch_size):
        block = frames[start:start + batch_size]
        low_power[start:start + len(block)] = power_spectra(block)[:, low_band].sum(axis=1)

    p95 = np.percentile(low_power, 95)
    if p95 <= 0:
        return np.full_like(FREQUENCIES_HZ, np.nan)
    with np.errstate(divide="ignore"):
        keep = 10 * np.log10(low_power / p95) >= threshold_db
    if not keep.any():
        return np.full_like(FREQUENCIES_HZ, np.nan)

    ltas = np.zeros_like(FREQUENCIES_HZ)
    for start in range(0, len(frames), batch_size):
        block = frames[start:start + batch_size]
        selected = keep[start:start + len(block)]
        if selected.any():
            ltas += power_spectra(block[selected]).sum(axis=0)
    return ltas / keep.sum()
