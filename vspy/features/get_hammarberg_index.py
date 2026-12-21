"""Recording-level Hammarberg index from a gated mean power spectrum."""

import numpy as np

from vspy.features._ltas import FREQUENCIES_HZ, gated_ltas


def hammarberg_index_from_ltas(ltas):
    """Compare peak powers below 2 kHz and from 2 to 5 kHz in dB."""
    low_peak = ltas[(FREQUENCIES_HZ > 0) & (FREQUENCIES_HZ < 2000)].max()
    high_peak = ltas[(FREQUENCIES_HZ >= 2000) & (FREQUENCIES_HZ <= 5000)].max()
    if low_peak <= 0 or high_peak <= 0:
        return np.nan
    return float(10 * np.log10(low_peak / high_peak))


def get_hammarberg_index(y, fs, *, low_band_hz=500.0, threshold_db=-15.0):
    """Return one HI in dB for a mono waveform, or NaN if it is undefined."""
    ltas = gated_ltas(y, fs, low_band_hz=low_band_hz, threshold_db=threshold_db)
    return hammarberg_index_from_ltas(ltas)
