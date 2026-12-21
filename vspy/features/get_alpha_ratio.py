"""Recording-level alpha ratio from the same gated spectrum as HI."""

import numpy as np

from vspy.features._ltas import FREQUENCIES_HZ, gated_ltas


def alpha_ratio_from_ltas(ltas):
    """Sum linear power in each band before converting the ratio to dB."""
    low_power = ltas[(FREQUENCIES_HZ > 0) & (FREQUENCIES_HZ < 1000)].sum()
    high_power = ltas[(FREQUENCIES_HZ >= 1000) & (FREQUENCIES_HZ <= 5000)].sum()
    if low_power <= 0 or high_power <= 0:
        return np.nan
    return float(10 * np.log10(high_power / low_power))


def get_alpha_ratio(y, fs, *, low_band_hz=500.0, threshold_db=-15.0):
    """Return the high-to-low power ratio in dB for one mono recording.

    Use the 1 kHz split and 5 kHz upper limit of openSMILE's cSpectral,
    excluding DC. Average power over retained frames before taking the
    ratio. The low_band_hz and threshold_db settings control frame selection
    only. Return NaN for an undefined ratio or an unusable recording.
    """
    ltas = gated_ltas(y, fs, low_band_hz=low_band_hz, threshold_db=threshold_db)
    return alpha_ratio_from_ltas(ltas)
