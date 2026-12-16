"""Normalized spectral flux after Tzanetakis and Cook (2002). This implementation uses unit-sum normalization.

Rows are frames; columns are matching linear-magnitude bins.
"""
import numpy as np


def _magnitudes(frames):
    if np.iscomplexobj(frames):
        raise ValueError("Pass linear magnitudes, e.g. abs(complex_spectrum).")
    frames = np.asarray(frames, dtype=float)
    if frames.ndim != 2 or frames.shape[1] == 0:
        raise ValueError("Expected a frames-by-frequency-bins matrix.")
    if np.any(frames < 0) or np.isinf(frames).any():
        raise ValueError("Magnitudes must be nonnegative; use NaN for missing data.")
    return frames


def get_spectral_flux_normalized_tzanetakis_cook(frames):
    """Squared distance between unit-sum spectra; silent frames have no shape."""
    magnitude = _magnitudes(frames)
    total = magnitude.sum(axis=1, keepdims=True)
    share = np.full_like(magnitude, np.nan)
    np.divide(magnitude, total, out=share, where=total > 0)
    change = np.diff(share, axis=0)
    flux = np.full(len(magnitude), np.nan)
    flux[1:] = np.sum(change ** 2, axis=1)
    return flux
