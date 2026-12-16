"""Raw L2 flux following Essentia Flux, which cites Tzanetakis and Cook (1999).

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


def get_spectral_flux_l2_essentia(frames):
    """Euclidean distance between raw linear magnitude spectra."""
    magnitude = _magnitudes(frames)
    change = np.diff(magnitude, axis=0)
    flux = np.full(len(magnitude), np.nan)
    flux[1:] = np.linalg.norm(change, axis=1)
    return flux
