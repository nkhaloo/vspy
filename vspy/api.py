
import math
from collections.abc import Mapping
import numpy as np
import tempfile
import pandas as pd
import soundfile as sf
from pathlib import Path
from scipy.signal import resample_poly, lfilter
from vspy.io import resolve_paths, read_wav
from vspy import registry
from vspy.align.textgrid import parse_textgrid, label_frames


from vspy.features.get_harmonics import get_harmonics
from vspy.features.get_formant_amplitudes import get_formant_amplitudes
from vspy.features.get_2k5k import get_2k5k
from vspy.features.spectral_tilts import compute_tilts
from vspy.features.get_cpp import get_cpp
from vspy.features.get_soe import get_soe
from vspy.features.get_hnr import get_hnr
from vspy.features.get_energy import get_energy
from vspy.features.get_nasality import NASALITY_COLUMNS
from vspy.features.get_spectral_moments import COLUMNS as SPECTRAL_COLUMNS

TARGET_FS = 16000
DEFAULT_FORMANT_SOURCE = "snack"
DEFAULT_F0_SOURCE = "straight"
F0_EXTRACTORS = {
    "straight": "f0_straight",
    "praat": "f0_praat",
    "snack": "f0_snack",
    "shr": "shrp",
}





SMOOTH_WIN = 20
SMOOTHED_COLUMNS = (
    'H1', 'H2', 'H4', 'A1', 'A2', 'A3', 'H2K', 'H5K',
    'H1c', 'H2c', 'H4c', 'A1c', 'A2c', 'A3c', 'H2Kc',
    'H1H2', 'H2H4', 'H1A1', 'H1A2', 'H1A3', 'H4H2K', 'H2KH5K',
    'H1H2u', 'H2H4u', 'H1A1u', 'H1A2u', 'H1A3u', 'H42Ku', 'H2KH5Ku',
    'CPP', 'HNR05', 'HNR15', 'HNR25', 'HNR35',
)


VOICESAUCE_AMPLITUDE_NAMES = {
    f'{name}u': name for name in ('H1', 'H2', 'H4', 'A1', 'A2', 'A3', 'H2K', 'H5K')
}
VOICESAUCE_CORRECTED_TILT_NAMES = {
    'H1H2c': 'H1H2',
    'H2H4c': 'H2H4',
    'H1A1c': 'H1A1',
    'H1A2c': 'H1A2',
    'H1A3c': 'H1A3',
    'H42Kc': 'H4H2K',
    'H2KH5Kc': 'H2KH5K',
}


def _normalize_tiers(tier):
    if tier is None:
        return []
    if isinstance(tier, str):
        return [tier]
    tiers = list(tier)
    if not tiers or not all(isinstance(name, str) and name for name in tiers):
        raise ValueError("tier must be a non-empty string or iterable of strings")
    return list(dict.fromkeys(tiers))


def _resample(y, fs, target=TARGET_FS):
    if fs == target:
        return y, fs
    g = math.gcd(int(fs), target)
    return resample_poly(y, target // g, int(fs) // g), target


def _smooth(df, smoothwin=SMOOTH_WIN):
    if not smoothwin:
        return df
    b = [1.0 / smoothwin] * smoothwin
    for col in SMOOTHED_COLUMNS:
        if col in df.columns:
            df[col] = lfilter(b, 1.0, df[col].to_numpy(dtype=float))
    return df



def _measure(features, tmp_path, path, y_16k, fs_16k, frameshift_ms, datalen,
             f0_col, formant_source, intervals, nasality_options, measure_derived):
    interval_options = {} if intervals is None else {"intervals": intervals}
    results = registry.run(
        features, tmp_path, frameshift_ms, datalen,
        straight_options=interval_options,
        spectral_wavfile=path,
        spectral_options=interval_options,
        nasality_options={**nasality_options, **interval_options},
        nasality_wavfile=path,
    )
    df = pd.DataFrame(index=pd.RangeIndex(datalen))
    for name, result in results.items():
        if isinstance(result, pd.DataFrame):
            result = result.drop(columns=["t_ms"], errors="ignore")
            df = pd.concat([df, result], axis=1)
        else:
            df[name] = result

    f1_col = f"F1_{formant_source}"
    f2_col = f"F2_{formant_source}"
    f3_col = f"F3_{formant_source}"

    has_f0 = f0_col in df.columns
    has_formants = all(c in df.columns for c in [f1_col, f2_col, f3_col])

    if measure_derived and has_f0 and has_formants:
        F0 = df[f0_col].to_numpy(dtype=float)
        F0 = np.where(np.isfinite(F0) & (F0 > 0), F0, np.nan)
        F1 = df[f1_col].to_numpy()
        F2 = df[f2_col].to_numpy()
        F3 = df[f3_col].to_numpy()

        H1, H2, H4 = get_harmonics(y_16k, fs_16k, F0)
        A1, A2, A3 = get_formant_amplitudes(y_16k, fs_16k, F0, F1, F2, F3)
        H2K, F2K, H5K = get_2k5k(y_16k, fs_16k, F0)

        df['H1'], df['H2'], df['H4'] = H1, H2, H4
        df['A1'], df['A2'], df['A3'] = A1, A2, A3
        df['H2K'], df['F2K'], df['H5K'] = H2K, F2K, H5K

        tilts = compute_tilts(H1, H2, H4, A1, A2, A3, H2K, F2K, H5K,
                              F0, F1, F2, F3, fs_16k)
        for col, arr in tilts.items():
            df[col] = arr

        df['CPP'] = get_cpp(y_16k, fs_16k, F0, frame_shift=frameshift_ms)

        df['Energy'] = get_energy(y_16k, fs_16k, F0, frame_shift=frameshift_ms)

        soe_df = get_soe(y_16k, fs_16k, F0, frameshift_ms=frameshift_ms)
        df['epoch'] = soe_df['epoch'].values
        df['SoE'] = soe_df['soe'].values

        HNR05, HNR15, HNR25, HNR35 = get_hnr(y_16k, fs_16k, F0, frameshift_ms=frameshift_ms)
        df['HNR05'] = HNR05
        df['HNR15'] = HNR15
        df['HNR25'] = HNR25
        df['HNR35'] = HNR35


    _smooth(df)

    # Give the existing series their VoiceSauce export names after smoothing.
    for name, source_column in (VOICESAUCE_AMPLITUDE_NAMES |
                                VOICESAUCE_CORRECTED_TILT_NAMES).items():
        if source_column in df.columns:
            df[name] = df[source_column]

    return df


EXTRACTOR_COLUMNS = {
    "shrp": ("f0", "shr"),
    "nasality": NASALITY_COLUMNS,
    "spectral_moments": SPECTRAL_COLUMNS,
    **{
        f"formants_{source}": tuple(f"{kind}{number}_{source}"
                                    for kind in ("F", "B") for number in range(1, 5))
        for source in ("praat", "snack")
    },
}
DERIVED_COLUMNS = (set(SMOOTHED_COLUMNS) | VOICESAUCE_AMPLITUDE_NAMES.keys()
                   | VOICESAUCE_CORRECTED_TILT_NAMES.keys() | {"F2K", "Energy", "epoch", "SoE"})


def _tier_plan(requested, driving_f0, driving_formants):
    names = [requested] if isinstance(requested, str) else requested
    if names is None:
        raise ValueError("Each tier must request at least one measurement")
    names = list(names)
    if not names or not all(isinstance(name, str) and name for name in names):
        raise ValueError("Each tier must request at least one measurement by name")
    columns_by_extractor = {
        name: EXTRACTOR_COLUMNS.get(name, (name,))
        for name in registry.REGISTRY | registry.RECORDING_FEATURES
    }
    extractors_by_column = {
        col: name for name, cols in columns_by_extractor.items() for col in cols
    }
    extractors, columns = [], []
    derived = False
    for name in names:
        if name in columns_by_extractor:
            extractors.append(name)
            columns.extend(columns_by_extractor[name])
        elif name in extractors_by_column:
            extractors.append(extractors_by_column[name])
            columns.append(name)
        elif name in DERIVED_COLUMNS:
            derived = True
            columns.append(name)
        else:
            raise ValueError(f"Unknown measurement: {name}")
    if derived:
        extractors.extend((driving_f0, driving_formants))
    return list(dict.fromkeys(extractors)), list(dict.fromkeys(columns)), derived


def vspy(source, output_file, features=None, frameshift_ms=1,
         textgrid_dir=None, tier=None,
         f0_source=DEFAULT_F0_SOURCE, formant_source=DEFAULT_FORMANT_SOURCE,
         nasality_p1search=950.0, nasality_tpnum=5, nasality_scoot=0.0, *,
         tier_features=None):
    """Extract measurements, optionally selecting them per TextGrid tier.

    tier_features maps tier names to extractor or output column names.
    Selected measurements are exported as <tier>__<column>.
    Request "alpha_ratio" or "hammarberg_index" explicitly for recording-level
    results in dB. Both use the same long-term average spectrum. Each value
    repeats on all selected rows for that recording.
    """
    output_path = Path(output_file).expanduser()
    if output_path.is_dir():
        raise IsADirectoryError(
            f"output_file must include a filename, not just a directory: {output_path}"
        )
    if not output_path.parent.is_dir():
        raise FileNotFoundError(
            f"Output directory does not exist: {output_path.parent}"
        )
    output_format = output_path.suffix.lower()
    if output_format not in {'.csv', '.parquet'}:
        raise ValueError("output_file must end in .csv or .parquet")
    if tier_features is not None:
        if tier is not None or features is not None:
            raise ValueError("Use tier_features by itself to specify tiers and measurements")
        if not isinstance(tier_features, Mapping):
            raise ValueError("tier_features must map tier names to measurements")
        tier = tier_features
    tiers = _normalize_tiers(tier)
    if (textgrid_dir is None) != (not tiers):
        raise ValueError("textgrid_dir and tier must be provided together")
    if f0_source not in F0_EXTRACTORS:
        raise ValueError(f"Unknown F0 source: {f0_source}")
    driving_f0 = F0_EXTRACTORS[f0_source]
    f0_col = "f0" if f0_source == "shr" else driving_f0
    formant_extractors = {"formants_praat", "formants_snack"}
    driving_formants = f"formants_{formant_source}"
    if driving_formants not in formant_extractors:
        raise ValueError(f"Unknown formant source: {formant_source}")
    if tier_features is None:
        features = list(registry.REGISTRY if features is None else features)
        # Recording-only requests do not need a driving pitch track.
        recording_only = bool(features) and all(
            name in registry.RECORDING_FEATURES for name in features
        )
        if not recording_only and driving_f0 not in features:
            features.append(driving_f0)
        if formant_extractors.intersection(features) and driving_formants not in features:
            features.append(driving_formants)
    tier_plans = {}
    output_names = {"t_ms", "filename", *tiers}
    if tier_features is not None:
        if len(output_names) != len(tiers) + 2:
            raise ValueError("Tier names cannot be t_ms or filename")
        for tier_name, requested in tier_features.items():
            plan = _tier_plan(requested, driving_f0, driving_formants)
            names = {f"{tier_name}__{column}" for column in plan[1]}
            if output_names.intersection(names):
                raise ValueError(f"Duplicate output column for tier {tier_name!r}")
            output_names.update(names)
            tier_plans[tier_name] = plan
    paths = resolve_paths(source)

    all_frames = []
    for path in paths:
        y, fs = read_wav(path)
        nasality_options = {
            'p1search': nasality_p1search,
            'tpnum': nasality_tpnum,
            'scoot': nasality_scoot,
        }
        tier_intervals = {}
        if tiers:
            textgrid_path = Path(textgrid_dir) / (path.stem + '.TextGrid')
            tier_intervals = {
                name: parse_textgrid(textgrid_path, name, round_times=False)
                for name in tiers
            }

        y_16k, fs_16k = _resample(y, fs)
        datalen = int(len(y_16k) / fs_16k * 1000 / frameshift_ms)

        df = pd.DataFrame({"t_ms": np.arange(datalen) * frameshift_ms})
        labels = {
            name: label_frames(intervals, datalen, frameshift_ms)
            for name, intervals in tier_intervals.items()
        }
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            sf.write(tmp_path, y_16k, fs_16k, subtype='PCM_16')
            y_16k, fs_16k = read_wav(tmp_path)
            if tier_plans:
                for name, (extractors, columns, derived) in tier_plans.items():
                    measurements = _measure(
                        extractors, tmp_path, path, y_16k, fs_16k, frameshift_ms,
                        datalen, f0_col, formant_source, tier_intervals[name],
                        nasality_options, derived,
                    )
                    on_tier = pd.Series(pd.notna(labels[name]), index=df.index)
                    selected = measurements[columns].where(on_tier, axis=0)
                    df = pd.concat([df, selected.add_prefix(f"{name}__")], axis=1)
            else:
                intervals = [interval for group in tier_intervals.values()
                             for interval in group] if tiers else None
                measurements = _measure(
                    features, tmp_path, path, y_16k, fs_16k, frameshift_ms, datalen,
                    f0_col, formant_source, intervals, nasality_options, True,
                )
                df = pd.concat([df, measurements], axis=1)
        finally:
            tmp_path.unlink(missing_ok=True)

        df["filename"] = path.name
        if labels:
            labeled = np.zeros(datalen, dtype=bool)
            for name, frame_labels in labels.items():
                df[name] = frame_labels
                labeled |= pd.notna(frame_labels)
            df = df[labeled]
        all_frames.append(df)

    combined = pd.concat(all_frames, ignore_index=True)
    if output_format == '.parquet':
        combined.to_parquet(output_path, index=False)
    else:
        combined.to_csv(output_path, index=False)
    return combined
