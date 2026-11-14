
"""Utilities for preparing acoustic signals for simulation."""

import math
import numpy as np
import warnings
from math import gcd
from scipy.signal import resample_poly
from simulok.call_catalog import CallCatalog


def resample_audio(audio, source_rate, target_rate):
    """Resample a mono signal using polyphase filtering.

    Returns a float64 array without modifying the input.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    for name, rate in (
        ("source_rate", source_rate),
        ("target_rate", target_rate),
    ):
        if isinstance(rate, (bool, np.bool_)) or not isinstance(
            rate, (int, np.integer)
        ) or rate <= 0:
            raise ValueError(f"{name} must be a positive integer")

    if source_rate == target_rate:
        return audio.copy()

    common_divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // common_divisor
    down = int(source_rate) // common_divisor

    return resample_poly(audio, up, down)


def calculate_rms(audio, sample_rate=None, active_intervals=None):
    """Calculate global RMS or RMS over the union of active intervals.

    Intervals are expressed in seconds relative to the signal start.
    Missing or empty intervals result in global RMS.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    if active_intervals:
        if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
            sample_rate, (int, np.integer)
        ) or sample_rate <= 0:
            raise ValueError("A positive integer sample_rate is required")

        duration = audio.size / sample_rate
        mask = np.zeros(audio.size, dtype=bool)

        for start, end in active_intervals:
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or start >= end
                or end > duration
            ):
                raise ValueError("Invalid active interval")

            # Select samples whose timestamps lie within [start, end).
            first = math.ceil(start * sample_rate)
            last = math.ceil(end * sample_rate)
            mask[first:last] = True

        if not mask.any():
            raise ValueError("Active intervals contain no audio samples")

        audio = audio[mask]

    return float(np.sqrt(np.mean(np.square(audio))))


def calculate_peak(audio):
    """Calculate the maximum absolute amplitude of a mono signal."""
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    return float(np.max(np.abs(audio)))



def calculate_target_level(
    levels, strategy="fixed", target_level=0.1
):
    """Determine the target amplitude from measured signal levels."""
    valid_strategies = {"fixed", "mean", "median", "p95"}

    if strategy not in valid_strategies:
        raise ValueError(f"Invalid target strategy: {strategy}")

    if strategy == "fixed":
        if (
            isinstance(target_level, (bool, np.bool_))
            or not isinstance(target_level, (int, float, np.number))
            or not np.isfinite(target_level)
            or target_level <= 0
        ):
            raise ValueError("target_level must be positive and finite")
        return float(target_level)

    levels = np.asarray(levels, dtype=np.float64)

    if levels.ndim != 1 or levels.size == 0:
        raise ValueError("Levels must be a nonempty 1D array")

    if not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("All levels must be positive and finite")

    if strategy == "mean":
        return float(np.mean(levels))
    if strategy == "median":
        return float(np.median(levels))

    return float(np.percentile(levels, 95))


def normalize_audio(audio, original_level, target_level):
    """Scale a mono signal to a target amplitude level.

    Returns the normalized float64 audio and the applied scale factor.
    No clipping or limiting is performed.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    for name, level in (
        ("original_level", original_level),
        ("target_level", target_level),
    ):
        if (
            isinstance(level, (bool, np.bool_))
            or not isinstance(level, (int, float, np.number))
            or not np.isfinite(level)
            or level <= 0
        ):
            raise ValueError(f"{name} must be positive and finite")

    factor = float(target_level / original_level)
    normalized = audio * factor

    if not np.isfinite(factor) or not np.isfinite(normalized).all():
        raise ValueError("Normalization produced non-finite values")

    return normalized, factor



def prepare_catalog(
    catalog,
    sample_rate=192000,
    normalization="active_rms",
    target_strategy="fixed",
    target_level=0.1,
):
    """Prepare all catalog vocalizations for acoustic simulation.

    Resample and normalize each signal without modifying source WAV files.

    Returns
    -------
    dict
        Dictionary indexed by call_id containing prepared float32 audio,
        sample rate, measurement method, amplitude levels, normalization
        factor, and active intervals.
    """
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")

    valid_methods = {"active_rms", "global_rms", "peak"}
    if normalization not in valid_methods:
        raise ValueError(f"Invalid normalization method: {normalization}")

    call_ids = catalog.list_calls()
    if not call_ids:
        raise ValueError("Cannot prepare an empty catalog")

    # First pass: resample and measure every vocalization.
    prepared = {}
    levels = []

    for call_id in call_ids:
        call = catalog.get_call(call_id)
        audio, source_rate = call.load_audio()

        audio = resample_audio(audio, source_rate, sample_rate)

        method = normalization
        intervals = call.active_intervals

        if normalization == "active_rms":
            if not intervals:
                method = "global_rms"
                warnings.warn(
                    f"{call_id}: no active intervals; using global RMS",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if method == "active_rms":
            level = calculate_rms(audio, sample_rate, intervals)
        elif method == "global_rms":
            level = calculate_rms(audio)
        else:
            level = calculate_peak(audio)

        if level == 0:
            raise ValueError(
                f"{call_id}: measured amplitude is zero"
            )

        if level < 1e-6:
            warnings.warn(
                f"{call_id}: very low amplitude ({level:.3e})",
                RuntimeWarning,
                stacklevel=2,
            )

        prepared[call_id] = {
            "audio": audio,
            "sample_rate": int(sample_rate),
            "measurement_method": method,
            "original_level": level,
            "target_level": None,
            "normalization_factor": None,
            "active_intervals": (
                list(intervals) if intervals else None
            ),
        }

        levels.append(level)

    # Calculate one shared target from the measured catalog levels.
    target = calculate_target_level(
        levels,
        strategy=target_strategy,
        target_level=target_level,
    )

    # Second pass: normalize every vocalization.
    for call_id, record in prepared.items():
        audio, factor = normalize_audio(
            record["audio"],
            original_level=record["original_level"],
            target_level=target,
        )

        audio = audio.astype(np.float32)

        if not np.isfinite(audio).all():
            raise ValueError(
                f"{call_id}: float32 conversion produced non-finite values"
            )

        if calculate_peak(audio) > 1:
            warnings.warn(
                f"{call_id}: normalized peak exceeds 1",
                RuntimeWarning,
                stacklevel=2,
            )

        record["audio"] = audio
        record["target_level"] = target
        record["normalization_factor"] = factor

    return prepared
