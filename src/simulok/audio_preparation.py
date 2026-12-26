"""Utilities for preparing acoustic signals for simulation."""

import math
from math import gcd

import numpy as np
from scipy.signal import resample_poly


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
