"""Stationary spectral denoising for annotated mono vocalizations."""

import math
from numbers import Integral, Real

import numpy as np
from scipy import signal
from scipy.special import expit


_COMMON_DEFAULTS = {
    "max_attenuation_db": 12.0,
    "window": "hann",
    "nperseg": 1024,
    "nfft": 1024,
    "hop_length": 256,
    "guard_margin_s": 0.01,
    "min_noise_windows": 5,
}

_METHOD_DEFAULTS = {
    "spectral_gating": {"threshold_db": 3.0, "transition_db": 2.0},
    "wiener": {},
    "spectral_subtraction": {"subtraction_factor": 1.0},
}


def _resolve_denoising_config(denoising):
    """Validate the request and return JSON-compatible effective settings."""
    if denoising is None:
        return None
    if not isinstance(denoising, dict):
        raise TypeError("denoising must be a dictionary or None")

    method = denoising.get("method", "spectral_gating")
    if not isinstance(method, str) or method not in _METHOD_DEFAULTS:
        raise ValueError(f"Unknown denoising method: {method!r}")

    config = {"method": method, **_COMMON_DEFAULTS, **_METHOD_DEFAULTS[method]}
    unknown = denoising.keys() - config.keys()
    if unknown:
        names = ", ".join(sorted(repr(name) for name in unknown))
        raise ValueError(f"Unknown denoising parameters for {method}: {names}")

    config.update(denoising)

    for name in ("nperseg", "nfft", "hop_length", "min_noise_windows"):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"denoising {name} must be a positive integer")
        config[name] = int(value)

    if config["nperseg"] < 2:
        raise ValueError("denoising nperseg must be at least 2 for inverse STFT")
    if config["nfft"] < config["nperseg"]:
        raise ValueError("denoising nfft must be at least nperseg")
    if config["hop_length"] > config["nperseg"]:
        raise ValueError("denoising hop_length must not exceed nperseg")

    for name in ("max_attenuation_db", "guard_margin_s", *_METHOD_DEFAULTS[method]):
        value = config[name]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"denoising {name} must be a finite number")
        try:
            value = float(value)
        except OverflowError as error:
            raise ValueError(f"denoising {name} must be a finite number") from error
        if not math.isfinite(value):
            raise ValueError(f"denoising {name} must be a finite number")
        if name == "transition_db" and value <= 0:
            raise ValueError("denoising transition_db must be positive")
        if name not in {"threshold_db", "transition_db"} and value < 0:
            raise ValueError(f"denoising {name} must be nonnegative")
        config[name] = value

    window = config["window"]
    if not isinstance(window, str):
        raise ValueError("denoising window must be a named SciPy window")
    try:
        weights = signal.get_window(window, config["nperseg"])
    except ValueError as error:
        raise ValueError(f"Invalid denoising window: {window!r}") from error

    overlap = config["nperseg"] - config["hop_length"]
    if (
        not np.isfinite(weights).all()
        or weights.sum() == 0
        or not signal.check_NOLA(weights, config["nperseg"], overlap)
    ):
        raise ValueError("denoising window and hop must support STFT reconstruction")

    return config


def _compute_stft(audio, sample_rate, config):
    """Compute the one-sided complex STFT with boundary and hop padding."""
    return signal.stft(
        audio,
        fs=sample_rate,
        window=config["window"],
        nperseg=config["nperseg"],
        noverlap=config["nperseg"] - config["hop_length"],
        nfft=config["nfft"],
        boundary="zeros",
        padded=True,
    )


def _compute_istft(coefficients, original_length, sample_rate, config):
    """Invert the STFT and trim the extra samples from hop padding."""
    _, audio = signal.istft(
        coefficients,
        fs=sample_rate,
        window=config["window"],
        nperseg=config["nperseg"],
        noverlap=config["nperseg"] - config["hop_length"],
        nfft=config["nfft"],
        boundary=True,
    )
    return audio[:original_length]


def _select_noise_frames(times, audio_length, active_intervals, sample_rate, config):
    """Return the full-frame noise mask and its independent window count."""
    window_length = config["nperseg"]
    centers = np.rint(times * sample_rate).astype(int)
    starts = centers - window_length // 2
    ends = starts + window_length

    # Keep the window entirely within the original recording.
    valid = (starts >= 0) & (ends <= audio_length)
    guard_seconds = min(config["guard_margin_s"], audio_length / sample_rate)
    margin = math.ceil(guard_seconds * sample_rate)

    # Removing each overlap is equivalent to excluding the union of the intervals.
    for start, end in active_intervals:
        active_start = math.floor(start * sample_rate) - margin
        active_end = math.ceil(end * sample_rate) + margin
        overlap = (starts < active_end) & (ends > active_start)
        valid &= ~overlap

    # For equal-length frames, choosing the earliest available end maximizes
    # the number of disjoint windows. All valid frames still inform the profile.
    independent_windows = 0
    next_start = 0
    for start in starts[valid]:
        if start >= next_start:
            independent_windows += 1
            next_start = start + window_length

    return valid, independent_windows


def _clip_gain(gain, max_attenuation_db):
    min_gain = 10 ** (-max_attenuation_db / 20)
    return np.clip(gain, min_gain, 1.0)


def _spectral_gating_gain(
    observed_power, noise_power, *, threshold_db, transition_db, max_attenuation_db
):
    """Compute the approved soft gate from the observed-to-noise power ratio."""
    eps = np.finfo(np.float64).tiny
    ratio_db = 10 * (
        np.log10(np.maximum(observed_power, eps))
        - np.log10(np.maximum(noise_power, eps))
    )
    gain = expit((ratio_db - threshold_db) / transition_db)
    return _clip_gain(gain, max_attenuation_db)


def _wiener_gain(observed_power, noise_power, *, max_attenuation_db):
    """Compute the approved Wiener amplitude gain without power smoothing."""
    eps = np.finfo(np.float64).tiny
    signal_power = np.maximum(observed_power - noise_power, 0.0)
    gain = signal_power / np.maximum(signal_power + noise_power, eps)
    return _clip_gain(gain, max_attenuation_db)


def _spectral_subtraction_gain(
    observed_power, noise_power, *, subtraction_factor, max_attenuation_db
):
    """Subtract estimated noise power and convert the ratio to amplitude."""
    eps = np.finfo(np.float64).tiny
    signal_power = np.maximum(observed_power - subtraction_factor * noise_power, 0.0)
    gain = np.sqrt(signal_power / np.maximum(observed_power, eps))
    return _clip_gain(gain, max_attenuation_db)


_GAIN_FUNCTIONS = {
    "spectral_gating": _spectral_gating_gain,
    "wiener": _wiener_gain,
    "spectral_subtraction": _spectral_subtraction_gain,
}


def _denoise(audio, sample_rate, active_intervals, config):
    """Return native-rate audio and an applied or skipped processing record."""
    method = config["method"]
    result = {
        "status": "skipped",
        "config": dict(config),
        "input_sample_rate": int(sample_rate),
        "valid_noise_frames": 0,
        "independent_noise_windows": 0,
    }

    if not active_intervals:
        result["reason"] = "missing_active_intervals"
        return audio, result
    if len(audio) < config["nperseg"]:
        result["reason"] = "signal_too_short"
        return audio, result

    _, times, coefficients = _compute_stft(audio, sample_rate, config)
    noise_frames, independent_windows = _select_noise_frames(
        times, len(audio), active_intervals, sample_rate, config
    )
    result["valid_noise_frames"] = int(np.count_nonzero(noise_frames))
    result["independent_noise_windows"] = independent_windows

    if independent_windows < config["min_noise_windows"]:
        result["reason"] = "insufficient_noise_windows"
        return audio, result

    observed_power = np.abs(coefficients) ** 2
    noise_power = np.mean(observed_power[:, noise_frames], axis=1, keepdims=True)
    if not np.isfinite(observed_power).all() or not np.isfinite(noise_power).all():
        raise ValueError("Denoising produced non-finite spectral power")
    if not noise_power.any():
        result["reason"] = "zero_noise_profile"
        return audio, result

    gain = _GAIN_FUNCTIONS[method](
        observed_power,
        noise_power,
        max_attenuation_db=config["max_attenuation_db"],
        **{name: config[name] for name in _METHOD_DEFAULTS[method]},
    )
    processed = _compute_istft(coefficients * gain, len(audio), sample_rate, config)
    if processed.shape != audio.shape or not np.isfinite(processed).all():
        raise ValueError("Denoising produced invalid reconstructed audio")

    result["status"] = "applied"
    return processed, result
