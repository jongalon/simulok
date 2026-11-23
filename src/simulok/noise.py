"""Reference signal power and reproducible independent Gaussian noise.

Noise power refers to the prepared call before free-field propagation.
Spatial correlation and event/recorder seed assignment belong to later modules.
"""

import math
from numbers import Integral, Real

import numpy as np
import soundfile as sf

from simulok.audio_preparation import calculate_rms
from simulok.call import Call


def _positive_finite(name: str, value: Real) -> float:
    """Return a strictly positive, finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def calculate_reference_power(call: Call) -> float:
    """Measure the digital mean-square reference power of a prepared call.

    Use the effective preparation measurement method. ``active_rms`` measures
    the union of active intervals; ``global_rms`` and ``peak`` use the full WAV.
    This function checks preparation metadata but cannot independently prove
    the call belongs to a finalized prepared catalog.
    """
    if not isinstance(call, Call):
        raise TypeError("call must be a Call")
    if not isinstance(call.metadata, dict):
        raise ValueError("call must have preparation metadata")
    preparation = call.metadata.get("preparation")
    if not isinstance(preparation, dict):
        raise ValueError("call must have preparation metadata")

    method = preparation.get("measurement_method")
    if method not in ("active_rms", "global_rms", "peak"):
        raise ValueError("Invalid preparation measurement_method")

    expected_rate = preparation.get("sample_rate")
    if (isinstance(expected_rate, (bool, np.bool_))
            or not isinstance(expected_rate, Integral) or expected_rate <= 0):
        raise ValueError("Invalid preparation sample_rate")

    info = sf.info(call.audio_path)
    if info.format != "WAV" or info.subtype != "FLOAT" or info.channels != 1:
        raise ValueError("Prepared audio must be mono FLOAT WAV")
    if info.samplerate != expected_rate:
        raise ValueError("WAV sample rate differs from preparation metadata")

    audio, sample_rate = call.load_audio()
    if np.asarray(audio).ndim != 1:
        raise ValueError("Prepared audio must be mono")
    if method == "active_rms":
        if not call.active_intervals:
            raise ValueError("active_rms requires active intervals")
        rms = calculate_rms(audio, sample_rate, call.active_intervals)
    else:
        # Peak normalization still uses global mean-square reference power.
        rms = calculate_rms(audio)

    power = rms * rms
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError("Reference power must be finite and positive")
    return float(power)


def calculate_noise_power(reference_power: float, snr_ref_db: float) -> float:
    """Compute expected noise power for a pre-propagation reference SNR."""
    power = _positive_finite("reference_power", reference_power)
    if isinstance(snr_ref_db, (bool, np.bool_)) or not isinstance(snr_ref_db, Real):
        raise TypeError("snr_ref_db must be a real number")
    snr = float(snr_ref_db)
    if not math.isfinite(snr):
        raise ValueError("snr_ref_db must be finite")

    # A logarithmic calculation avoids overflow in 10 ** (snr / 10).
    log_noise_power = math.log(power) - snr * (math.log(10.0) / 10.0)
    try:
        noise_power = math.exp(log_noise_power)
    except OverflowError as exc:
        raise ValueError("Noise power is not representable") from exc
    if not math.isfinite(noise_power) or noise_power <= 0.0:
        raise ValueError("Noise power is not representable")
    return float(noise_power)


def generate_white_gaussian_noise(
    n_samples: int, noise_power: float, seed: int,
) -> np.ndarray:
    """Draw one float64 N(0, noise_power) realization with a local RNG.

    Variance is expected, not enforced for a finite realization. Different
    recorders require different seeds, assigned by a future execution engine.
    """
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, Integral):
        raise TypeError("n_samples must be a positive integer")
    if n_samples <= 0:
        raise ValueError("n_samples must be a positive integer")
    power = _positive_finite("noise_power", noise_power)
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, Integral):
        raise TypeError("seed must be a non-negative integer")
    if seed < 0:
        raise ValueError("seed must be a non-negative integer")

    rng = np.random.default_rng(int(seed))
    samples = rng.normal(loc=0.0, scale=math.sqrt(power), size=int(n_samples))
    if not np.isfinite(samples).all():
        raise ValueError("Generated noise contains non-finite samples")
    return samples
