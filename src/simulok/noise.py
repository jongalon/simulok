"""Noise power conversion and reproducible Gaussian sampling utilities."""

import math
from numbers import Integral, Real

import numpy as np


def _positive_finite(name: str, value: Real) -> float:
    """Return a strictly positive, finite real number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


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
