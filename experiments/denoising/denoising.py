
"""Shared spectral processing functions for denoising experiments."""

import numpy as np
from scipy import signal
from scipy.special import expit 


def compute_stft(
    audio,
    sample_rate=48000,
    window_length=1024,
    hop_length=256,
):
    """Compute the complex STFT of a mono audio signal."""
    frequencies, times, coefficients = signal.stft(
        audio,
        fs=sample_rate,
        window="hann",
        nperseg=window_length,
        noverlap=window_length - hop_length,
        nfft=window_length,
        boundary="zeros", # allow zero-padding to handle edge effects
        padded=True, # allow covering the entire signal with STFT frames
    )

    return frequencies, times, coefficients


def compute_istft(
    coefficients,
    original_length,  # The original length of the audio signal before STFT.
    sample_rate=48000,
    window_length=1024,
    hop_length=256,
):
    """Reconstruct audio and restore its original length."""
    _, audio = signal.istft(
        coefficients,
        fs=sample_rate,
        window="hann",
        nperseg=window_length,
        noverlap=window_length - hop_length,
        nfft=window_length,
        boundary=True,
    )

    return audio[:original_length]


def estimate_noise_power(coefficients, noise_frames):
    """Estimate mean noise power from noise-only STFT frames."""
    # noise_frames is a boolean array indicating which frames are noise-only.
    noise_coefficients = coefficients[:, noise_frames]

    if noise_coefficients.shape[1] == 0:
        raise ValueError("No noise-only frames available.")

    return np.mean(
        np.abs(noise_coefficients) ** 2,
        axis=1,
        keepdims=True, # Keep the frequency dimension for broadcasting
    )


def apply_spectral_gain(coefficients, gain):
    """Apply a real-valued spectral gain to complex STFT coefficients."""
    return coefficients * gain



def select_noise_frames(
    times,
    audio_length,
    active_intervals,
    sample_rate=48000,
    window_length=1024,
    margin_seconds=0.010,
):
    """Select complete STFT frames outside active intervals."""
    centers = np.rint(times * sample_rate).astype(int)

    starts = centers - window_length // 2
    ends = starts + window_length

    # Exclude frames containing artificial padding.
    valid = (starts >= 0) & (ends <= audio_length)

    margin = int(np.ceil(margin_seconds * sample_rate))

    # Exclude frames overlapping expanded active intervals.
    for start, end in active_intervals:
        active_start = int(np.floor(start * sample_rate)) - margin
        active_end = int(np.ceil(end * sample_rate)) + margin

        overlap = (starts < active_end) & (ends > active_start)
        valid &= ~overlap

    return valid



def spectral_gating_gain(
    observed_power,
    noise_power,
    threshold_db=3.0,
    softness_db=2.0,
    max_attenuation_db=12.0,
):
    """Compute a stationary soft spectral gating mask.

    The gain is determined by the local observed-to-noise
    power ratio using a smooth sigmoid transition.
    """
    eps = np.finfo(np.float64).tiny

    # Compute the local observed-to-noise power ratio in dB.
    ratio_db = 10 * (
        np.log10(np.maximum(observed_power, eps))
        - np.log10(np.maximum(noise_power, eps))
    )

    # Use a smooth transition instead of a hard threshold.
    gain = expit(
        (ratio_db - threshold_db) / softness_db
    )

    # Limit attenuation to preserve weak signal components.
    min_gain = 10 ** (-max_attenuation_db / 20)

    return np.clip(gain, min_gain, 1.0)



def wiener_gain(
    observed_power,
    noise_power,
    max_attenuation_db=12.0,
):
    """Compute a spectral Wiener gain without power smoothing."""
    eps = np.finfo(np.float64).tiny

    # Estimate clean signal power under an additive noise model.
    signal_power = np.maximum(
        observed_power - noise_power, 0.0
    )

    # Compute the Wiener amplitude gain.
    gain = signal_power / np.maximum(
        signal_power + noise_power, eps
    )

    # Limit attenuation to preserve weak signal components.
    min_gain = 10 ** (-max_attenuation_db / 20)

    return np.clip(gain, min_gain, 1.0)



def spectral_subtraction_gain(
    observed_power,
    noise_power,
    subtraction_factor=1.0,
    max_attenuation_db=12.0,
):
    """Compute an amplitude gain using power spectral subtraction."""
    eps = np.finfo(np.float64).tiny

    # Subtract the estimated noise power and prevent negative values.
    signal_power = np.maximum(
        observed_power - subtraction_factor * noise_power,
        0.0,
    )

    # Convert the power ratio into an amplitude gain.
    gain = np.sqrt(
        signal_power / np.maximum(observed_power, eps)
    )

    # Limit attenuation to preserve weak signal components.
    min_gain = 10 ** (-max_attenuation_db / 20)

    return np.clip(gain, min_gain, 1.0)
