
"""Shared spectral processing functions for denoising experiments."""

import numpy as np
from scipy import signal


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
