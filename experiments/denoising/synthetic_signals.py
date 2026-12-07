
"""Synthetic acoustic signals for controlled denoising experiments."""

import numpy as np


def generate_clean_signal(
    signal_type,
    sample_rate=48000,
    harmonic=None,
):
    """Generate a synthetic acoustic signal with known active intervals.

    Supported signal types:
        S01: AM sinusoid.
        S02: Harmonic AM sinusoid.
        S03: AM linear chirp.
        S04: Harmonic AM linear chirp.

    harmonic : int or None
        If None, generate the complete signal.
        If 1, 2, or 3, generate only the selected harmonic
        with its original relative amplitude.

    Returns
    -------
    audio : ndarray
        Clean synthetic waveform.
    active_intervals : list of tuples
        Active intervals expressed in seconds.
    """
    valid_types = ("S01", "S02", "S03", "S04")

    if signal_type not in valid_types:
        raise ValueError("Unknown signal type.")

    if harmonic not in (None, 1, 2, 3):
        raise ValueError("Unknown harmonic number.")

    if harmonic in (2, 3) and signal_type in ("S01", "S03"):
        raise ValueError("The selected signal has no higher harmonics.")

    duration = 2.0
    pulse_duration = 0.2

    n_samples = round(duration * sample_rate)
    audio = np.zeros(n_samples, dtype=np.float64)

    pulse_starts = (0.3, 0.9, 1.5)

    # Vary attack and release times to evaluate temporal preservation.
    envelope_parameters = (
        (0.100, 0.100),
        (0.010, 0.050),
        (0.050, 0.010),
    )

    active_intervals = []

    for start, (attack, release) in zip(
        pulse_starts, envelope_parameters
    ):
        start_idx = round(start * sample_rate)
        n_pulse = round(pulse_duration * sample_rate)
        end_idx = start_idx + n_pulse

        t = np.arange(n_pulse) / sample_rate

        # Construct a raised-cosine amplitude envelope.
        envelope = np.ones(n_pulse)

        attack_mask = t < attack
        release_mask = t >= pulse_duration - release

        envelope[attack_mask] = 0.5 * (
            1 - np.cos(np.pi * t[attack_mask] / attack)
        )

        envelope[release_mask] = 0.5 * (
            1 - np.cos(
                np.pi * (pulse_duration - t[release_mask])
                / release
            )
        )

        # Define the fundamental phase.
        if signal_type in ("S01", "S02"):
            phase = 2 * np.pi * 3000 * t

        else:
            f_start = 1500
            f_end = 4000

            chirp_rate = (
                f_end - f_start
            ) / pulse_duration

            phase = 2 * np.pi * (
                f_start * t + 0.5 * chirp_rate * t**2
            )

        # pulse = np.sin(phase)

        # # Include weak harmonics at -20 and -40 dB.
        # if signal_type in ("S02", "S04"):
        #     pulse += 0.1 * np.sin(2 * phase)
        #     pulse += 0.01 * np.sin(3 * phase)

        # Define the original relative harmonic amplitudes.
        harmonic_amplitudes = {1: 1.0, 2: 0.1, 3: 0.01}

        if harmonic is not None:

            # Generate an isolated harmonic for fidelity analysis.
            pulse = harmonic_amplitudes[harmonic] * np.sin(
                harmonic * phase
            )

        else:

            # Generate the complete reference signal.
            pulse = np.sin(phase)

            if signal_type in ("S02", "S04"):
                pulse += 0.1 * np.sin(2 * phase)
                pulse += 0.01 * np.sin(3 * phase)

        audio[start_idx:end_idx] = envelope * pulse

        active_intervals.append(
            (start_idx / sample_rate, end_idx / sample_rate)
        )

    return audio, active_intervals



def generate_noise(
    n_samples,
    noise_type="white",
    seed=42,
):
    """Generate reproducible zero-mean, unit-RMS noise."""
    rng = np.random.default_rng(seed)

    noise = rng.standard_normal(n_samples)

    if noise_type == "pink":

        # Shape white noise to obtain an approximate 1/f PSD.
        spectrum = np.fft.rfft(noise)
        frequencies = np.fft.rfftfreq(n_samples)

        weights = np.zeros_like(frequencies)

        # Exclude DC to avoid division by zero.
        weights[1:] = 1 / np.sqrt(frequencies[1:])

        spectrum *= weights

        noise = np.fft.irfft(
            spectrum,
            n=n_samples,
        )

    elif noise_type != "white":
        raise ValueError("Unknown noise type.")

    # Standardize the noise before SNR adjustment.
    noise -= np.mean(noise)
    noise /= np.sqrt(np.mean(noise**2))

    return noise



def create_active_mask(
    n_samples,
    active_intervals,
    sample_rate=48000,
):
    """Convert active intervals into a sample-level Boolean mask."""
    mask = np.zeros(n_samples, dtype=bool)

    for start, end in active_intervals:
        start_idx = round(start * sample_rate)
        end_idx = round(end * sample_rate)

        mask[start_idx:end_idx] = True

    return mask


def add_noise_at_snr(
    clean,
    noise,
    active_mask,
    snr_db,
):
    """Add noise at a target SNR measured over active samples.

    Returns
    -------
    noisy : ndarray
        Mixture of the clean signal and scaled noise.
    scaled_noise : ndarray
        Noise realization at the requested SNR.
    """
    # Estimate both powers over the same active samples.
    signal_power = np.mean(clean[active_mask] ** 2)
    noise_power = np.mean(noise[active_mask] ** 2)

    target_ratio = 10 ** (snr_db / 10)

    scale = np.sqrt(
        signal_power / (noise_power * target_ratio)
    )

    # Apply the same scale to the entire noise realization.
    scaled_noise = scale * noise

    noisy = clean + scaled_noise

    return noisy, scaled_noise
