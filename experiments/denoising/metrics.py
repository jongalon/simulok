
"""Objective metrics for synthetic denoising experiments."""

import numpy as np
from scipy import signal


def noise_attenuation(noise, residual_noise):
    """Measure noise energy attenuation in decibels."""
    input_energy = np.sum(noise**2)
    output_energy = np.sum(residual_noise**2)

    # Noise attenuation is undefined for noise-free inputs.
    if input_energy == 0:
        return np.nan

    if output_energy == 0:
        return np.inf

    return 10 * np.log10(
        input_energy / output_energy
    )



def si_sdr(reference, estimate):
    """Compute zero-mean scale-invariant SDR in decibels."""
    reference = reference - np.mean(reference)
    estimate = estimate - np.mean(estimate)

    reference_energy = np.sum(reference**2)

    if reference_energy == 0:
        return np.nan

    # Project the estimated signal onto the clean reference.
    scale = np.dot(estimate, reference) / reference_energy

    target = scale * reference
    error = estimate - target

    target_energy = np.sum(target**2)
    error_energy = np.sum(error**2)

    if target_energy == 0:
        return -np.inf

    if error_energy == 0:
        return np.inf

    return 10 * np.log10(
        target_energy / error_energy
    )



def signal_distortion(reference, processed):
    """Measure normalized waveform distortion as a percentage."""
    reference_norm = np.linalg.norm(reference)

    if reference_norm == 0:
        return np.nan

    error_norm = np.linalg.norm(
        processed - reference
    )

    return 100 * error_norm / reference_norm



def energy_bandwidth(
    audio,
    sample_rate=48000,
):
    """Estimate the bandwidth containing 90% of spectral energy."""
    spectrum = np.fft.rfft(audio)
    frequencies = np.fft.rfftfreq(
        len(audio),
        d=1 / sample_rate,
    )

    power = np.abs(spectrum) ** 2

    # Account for negative-frequency energy in the one-sided FFT.
    if len(audio) % 2 == 0:
        power[1:-1] *= 2
    else:
        power[1:] *= 2

    total_energy = np.sum(power)

    if total_energy == 0:
        return np.nan

    cumulative = np.cumsum(power) / total_energy

    f05, f95 = np.interp(
        [0.05, 0.95],
        cumulative,
        frequencies,
    )

    return f95 - f05



def envelope_correlation(
    reference,
    processed,
    active_mask=None,
):
    """Measure Pearson correlation between amplitude envelopes."""
    reference_envelope = np.abs(
        signal.hilbert(reference)
    )

    processed_envelope = np.abs(
        signal.hilbert(processed)
    )

    # Extract active samples after computing continuous envelopes.
    if active_mask is not None:
        reference_envelope = reference_envelope[active_mask]
        processed_envelope = processed_envelope[active_mask]

    if (
        np.std(reference_envelope) == 0
        or np.std(processed_envelope) == 0
    ):
        return np.nan

    return np.corrcoef(
        reference_envelope,
        processed_envelope,
    )[0, 1]



def active_rms_change(
    reference,
    processed,
    active_mask,
):
    """Measure active RMS variation in decibels."""
    reference_rms = np.sqrt(
        np.mean(reference[active_mask] ** 2)
    )

    processed_rms = np.sqrt(
        np.mean(processed[active_mask] ** 2)
    )

    if reference_rms == 0:
        return np.nan

    if processed_rms == 0:
        return -np.inf

    return 20 * np.log10(
        processed_rms / reference_rms
    )




def temporal_shift(
    reference,
    processed,
    sample_rate=48000,
    max_shift_seconds=0.020,
):
    """Estimate global temporal displacement in samples."""
    correlation = signal.correlate(
        processed,
        reference,
        mode="full",
        method="fft",
    )

    lags = signal.correlation_lags(
        len(processed),
        len(reference),
        mode="full",
    )

    # Restrict the search to a small displacement interval.
    max_shift = round(
        max_shift_seconds * sample_rate
    )

    valid = np.abs(lags) <= max_shift

    return int(
        lags[valid][np.argmax(correlation[valid])]
    )



def harmonic_attenuation(reference, processed):
    """Measure the energy change of an isolated harmonic in dB.

    Negative values indicate harmonic attenuation.
    Zero indicates energy preservation.
    """
    reference_energy = np.sum(reference**2)
    processed_energy = np.sum(processed**2)

    if reference_energy == 0:
        return np.nan

    if processed_energy == 0:
        return -np.inf

    return 10 * np.log10(
        processed_energy / reference_energy
    )
