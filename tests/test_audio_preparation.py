
"""Tests for acoustic signal preparation utilities."""

import numpy as np
import pytest


from simulok.audio_preparation import (
    resample_audio,
    calculate_rms,
    calculate_peak,
    calculate_target_level,
    normalize_audio,
)


def test_resample_duration():
    audio = np.ones(16000)
    result = resample_audio(audio, 16000, 192000)

    assert len(result) == 192000
    assert result.dtype == np.float64


def test_resample_same_rate():
    audio = np.array([0.1, 0.2, 0.3])
    result = resample_audio(audio, 16000, 16000)

    np.testing.assert_array_equal(result, audio)
    assert result is not audio


def test_resample_preserves_input():
    audio = np.arange(100, dtype=float)
    original = audio.copy()

    resample_audio(audio, 16000, 48000)

    np.testing.assert_array_equal(audio, original)


def test_resample_rejects_invalid_rate():
    with pytest.raises(ValueError):
        resample_audio(np.ones(100), 16000, 0)


def test_resample_rejects_multichannel():
    with pytest.raises(ValueError):
        resample_audio(np.ones((100, 2)), 16000, 192000)


def test_global_rms():
    audio = np.array([1.0, -1.0, 1.0, -1.0])

    assert calculate_rms(audio) == pytest.approx(1.0)


def test_active_rms():
    audio = np.array([0.0, 0.0, 1.0, -1.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.5, 1.0)],
    )

    assert result == pytest.approx(1.0)


def test_multiple_active_intervals():
    audio = np.array([1.0, 0.0, 0.0, 1.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.0, 0.25), (0.75, 1.0)],
    )

    assert result == pytest.approx(1.0)


def test_overlapping_active_intervals():
    audio = np.array([1.0, 2.0, 3.0, 4.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.0, 0.75), (0.5, 1.0)],
    )

    expected = np.sqrt(np.mean(audio**2))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("intervals", [None, []])
def test_rms_without_active_intervals(intervals):
    audio = np.array([0.0, 1.0])

    result = calculate_rms(
        audio,
        sample_rate=2,
        active_intervals=intervals,
    )

    assert result == pytest.approx(np.sqrt(0.5))


def test_rms_rejects_interval_outside_duration():
    with pytest.raises(ValueError):
        calculate_rms(
            np.ones(10),
            sample_rate=10,
            active_intervals=[(0.5, 1.5)],
        )


def test_rms_rejects_interval_without_samples():
    with pytest.raises(ValueError):
        calculate_rms(
            np.ones(10),
            sample_rate=10,
            active_intervals=[(0.01, 0.02)],
        )


def test_peak():
    audio = np.array([-0.8, 0.3, 0.5])

    assert calculate_peak(audio) == pytest.approx(0.8)


def test_silent_signal_measurements():
    audio = np.zeros(100)

    assert calculate_rms(audio) == 0.0
    assert calculate_peak(audio) == 0.0


def test_nonfinite_audio_rejected():
    audio = np.array([0.0, np.nan])

    with pytest.raises(ValueError):
        calculate_rms(audio)

    with pytest.raises(ValueError):
        calculate_peak(audio)

    with pytest.raises(ValueError):
        resample_audio(audio, 16000, 48000)



def test_resample_preserves_frequency():
    """Verify that upsampling preserves a sinusoid's frequency."""
    source_rate = 16000
    target_rate = 192000
    frequency = 1000
    duration = 1.0

    time = np.arange(source_rate) / source_rate
    audio = np.sin(2 * np.pi * frequency * time)

    result = resample_audio(audio, source_rate, target_rate)

    # Identify the dominant frequency in the resampled signal.
    spectrum = np.abs(np.fft.rfft(result))
    frequencies = np.fft.rfftfreq(len(result), 1 / target_rate)
    dominant_frequency = frequencies[np.argmax(spectrum)]

    assert dominant_frequency == pytest.approx(frequency, abs=1.0)


def test_resample_suppresses_aliasing():
    """Verify that downsampling attenuates out-of-band frequencies."""
    source_rate = 192000
    target_rate = 16000
    frequency = 20000
    duration = 1.0

    time = np.arange(source_rate) / source_rate
    audio = np.sin(2 * np.pi * frequency * time)

    result = resample_audio(audio, source_rate, target_rate)

    # Exclude filter transients near the signal boundaries.
    trimmed = result[100:-100]
    output_rms = calculate_rms(trimmed)

    assert output_rms < 0.01



@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("mean", 0.04),
        ("median", 0.03),
        ("p95", 0.074),
    ],
)
def test_target_strategies(strategy, expected):
    """Verify statistical target level calculations."""
    levels = [0.01, 0.03, 0.03, 0.05, 0.08]

    result = calculate_target_level(levels, strategy=strategy)

    assert result == pytest.approx(expected)


def test_fixed_target():
    result = calculate_target_level(
        [], strategy="fixed", target_level=0.1
    )
    assert result == pytest.approx(0.1)


def test_invalid_target_strategy():
    with pytest.raises(ValueError):
        calculate_target_level([0.1], strategy="invalid")


@pytest.mark.parametrize("levels", [[], [0.0, 0.1], [-0.1, 0.1]])
def test_invalid_statistical_levels(levels):
    with pytest.raises(ValueError):
        calculate_target_level(levels, strategy="mean")


def test_normalize_audio():
    audio = np.array([0.0, 0.2, -0.2])
    original = audio.copy()

    normalized, factor = normalize_audio(
        audio, original_level=0.2, target_level=0.1
    )

    assert factor == pytest.approx(0.5)
    np.testing.assert_allclose(normalized, audio * 0.5)
    np.testing.assert_array_equal(audio, original)


def test_normalization_reaches_target_rms():
    audio = np.array([0.1, -0.2, 0.3, -0.4])
    original_level = calculate_rms(audio)

    normalized, _ = normalize_audio(
        audio, original_level, target_level=0.1
    )

    assert calculate_rms(normalized) == pytest.approx(0.1)


def test_normalization_reaches_target_peak():
    audio = np.array([-0.8, 0.2, 0.5])
    original_level = calculate_peak(audio)

    normalized, _ = normalize_audio(
        audio, original_level, target_level=0.5
    )

    assert calculate_peak(normalized) == pytest.approx(0.5)


def test_normalization_rejects_silence():
    with pytest.raises(ValueError):
        normalize_audio(
            np.zeros(100), original_level=0.0, target_level=0.1
        )


def test_normalization_preserves_values_above_one():
    audio = np.array([0.1, -0.5, 0.2])

    normalized, factor = normalize_audio(
        audio, original_level=0.1, target_level=0.3
    )

    assert factor == pytest.approx(3.0)
    assert calculate_peak(normalized) == pytest.approx(1.5)


def test_invalid_fixed_target():
    with pytest.raises(ValueError):
        calculate_target_level(
            [0.1], strategy="fixed", target_level=0
        )
