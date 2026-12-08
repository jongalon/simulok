"""Synthetic tests for the stationary denoising pipeline."""

import numpy as np
import pytest
from scipy.special import expit

from simulok.denoising import (
    _compute_istft,
    _compute_stft,
    _denoise,
    _resolve_denoising_config,
    _select_noise_frames,
    _spectral_gating_gain,
    _spectral_subtraction_gain,
    _wiener_gain,
)


def test_denoising_configuration_defaults():
    assert _resolve_denoising_config(None) is None
    assert _resolve_denoising_config({}) == {
        "method": "spectral_gating",
        "max_attenuation_db": 12.0,
        "threshold_db": 3.0,
        "transition_db": 2.0,
        "window": "hann",
        "nperseg": 1024,
        "nfft": 1024,
        "hop_length": 256,
        "guard_margin_s": 0.01,
        "min_noise_windows": 5,
    }


@pytest.mark.parametrize(
    "overrides, field",
    [
        ({"method": "unknown"}, "method"),
        ({"method": []}, "method"),
        ({"method": "wiener", "threshold_db": 3}, "threshold_db"),
        ({"method": "spectral_gating", "subtraction_factor": 2}, "subtraction_factor"),
        ({"unknown": 2}, "unknown"),
        ({"window": "unknown"}, "window"),
        ({"window": ["hann"]}, "window"),
        ({"hop_length": 1024}, "reconstruction"),
        ({"hop_length": 1025}, "hop_length"),
        ({"hop_length": 0}, "hop_length"),
        ({"nperseg": 1}, "nperseg"),
        ({"nperseg": 1024.0}, "nperseg"),
        ({"nfft": 512}, "nfft"),
        ({"min_noise_windows": True}, "min_noise_windows"),
        ({"min_noise_windows": np.bool_(True)}, "min_noise_windows"),
        ({"min_noise_windows": 0}, "min_noise_windows"),
        ({"max_attenuation_db": -1}, "max_attenuation_db"),
        ({"max_attenuation_db": np.inf}, "max_attenuation_db"),
        ({"threshold_db": np.nan}, "threshold_db"),
        ({"transition_db": 0}, "transition_db"),
        ({"guard_margin_s": -0.01}, "guard_margin_s"),
        ({"method": "spectral_subtraction", "subtraction_factor": -1}, "subtraction_factor"),
    ],
)
def test_reject_invalid_denoising_configuration(overrides, field):
    with pytest.raises(ValueError, match=field):
        _resolve_denoising_config(overrides)


@pytest.mark.parametrize("invalid_request", [False, "spectral_gating", ["wiener"]])
def test_denoising_request_must_be_a_dictionary(invalid_request):
    with pytest.raises(TypeError, match="dictionary"):
        _resolve_denoising_config(invalid_request)


@pytest.mark.parametrize(
    "method, settings, gain_function",
    [
        (
            "spectral_gating",
            {"threshold_db": -1.0, "transition_db": 3.0},
            _spectral_gating_gain,
        ),
        ("wiener", {}, _wiener_gain),
        (
            "spectral_subtraction",
            {"subtraction_factor": 1.5},
            _spectral_subtraction_gain,
        ),
    ],
)
def test_approved_gain_equations_and_limits(method, settings, gain_function):
    observed = np.array([[0.0, 1.0, 2.0, 4.0, 100.0]])
    noise = np.array([[1.0]])
    config = _resolve_denoising_config(
        {"method": method, "max_attenuation_db": 6.0, **settings}
    )
    assert all(config[name] == value for name, value in settings.items())

    if method == "spectral_gating":
        ratio_db = 10 * np.log10(np.maximum(observed, np.finfo(float).tiny))
        expected = expit((ratio_db + 1.0) / 3.0)
    elif method == "wiener":
        clean_power = np.maximum(observed - noise, 0.0)
        expected = clean_power / (clean_power + noise)
    else:
        clean_power = np.maximum(observed - 1.5 * noise, 0.0)
        expected = np.zeros_like(clean_power)
        expected[observed > 0] = np.sqrt(
            clean_power[observed > 0] / observed[observed > 0]
        )

    gain = gain_function(observed, noise, max_attenuation_db=6.0, **settings)
    floor = 10 ** (-6.0 / 20)
    np.testing.assert_allclose(gain, np.clip(expected, floor, 1.0))
    assert np.all(np.isfinite(gain))
    assert np.all((gain >= floor) & (gain <= 1))


@pytest.mark.parametrize(
    "overrides",
    [{}, {"window": "hamming", "nperseg": 129, "nfft": 193, "hop_length": 41}],
)
def test_unit_gain_reconstructs_edges_and_preserves_alignment(overrides):
    config = _resolve_denoising_config(overrides)
    audio = np.random.default_rng(42).normal(size=2347)
    frequencies, _, spectrum = _compute_stft(audio, 16000, config)

    reconstructed = _compute_istft(
        spectrum * np.ones_like(spectrum.real), len(audio), 16000, config
    )
    assert len(frequencies) == config["nfft"] // 2 + 1
    assert reconstructed.shape == audio.shape
    assert np.isfinite(reconstructed).all()
    np.testing.assert_allclose(reconstructed, audio, atol=1e-12, rtol=1e-10)
    assert np.argmax(np.correlate(reconstructed, audio, mode="full")) == len(audio) - 1


def test_noise_frames_exclude_padding_and_union_of_guarded_intervals():
    sample_rate = 32
    audio = np.ones(33)
    config = _resolve_denoising_config(
        {"nperseg": 8, "nfft": 8, "hop_length": 2, "guard_margin_s": 2 / sample_rate}
    )
    _, times, _ = _compute_stft(audio, sample_rate, config)
    intervals = [(14 / sample_rate, 16 / sample_rate), (12 / sample_rate, 15 / sample_rate)]
    mask, independent = _select_noise_frames(times, len(audio), intervals, sample_rate, config)

    # The guarded union covers [10, 18). Windows touching either boundary are valid.
    starts = np.rint(times * sample_rate).astype(int) - 4
    np.testing.assert_array_equal(starts[mask], [0, 2, 18, 20, 22, 24])
    assert independent == 2
    assert not mask[0] and not mask[-1]

    config["guard_margin_s"] = 0.0
    unguarded, _ = _select_noise_frames(times, len(audio), intervals, sample_rate, config)
    np.testing.assert_array_equal(starts[unguarded], [0, 2, 4, 16, 18, 20, 22, 24])


@pytest.mark.parametrize(
    "method", ["spectral_gating", "wiener", "spectral_subtraction"]
)
def test_denoise_reduces_synthetic_background_without_changing_sample_grid(method):
    sample_rate = 8000
    times = np.arange(sample_rate * 2) / sample_rate
    active = (times >= 0.75) & (times < 1.25)
    noise = np.random.default_rng(42).normal(scale=0.01, size=len(times))
    mixture = noise + 0.2 * np.sin(2 * np.pi * 500 * times) * active
    config = _resolve_denoising_config({"method": method})

    processed, result = _denoise(mixture, sample_rate, [(0.75, 1.25)], config)
    assert processed.shape == mixture.shape
    assert np.isfinite(processed).all()
    assert np.mean(processed[~active] ** 2) < np.mean(noise[~active] ** 2)
    assert result["status"] == "applied"
    assert result["input_sample_rate"] == sample_rate
    assert result["config"] == config
    assert result["valid_noise_frames"] >= result["independent_noise_windows"] >= 5
    assert "reason" not in result


@pytest.mark.parametrize(
    "length, intervals, min_windows, reason",
    [
        (33, None, 1, "missing_active_intervals"),
        (33, [], 1, "missing_active_intervals"),
        (7, [(1 / 32, 2 / 32)], 1, "signal_too_short"),
        (33, [(10 / 32, 18 / 32)], 3, "insufficient_noise_windows"),
        (33, [(10 / 32, 18 / 32)], 2, "zero_noise_profile"),
    ],
)
def test_skipped_denoising_returns_unchanged_audio(length, intervals, min_windows, reason):
    sample_rate = 32
    audio = np.zeros(length)
    if intervals:
        start, end = intervals[0]
        audio[round(start * sample_rate):round(end * sample_rate)] = 1.0
    config = _resolve_denoising_config(
        {
            "nperseg": 8,
            "nfft": 8,
            "hop_length": 2,
            "guard_margin_s": 0.0,
            "min_noise_windows": min_windows,
        }
    )
    processed, result = _denoise(audio, sample_rate, intervals, config)
    np.testing.assert_array_equal(processed, audio)
    assert result["status"] == "skipped"
    assert result["reason"] == reason

    if reason == "insufficient_noise_windows":
        assert result["valid_noise_frames"] == 6
        assert result["independent_noise_windows"] == 2
    if reason == "zero_noise_profile":
        assert result["independent_noise_windows"] == 2
