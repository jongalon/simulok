"""Tests for Gaussian noise generation and power conversion."""

import numpy as np
import pytest

from simulok.noise import calculate_noise_power, generate_white_gaussian_noise


def test_noise_power_snr_values_and_extremes():
    assert calculate_noise_power(0.04, 0.0) == pytest.approx(0.04)
    assert calculate_noise_power(0.04, 10.0) == pytest.approx(0.004)
    assert calculate_noise_power(0.04, -10.0) == pytest.approx(0.4)
    with pytest.raises(ValueError, match="representable"):
        calculate_noise_power(0.04, -4000.0)
    with pytest.raises(ValueError, match="representable"):
        calculate_noise_power(0.04, 4000.0)


def test_reproducible_and_different_seeds_without_global_rng_changes():
    np.random.seed(2026)
    before = np.random.get_state()
    first = generate_white_gaussian_noise(2000, 0.03, 42)
    second = generate_white_gaussian_noise(2000, 0.03, 42)
    third = generate_white_gaussian_noise(2000, 0.03, 43)
    after = np.random.get_state()
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, third)
    assert first.dtype == np.float64 and first.ndim == 1
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_gaussian_statistics_with_expected_not_forced_power():
    power = 0.04
    samples = generate_white_gaussian_noise(200_000, power, seed=17)
    # Standard error of the mean: sqrt(P/N); variance relative SD: sqrt(2/N).
    assert abs(float(np.mean(samples))) < 5 * np.sqrt(power / samples.size)
    assert float(np.mean(samples ** 2)) == pytest.approx(power, rel=0.02)
    assert float(np.mean(samples ** 2)) != power


@pytest.mark.parametrize("parameter", [0, -1, np.nan, np.inf, True, "0.1"])
def test_invalid_reference_power(parameter):
    with pytest.raises((TypeError, ValueError)):
        calculate_noise_power(parameter, 15.0)


@pytest.mark.parametrize("values", [
    (0, 0.1, 1), (True, 0.1, 1), (10, 0, 1), (10, np.nan, 1),
    (10, 0.1, -1), (10, 0.1, True), (10, 0.1, 1.5),
])
def test_invalid_noise_generation_parameters(values):
    with pytest.raises((TypeError, ValueError)):
        generate_white_gaussian_noise(*values)


def test_invalid_snr():
    for snr in (np.nan, np.inf, True, "15"):
        with pytest.raises((TypeError, ValueError)):
            calculate_noise_power(0.1, snr)
