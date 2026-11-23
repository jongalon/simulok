"""Focused tests of prepared-call reference power and Gaussian noise."""

import numpy as np
import pytest
import soundfile as sf

from simulok.audio_preparation import calculate_rms, prepare_catalog
from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.noise import (
    calculate_reference_power,
    calculate_noise_power,
    generate_white_gaussian_noise,
)


@pytest.fixture
def prepared_call(tmp_path):
    """Produce a real prepared call using the catalog preparation pipeline."""
    wav = tmp_path / "input.wav"
    # Different active and global powers make incorrect interval use visible.
    signal = np.concatenate([np.full(800, 0.02), np.full(800, 0.2)])
    sf.write(wav, signal, 8000, subtype="FLOAT")
    original = CallCatalog("original", tmp_path / "original")
    original.add_call(Call("c01", wav, species="Test bird", individual_id="bird_1",
                           active_intervals=[(0.1, 0.2)]))
    original.finalize()

    def make(method, *, intervals=True):
        if not intervals:
            # Create a separate original catalog for the no-interval case.
            other = CallCatalog("original_no_intervals", tmp_path / "original_no_intervals")
            other.add_call(Call("c01", wav, species="Test bird", individual_id="bird_1"))
            other.finalize()
            source = other
        else:
            source = original
        prepared = prepare_catalog(
            source, output_dir=tmp_path / f"prepared_{method}_{intervals}",
            catalog_id=f"prepared_{method}_{intervals}", sample_rate=8000,
            normalization=method, target_level=0.1,
        )
        return CallCatalog.load(prepared.catalog_path).get_call("c01")

    return make


def test_reference_power_active_intervals(prepared_call):
    call = prepared_call("active_rms")
    audio, sample_rate = call.load_audio()
    expected = calculate_rms(audio, sample_rate, call.active_intervals) ** 2
    global_power = calculate_rms(audio) ** 2
    assert call.metadata["preparation"]["measurement_method"] == "active_rms"
    assert calculate_reference_power(call) == pytest.approx(expected)
    assert expected != pytest.approx(global_power)


@pytest.mark.parametrize("method,intervals,expected_method", [
    ("global_rms", True, "global_rms"),
    ("peak", True, "peak"),
    ("active_rms", False, "global_rms"),
])
def test_reference_power_global_peak_and_fallback(prepared_call, method, intervals, expected_method):
    if not intervals:
        with pytest.warns(RuntimeWarning, match="global RMS"):
            call = prepared_call(method, intervals=intervals)
    else:
        call = prepared_call(method, intervals=intervals)
    audio, _ = call.load_audio()
    expected = calculate_rms(audio) ** 2
    assert call.metadata["preparation"]["measurement_method"] == expected_method
    assert calculate_reference_power(call) == pytest.approx(expected)
    if method == "peak":
        assert calculate_reference_power(call) != pytest.approx(np.max(np.abs(audio)) ** 2)


def test_original_wav_unchanged(prepared_call):
    call = prepared_call("global_rms")
    before = call.audio_path.read_bytes()
    assert calculate_reference_power(call) > 0
    assert call.audio_path.read_bytes() == before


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


def test_invalid_snr_and_preparation_metadata(prepared_call):
    for snr in (np.nan, np.inf, True, "15"):
        with pytest.raises((TypeError, ValueError)):
            calculate_noise_power(0.1, snr)
    call = prepared_call("global_rms")
    for preparation in (None, {}, {"measurement_method": "unexpected", "sample_rate": 8000},
                        {"measurement_method": "global_rms", "sample_rate": 16000}):
        altered = Call(call.call_id, call.audio_path, species=call.species,
                       metadata={"preparation": preparation})
        with pytest.raises((TypeError, ValueError)):
            calculate_reference_power(altered)
    with pytest.raises(TypeError):
        calculate_reference_power(None)


def test_invalid_prepared_audio_and_active_intervals(tmp_path):
    metadata = {"preparation": {"measurement_method": "global_rms", "sample_rate": 8000}}
    stereo = tmp_path / "stereo.wav"
    sf.write(stereo, np.ones((80, 2)), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="mono"):
        calculate_reference_power(Call("stereo", stereo, species="Test", metadata=metadata))

    silent = tmp_path / "silent.wav"
    sf.write(silent, np.zeros(80), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="positive"):
        calculate_reference_power(Call("silent", silent, species="Test", metadata=metadata))

    metadata_active = {"preparation": {"measurement_method": "active_rms", "sample_rate": 8000}}
    with pytest.raises(ValueError, match="active intervals"):
        calculate_reference_power(Call("missing", silent, species="Test", metadata=metadata_active))
