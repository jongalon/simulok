"""Tests for the free-field propagation model."""

import math

import pytest

from simulok.propagation import calculate_free_field


def test_analytic_geometry_delays_and_gains():
    result = calculate_free_field(source_position=(0, 0), recorder_geometry={"R01": (3, 4), "R02": (6, 8)}, sound_speed_m_s=343)
    r1, r2 = result["receivers"]["R01"], result["receivers"]["R02"]
    assert r1["distance_m"] == pytest.approx(5)
    assert r2["distance_m"] == pytest.approx(10)
    assert r1["delay_s"] == pytest.approx(5 / 343)
    assert r2["delay_s"] == pytest.approx(10 / 343)
    assert r2["delay_s"] - r1["delay_s"] == pytest.approx(5 / 343)
    assert r1["gain"] == pytest.approx(0.2)
    assert r2["gain"] == pytest.approx(0.1)


def test_reference_distance_and_source_coordinates():
    result = calculate_free_field((-2, -3), {"R01": (-2, 1)}, 340, 2)
    assert result["receivers"]["R01"] == {
        "distance_m": 4.0, "delay_s": 4 / 340, "gain": 0.5
    }
    assert result["reference_distance_m"] == 2.0


def test_recorder_order_and_inputs_unchanged():
    geometry = {"R09": (7, 0), "R01": (3, 4)}
    source = [0, 0]
    result = calculate_free_field(source_position=source, recorder_geometry=geometry, sound_speed_m_s=343)
    assert list(result["receivers"]) == ["R09", "R01"]
    assert geometry == {"R09": (7, 0), "R01": (3, 4)}
    assert source == [0, 0]


def test_different_sound_speeds_change_delay_not_distance_or_gain():
    a = calculate_free_field((0, 0), {"R01": (3, 4)}, 340)
    b = calculate_free_field((0, 0), {"R01": (3, 4)}, 350)
    for key in ("distance_m", "gain"):
        assert a["receivers"]["R01"][key] == b["receivers"]["R01"][key]
    assert a["receivers"]["R01"]["delay_s"] > b["receivers"]["R01"]["delay_s"]


def test_zero_distance_rejected():
    with pytest.raises(ValueError, match="coincide"):
        calculate_free_field((1, 2), {"R01": (1, 2)}, 343)


@pytest.mark.parametrize("source", [None, (1,), (1, 2, 3), (True, 2), (math.nan, 1), (math.inf, 2), ("1", 2)])
def test_invalid_source_rejected(source):
    with pytest.raises((TypeError, ValueError)):
        calculate_free_field(source, {"R01": (3, 4)}, 343)


@pytest.mark.parametrize("field,value", [
    ("sound_speed_m_s", 0), ("sound_speed_m_s", -343),
    ("sound_speed_m_s", math.inf), ("sound_speed_m_s", True),
    ("reference_distance_m", 0), ("reference_distance_m", -1),
    ("reference_distance_m", math.nan), ("reference_distance_m", False),
])
def test_invalid_acoustic_parameters_rejected(field, value):
    kwargs = {field: value}
    with pytest.raises((TypeError, ValueError)):
        if field == "sound_speed_m_s":
            calculate_free_field((0, 0), {"R01": (3, 4)}, value)
        else:
            calculate_free_field((0, 0), {"R01": (3, 4)}, 343, **kwargs)


def test_invalid_geometry_rejected():
    with pytest.raises((TypeError, ValueError)):
        calculate_free_field((0, 0), {"R01": (1, 1), "R02": (1, 1)}, 343)


def test_reproducibility():
    geometry = {"R01": (3, 4), "R02": (6, 8)}
    assert calculate_free_field((0, 0), geometry, 343) == calculate_free_field((0, 0), geometry, 343)


# Integer-delay multichannel audio tests (09C-C).
import numpy as np
from simulok.propagation import apply_propagation


def test_propagation_two_channels_absolute_delays():
    physical = calculate_free_field((0, 0), {"R02": (20, 0), "R01": (10, 0)}, 100)
    output = apply_propagation(np.array([1., -0.5]), 1000, physical)
    assert output["recorder_ids"] == ["R02", "R01"]
    assert output["audio"].shape == (202, 2)
    np.testing.assert_array_equal(output["audio"][200:202, 0], [0.05, -0.025])
    np.testing.assert_array_equal(output["audio"][100:102, 1], [0.1, -0.05])
    assert output["timing"]["R02"]["applied_delay_samples"] == 200
    assert output["timing"]["R01"]["applied_delay_samples"] == 100


def test_propagation_rounding_and_error():
    physical = {"receivers": {"R01": {"delay_s": 1.25 / 1000, "gain": 1},
                              "R02": {"delay_s": 1.75 / 1000, "gain": 1}}}
    r = apply_propagation(np.array([1.]), 1000, physical)
    assert r["timing"]["R01"]["applied_delay_samples"] == 1
    assert r["timing"]["R02"]["applied_delay_samples"] == 2
    assert r["timing"]["R01"]["delay_error_s"] == pytest.approx(-0.00025)
    assert r["timing"]["R02"]["delay_error_s"] == pytest.approx(0.00025)


def test_propagation_ties_round_to_even():
    physical = {"receivers": {"R01": {"delay_s": 0.5, "gain": 1},
                              "R02": {"delay_s": 1.5, "gain": 1}}}
    result = apply_propagation([1], 1, physical)
    assert [t["applied_delay_samples"] for t in result["timing"].values()] == [0, 2]


def test_propagation_preserves_input_and_no_clipping():
    audio = np.array([0.8, -0.4], dtype=np.float32)
    original = audio.copy()
    physical = {"receivers": {"R01": {"delay_s": 0., "gain": 2.}}}
    out = apply_propagation(audio, 16000, physical)
    np.testing.assert_array_equal(audio, original)
    assert out["audio"][0, 0] > 1
    assert out["audio"].dtype == np.float64


def test_propagation_retains_last_sample():
    physical = {"receivers": {"R01": {"delay_s": 0.002, "gain": 1.}}}
    out = apply_propagation([0, 1], 1000, physical)
    np.testing.assert_array_equal(out["audio"][:, 0], [0, 0, 0, 1])


def test_propagation_reproducible():
    physical = calculate_free_field((0, 0), {"R01": (3, 4)}, 343)
    x = np.array([0.1, 0.5, -0.9])
    a = apply_propagation(x, 192000, physical)
    b = apply_propagation(x, 192000, physical)
    np.testing.assert_array_equal(a["audio"], b["audio"])
    assert a["timing"] == b["timing"]


@pytest.mark.parametrize("rate", [16000, 48000, 192000])
def test_propagation_sample_rates(rate):
    physical = {"receivers": {"R01": {"delay_s": 0.00123, "gain": 0.5}}}
    out = apply_propagation([1., -1.], rate, physical)
    t = out["timing"]["R01"]
    assert abs(t["delay_error_s"]) <= 0.5 / rate + 1e-15
    np.testing.assert_array_equal(out["audio"][t["applied_delay_samples"]:, 0][:2], [0.5, -0.5])


@pytest.mark.parametrize("bad_audio", [[], [[1, 2]], [float("nan")], [float("inf")]])
def test_propagation_bad_audio(bad_audio):
    with pytest.raises(ValueError):
        apply_propagation(bad_audio, 16000, {"receivers": {"R01": {"delay_s": 0, "gain": 1}}})


@pytest.mark.parametrize("bad_rate", [0, -1, True, 16000.5])
def test_propagation_bad_rate(bad_rate):
    with pytest.raises(ValueError):
        apply_propagation([1], bad_rate, {"receivers": {"R01": {"delay_s": 0, "gain": 1}}})


@pytest.mark.parametrize("bad_physical", [None, {}, {"receivers": {}},
    {"receivers": {"R01": {"delay_s": -1, "gain": 1}}},
    {"receivers": {"R01": {"delay_s": 0, "gain": 0}}},
    {"receivers": {"R01": {"delay_s": float("inf"), "gain": 1}}},
    {"receivers": {"R01": {"delay_s": True, "gain": 1}}},
    {"receivers": {"R01": {"delay_s": 0, "gain": float("nan")}}},
    {"receivers": {"": {"delay_s": 0, "gain": 1}}},
    {"receivers": {"R01": None}},
])
def test_propagation_bad_physical(bad_physical):
    with pytest.raises((TypeError, ValueError)):
        apply_propagation([1], 16000, bad_physical)
