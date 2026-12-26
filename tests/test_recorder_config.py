"""Tests for recorder configuration and array geometry."""

from dataclasses import replace
import math

import pytest

from simulok import Recorder, Scenario, circular_array, linear_array, recorders_from_coordinates, rectangular_array


def test_custom_coordinates_keep_explicit_ids_and_shared_settings():
    recorders = recorders_from_coordinates(
        {"north": (3, 4), "south": [0, -2]}, orientation_deg=90, gain_db=-3,
    )
    assert [recorder.recorder_id for recorder in recorders] == ["north", "south"]
    assert [recorder.position for recorder in recorders] == [(3.0, 4.0), (0.0, -2.0)]
    assert all(recorder.orientation_deg == 90 and recorder.gain_db == -3 for recorder in recorders)
    recorders[1] = replace(recorders[1], gain_db=6)
    assert recorders[0].gain_db == -3 and recorders[1].gain_db == 6


def test_automatic_ids_skip_explicit_ids_without_mutating_input():
    pending = Recorder([1, 2])
    recorders = [pending, Recorder((2, 3), "r01"), Recorder((3, 4))]
    scenario = Scenario(recorders)
    assert pending.recorder_id is None
    assert recorders[2].recorder_id is None
    assert [recorder.recorder_id for recorder in scenario.recorders] == ["R02", "r01", "R03"]
    recorders.clear()
    assert len(scenario.recorders) == 3


def test_linear_circular_and_rectangular_arrays():
    line = linear_array(3, 2, origin=(1, -1), angle_deg=90)
    for recorder, xy in zip(line, [(1, -1), (1, 1), (1, 3)], strict=True):
        assert recorder.position == pytest.approx(xy)

    ring = circular_array(4, 2, center=(3, 4), start_angle_deg=90)
    for recorder, xy in zip(ring, [(3, 6), (1, 4), (3, 2), (5, 4)], strict=True):
        assert recorder.position == pytest.approx(xy)

    grid = rectangular_array(2, 2, 4, 6, origin=(1, 2))
    assert [recorder.position for recorder in grid] == [(1, 2), (5, 2), (1, 8), (5, 8)]
    assert [recorder.recorder_id for recorder in grid] == ["R01", "R02", "R03", "R04"]


@pytest.mark.parametrize("kwargs, message", [
    ({"position": (1, 2, 3)}, "two coordinates"),
    ({"position": (math.nan, 0)}, "finite"),
    ({"position": (True, 0)}, "real number"),
    ({"position": (0, 0), "orientation_deg": math.inf}, "finite"),
    ({"position": (0, 0), "gain_db": 10_000}, "amplitude factor"),
    ({"position": (0, 0), "recorder_id": "../R01"}, "recorder_id"),
    ({"position": (0, 0), "recorder_id": "CON"}, "recorder_id"),
])
def test_invalid_recorder_fields_are_rejected(kwargs, message):
    with pytest.raises((TypeError, ValueError), match=message):
        Recorder(**kwargs)


def test_recorders_require_unique_ids_and_nonempty_arrays():
    with pytest.raises(ValueError, match="Duplicate recorder_id"):
        Scenario([Recorder((0, 1), "R1"), Recorder((0, 2), "r1")])
    with pytest.raises(ValueError, match="at least one recorder"):
        Scenario([])
    with pytest.raises(ValueError, match="radius_m"):
        circular_array(4, 0)
    with pytest.raises(ValueError, match="spacing_m"):
        linear_array(2, -1)
