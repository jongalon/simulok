"""Tests for recorder configuration construction and geometry extraction."""

import math

import pytest

from simulok.geometry import (
    build_recorder_config,
    extract_recorder_geometry,
    generate_grid,
    validate_geometry,
)


def test_build_config_from_grid():
    geometry = generate_grid(2, 3, 20.0, 10.0)

    config = build_recorder_config(geometry)

    assert list(config) == list(geometry)
    assert config == {
        recorder_id: {"position": position}
        for recorder_id, position in geometry.items()
    }


def test_round_trip_with_grid():
    geometry = generate_grid(5, 5, 20.0, 20.0)

    recovered = extract_recorder_geometry(build_recorder_config(geometry))

    assert recovered == geometry
    assert list(recovered) == list(geometry)
    assert validate_geometry(recovered) is None


def test_preserve_custom_ids_and_order():
    geometry = {
        "west": (-10.0, 5.0),
        "central": (0.0, 0.0),
        "east": (15.0, -2.0),
    }

    config = build_recorder_config(geometry)
    recovered = extract_recorder_geometry(config)

    assert list(config) == ["west", "central", "east"]
    assert list(recovered) == list(geometry)
    assert recovered == geometry


def test_config_independent_of_input_geometry():
    # Coordinate lists are valid inputs under validate_geometry().
    geometry = {"R01": [0.0, 0.0], "R02": [20.0, 0.0]}
    config = build_recorder_config(geometry)

    assert config["R01"]["position"] == (0.0, 0.0)
    assert isinstance(config["R01"]["position"], tuple)

    geometry["R01"][0] = 5.0
    assert config["R01"]["position"] == (0.0, 0.0)

    config["R02"]["position"] = (30.0, 0.0)
    assert geometry["R02"] == [20.0, 0.0]


def test_extraction_does_not_modify_config():
    config = {
        "R01": {"position": [0.0, 0.0], "noise_gain_db": 10.0},
        "R02": {"position": (20.0, 0.0), "custom": {"enabled": True}},
    }
    recovered = extract_recorder_geometry(config)

    assert recovered == {"R01": (0.0, 0.0), "R02": (20.0, 0.0)}
    assert config["R01"]["position"] == [0.0, 0.0]
    assert config["R01"]["noise_gain_db"] == 10.0
    assert config["R02"]["custom"] == {"enabled": True}

    recovered["R01"] = (99.0, 99.0)
    assert config["R01"]["position"] == [0.0, 0.0]


def test_additional_properties_are_ignored():
    geometry = generate_grid(1, 2, 20.0, 20.0)
    config = build_recorder_config(geometry)
    config["R02"]["noise_gain_db"] = "not validated yet"
    config["R02"]["future_setting"] = {"any": ["value"]}

    assert extract_recorder_geometry(config) == geometry


@pytest.mark.parametrize("geometry", [{}, {"R01": (0.0, 0.0), "R02": (0.0, 0.0)}])
def test_build_rejects_invalid_geometry(geometry):
    with pytest.raises(ValueError):
        build_recorder_config(geometry)


@pytest.mark.parametrize("invalid_input", [None, [], "geometry"])
def test_build_rejects_non_dict(invalid_input):
    with pytest.raises(TypeError):
        build_recorder_config(invalid_input)


@pytest.mark.parametrize("invalid_input", [{}, {"R01": (0.0, 0.0)}, None, []])
def test_extract_rejects_empty_or_non_config(invalid_input):
    with pytest.raises((TypeError, ValueError)):
        extract_recorder_geometry(invalid_input)


def test_extract_rejects_missing_position():
    with pytest.raises(ValueError, match="position"):
        extract_recorder_geometry({"R01": {"noise_gain_db": 10.0}})


@pytest.mark.parametrize(
    "position",
    [
        None,
        (0.0,),
        (0.0, 1.0, 2.0),
        (math.nan, 0.0),
        (math.inf, 0.0),
        (True, 0.0),
        ("10", 0.0),
    ],
)
def test_extract_rejects_invalid_position(position):
    with pytest.raises((TypeError, ValueError)):
        extract_recorder_geometry({"R01": {"position": position}})


@pytest.mark.parametrize("recorder_id", ["", "   ", 1, None])
def test_extract_rejects_invalid_id(recorder_id):
    with pytest.raises((TypeError, ValueError)):
        extract_recorder_geometry({recorder_id: {"position": (0.0, 0.0)}})


def test_extract_rejects_duplicate_positions():
    config = {
        "R01": {"position": (0.0, 0.0)},
        "R02": {"position": [0.0, 0.0]},
    }
    with pytest.raises(ValueError, match="Duplicate"):
        extract_recorder_geometry(config)
