"""Tests for stationary source position sampling and validation."""

import math

import pytest

from simulok.geometry import generate_grid
from simulok.source_positions import generate_source_positions, validate_source_positions


@pytest.fixture
def recorders():
    return generate_grid(5, 5, 20.0, 20.0)


def test_uniform_count_bounds_and_ids(recorders):
    result = generate_source_positions("uniform", recorders, n_positions=20, seed=42)
    assert list(result) == [f"P{i:03d}" for i in range(1, 21)]
    assert all(0 <= x <= 80 and 0 <= y <= 80 for x, y in result.values())


def test_stratified_default_count_and_strata(recorders):
    result = generate_source_positions("stratified", recorders, rows=4, cols=5, seed=42)
    assert len(result) == 20
    assert {
        (min(int(y // 20), 3), min(int(x // 16), 4))
        for x, y in result.values()
    } == {(r, c) for r in range(4) for c in range(5)}


def test_stratified_subset_has_unique_strata(recorders):
    result = generate_source_positions(
        "stratified", recorders, rows=4, cols=5, n_positions=15, seed=42
    )
    assert len(result) == 15
    strata = {(min(int(y // 20), 3), min(int(x // 16), 4)) for x, y in result.values()}
    assert len(strata) == 15


@pytest.mark.parametrize("method,kwargs", [
    ("uniform", {"n_positions": 20}),
    ("stratified", {"rows": 4, "cols": 5, "n_positions": 15}),
])
def test_seed_reproducible(recorders, method, kwargs):
    a = generate_source_positions(method, recorders, seed=8082026, **kwargs)
    b = generate_source_positions(method, recorders, seed=8082026, **kwargs)
    c = generate_source_positions(method, recorders, seed=8082027, **kwargs)
    assert a == b
    assert a != c


@pytest.mark.parametrize("method,kwargs", [
    ("uniform", {"n_positions": 15}),
    ("stratified", {"rows": 4, "cols": 5, "n_positions": 15}),
])
def test_minimum_separation(recorders, method, kwargs):
    points = generate_source_positions(
        method, recorders, seed=8082026, min_distance=5, max_attempts=1000, **kwargs
    )
    validate_source_positions(points, min_distance=5)


def test_custom_limits_outside_array(recorders):
    points = generate_source_positions(
        "uniform", recorders, x_limits=(-100, -90), y_limits=(90, 100),
        n_positions=8, seed=10
    )
    assert all(-100 <= x <= -90 and 90 <= y <= 100 for x, y in points.values())


def test_partial_explicit_limits_for_degenerate_geometry():
    vertical_recorders = {"R1": (10.0, 0.0), "R2": (10.0, 20.0)}
    points = generate_source_positions(
        "uniform", vertical_recorders, x_limits=(-5, 5),
        n_positions=5, seed=1
    )
    assert len(points) == 5


def test_degenerate_geometry_requires_explicit_extent():
    with pytest.raises(ValueError, match="x_limits"):
        generate_source_positions(
            "uniform", {"R1": (10, 0), "R2": (10, 20)}, n_positions=2
        )


def test_manual_negative_coordinates_and_identifiers():
    assert validate_source_positions({"west": (-10.0, -3.5), "east": (0, 1)}) is None


def test_manual_sources_not_modified():
    points = {"A": (-1.0, 0.0), "B": (5.0, 5.0)}
    expected = points.copy()
    validate_source_positions(points)
    assert points == expected


@pytest.mark.parametrize("positions", [
    {}, {"A": (0, 0), "B": (0, 0)}, {"A": (math.inf, 1)},
    {"A": (True, 1)}, {"A": (1, 2, 3)},
])
def test_invalid_manual_positions(positions):
    with pytest.raises((TypeError, ValueError)):
        validate_source_positions(positions)


def test_manual_minimum_distance_violation():
    with pytest.raises(ValueError, match="minimum"):
        validate_source_positions({"A": (0, 0), "B": (3, 4)}, min_distance=5.1)
    assert validate_source_positions({"A": (0, 0), "B": (3, 4)}, min_distance=5) is None


@pytest.mark.parametrize("kwargs", [
    {"method": "other", "n_positions": 3},
    {"method": "uniform", "n_positions": 0},
    {"method": "uniform", "n_positions": True},
    {"method": "uniform", "n_positions": 3, "rows": 2},
    {"method": "stratified", "rows": 4, "cols": 5, "n_positions": 21},
    {"method": "stratified", "rows": 0, "cols": 5},
    {"method": "stratified", "rows": 4},
    {"method": "uniform", "n_positions": 2, "seed": -1},
    {"method": "uniform", "n_positions": 2, "seed": True},
    {"method": "uniform", "n_positions": 2, "max_attempts": 0},
    {"method": "uniform", "n_positions": 2, "min_distance": -1},
    {"method": "uniform", "n_positions": 2, "x_limits": (0, 0)},
    {"method": "uniform", "n_positions": 2, "x_limits": (math.nan, 1)},
])
def test_invalid_sampling_inputs(recorders, kwargs):
    with pytest.raises((TypeError, ValueError)):
        generate_source_positions(recorder_geometry=recorders, **kwargs)


def test_missing_geometry_and_bounds():
    with pytest.raises(ValueError, match="x_limits"):
        generate_source_positions("uniform", n_positions=2)


def test_impossible_domain_diagonal(recorders):
    with pytest.raises(ValueError, match="diagonal"):
        generate_source_positions("uniform", recorders, n_positions=2, min_distance=200)


def test_attempt_limit_rejects_whole_configuration():
    with pytest.raises(ValueError, match="after 2"):
        generate_source_positions(
            "uniform", x_limits=(0, 1), y_limits=(0, 1),
            n_positions=3, min_distance=1.4, seed=10, max_attempts=2
        )


def test_id_width_expands():
    points = generate_source_positions(
        "uniform", x_limits=(0, 100), y_limits=(0, 100),
        n_positions=1001, seed=11
    )
    assert next(iter(points)) == "P0001"
    assert list(points)[-1] == "P1001"
