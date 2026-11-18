"""Tests for stationary acoustic event generation and validation."""


import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.events import generate_events, validate_events
from typing import Any, cast


@pytest.fixture
def catalog(tmp_path):
    """Build a small real CallCatalog without external audio dependencies."""
    result = CallCatalog("test_catalog", tmp_path / "catalog")
    for index in range(1, 4):
        path = tmp_path / f"call_{index:03d}.wav"
        sf.write(path, np.zeros(160, dtype=np.float32), 16000)
        result.add_call(Call(f"call_{index:03d}", path, species="Test bird"))
    return result


@pytest.fixture
def positions():
    return {
        "P001": (0.0, 0.0),
        "P002": (10.0, 0.0),
        "P003": (20.0, 0.0),
        "P004": (30.0, 0.0),
        "P005": (40.0, 0.0),
    }


def test_factorial_counts_and_order(catalog, positions):
    events = generate_events(catalog, positions)
    assert len(events) == 15
    assert events[0] == {
        "event_id": "E001", "call_id": "call_001", "position_id": "P001"
    }
    assert events[4]["position_id"] == "P005"
    assert events[5] == {
        "event_id": "E006", "call_id": "call_002", "position_id": "P001"
    }
    assert events[-1]["event_id"] == "E015"
    assert len({(e["call_id"], e["position_id"]) for e in events}) == 15


def test_select_call_ids_preserves_explicit_order(catalog, positions):
    events = generate_events(catalog, positions, call_ids=["call_003", "call_001"])
    assert len(events) == 10
    assert [e["call_id"] for e in events] == ["call_003"] * 5 + ["call_001"] * 5


def test_independent_sampled_positions(catalog, positions):
    events = generate_events(catalog, positions, positions_per_call=2, seed=42)
    assert len(events) == 6
    for call_id in catalog.list_calls():
        sampled = [e["position_id"] for e in events if e["call_id"] == call_id]
        assert len(sampled) == len(set(sampled)) == 2
        assert sampled == sorted(sampled, key=list(positions).index)


def test_shared_sampled_positions(catalog, positions):
    events = generate_events(
        catalog, positions, positions_per_call=2, shared_positions=True, seed=42
    )
    groups = [
        [e["position_id"] for e in events if e["call_id"] == call_id]
        for call_id in catalog.list_calls()
    ]
    assert groups[0] == groups[1] == groups[2]
    assert len(groups[0]) == 2


def test_seed_reproducible(catalog, positions):
    kwargs = {"positions_per_call": 2, "seed": 17}
    assert generate_events(catalog, positions, **cast(Any, kwargs)) == generate_events(
    catalog, positions, **cast(Any, kwargs)
)


def test_shared_sample_reproducible(catalog, positions):
    kwargs = {"positions_per_call": 3, "shared_positions": True, "seed": 17}
    assert generate_events(catalog, positions, **kwargs) == generate_events(catalog, positions, **kwargs)


def test_all_positions_with_explicit_count(catalog, positions):
    events = generate_events(catalog, positions, positions_per_call=5, seed=12)
    assert {(e["call_id"], e["position_id"]) for e in events} == {
        (call_id, position_id)
        for call_id in catalog.list_calls()
        for position_id in positions
    }


def test_position_order_is_not_lexicographical(catalog):
    positions = {"west": (-2.0, 0.0), "north": (0.0, 3.0), "east": (2.0, 0.0)}
    events = generate_events(catalog, positions, call_ids=["call_001"])
    assert [e["position_id"] for e in events] == list(positions)


def test_event_id_width_over_999(catalog):
    positions = {f"P{i:04d}": (float(i), 0.0) for i in range(1, 1001)}
    events = generate_events(catalog, positions, call_ids=["call_001"])
    assert events[0]["event_id"] == "E0001"
    assert events[-1]["event_id"] == "E1000"


def test_generation_output_is_valid(catalog, positions):
    events = generate_events(catalog, positions, positions_per_call=3, seed=5)
    assert validate_events(events, catalog, positions) is None


def test_generated_ids_unique(catalog, positions):
    events = generate_events(catalog, positions)
    assert len({e["event_id"] for e in events}) == len(events)


@pytest.mark.parametrize("invalid", [[], ["call_001", "call_001"], ["unknown"]])
def test_invalid_call_selection_values(catalog, positions, invalid):
    with pytest.raises(ValueError):
        generate_events(catalog, positions, call_ids=invalid)


@pytest.mark.parametrize("invalid", ["call_001", [None], [123], [" "]])
def test_invalid_call_selection_types(catalog, positions, invalid):
    with pytest.raises(TypeError):
        generate_events(catalog, positions, call_ids=cast(Any, invalid))


@pytest.mark.parametrize("invalid", [0, -1, 6])
def test_invalid_position_counts(catalog, positions, invalid):
    with pytest.raises(ValueError):
        generate_events(catalog, positions, positions_per_call=invalid)


@pytest.mark.parametrize("invalid", [True, 2.5, "2"])
def test_invalid_position_count_types(catalog, positions, invalid):
    with pytest.raises(TypeError):
        generate_events(catalog, positions, positions_per_call=invalid)


@pytest.mark.parametrize("invalid", [None, 1, "yes"])
def test_invalid_shared_positions_types(catalog, positions, invalid):
    with pytest.raises(TypeError):
        generate_events(catalog, positions, shared_positions=invalid)


@pytest.mark.parametrize("invalid", [-1, True, 3.5, "42"])
def test_invalid_seeds(catalog, positions, invalid):
    with pytest.raises((TypeError, ValueError)):
        generate_events(catalog, positions, seed=invalid)


def test_invalid_catalog_type(positions):
    with pytest.raises(TypeError):
        generate_events(cast(Any, None), positions)
    with pytest.raises(TypeError):
        validate_events([], cast(Any, None), positions)


def test_invalid_source_positions(catalog):
    with pytest.raises(ValueError):
        generate_events(catalog, {})
    with pytest.raises(ValueError):
        validate_events([], catalog, {})


def test_manual_events_allow_repeated_pairs(catalog, positions):
    events = [
        {"event_id": "E1", "call_id": "call_001", "position_id": "P001"},
        {"event_id": "E2", "call_id": "call_001", "position_id": "P001"},
    ]
    original = [event.copy() for event in events]
    assert validate_events(events, catalog, positions) is None
    assert events == original


def test_manual_events_allow_arbitrary_ids(catalog, positions):
    events = [{"event_id": "run-A", "call_id": "call_002", "position_id": "P003"}]
    assert validate_events(events, catalog, positions) is None


def test_events_must_be_list(catalog, positions):
    with pytest.raises(TypeError):
        validate_events(cast(Any, {"event_id": "E1"}), catalog, positions)


def test_events_must_not_be_empty(catalog, positions):
    with pytest.raises(ValueError):
        validate_events([], catalog, positions)


def test_each_event_must_be_dict(catalog, positions):
    with pytest.raises(TypeError):
        validate_events([cast(Any, None)], catalog, positions)


@pytest.mark.parametrize("event", [
    {"event_id": "E1", "call_id": "call_001"},
    {"event_id": "E1", "call_id": "call_001", "position_id": "P001", "snr": 5},
])
def test_event_requires_exact_fields(catalog, positions, event):
    with pytest.raises(ValueError):
        validate_events([event], catalog, positions)


@pytest.mark.parametrize("field,value,error", [
    ("event_id", 1, TypeError),
    ("call_id", None, TypeError),
    ("position_id", False, TypeError),
    ("event_id", "", ValueError),
    ("call_id", "   ", ValueError),
    ("position_id", "", ValueError),
])
def test_event_field_validation(catalog, positions, field, value, error):
    event = {"event_id": "E1", "call_id": "call_001", "position_id": "P001"}
    event[field] = value
    with pytest.raises(error):
        validate_events([event], catalog, positions)


def test_duplicate_event_ids_rejected(catalog, positions):
    events = [
        {"event_id": "E1", "call_id": "call_001", "position_id": "P001"},
        {"event_id": "E1", "call_id": "call_002", "position_id": "P002"},
    ]
    with pytest.raises(ValueError, match="Duplicate event_id"):
        validate_events(events, catalog, positions)


def test_unknown_call_id_rejected(catalog, positions):
    events = [{"event_id": "E1", "call_id": "missing", "position_id": "P001"}]
    with pytest.raises(ValueError, match="unknown call_id"):
        validate_events(events, catalog, positions)


def test_unknown_position_id_rejected(catalog, positions):
    events = [{"event_id": "E1", "call_id": "call_001", "position_id": "missing"}]
    with pytest.raises(ValueError, match="unknown position_id"):
        validate_events(events, catalog, positions)
