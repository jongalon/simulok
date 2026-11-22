"""Tests for acoustic events linked to catalog individuals and sources."""

from copy import deepcopy
from typing import Any, cast

import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.events import generate_events, validate_events
from simulok.sources import build_sources


@pytest.fixture
def catalog(tmp_path):
    """A finalized prepared catalog with multiple calls per individual."""
    result = CallCatalog(
        "event_test", tmp_path / "prepared", catalog_type="prepared",
        source_catalog={"catalog_id": "original", "relative_path": "../original"},
        preparation_config={"sample_rate": 16000},
    )
    for call_id, individual_id, species in (
        ("c03", "owl_12", "Athene noctua"),
        ("c01", "owl_07", "Athene noctua"),
        ("c02", "owl_07", "Athene noctua"),
        ("c04", "tit_01", "Parus major"),
    ):
        path = tmp_path / f"{call_id}.wav"
        sf.write(path, np.zeros(160, dtype=np.float32), 16000, subtype="FLOAT")
        result.add_call(Call(call_id, path, species=species, individual_id=individual_id))
    result.finalize()
    return CallCatalog.load(result.catalog_path)


@pytest.fixture
def sources(catalog):
    return build_sources(
        catalog, individuals=["owl_07", "tit_01"],
        source_ids={"owl_07": "buho_norte"},
    )


@pytest.fixture
def positions():
    return {
        "west": (-10.0, 0.0),
        "north": (0.0, 10.0),
        "east": (10.0, 0.0),
    }


def test_default_generates_only_selected_individual_calls(catalog, sources, positions):
    events = generate_events(catalog, sources, positions)
    assert len(events) == 9
    assert events[0] == {
        "event_id": "E001", "source_id": "buho_norte",
        "call_id": "c01", "position_id": "west",
    }
    assert events[3] == {
        "event_id": "E004", "source_id": "buho_norte",
        "call_id": "c02", "position_id": "west",
    }
    assert events[6] == {
        "event_id": "E007", "source_id": "tit_01",
        "call_id": "c04", "position_id": "west",
    }
    assert "c03" not in {event["call_id"] for event in events}
    assert validate_events(events, catalog, sources, positions) is None


def test_explicit_selections_and_repetitions_preserve_order(catalog, sources, positions):
    kwargs = {"call_ids": ["c04", "c02"], "position_ids": ["east", "west"],
              "repetitions": 2}
    events = generate_events(catalog, sources, positions, **kwargs)
    assert len(events) == 8
    assert [(e["source_id"], e["call_id"], e["position_id"]) for e in events] == [
        ("tit_01", "c04", "east"), ("tit_01", "c04", "east"),
        ("tit_01", "c04", "west"), ("tit_01", "c04", "west"),
        ("buho_norte", "c02", "east"), ("buho_norte", "c02", "east"),
        ("buho_norte", "c02", "west"), ("buho_norte", "c02", "west"),
    ]
    assert [e["event_id"] for e in events] == [f"E{i:03d}" for i in range(1, 9)]
    assert events == generate_events(catalog, sources, positions, **kwargs)
    assert validate_events(events, catalog, sources, positions) is None


def test_default_source_ids_are_valid(catalog, positions):
    all_sources = build_sources(catalog)
    events = generate_events(catalog, all_sources, positions)
    assert len(events) == 12
    assert events[0]["source_id"] == "owl_12"
    assert validate_events(events, catalog, all_sources, positions) is None


def test_event_id_width_expands_after_999(catalog, sources):
    positions = {f"P{i:04d}": (float(i), 0.0) for i in range(1, 1001)}
    events = generate_events(catalog, sources, positions, call_ids=["c01"])
    assert events[0]["event_id"] == "E0001"
    assert events[-1]["event_id"] == "E1000"


def test_generation_does_not_modify_inputs(catalog, sources, positions):
    original_sources = deepcopy(sources)
    original_positions = deepcopy(positions)
    calls = ["c04", "c01"]
    selected_positions = ["north", "west"]
    generate_events(catalog, sources, positions, calls, selected_positions, 2)
    assert sources == original_sources
    assert positions == original_positions
    assert calls == ["c04", "c01"]
    assert selected_positions == ["north", "west"]


def test_unselected_individual_call_is_rejected(catalog, sources, positions):
    with pytest.raises(ValueError, match="no selected source"):
        generate_events(catalog, sources, positions, call_ids=["c03"])


@pytest.mark.parametrize("field,selection,error", [
    ("call_ids", [], ValueError),
    ("call_ids", ["c01", "c01"], ValueError),
    ("call_ids", ["missing"], ValueError),
    ("call_ids", "c01", TypeError),
    ("call_ids", [None], TypeError),
    ("call_ids", ["  "], ValueError),
    ("position_ids", [], ValueError),
    ("position_ids", ["west", "west"], ValueError),
    ("position_ids", ["missing"], ValueError),
    ("position_ids", "west", TypeError),
    ("position_ids", [True], TypeError),
    ("position_ids", [""], ValueError),
])
def test_invalid_selections(catalog, sources, positions, field, selection, error):
    with pytest.raises(error):
        generate_events(catalog, sources, positions, **{field: selection})


@pytest.mark.parametrize("repetitions,error", [
    (0, ValueError), (-2, ValueError), (1.5, TypeError),
    ("2", TypeError), (True, TypeError), (None, TypeError),
])
def test_invalid_repetitions(catalog, sources, positions, repetitions, error):
    with pytest.raises(error):
        generate_events(catalog, sources, positions, repetitions=repetitions)


def test_manual_events_can_repeat_the_same_combination(catalog, sources, positions):
    events = [
        {"event_id": "trialA", "source_id": "buho_norte", "call_id": "c01",
         "position_id": "west"},
        {"event_id": "trialB", "source_id": "buho_norte", "call_id": "c01",
         "position_id": "west"},
    ]
    before = deepcopy(events)
    assert validate_events(events, catalog, sources, positions) is None
    assert events == before


@pytest.mark.parametrize("event,fragment", [
    ({"event_id": "E1", "source_id": "missing", "call_id": "c01",
      "position_id": "west"}, "unknown source_id"),
    ({"event_id": "E1", "source_id": "buho_norte", "call_id": "missing",
      "position_id": "west"}, "unknown call_id"),
    ({"event_id": "E1", "source_id": "buho_norte", "call_id": "c01",
      "position_id": "missing"}, "unknown position_id"),
    ({"event_id": "E1", "source_id": "buho_norte", "call_id": "c04",
      "position_id": "west"}, "does not match"),
])
def test_manual_event_references_and_identity_must_match(
    catalog, sources, positions, event, fragment,
):
    with pytest.raises(ValueError, match=fragment):
        validate_events([event], catalog, sources, positions)


def test_duplicate_event_ids_rejected(catalog, sources, positions):
    events = [
        {"event_id": "E1", "source_id": "buho_norte", "call_id": "c01",
         "position_id": "west"},
        {"event_id": "E1", "source_id": "tit_01", "call_id": "c04",
         "position_id": "east"},
    ]
    with pytest.raises(ValueError, match="Duplicate event_id"):
        validate_events(events, catalog, sources, positions)


def test_manual_events_require_exactly_four_fields(catalog, sources, positions):
    valid = {"event_id": "E1", "source_id": "buho_norte",
             "call_id": "c01", "position_id": "west"}
    for invalid in ({key: value for key, value in valid.items() if key != "source_id"},
                    {**valid, "snr": 10}):
        with pytest.raises(ValueError, match="exactly"):
            validate_events([invalid], catalog, sources, positions)


@pytest.mark.parametrize("field,value,error", [
    ("event_id", 3, TypeError), ("source_id", None, TypeError),
    ("call_id", False, TypeError), ("position_id", 1, TypeError),
    ("event_id", " ", ValueError), ("source_id", "", ValueError),
    ("call_id", "", ValueError), ("position_id", " ", ValueError),
])
def test_event_field_types(catalog, sources, positions, field, value, error):
    event: dict[str, Any] = {
        "event_id": "E1", "source_id": "buho_norte",
        "call_id": "c01", "position_id": "west",
    }
    event[field] = value
    with pytest.raises(error):
        validate_events([event], catalog, sources, positions)


@pytest.mark.parametrize("bad_events,error", [
    ([], ValueError), (None, TypeError), ([None], TypeError),
])
def test_bad_event_container(catalog, sources, positions, bad_events, error):
    with pytest.raises(error):
        validate_events(cast(Any, bad_events), catalog, sources, positions)


def test_inconsistent_source_species_is_rejected(catalog, sources, positions):
    invalid = deepcopy(sources)
    invalid["buho_norte"]["species"] = "Parus major"
    with pytest.raises(ValueError, match="species"):
        generate_events(catalog, invalid, positions)
    with pytest.raises(ValueError, match="species"):
        validate_events([
            {"event_id": "E1", "source_id": "buho_norte",
             "call_id": "c01", "position_id": "west"},
        ], catalog, invalid, positions)


def test_ambiguous_source_identity_is_rejected(catalog, sources, positions):
    invalid = deepcopy(sources)
    invalid["duplicate"] = deepcopy(invalid["buho_norte"])
    with pytest.raises(ValueError, match="multiple sources"):
        generate_events(catalog, invalid, positions)


def test_source_identity_missing_in_catalog_is_rejected(catalog, sources, positions):
    invalid = deepcopy(sources)
    invalid["buho_norte"]["individual_id"] = "other"
    with pytest.raises(ValueError, match="unknown individual_id"):
        generate_events(catalog, invalid, positions)


def test_invalid_catalog_sources_and_positions(catalog, sources, positions):
    with pytest.raises(TypeError, match="catalog"):
        generate_events(cast(Any, None), sources, positions)
    with pytest.raises(TypeError, match="sources"):
        generate_events(catalog, cast(Any, []), positions)
    with pytest.raises(ValueError, match="sources"):
        generate_events(catalog, {}, positions)
    with pytest.raises(ValueError):
        generate_events(catalog, sources, {})
