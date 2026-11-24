"""Focused integration tests for portable scenario descriptions."""

from copy import deepcopy
import json
import shutil

import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.events import generate_events
from simulok.geometry import build_recorder_config
from simulok.scenario import (build_scenario, validate_scenario, save_scenario,
                              load_scenario, resolve_event_config)
from simulok.sources import build_sources


@pytest.fixture
def setup(tmp_path):
    catalog = CallCatalog("prepared", tmp_path / "assets" / "prepared",
                          catalog_type="prepared",
                          source_catalog={"catalog_id": "original", "relative_path": "../original"},
                          preparation_config={"sample_rate": 16000})
    audio = tmp_path / "sample.wav"
    sf.write(audio, np.ones(128, dtype=np.float32) * 0.01, 16000, subtype="FLOAT")
    catalog.add_call(Call("C01", audio, species="Athene noctua", individual_id="owl_07"))
    catalog.finalize()
    catalog = CallCatalog.load(catalog.catalog_path)
    sources = build_sources(catalog)
    positions = {"P001": (5., 5.), "P002": (8., 8.)}
    events = generate_events(catalog, sources, positions)
    recorders = build_recorder_config({"R01": (0., 0.), "R02": (10., 0.)},
                                      sample_rate=16000)
    propagation = {"model": "free_field", "sound_speed_m_s": 343.,
                   "reference_distance_m": 1.}
    noise = {"model": "white_gaussian", "snr_ref_db": 15., "seed": 42}
    scenario = build_scenario("S001", catalog, sources, positions, events,
                              recorders, propagation, noise)
    return catalog, scenario


def test_build_and_independence(setup):
    catalog, scenario = setup
    assert scenario["catalog"]["catalog_id"] == catalog.catalog_id
    assert scenario["recorders"]["R01"]["sample_rate"] == 16000
    assert validate_scenario(scenario) is None
    original = deepcopy(scenario)
    config = resolve_event_config(scenario, "E001")
    config["noise"]["seed"] = 123
    assert scenario == original


def test_overrides_and_switching_models(setup):
    _, scenario = setup
    scenario["event_overrides"] = {
        "E001": {"noise": {"model": "none"},
                 "propagation": {"sound_speed_m_s": 340.}},
        "E002": {"noise": {"snr_ref_db": 5.}},
    }
    validate_scenario(scenario)
    assert resolve_event_config(scenario, "E001")["noise"] == {"model": "none"}
    assert resolve_event_config(scenario, "E002")["noise"]["seed"] == 42
    scenario["noise"] = {"model": "none"}
    scenario["event_overrides"] = {"E001": {"noise": {
        "model": "white_gaussian", "snr_ref_db": 5., "seed": 11}}}
    assert resolve_event_config(scenario, "E001")["noise"]["seed"] == 11


@pytest.mark.parametrize("change", [
    lambda s: s["events"][0].update(source_id="unknown"),
    lambda s: s["events"][0].update(call_id="missing"),
    lambda s: s["positions"].update(P001=(0., 0.)),
    lambda s: s["recorders"]["R01"].update(sample_rate=8000),
    lambda s: s["noise"].update(snr_ref_db=float("nan")),
    lambda s: s["propagation"].update(reference_distance_m=0),
    lambda s: s["event_overrides"].update(MISSING={"noise": {"model": "none"}}),
    lambda s: s["event_overrides"].update(E001={"propagation": {"model": "free_field"}}),
])
def test_reject_invalid_scenarios(setup, change):
    _, scenario = setup
    change(scenario)
    with pytest.raises((ValueError, TypeError)):
        validate_scenario(scenario)


def test_disabled_to_white_requires_seed_and_snr(setup):
    _, scenario = setup
    scenario["noise"] = {"model": "none"}
    scenario["event_overrides"] = {"E001": {"noise": {"model": "white_gaussian", "snr_ref_db": 5.}}}
    with pytest.raises(ValueError, match="requires"):
        validate_scenario(scenario)


def test_persistence_and_portability(setup, tmp_path):
    _, scenario = setup
    root = tmp_path / "scenario"
    path = save_scenario(scenario, root)
    assert path.name == "scenario.json"
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert stored["schema_version"] == 2
    assert stored["recording"] == {"pre_roll_s": 0.5, "post_roll_s": 0.5}
    assert not stored["catalog"]["path"].startswith(str(tmp_path))
    assert isinstance(stored["positions"]["P001"], list)
    loaded = load_scenario(root)
    assert loaded == scenario
    assert isinstance(loaded["positions"]["P001"], tuple)
    with pytest.raises(FileExistsError):
        save_scenario(scenario, root)
    moved = tmp_path / "relocated"
    moved.mkdir()
    shutil.copytree(tmp_path / "assets", moved / "assets")
    shutil.copytree(root, moved / "scenario")
    assert load_scenario(moved / "scenario")["catalog"]["catalog_id"] == "prepared"


def test_catalog_mismatch_detected(setup, tmp_path):
    _, scenario = setup
    path = save_scenario(scenario, tmp_path / "scenario")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["catalog"]["catalog_id"] = "wrong"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        load_scenario(path)


def test_recorder_builder_common_and_individual_settings():
    geometry = {"R01": (0., 0.), "R02": (10., 0.)}
    recorders = build_recorder_config(
        geometry, sample_rate=16000,
        overrides={"R02": {"sample_rate": 16000}},
    )
    assert all(set(r) == {"position", "sample_rate", "instrument_noise"}
               for r in recorders.values())
    assert recorders["R02"]["instrument_noise"] == {"model": "none"}
    assert build_recorder_config(geometry)["R01"] == {"position": (0., 0.)}
    with pytest.raises(ValueError):
        build_recorder_config(geometry, sample_rate=16000,
                              overrides={"R02": {"position": (3., 4.)}})
    with pytest.raises(ValueError):
        build_recorder_config(geometry, sample_rate=16000,
                              instrument_noise={"model": "pink"})
