"""Focused integration tests for the stationary scenario executor."""

from copy import deepcopy
import csv
import json

import numpy as np
import pytest
import soundfile as sf

from simulok import call_catalog
from simulok.audio_preparation import prepare_catalog
from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.geometry import build_recorder_config
from simulok.scenario import build_scenario, load_scenario, save_scenario, validate_scenario
from simulok.simulation import simulate_event, simulate_scenario, save_event


@pytest.fixture
def scenario(tmp_path):
    rate = 8000
    wav = tmp_path / "call.wav"
    signal = np.concatenate([np.zeros(80), np.full(160, 0.1), np.zeros(80)])
    sf.write(wav, signal, rate, subtype="FLOAT")
    original = CallCatalog("original", tmp_path / "original")
    original.add_call(Call("C01", wav, species="Test bird", individual_id="A",
                           active_intervals=[(0.01, 0.03)]))
    original.finalize()
    prepared = prepare_catalog(original, output_dir=tmp_path / "prepared",
                               catalog_id="prepared", sample_rate=rate,
                               normalization="global_rms", target_level=0.1)
    catalog = CallCatalog.load(prepared.catalog_path)
    sources = {"S01": {"species": "Test bird", "individual_id": "A"}}
    positions = {"P01": (1., 0.)}
    events = [{"event_id": "E001", "source_id": "S01", "call_id": "C01", "position_id": "P01"},
              {"event_id": "E002", "source_id": "S01", "call_id": "C01", "position_id": "P01"}]
    recorders = build_recorder_config({"R01": (0., 0.), "R02": (3., 0.)}, sample_rate=rate)
    prop = {"model": "free_field", "sound_speed_m_s": 100., "reference_distance_m": 1.}
    noise = {"model": "white_gaussian", "snr_ref_db": 15., "seed": 42}
    result = build_scenario("SC01", catalog, sources, positions, events, recorders,
                            prop, noise, recording={"pre_roll_s": 0.01, "post_roll_s": 0.02})
    return result


def test_recording_schema_and_validation(scenario, tmp_path):
    assert scenario["recording"]["pre_roll_s"] == 0.01
    save_scenario(scenario, tmp_path / "scenario")
    assert load_scenario(tmp_path / "scenario") == scenario
    for value in (-1, float("nan"), float("inf"), True):
        broken = deepcopy(scenario)
        broken["recording"]["pre_roll_s"] = value
        with pytest.raises((TypeError, ValueError)):
            validate_scenario(broken)


def test_propagation_timing_and_intervals(scenario):
    scenario["noise"] = {"model": "none"}
    original = deepcopy(scenario)
    result = simulate_event(scenario, "E001")
    assert scenario == original
    assert result["audio"].dtype == np.float64
    assert result["recorder_ids"] == ["R01", "R02"]
    assert result["audio"].shape == (80 + 320 + 160 + 160, 2)
    r1 = result["metadata"]["recorders"]["R01"]
    r2 = result["metadata"]["recorders"]["R02"]
    assert r1["applied_delay_samples"] == 80
    assert r2["applied_delay_samples"] == 160
    assert r1["gain"] == pytest.approx(1.0)
    assert r2["gain"] == pytest.approx(0.5)
    assert r1["arrival_start_sample"] == 160
    assert r2["arrival_start_sample"] == 240
    assert r1["active_intervals_received_s"][0][0] == pytest.approx(0.03)
    assert not np.any(result["audio"][:160, 0])


def test_noise_seed_independence_and_event_order(scenario):
    first = simulate_event(scenario, "E001")
    repeated = simulate_event(scenario, "E001")
    np.testing.assert_array_equal(first["audio"], repeated["audio"])
    a, b = first["metadata"]["recorders"].values()
    assert a["noise_seed"] != b["noise_seed"]
    reversed_scenario = deepcopy(scenario)
    reversed_scenario["recorders"] = dict(reversed(list(reversed_scenario["recorders"].items())))
    other = simulate_event(reversed_scenario, "E001")
    for rid in first["recorder_ids"]:
        np.testing.assert_array_equal(first["audio"][:, first["recorder_ids"].index(rid)],
                                      other["audio"][:, other["recorder_ids"].index(rid)])
    assert first["metadata"]["recorders"]["R01"]["noise_seed"] != simulate_event(scenario, "E002")["metadata"]["recorders"]["R01"]["noise_seed"]


def test_overrides_and_rejected_id(scenario):
    scenario["event_overrides"] = {"E001": {"noise": {"model": "none"},
                                              "propagation": {"sound_speed_m_s": 200.}}}
    first = simulate_event(scenario, "E001")
    second = simulate_event(scenario, "E002")
    assert first["metadata"]["acoustics"]["noise_model"] == "none"
    assert first["metadata"]["recorders"]["R01"]["applied_delay_samples"] == 40
    assert second["metadata"]["recorders"]["R01"]["applied_delay_samples"] == 80
    with pytest.raises(ValueError, match="Unknown event_id"):
        simulate_event(scenario, "missing")


def test_export_csv_and_overwrite(scenario, tmp_path):
    output = tmp_path / "results"
    events = list(simulate_scenario(scenario, output_dir=output))
    assert len(events) == 2
    root = output / "scenario_SC01"
    with (root / "recordings.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["wav_path"] == "event_E001/R01.wav"
    for event in events:
        folder = root / f"event_{event['event_id']}"
        stored = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        assert stored["identity"]["event_id"] == event["event_id"]
        for recorder_id in event["recorder_ids"]:
            data, sr = sf.read(folder / f"{recorder_id}.wav")
            assert sr == event["sample_rate"]
            assert data.shape == (event["audio"].shape[0],)
            assert sf.info(folder / f"{recorder_id}.wav").subtype == "FLOAT"
    with pytest.raises(FileExistsError):
        list(simulate_scenario(scenario, output_dir=output))
    assert len(list(simulate_scenario(scenario, output_dir=output, overwrite=True))) == 2
    with pytest.raises(FileExistsError):
        save_event(events[0], output)
    save_event(events[0], output, overwrite=True)


def test_iterator_does_not_export_without_directory(scenario):
    iterator = simulate_scenario(scenario)
    assert iter(iterator) is iterator
    assert [x["event_id"] for x in iterator] == ["E001", "E002"]


@pytest.mark.parametrize("collision", ["recorders", "events"])
def test_scenario_export_rejects_collisions_before_writing(scenario, tmp_path, collision):
    if collision == "recorders":
        scenario["recorders"]["r01"] = scenario["recorders"].pop("R02")
    else:
        scenario["events"][1]["event_id"] = "e001"

    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Export name collision"):
        list(simulate_scenario(scenario, output_dir=output, overwrite=True))
    assert not output.exists()


def test_save_event_rejects_colliding_recorder_filenames(scenario, tmp_path):
    scenario["recorders"]["r01"] = scenario["recorders"].pop("R02")
    result = simulate_event(scenario, "E001")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match=r"'R01\.wav' and 'r01\.wav'"):
        save_event(result, output, overwrite=True)
    assert not output.exists()


@pytest.mark.parametrize("alias", ["scenario_sc01", "event_e001", "Recordings.csv"])
def test_export_rejects_existing_alias_even_with_overwrite(scenario, tmp_path, alias):
    output = tmp_path / "results"
    if alias == "scenario_sc01":
        occupied = output / alias
    else:
        occupied = output / "scenario_SC01" / alias
    occupied.parent.mkdir(parents=True)
    occupied.write_text("keep", encoding="utf-8")
    result = simulate_event(scenario, "E001")

    with pytest.raises(FileExistsError, match="Export name collision"):
        list(simulate_scenario(scenario, output_dir=output, overwrite=True))
    if alias != "Recordings.csv":
        with pytest.raises(FileExistsError, match="Export name collision"):
            save_event(result, output, overwrite=True)
    assert occupied.read_text(encoding="utf-8") == "keep"
    assert [p for p in output.rglob("*") if p.is_file()] == [occupied]


@pytest.mark.parametrize("recorder_id", ["NUL", "con.mono"])
def test_save_event_rejects_windows_device_filenames(scenario, tmp_path, recorder_id):
    scenario["recorders"][recorder_id] = scenario["recorders"].pop("R01")
    result = simulate_event(scenario, "E001")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Nonportable export name"):
        save_event(result, output)
    assert not output.exists()


def test_scenario_checks_catalog_hashes_once_for_multiple_events(scenario, monkeypatch):
    checked = []
    original = call_catalog._file_digest

    def track(path):
        checked.append(path)
        return original(path)

    monkeypatch.setattr(call_catalog, "_file_digest", track)
    assert len(list(simulate_scenario(scenario))) == 2
    assert len(checked) == 1


def test_simulation_detects_changed_prepared_wav(scenario, tmp_path):
    catalog = CallCatalog.load(scenario["catalog"]["path"])
    path = catalog.get_call("C01").audio_path
    frames, rate = sf.read(path)
    sf.write(path, -frames, rate, format="WAV", subtype="FLOAT")
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Catalog SHA-256 mismatch"):
        list(simulate_scenario(scenario, output_dir=output))
    assert not output.exists()
