"""Integration checks for continuous acoustic sessions."""

import csv
from dataclasses import replace
import json
import math
import ntpath
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import resample_poly
import soundfile as sf

from simulok import (
    CallCatalog, Environment, Event, PropagationModel, Recorder, Scenario, SimulationConfig,
    SimulationEngine, Source, build_call_catalog, load_collection,
)
from simulok.simulation_engine import _encode


RATE = 8_000


@pytest.fixture
def catalog(tmp_path):
    collection = tmp_path / "calls"
    for individual in ("A", "B"):
        folder = collection / "Owls" / individual
        folder.mkdir(parents=True)
        sf.write(folder / "call.wav", [0.1, 0.15, -0.08, 0.12, 0.0, -0.05], RATE, subtype="FLOAT")
        (folder / "call.Table.1.selections.txt").write_text(
            "Selection\tChannel\tBegin Time (s)\tEnd Time (s)\n1\t1\t0\t0.00075\n",
            encoding="utf-8",
        )
    return build_call_catalog(load_collection(collection), tmp_path / "catalog", sample_rate=RATE)


def rows(session, name):
    with (session / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def source(call, start_samples=0.49):
    return Source(call.individual_id, call.species, call.individual_id, [
        Event(call.call_id, (0.49, 0), start_samples / RATE),
    ])


def recording(output, recorder="R1"):
    return sf.read(output / "recordings" / f"{recorder}.wav", dtype="float64")


def test_placement_overlap_and_boundary_metadata(catalog, tmp_path):
    a, b = catalog.list_calls()
    scenario = Scenario(
        [Recorder((0, 0), "R1"), Recorder((10.49, 0), "R2"), Recorder((20.49, 0), "R3")],
        [source(a), source(b)], Environment(enabled=False), PropagationModel(RATE),
    )
    config = SimulationConfig(12 / RATE, RATE, output_subtype="FLOAT")
    path = SimulationEngine().run(scenario, catalog, config, tmp_path / "session")
    close, fs = recording(path)
    partial, _ = recording(path, "R2")
    absent, _ = recording(path, "R3")
    assert fs == RATE and close.shape == partial.shape == absent.shape == (12,)
    summed = a.load_audio()[0].astype("float64") + b.load_audio()[0]
    np.testing.assert_array_equal(close[1:7], summed.astype("float32"))
    np.testing.assert_array_equal(close[[0, 7, 8, 9, 10, 11]], 0)
    np.testing.assert_array_equal(partial[10:], (summed[:2] * 0.1).astype("float32"))
    np.testing.assert_array_equal(partial[:10], 0)
    np.testing.assert_array_equal(absent, 0)

    events = rows(path, "events.csv")
    assert len(events) == 2 and all(float(row["duration_s"]) == 6 / RATE for row in events)
    assert {(row["source_id"], row["event_id"]) for row in events} == {("A", "E001"), ("B", "E001")}
    arrivals = rows(path, "arrivals.csv")
    assert len(arrivals) == 6 and len(arrivals[0]) == 10
    for recorder, index, fraction in (("R1", 1, 1), ("R2", 10, 2 / 6), ("R3", 20, 0)):
        selected = [row for row in arrivals if row["recorder_id"] == recorder]
        assert len(selected) == 2
        for row in selected:
            assert int(row["arrival_sample_index"]) == index
            assert float(row["arrival_time_effective_s"]) == index / RATE
            assert float(row["arrival_time_theoretical_s"]) == float(row["propagation_delay_s"]) + 0.49 / RATE
            assert float(row["received_fraction"]) == fraction
    meta = rows(path, "recordings.csv")
    assert len(meta) == 3 and len(meta[0]) == 16
    assert meta[0]["audio_path"] == "recordings/R1.wav"
    assert float(meta[0]["recording_rms_dbfs"]) == pytest.approx(10 * math.log10(np.mean(close**2)))
    assert meta[2]["recording_rms_dbfs"] == "-inf" and meta[0]["ambient_noise_rms_dbfs"] == ""
    session = json.loads((path / "session.json").read_bytes())
    assert session["n_events"] == 2 and session["n_samples_per_recording"] == 12
    snapshot = json.loads((path / "scenario.json").read_bytes())
    assert snapshot["sources"][0]["event_schedule"][0]["event_id"] == "E001"
    back = json.loads((path / "simulation_config.json").read_bytes())
    assert back["sample_rate"] == RATE and back["output_subtype"] == "FLOAT"


def test_noninteger_rate_ratio_preserves_grid_and_length(catalog, tmp_path):
    call = catalog.list_calls()[0]
    config = SimulationConfig(7 / 3000, 3000, output_subtype="FLOAT")
    scenario = Scenario([Recorder((0, 0), "R1")], [source(call)],
                        Environment(enabled=False), PropagationModel(RATE))
    path = SimulationEngine().run(scenario, catalog, config, tmp_path / "resampled")
    actual, rate = recording(path)
    internal = np.zeros(19)
    internal[1:7] = call.load_audio()[0]
    expected = resample_poly(internal, 3, 8)[:7].astype("float32")
    assert rate == 3000 and len(actual) == 7
    np.testing.assert_array_equal(actual, expected)


def test_noise_streams_levels_and_empty_controls(catalog, tmp_path):
    engine = SimulationEngine()
    config = SimulationConfig(0.02, RATE, output_subtype="FLOAT")
    scenario = Scenario([Recorder((0, 0), "R1", gain_db=6), Recorder((0, 0), "R2")],
                        environment=Environment(reference_snr_std_db=2))
    base = engine.run(scenario, catalog, config, tmp_path / "base")
    reversed_order = engine.run(replace(scenario, recorders=list(reversed(scenario.recorders))),
                                catalog, config, tmp_path / "reordered")
    changed_events = engine.run(replace(scenario, sources=[source(catalog.list_calls()[0])]),
                                catalog, config, tmp_path / "events")
    changed_sim_seed = engine.run(scenario, catalog, replace(config, seed=11), tmp_path / "sim_seed")
    changed_scene_seed = engine.run(replace(scenario, seed=11), catalog, config, tmp_path / "scene_seed")
    original = rows(base, "recordings.csv")
    assert rows(base, "events.csv") == rows(base, "arrivals.csv") == []
    assert (base / "events.csv").read_text().startswith("source_id,event_id")
    assert (base / "arrivals.csv").read_text().startswith("source_id,event_id,recorder_id")
    for row, changed_row, changed_snr in zip(original, rows(changed_sim_seed, "recordings.csv"),
                                             rows(changed_scene_seed, "recordings.csv"), strict=True):
        rec = row["recorder_id"]
        gain = 6 if rec == "R1" else 0
        data = recording(base, rec)[0]
        np.testing.assert_array_equal(data, recording(reversed_order, rec)[0])
        np.testing.assert_array_equal(data[40:], recording(changed_events, rec)[0][40:])
        assert np.any(data[40:] != 0)
        assert not np.array_equal(data, recording(changed_sim_seed, rec)[0])
        assert changed_row["ambient_reference_snr_db"] == row["ambient_reference_snr_db"]
        assert changed_snr["ambient_reference_snr_db"] != row["ambient_reference_snr_db"]
        scene_data = recording(changed_scene_seed, rec)[0]
        np.testing.assert_allclose(scene_data / np.linalg.norm(scene_data),
                                   data / np.linalg.norm(data), atol=1e-7)
        level = float(row["ambient_noise_rms_dbfs"])
        assert level == pytest.approx(catalog.target_rms_dbfs - float(row["ambient_reference_snr_db"]))
        assert float(row["recording_rms_dbfs"]) == pytest.approx(level + gain)
    assert not np.array_equal(recording(base, "R1")[0], recording(base, "R2")[0])


@pytest.mark.parametrize("file_format, subtype", [
    ("WAV", "PCM_16"), ("WAV", "PCM_24"), ("WAV", "PCM_32"), ("WAV", "FLOAT"),
    ("AIFF", "PCM_16"), ("AIFF", "PCM_24"), ("AIFF", "PCM_32"), ("AIFF", "FLOAT"),
    ("FLAC", "PCM_16"), ("FLAC", "PCM_24"),
])
def test_encoding_uses_distinct_overrange_and_saturation_counts(tmp_path, file_format, subtype):
    if not sf.check_format(file_format, subtype):
        pytest.skip("Format pair unavailable in this backend")
    config = SimulationConfig(sample_rate=RATE, output_format=file_format, output_subtype=subtype)
    bits = 16 if subtype == "FLOAT" else int(subtype.split("_")[1])
    step = 2 ** (1 - bits)
    data = np.array([-1.5, -1 - step / 4, -1, 0, 1 - step, 1, 1.5])
    path = tmp_path / "encoding"
    with pytest.warns(RuntimeWarning, match="outside"):
        stats = _encode(path, data, config, "R01")
    decoded, rate = sf.read(path, dtype="float64")
    assert sf.info(path).subtype == subtype and rate == RATE
    assert stats["overrange_samples"] == 3
    assert stats["clipped_samples"] == (0 if subtype == "FLOAT" else 3)
    if subtype == "FLOAT":
        np.testing.assert_array_equal(decoded, data)
    else:
        np.testing.assert_array_equal(decoded, [-1, -1, -1, 0, 1-step, 1-step, 1-step])
    assert stats["peak_after_encoding_dbfs"] == pytest.approx(20 * math.log10(max(abs(decoded))))


def test_existing_destination_and_failed_write(catalog, tmp_path, monkeypatch):
    config = SimulationConfig(0.01, RATE, output_format="FLAC")
    scenario = Scenario([Recorder((0, 0), "R1")], environment=Environment(enabled=False))
    engine = SimulationEngine()
    path = engine.run(scenario, catalog, config, tmp_path / "kept")
    assert (path / "recordings" / "R1.flac").is_file()
    snapshot = (path / "session.json").read_bytes()
    with pytest.raises(FileExistsError):
        engine.run(scenario, catalog, config, path)
    assert (path / "session.json").read_bytes() == snapshot

    def fail(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(sf, "write", fail)
    with pytest.raises(OSError, match="simulated write failure"):
        engine.run(scenario, catalog, config, tmp_path / "failed")
    assert not (tmp_path / "failed").exists()



def test_catalog_reference_follows_relocated_session_and_catalog(catalog, tmp_path, monkeypatch):
    scenario = Scenario([Recorder((0, 0), "R1")], [source(catalog.list_calls()[0])],
                        Environment(enabled=False), PropagationModel(RATE))
    config = SimulationConfig(12 / RATE, RATE, output_subtype="FLOAT")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    catalog = CallCatalog.load(catalog.path.rename(bundle / "catalog"))
    session = SimulationEngine().run(scenario, catalog, config, bundle / "runs" / "session")
    manifest = session / "session.json"
    reference = json.loads(manifest.read_bytes())["call_catalog_path"]
    assert reference == "../../catalog"
    assert (manifest.parent / reference).resolve() == catalog.path

    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    moved = bundle.rename(tmp_path / "relocated")
    moved_manifest = moved / "runs" / "session" / "session.json"
    moved_reference = json.loads(moved_manifest.read_bytes())["call_catalog_path"]
    reopened = CallCatalog.load(moved_manifest.parent / moved_reference)
    assert reopened.path == moved / "catalog"
    assert [call.call_id for call in reopened.list_calls()] == [
        call.call_id for call in catalog.list_calls()
    ]


def test_catalog_reference_falls_back_to_absolute_across_drives(catalog, tmp_path, monkeypatch):
    scenario = Scenario([Recorder((0, 0), "R1")], [source(catalog.list_calls()[0])],
                        Environment(enabled=False), PropagationModel(RATE))
    config = SimulationConfig(12 / RATE, RATE, output_subtype="FLOAT")
    engine = SimulationEngine()
    relative = engine.run(scenario, catalog, config, tmp_path / "relative")

    def different_drives(path, *, start):
        assert path == catalog.path
        assert start == (tmp_path / "absolute").resolve()
        return ntpath.relpath("D:/catalog", start="C:/session")

    monkeypatch.setattr("simulok.simulation_engine.relpath", different_drives)
    absolute = engine.run(scenario, catalog, config, tmp_path / "absolute")
    reference = json.loads((absolute / "session.json").read_bytes())["call_catalog_path"]
    assert reference == catalog.path.as_posix()
    assert Path(reference).is_absolute()
    assert CallCatalog.load(absolute / reference).path == catalog.path

    relative_audio, relative_rate = recording(relative)
    absolute_audio, absolute_rate = recording(absolute)
    assert relative_rate == absolute_rate == RATE
    np.testing.assert_array_equal(relative_audio, absolute_audio)

    for name in ("scenario.json", "simulation_config.json", "recordings.csv",
                 "events.csv", "arrivals.csv"):
        assert (relative / name).read_bytes() == (absolute / name).read_bytes()
    first = json.loads((relative / "session.json").read_bytes())
    second = json.loads((absolute / "session.json").read_bytes())
    for key in ("session_id", "call_catalog_path", "created_at"):
        first.pop(key)
        second.pop(key)
    assert first == second
