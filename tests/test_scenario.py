"""End-to-end validation of physical scenarios and output settings."""

from dataclasses import replace
import math

import numpy as np
import pytest
import soundfile as sf

from simulok import (
    Environment,
    Event,
    PropagationModel,
    Recorder,
    Scenario,
    SimulationConfig,
    Source,
    build_call_catalog,
    load_collection,
    validate_simulation,
)


@pytest.fixture
def prepared(tmp_path):
    root = tmp_path / "collection"
    for species, frames in (("Owls", 1600), ("Tits", 800)):
        folder = root / species / "P01"
        folder.mkdir(parents=True)
        path = folder / "call.wav"
        sf.write(path, np.full(frames, 0.1, dtype=np.float32), 8_000, subtype="FLOAT")
        path.with_name("call.Table.1.selections.txt").write_text(
            "Selection\tChannel\tBegin Time (s)\tEnd Time (s)\n"
            f"1\t1\t0\t{frames / 8_000}\n",
            encoding="utf-8",
        )
    return build_call_catalog(load_collection(root), tmp_path / "catalog", sample_rate=8_000)


def event(call, start, position=(8, 6)):
    return Event(call.call_id, position, start)


def source_for(call, *events, source_id="S1"):
    return Source(source_id, call.species, call.individual_id, list(events))


def test_scenario_keeps_physics_separate_and_sorts_events_without_mutating_input(prepared):
    owl, tit = prepared.list_calls()
    late, early = event(owl, 0.3, (9, 6)), event(owl, 0.1)
    schedule = [late, early]
    first = Source("S1", owl.species, owl.individual_id, schedule)
    second = source_for(tit, event(tit, 0.1), source_id="S2")
    sources = [first, second]
    scenario = Scenario([Recorder((0, 0)), Recorder((20, 0), "East")], sources)
    config = SimulationConfig(duration_s=0.5, sample_rate=8_000)

    assert [event.start_time_s for event in first.event_schedule] == [0.1, 0.3]
    assert [event.event_id for event in first.event_schedule] == ["E001", "E002"]
    assert schedule == [late, early] and late.event_id is None and early.event_id is None
    assert second.event_schedule[0].event_id == "E001"
    sources.clear()
    schedule.clear()
    assert len(scenario.sources) == 2 and len(first.event_schedule) == 2
    assert not hasattr(scenario, "catalog") and not hasattr(scenario, "sample_rate")
    assert scenario.seed == config.seed == 42
    assert scenario.environment == Environment()
    assert scenario.propagation_model == PropagationModel()
    # 0.1 + 0.2 meets 0.3, even with floating-point roundoff.
    validate_simulation(scenario, prepared, config)


def test_simulation_config_defaults_and_effective_output_duration():
    config = SimulationConfig()
    assert (config.duration_s, config.sample_rate, config.output_format, config.output_subtype) == (
        60, 48_000, "WAV", "PCM_16",
    )
    assert config.n_output_samples == 2_880_000
    assert config.duration_actual_s == 60
    assert SimulationConfig(duration_s=0.25, sample_rate=10).n_output_samples == 2
    assert SimulationConfig(duration_s=0.35, sample_rate=10).n_output_samples == 4
    with pytest.raises(ValueError, match="zero output samples"):
        SimulationConfig(duration_s=0.05, sample_rate=10)


def test_emission_boundary_uses_effective_duration_in_both_rounding_directions(prepared):
    owl, _ = prepared.list_calls()
    emission = source_for(owl, event(owl, 0.15))
    scenario = Scenario([Recorder((0, 0))], [emission])
    short = SimulationConfig(duration_s=0.349, sample_rate=10)
    assert short.duration_actual_s == 0.3
    with pytest.raises(ValueError, match="effective session duration"):
        validate_simulation(scenario, prepared, short)

    long = replace(short, duration_s=0.351)
    assert long.duration_actual_s == 0.4
    validate_simulation(scenario, prepared, long)
    exact = Scenario(scenario.recorders, [source_for(owl, event(owl, 0.2))])
    validate_simulation(exact, prepared, long)
    late = Scenario(scenario.recorders, [source_for(owl, event(owl, 0.4))])
    with pytest.raises(ValueError, match="effective session duration"):
        validate_simulation(late, prepared, long)


def test_duplicate_source_ids_and_biological_identity_are_rejected(prepared):
    owl, tit = prepared.list_calls()
    recorders = [Recorder((0, 0))]
    with pytest.raises(ValueError, match="Duplicate biological identity"):
        Scenario(recorders, [source_for(owl), source_for(owl, source_id="S2")])
    with pytest.raises(ValueError, match="Duplicate source_id"):
        Scenario(recorders, [source_for(owl), source_for(tit, source_id="s1")])


@pytest.mark.parametrize("case, message", [
    ("missing_call", "call .* is not in the catalog"),
    ("wrong_individual", "different biological identity"),
    ("missing_identity", "biological identity .* is not in the catalog"),
    ("overlap", "overlaps"),
    ("coincident", "R01.*coincide"),
    ("upsampling", "must not exceed the catalog"),
])
def test_preflight_rejects_invalid_relationships(prepared, case, message):
    owl, tit = prepared.list_calls()
    recorders = [Recorder((0, 0))]
    first = event(owl, 0.1)
    config = SimulationConfig(duration_s=1, sample_rate=8_000)
    candidates = {
        "missing_call": source_for(owl, replace(first, call_id="missing")),
        "wrong_individual": source_for(owl, event(tit, 0.1)),
        "missing_identity": replace(source_for(owl), individual_id="missing"),
        "overlap": source_for(owl, first, event(owl, 0.29)),
        "coincident": source_for(owl, replace(first, position=(0, 0))),
        "upsampling": source_for(owl, first),
    }
    if case == "upsampling":
        config = replace(config, sample_rate=8_001)
    scenario = Scenario(recorders, [candidates[case]])
    with pytest.raises(ValueError, match=message):
        validate_simulation(scenario, prepared, config)


def test_no_sources_and_idle_sources_provide_valid_control_sessions(prepared):
    owl, _ = prepared.list_calls()
    # Individual recorders may share coordinates; their IDs distinguish channels.
    recorders = [Recorder((0, 0)), Recorder((0, 0))]
    config = SimulationConfig(duration_s=1, sample_rate=8_000)
    validate_simulation(Scenario(recorders), prepared, config)
    validate_simulation(
        Scenario(recorders, [source_for(owl)], environment=Environment(enabled=False)),
        prepared, config,
    )
    with pytest.raises(TypeError, match="prepared CallCatalog"):
        validate_simulation(Scenario(recorders), None, config)


def test_corrupt_catalog_files_are_detected_before_simulation(prepared):
    owl, _ = prepared.list_calls()
    scenario = Scenario([Recorder((0, 0))], [source_for(owl, event(owl, 0.1))])
    config = SimulationConfig(duration_s=1, sample_rate=8_000)
    audio, rate = owl.load_audio()
    corrupted = audio.copy()
    corrupted[1] = np.nan
    sf.write(owl.audio_path, corrupted, rate, subtype="FLOAT")
    with pytest.raises(ValueError, match="finite samples"):
        validate_simulation(scenario, prepared, config)
    owl.audio_path.unlink()
    with pytest.raises(ValueError, match="Cannot validate prepared catalog"):
        validate_simulation(Scenario(scenario.recorders), prepared, config)


def test_free_field_caps_gain_without_changing_travel_time():
    model = PropagationModel(speed_of_sound_m_s=340, reference_distance_m=1)
    assert model.calculate((0, 0), (0.25, 0)) == {
        "distance_m": 0.25, "delay_s": 0.25 / 340, "gain": 1.0,
    }
    small_reference = replace(model, reference_distance_m=0.1)
    assert small_reference.calculate((0, 0), (1, 0)) == {
        "distance_m": 1.0, "delay_s": 1 / 340, "gain": 0.1,
    }


@pytest.mark.parametrize("build, message", [
    (lambda: Event("call", (0, 0), -0.01), "start_time_s"),
    (lambda: Event("call", (0, math.inf), 0), "event position"),
    (lambda: Source("S1", "", "P01"), "species"),
    (lambda: Source("S1", "Tits", "P01", ["call"]), "Event objects"),
    (lambda: Environment(enabled=1), "boolean"),
    (lambda: Environment(reference_snr_db=math.nan), "reference_snr_db"),
    (lambda: Environment(reference_snr_std_db=-1), "nonnegative"),
    (lambda: PropagationModel(speed_of_sound_m_s=0), "positive"),
    (lambda: PropagationModel(reference_distance_m=-1), "positive"),
    (lambda: Scenario([Recorder((0, 0))], seed=-1), "scenario seed"),
    (lambda: SimulationConfig(seed=True), "simulation seed"),
    (lambda: SimulationConfig(sample_rate=0), "sample_rate"),
    (lambda: SimulationConfig(duration_s=math.inf), "duration_s"),
    (lambda: SimulationConfig(duration_s=1e308), "finite sample count"),
    (lambda: SimulationConfig(output_format="OGG", output_subtype="VORBIS"), "Unsupported"),
    (lambda: SimulationConfig(output_format="FLAC", output_subtype="FLOAT"), "Unsupported"),
])
def test_invalid_configuration_parameters(build, message):
    with pytest.raises((TypeError, ValueError), match=message):
        build()


@pytest.mark.parametrize("file_format, subtype", [
    (file_format, encoding)
    for file_format, encodings in {
        "WAV": ("PCM_16", "PCM_24", "PCM_32", "FLOAT"),
        "AIFF": ("PCM_16", "PCM_24", "PCM_32", "FLOAT"),
        "FLAC": ("PCM_16", "PCM_24"),
    }.items()
    for encoding in encodings
])
def test_supported_format_pairs_are_checked_by_soundfile(file_format, subtype):
    label = (file_format.lower(), subtype.lower())
    if sf.check_format(file_format, subtype):
        result = SimulationConfig(output_format=label[0], output_subtype=label[1])
        assert (result.output_format, result.output_subtype) == (file_format, subtype)
    else:
        with pytest.raises(ValueError, match="SoundFile does not support"):
            SimulationConfig(output_format=label[0], output_subtype=label[1])


def test_format_pair_failure_from_backend_is_reported(monkeypatch):
    monkeypatch.setattr(sf, "check_format", lambda *_: False)
    with pytest.raises(ValueError, match="SoundFile does not support WAV/PCM_16"):
        SimulationConfig()
