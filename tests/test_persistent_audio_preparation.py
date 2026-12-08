
import numpy as np
import pytest
import soundfile as sf
import shutil

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.audio_preparation import prepare_catalog


def test_prepare_catalog_creates_persistent_catalog(tmp_path):
    """Verify persistent preparation and metadata preservation."""
    source_wav = tmp_path / "source.wav"
    sf.write(
        source_wav,
        np.full(8000, 0.04),
        8000,
        subtype="FLOAT",
    )

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call(
            "call_001",
            source_wav,
            species="Parus major",
            individual_id="bird01",
            active_intervals=[(0.1, 0.9)],
        )
    )
    original.finalize()

    prepared = prepare_catalog(
        catalog=original,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=16000,
        normalization="active_rms",
        target_strategy="fixed",
        target_level=0.1,
    )

    assert isinstance(prepared, CallCatalog)
    assert prepared.catalog_type == "prepared"
    assert prepared.status == "finalized"
    assert prepared.source_catalog["catalog_id"] == "original"

    loaded = CallCatalog.load(tmp_path / "prepared")
    loaded.validate()

    stored_call = loaded.get_call("call_001")
    audio, sample_rate = stored_call.load_audio()

    assert sample_rate == 16000
    assert audio.ndim == 1
    assert sf.info(stored_call.audio_path).subtype == "FLOAT"
    assert stored_call.species == "Parus major"
    assert stored_call.individual_id == "bird01"
    assert stored_call.individual_id_origin == "provided"
    assert stored_call.active_intervals == [(0.1, 0.9)]

    assert np.sqrt(np.mean(audio**2)) == pytest.approx(
        0.1, abs=1e-6
    )

    metadata = stored_call.metadata["preparation"]
    assert metadata["measurement_method"] == "active_rms"
    assert metadata["target_level"] == pytest.approx(0.1)
    assert metadata["sample_rate"] == 16000



@pytest.mark.parametrize(
    "strategy",
    ["mean", "median", "p95"],
)
def test_persistent_statistical_normalization(tmp_path, strategy):
    """Verify statistical targets and persisted normalization levels."""
    original = CallCatalog("original", tmp_path / "original")

    amplitudes = [0.02, 0.04, 0.08]

    for index, amplitude in enumerate(amplitudes, start=1):
        audio_path = tmp_path / f"source_{index}.wav"

        sf.write(
            audio_path,
            np.full(8000, amplitude),
            8000,
            subtype="FLOAT",
        )

        original.add_call(
            Call(
                call_id=f"call_{index:03d}",
                audio_path=audio_path,
                species="Parus major",
                individual_id=f"bird_{index:03d}",
                active_intervals=[(0.1, 0.9)],
            )
        )

    original.finalize()

    prepared = prepare_catalog(
        catalog=original,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=8000,
        normalization="active_rms",
        target_strategy=strategy,
    )

    if strategy == "mean":
        expected_target = np.mean(amplitudes)
    elif strategy == "median":
        expected_target = np.median(amplitudes)
    else:
        expected_target = np.percentile(amplitudes, 95)

    assert prepared.status == "finalized"

    loaded = CallCatalog.load(tmp_path / "prepared")
    loaded.validate()

    for index, original_amplitude in enumerate(amplitudes, start=1):
        call_id = f"call_{index:03d}"
        stored_call = loaded.get_call(call_id)

        audio, sample_rate = stored_call.load_audio()
        metadata = stored_call.metadata["preparation"]

        measured_rms = np.sqrt(np.mean(audio**2))

        assert sample_rate == 8000
        assert measured_rms == pytest.approx(
            expected_target, abs=1e-6
        )
        assert metadata["measurement_method"] == "active_rms"
        assert metadata["original_level"] == pytest.approx(
            original_amplitude, abs=1e-6
        )
        assert metadata["target_level"] == pytest.approx(
            expected_target, abs=1e-6
        )
        assert metadata["normalization_factor"] == pytest.approx(
            expected_target / original_amplitude, rel=1e-5
        )



def test_preparation_failure_cleans_temporary_files(tmp_path):
    """Remove incomplete outputs when audio preparation fails."""
    original = CallCatalog("original", tmp_path / "original")
    source_files = []

    for index, amplitude in enumerate([0.04, 0.0], start=1):
        source = tmp_path / f"source_{index}.wav"
        sf.write(
            source,
            np.full(8000, amplitude),
            8000,
            subtype="FLOAT",
        )
        source_files.append(source)

        original.add_call(
            Call(
                f"call_{index:03d}",
                source,
                species="Parus major",
            )
        )

    original.finalize()

    original_bytes = [path.read_bytes() for path in source_files]
    destination = tmp_path / "prepared"

    with pytest.raises(ValueError, match="measured amplitude"):
        prepare_catalog(
            catalog=original,
            output_dir=destination,
            catalog_id="prepared",
            sample_rate=8000,
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".prepared.tmp-*"))

    for path, expected_bytes in zip(source_files, original_bytes):
        assert path.read_bytes() == expected_bytes


def test_preparation_does_not_overwrite_existing_catalog(tmp_path):
    """Reject an existing destination without changing its contents."""
    source = tmp_path / "source.wav"
    sf.write(
        source,
        np.full(8000, 0.04),
        8000,
        subtype="FLOAT",
    )

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call("call_001", source, species="Parus major")
    )
    original.finalize()

    destination = tmp_path / "prepared"
    destination.mkdir()

    marker = destination / "existing_file.txt"
    marker.write_text("Preserve this file", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prepare_catalog(
            catalog=original,
            output_dir=destination,
            catalog_id="prepared",
            sample_rate=8000,
        )

    assert marker.read_text(encoding="utf-8") == "Preserve this file"
    assert list(destination.iterdir()) == [marker]
    assert not list(tmp_path.glob(".prepared.tmp-*"))


def test_prepared_catalog_portability_with_annotations(tmp_path):
    """Verify portability without requiring the original catalog."""
    source = tmp_path / "source.wav"
    sf.write(
        source,
        np.full(8000, 0.04),
        8000,
        subtype="FLOAT",
    )

    annotation = tmp_path / "selections.txt"
    annotation.write_text("Example annotation", encoding="utf-8")

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call(
            "call_001",
            source,
            species="Parus major",
            individual_id="bird01",
            active_intervals=[(0.1, 0.9)],
            provenance={"dataset_id": "test"},
        )
    )
    original.add_annotation("call_001", annotation)
    original.finalize()

    prepared = prepare_catalog(
        catalog=original,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=16000,
        normalization="active_rms",
        target_strategy="fixed",
        target_level=0.1,
    )

    assert prepared.get_call("call_001").audio_path.name == (
        "Parus_major_bird01_call001.wav"
    )
    assert prepared.get_annotation("call_001").name == (
        "Parus_major_bird01_call001.txt"
    )

    relocated = tmp_path / "relocated_catalog"
    shutil.copytree(prepared.catalog_path, relocated)

    # Remove the original and the first prepared catalog.
    shutil.rmtree(original.catalog_path)
    shutil.rmtree(prepared.catalog_path)

    loaded = CallCatalog.load(relocated)
    loaded.validate()

    stored = loaded.get_call("call_001")
    audio, sample_rate = stored.load_audio()

    assert sample_rate == 16000
    assert audio.ndim == 1
    assert sf.info(stored.audio_path).subtype == "FLOAT"

    assert stored.species == "Parus major"
    assert stored.individual_id == "bird01"
    assert stored.individual_id_origin == "provided"
    assert stored.active_intervals == [(0.1, 0.9)]
    assert stored.provenance["dataset_id"] == "test"

    assert loaded.get_annotation("call_001").read_text(
        encoding="utf-8"
    ) == "Example annotation"

    assert loaded.source_catalog["catalog_id"] == "original"

    # Source verification is optional and should fail explicitly.
    with pytest.raises(FileNotFoundError):
        loaded.verify_source_catalog()


def test_fallback_and_no_clipping(tmp_path):
    """Preserve amplitudes above one and record the effective method."""
    source = tmp_path / "source.wav"
    sf.write(
        source,
        np.full(8000, 0.04),
        8000,
        subtype="FLOAT",
    )

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call(
            "call_001",
            source,
            species="Parus major",
        )
    )
    original.finalize()

    with pytest.warns(RuntimeWarning) as captured:
        prepared = prepare_catalog(
            catalog=original,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
            normalization="active_rms",
            target_strategy="fixed",
            target_level=1.5,
        )

    messages = [str(w.message) for w in captured]

    assert any("using global RMS" in m for m in messages)
    assert any("normalized peak exceeds 1" in m for m in messages)

    stored = prepared.get_call("call_001")
    audio, sample_rate = stored.load_audio()
    metadata = stored.metadata["preparation"]

    assert sample_rate == 8000
    assert sf.info(stored.audio_path).subtype == "FLOAT"
    assert np.max(np.abs(audio)) == pytest.approx(1.5, abs=1e-6)
    assert metadata["measurement_method"] == "global_rms"
    assert metadata["target_level"] == pytest.approx(1.5)
    assert stored.active_intervals is None
    assert not list((prepared.catalog_path / "annotations").glob("*.txt"))


def test_prepared_catalog_versioning_without_original(tmp_path):
    """Version a prepared catalog without requiring its original source."""
    source = tmp_path / "source.wav"
    sf.write(
        source,
        np.full(8000, 0.04),
        8000,
        subtype="FLOAT",
    )

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call(
            "call_001",
            source,
            species="Parus major",
            individual_id="bird01",
        )
    )
    original.finalize()

    prepared = prepare_catalog(
        catalog=original,
        output_dir=tmp_path / "prepared_v1",
        catalog_id="prepared_v1",
        sample_rate=16000,
        normalization="global_rms",
        target_strategy="fixed",
        target_level=0.1,
    )

    # Simulate the original catalog becoming unavailable.
    shutil.rmtree(original.catalog_path)

    versioned = prepared.new_version(
        "prepared_v2",
        tmp_path / "versions" / "prepared_v2",
    )

    assert versioned.status == "draft"
    assert versioned.parent_catalog_id == "prepared_v1"
    assert versioned.source_catalog["catalog_id"] == "original"

    versioned.validate()
    versioned.finalize()

    loaded = CallCatalog.load(versioned.catalog_path)
    loaded.validate()

    assert loaded.status == "finalized"
    assert loaded.parent_catalog_id == "prepared_v1"

    audio, sample_rate = loaded.get_call("call_001").load_audio()

    assert sample_rate == 16000
    assert sf.info(loaded.get_call("call_001").audio_path).subtype == "FLOAT"
    assert np.sqrt(np.mean(audio**2)) == pytest.approx(
        0.1, abs=1e-6
    )

    # The original prepared version remains independently usable.
    prepared.validate()

    # Source verification must still report the missing original.
    with pytest.raises(FileNotFoundError):
        loaded.verify_source_catalog()


def test_prepared_version_rejects_incompatible_wav(tmp_path):
    """Reject incompatible WAV files in a prepared catalog version."""
    source = tmp_path / "source.wav"
    sf.write(source, np.full(8000, 0.05), 8000, subtype="FLOAT")

    original = CallCatalog("original", tmp_path / "original")
    original.add_call(
        Call("call_a", source, species="Parus major")
    )
    original.finalize()

    prepared = prepare_catalog(
        original,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=16000,
        normalization="global_rms",
    )

    versioned = prepared.new_version(
        "prepared_v2", tmp_path / "prepared_v2"
    )

    incompatible = tmp_path / "incompatible.wav"
    sf.write(
        incompatible,
        np.full(8000, 0.1),
        8000,
        subtype="PCM_16",
    )

    versioned.add_call(
        Call("call_b", incompatible, species="Parus major")
    )

    with pytest.raises(ValueError, match="Prepared WAV"):
        versioned.finalize()



@pytest.fixture
def denoising_source(tmp_path):
    sample_rate = 8000
    time = np.arange(2 * sample_rate) / sample_rate
    intervals = [(0.75, 1.25)]
    active = (time >= 0.75) & (time < 1.25)
    tone = 0.1 * np.sin(2 * np.pi * 500 * time) * active
    noise = np.random.default_rng(42).normal(scale=0.01, size=len(time))

    catalog = CallCatalog("original", tmp_path / "original")
    for call_id, audio, annotations in (
        ("mixture", tone + noise, intervals),
        ("no_annotation", tone + noise, None),
        ("quiet_background", tone, intervals),
    ):
        source = tmp_path / f"{call_id}.wav"
        sf.write(source, audio, sample_rate, subtype="FLOAT")
        catalog.add_call(
            Call(call_id, source, species="Synthetic", active_intervals=annotations)
        )

    annotation = tmp_path / "annotation.txt"
    annotation.write_text("0.75\t1.25\n", encoding="utf-8")
    catalog.add_annotation("mixture", annotation)
    catalog.finalize()
    return catalog


@pytest.mark.parametrize("target_strategy", ["fixed", "median"])
def test_prepare_catalog_denoises_before_resampling_and_measuring(
    tmp_path, denoising_source, target_strategy
):
    from simulok.audio_preparation import calculate_rms, resample_audio
    from simulok.denoising import _denoise, _resolve_denoising_config

    request = {
        "max_attenuation_db": 6.0,
        "threshold_db": 2.0,
        "transition_db": 1.5,
        "window": "hamming",
        "nperseg": 512,
        "nfft": 1024,
        "hop_length": 128,
        "guard_margin_s": 0.02,
        "min_noise_windows": 4,
    }
    resolved = _resolve_denoising_config(request)
    source_path = denoising_source.catalog_path
    original_files = {
        path: path.read_bytes()
        for path in source_path.rglob("*")
        if path.is_file()
    }
    prepared_samples = {}
    denoising_results = {}
    levels = {}
    for call_id in denoising_source.list_calls():
        call = denoising_source.get_call(call_id)
        audio, sample_rate = call.load_audio()
        audio, result = _denoise(audio, sample_rate, call.active_intervals, resolved)
        prepared_samples[call_id] = resample_audio(audio, sample_rate, 12000)
        levels[call_id] = calculate_rms(
            prepared_samples[call_id], 12000, call.active_intervals
        )
        denoising_results[call_id] = result

    with pytest.warns(RuntimeWarning, match="denoising skipped") as warnings:
        prepared = prepare_catalog(
            denoising_source,
            tmp_path / "prepared",
            "prepared",
            sample_rate=12000,
            target_strategy=target_strategy,
            denoising=request,
        )
    skip_warnings = [str(w.message) for w in warnings if "denoising skipped" in str(w.message)]
    assert len(skip_warnings) == 2
    assert any("missing active intervals" in w for w in skip_warnings)
    assert any("zero noise profile" in w for w in skip_warnings)

    reloaded = CallCatalog.load(prepared.catalog_path)
    reloaded.validate()
    reloaded.verify_source_catalog()
    assert reloaded.schema_version == denoising_source.schema_version
    assert reloaded.preparation_config["denoising"] == request

    target = 0.1 if target_strategy == "fixed" else np.median(list(levels.values()))
    assert reloaded.preparation_config["target_level"] == pytest.approx(target)

    for call_id in denoising_source.list_calls():
        original_call = denoising_source.get_call(call_id)
        stored_call = reloaded.get_call(call_id)
        samples, rate = stored_call.load_audio()
        assert rate == 12000
        assert stored_call.active_intervals == original_call.active_intervals
        expected = (prepared_samples[call_id] * (target / levels[call_id])).astype(np.float32)
        np.testing.assert_array_equal(samples, expected)
        assert stored_call.metadata["preparation"]["denoising"] == denoising_results[call_id]

    mixture_metadata = reloaded.get_call("mixture").metadata["preparation"]
    assert mixture_metadata["denoising"]["status"] == "applied"
    assert mixture_metadata["denoising"]["config"]["method"] == "spectral_gating"
    assert reloaded.get_annotation("mixture").read_bytes() == (
        denoising_source.get_annotation("mixture").read_bytes()
    )
    assert all(path.read_bytes() == contents for path, contents in original_files.items())


@pytest.mark.parametrize("legacy_schema", [False, True])
def test_prepare_catalog_disabled_matches_the_previous_audio_path(
    tmp_path, denoising_source, legacy_schema
):
    import json
    from simulok.audio_preparation import calculate_rms, normalize_audio, resample_audio

    if legacy_schema:
        catalog_path = denoising_source.catalog_path
        manifest = catalog_path / "catalog.json"
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["schema_version"] = 1
        data.pop("file_sha256")
        manifest.write_text(json.dumps(data), encoding="utf-8")
        denoising_source = CallCatalog.load(catalog_path)
        assert denoising_source.schema_version == 1

    for name, options in (("omitted", {}), ("disabled", {"denoising": None})):
        result = prepare_catalog(
            denoising_source,
            tmp_path / name,
            name,
            sample_rate=12000,
            normalization="global_rms",
            **options,
        )
        assert "denoising" not in result.preparation_config
        for call_id in result.list_calls():
            audio, sample_rate = denoising_source.get_call(call_id).load_audio()
            resampled = resample_audio(audio, sample_rate, 12000)
            expected, _ = normalize_audio(resampled, calculate_rms(resampled), 0.1)
            prepared_call = result.get_call(call_id)
            np.testing.assert_array_equal(prepared_call.load_audio()[0], expected.astype(np.float32))
            assert "denoising" not in prepared_call.metadata["preparation"]


def test_prepare_catalog_reports_unexpected_denoising_error(
    tmp_path, denoising_source, monkeypatch
):
    def fail(*args):
        raise RuntimeError("unexpected STFT error")

    monkeypatch.setattr("simulok.audio_preparation._denoise", fail)
    output = tmp_path / "failed"
    with pytest.raises(RuntimeError, match="unexpected STFT error"):
        prepare_catalog(denoising_source, output, "failed", denoising={})
    assert not output.exists()
    assert not list(tmp_path.glob(".failed.tmp-*"))
