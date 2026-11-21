
"""Tests for acoustic signal preparation utilities."""

import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.audio_preparation import prepare_catalog

from simulok.audio_preparation import (
    resample_audio,
    calculate_rms,
    calculate_peak,
    calculate_target_level,
    normalize_audio,
)


def test_resample_duration():
    audio = np.ones(16000)
    result = resample_audio(audio, 16000, 192000)

    assert len(result) == 192000
    assert result.dtype == np.float64


def test_resample_same_rate():
    audio = np.array([0.1, 0.2, 0.3])
    result = resample_audio(audio, 16000, 16000)

    np.testing.assert_array_equal(result, audio)
    assert result is not audio


def test_resample_preserves_input():
    audio = np.arange(100, dtype=float)
    original = audio.copy()

    resample_audio(audio, 16000, 48000)

    np.testing.assert_array_equal(audio, original)


def test_resample_rejects_invalid_rate():
    with pytest.raises(ValueError):
        resample_audio(np.ones(100), 16000, 0)


def test_resample_rejects_multichannel():
    with pytest.raises(ValueError):
        resample_audio(np.ones((100, 2)), 16000, 192000)


def test_global_rms():
    audio = np.array([1.0, -1.0, 1.0, -1.0])

    assert calculate_rms(audio) == pytest.approx(1.0)


def test_active_rms():
    audio = np.array([0.0, 0.0, 1.0, -1.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.5, 1.0)],
    )

    assert result == pytest.approx(1.0)


def test_multiple_active_intervals():
    audio = np.array([1.0, 0.0, 0.0, 1.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.0, 0.25), (0.75, 1.0)],
    )

    assert result == pytest.approx(1.0)


def test_overlapping_active_intervals():
    audio = np.array([1.0, 2.0, 3.0, 4.0])

    result = calculate_rms(
        audio,
        sample_rate=4,
        active_intervals=[(0.0, 0.75), (0.5, 1.0)],
    )

    expected = np.sqrt(np.mean(audio**2))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("intervals", [None, []])
def test_rms_without_active_intervals(intervals):
    audio = np.array([0.0, 1.0])

    result = calculate_rms(
        audio,
        sample_rate=2,
        active_intervals=intervals,
    )

    assert result == pytest.approx(np.sqrt(0.5))


def test_rms_rejects_interval_outside_duration():
    with pytest.raises(ValueError):
        calculate_rms(
            np.ones(10),
            sample_rate=10,
            active_intervals=[(0.5, 1.5)],
        )


def test_rms_rejects_interval_without_samples():
    with pytest.raises(ValueError):
        calculate_rms(
            np.ones(10),
            sample_rate=10,
            active_intervals=[(0.01, 0.02)],
        )


def test_peak():
    audio = np.array([-0.8, 0.3, 0.5])

    assert calculate_peak(audio) == pytest.approx(0.8)


def test_silent_signal_measurements():
    audio = np.zeros(100)

    assert calculate_rms(audio) == 0.0
    assert calculate_peak(audio) == 0.0


def test_nonfinite_audio_rejected():
    audio = np.array([0.0, np.nan])

    with pytest.raises(ValueError):
        calculate_rms(audio)

    with pytest.raises(ValueError):
        calculate_peak(audio)

    with pytest.raises(ValueError):
        resample_audio(audio, 16000, 48000)



def test_resample_preserves_frequency():
    """Verify that upsampling preserves a sinusoid's frequency."""
    source_rate = 16000
    target_rate = 192000
    frequency = 1000
    duration = 1.0

    time = np.arange(source_rate) / source_rate
    audio = np.sin(2 * np.pi * frequency * time)

    result = resample_audio(audio, source_rate, target_rate)

    # Identify the dominant frequency in the resampled signal.
    spectrum = np.abs(np.fft.rfft(result))
    frequencies = np.fft.rfftfreq(len(result), 1 / target_rate)
    dominant_frequency = frequencies[np.argmax(spectrum)]

    assert dominant_frequency == pytest.approx(frequency, abs=1.0)


def test_resample_suppresses_aliasing():
    """Verify that downsampling attenuates out-of-band frequencies."""
    source_rate = 192000
    target_rate = 16000
    frequency = 20000
    duration = 1.0

    time = np.arange(source_rate) / source_rate
    audio = np.sin(2 * np.pi * frequency * time)

    result = resample_audio(audio, source_rate, target_rate)

    # Exclude filter transients near the signal boundaries.
    trimmed = result[100:-100]
    output_rms = calculate_rms(trimmed)

    assert output_rms < 0.01



@pytest.mark.parametrize(
    "strategy, expected",
    [
        ("mean", 0.04),
        ("median", 0.03),
        ("p95", 0.074),
    ],
)
def test_target_strategies(strategy, expected):
    """Verify statistical target level calculations."""
    levels = [0.01, 0.03, 0.03, 0.05, 0.08]

    result = calculate_target_level(levels, strategy=strategy)

    assert result == pytest.approx(expected)


def test_fixed_target():
    result = calculate_target_level(
        [], strategy="fixed", target_level=0.1
    )
    assert result == pytest.approx(0.1)


def test_invalid_target_strategy():
    with pytest.raises(ValueError):
        calculate_target_level([0.1], strategy="invalid")


@pytest.mark.parametrize("levels", [[], [0.0, 0.1], [-0.1, 0.1]])
def test_invalid_statistical_levels(levels):
    with pytest.raises(ValueError):
        calculate_target_level(levels, strategy="mean")


def test_normalize_audio():
    audio = np.array([0.0, 0.2, -0.2])
    original = audio.copy()

    normalized, factor = normalize_audio(
        audio, original_level=0.2, target_level=0.1
    )

    assert factor == pytest.approx(0.5)
    np.testing.assert_allclose(normalized, audio * 0.5)
    np.testing.assert_array_equal(audio, original)


def test_normalization_reaches_target_rms():
    audio = np.array([0.1, -0.2, 0.3, -0.4])
    original_level = calculate_rms(audio)

    normalized, _ = normalize_audio(
        audio, original_level, target_level=0.1
    )

    assert calculate_rms(normalized) == pytest.approx(0.1)


def test_normalization_reaches_target_peak():
    audio = np.array([-0.8, 0.2, 0.5])
    original_level = calculate_peak(audio)

    normalized, _ = normalize_audio(
        audio, original_level, target_level=0.5
    )

    assert calculate_peak(normalized) == pytest.approx(0.5)


def test_normalization_rejects_silence():
    with pytest.raises(ValueError):
        normalize_audio(
            np.zeros(100), original_level=0.0, target_level=0.1
        )


def test_normalization_preserves_values_above_one():
    audio = np.array([0.1, -0.5, 0.2])

    normalized, factor = normalize_audio(
        audio, original_level=0.1, target_level=0.3
    )

    assert factor == pytest.approx(3.0)
    assert calculate_peak(normalized) == pytest.approx(1.5)


def test_invalid_fixed_target():
    with pytest.raises(ValueError):
        calculate_target_level(
            [0.1], strategy="fixed", target_level=0
        )




@pytest.fixture
def example_catalog(tmp_path):
    """Create a catalog with two known mono signals."""
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    signals = {
        "call_001": (0.02, [(0.0, 0.5)]),
        "call_002": (0.04, None),
    }

    for call_id, (amplitude, intervals) in signals.items():
        path = tmp_path / f"{call_id}.wav"
        sf.write(
            path,
            np.full(8000, amplitude),
            8000,
            subtype="FLOAT",
        )
        catalog.add_call(
            Call(
                call_id=call_id,
                audio_path=path,
                active_intervals=intervals,
             species="Parus major")
        )
    catalog.finalize()

    return catalog


def test_prepare_catalog_fixed(example_catalog, tmp_path):
    """Verify fixed-target preparation and persistent WAV files."""
    with pytest.warns(RuntimeWarning, match="call_002"):
        prepared = prepare_catalog(
            example_catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
            target_level=0.1,
        )

    assert isinstance(prepared, CallCatalog)
    assert prepared.catalog_type == "prepared"
    assert prepared.status == "finalized"
    assert set(prepared.list_calls()) == {"call_001", "call_002"}

    for call_id in prepared.list_calls():
        stored = prepared.get_call(call_id)
        audio, sample_rate = stored.load_audio()
        metadata = stored.metadata["preparation"]

        assert sample_rate == 8000
        assert sf.info(stored.audio_path).subtype == "FLOAT"
        assert metadata["target_level"] == pytest.approx(0.1)
        assert calculate_rms(audio) == pytest.approx(
            0.1, abs=1e-6
        )



def test_prepare_catalog_active_rms_fallback(example_catalog, tmp_path):
    """Verify fallback to global RMS when active intervals are missing."""
    with pytest.warns(RuntimeWarning, match="call_002"):
        prepared = prepare_catalog(
            example_catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
        )

    first = prepared.get_call("call_001")
    second = prepared.get_call("call_002")

    assert first.metadata["preparation"]["measurement_method"] == "active_rms"
    assert second.metadata["preparation"]["measurement_method"] == "global_rms"

    assert first.active_intervals == [(0.0, 0.5)]
    assert second.active_intervals is None

    # Verify that the effective methods survive persistence.
    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    assert (
        loaded.get_call("call_001").metadata["preparation"]["measurement_method"]
        == "active_rms"
    )
    assert (
        loaded.get_call("call_002").metadata["preparation"]["measurement_method"]
        == "global_rms"
    )




def test_prepare_catalog_mean_target(example_catalog, tmp_path):
    """Verify mean-target normalization and persistent results."""
    with pytest.warns(RuntimeWarning, match="call_002"):
        prepared = prepare_catalog(
            example_catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
            target_strategy="mean",
        )

    expected = np.mean([0.02, 0.04])

    assert prepared.catalog_type == "prepared"
    assert prepared.status == "finalized"
    assert prepared.preparation_config["target_strategy"] == "mean"
    assert prepared.preparation_config["target_level"] == pytest.approx(
        expected, abs=1e-7
    )

    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    for call_id in loaded.list_calls():
        stored = loaded.get_call(call_id)
        audio, sample_rate = stored.load_audio()
        metadata = stored.metadata["preparation"]

        assert sample_rate == 8000
        assert metadata["target_level"] == pytest.approx(
            expected, abs=1e-7
        )
        assert calculate_rms(audio) == pytest.approx(
            expected, abs=1e-6
        )




def test_prepare_catalog_peak(example_catalog, tmp_path):
    """Verify peak normalization in persisted WAV files."""
    prepared = prepare_catalog(
        example_catalog,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=8000,
        normalization="peak",
        target_level=0.5,
    )

    assert prepared.catalog_type == "prepared"
    assert prepared.status == "finalized"
    assert prepared.preparation_config["normalization"] == "peak"

    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    for call_id in loaded.list_calls():
        stored = loaded.get_call(call_id)
        audio, sample_rate = stored.load_audio()
        metadata = stored.metadata["preparation"]

        assert sample_rate == 8000
        assert sf.info(stored.audio_path).subtype == "FLOAT"
        assert metadata["measurement_method"] == "peak"
        assert metadata["target_level"] == pytest.approx(0.5)
        assert calculate_peak(audio) == pytest.approx(
            0.5, abs=1e-6
        )




def test_prepare_catalog_preserves_wav(example_catalog, tmp_path):
    """Verify that preparation does not modify original WAV files."""
    original_bytes = {
        call_id: example_catalog.get_call(call_id).audio_path.read_bytes()
        for call_id in example_catalog.list_calls()
    }

    with pytest.warns(RuntimeWarning, match="call_002"):
        prepared = prepare_catalog(
            example_catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=16000,
        )

    assert prepared.status == "finalized"

    for call_id, expected_bytes in original_bytes.items():
        original_call = example_catalog.get_call(call_id)
        prepared_call = prepared.get_call(call_id)

        assert original_call.audio_path.read_bytes() == expected_bytes
        assert prepared_call.audio_path != original_call.audio_path
        assert prepared_call.audio_path.is_file()

    example_catalog.validate()
    prepared.validate()




def test_prepare_catalog_rejects_silence(tmp_path):
    """Reject silent vocalizations without creating incomplete catalogs."""
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(8000), 8000, subtype="FLOAT")

    catalog = CallCatalog("silent_catalog", tmp_path / "catalog")
    catalog.add_call(
        Call("silent_call", path, species="Parus major")
    )
    catalog.finalize()

    destination = tmp_path / "prepared"

    with pytest.raises(
        ValueError,
        match="silent_call: measured amplitude must be positive",
    ):
        prepare_catalog(
            catalog,
            output_dir=destination,
            catalog_id="prepared",
            sample_rate=8000,
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".prepared.tmp-*"))
    assert np.all(sf.read(path)[0] == 0)

    catalog.validate()




def test_prepare_catalog_warns_low_amplitude(tmp_path):
    """Warn about weak signals while preserving valid preparation."""
    path = tmp_path / "weak.wav"
    sf.write(
        path,
        np.full(8000, 1e-7),
        8000,
        subtype="FLOAT",
    )

    catalog = CallCatalog("weak_catalog", tmp_path / "catalog")
    catalog.add_call(
        Call("weak_call", path, species="Parus major")
    )
    catalog.finalize()

    with pytest.warns(RuntimeWarning) as captured:
        prepared = prepare_catalog(
            catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
        )

    messages = [str(w.message) for w in captured]

    assert any("very low amplitude" in m for m in messages)
    assert any("using global RMS" in m for m in messages)

    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    stored = loaded.get_call("weak_call")
    audio, sample_rate = stored.load_audio()
    metadata = stored.metadata["preparation"]

    assert sample_rate == 8000
    assert sf.info(stored.audio_path).subtype == "FLOAT"
    assert metadata["measurement_method"] == "global_rms"
    assert metadata["original_level"] == pytest.approx(1e-7)
    assert calculate_rms(audio) == pytest.approx(0.1, abs=1e-6)




def test_prepare_catalog_warns_excessive_peak(tmp_path):
    """Warn about peaks above one without clipping FLOAT audio."""
    path = tmp_path / "source.wav"
    sf.write(
        path,
        np.full(8000, 0.4),
        8000,
        subtype="FLOAT",
    )

    catalog = CallCatalog("original", tmp_path / "original")
    catalog.add_call(
        Call("call_001", path, species="Parus major")
    )
    catalog.finalize()

    with pytest.warns(
        RuntimeWarning,
        match="normalized peak exceeds 1",
    ):
        prepared = prepare_catalog(
            catalog,
            output_dir=tmp_path / "prepared",
            catalog_id="prepared",
            sample_rate=8000,
            normalization="peak",
            target_level=1.5,
        )

    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    stored = loaded.get_call("call_001")
    audio, sample_rate = stored.load_audio()

    assert sample_rate == 8000
    assert sf.info(stored.audio_path).subtype == "FLOAT"
    assert calculate_peak(audio) == pytest.approx(1.5, abs=1e-6)

    metadata = stored.metadata["preparation"]
    assert metadata["measurement_method"] == "peak"
    assert metadata["target_level"] == pytest.approx(1.5)

    # The original audio must remain unchanged.
    original_audio, _ = catalog.get_call("call_001").load_audio()
    assert calculate_peak(original_audio) == pytest.approx(
        0.4, abs=1e-6
    )



def test_prepare_catalog_rejects_empty_catalog(tmp_path):
    """Reject empty catalogs without producing prepared output."""
    catalog = CallCatalog("empty", tmp_path / "original")

    # Empty catalogs cannot be finalized.
    with pytest.raises(ValueError, match="empty catalog"):
        catalog.finalize()

    destination = tmp_path / "prepared"

    # Preparation requires a finalized original catalog.
    with pytest.raises((ValueError, RuntimeError)):
        prepare_catalog(
            catalog,
            output_dir=destination,
            catalog_id="prepared",
        )

    assert not destination.exists()
    assert not list(tmp_path.glob(".prepared.tmp-*"))
