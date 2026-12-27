"""Exercise the researcher-facing collection and prepared-catalog workflow."""

import csv
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from simulok import CallCatalog, build_call_catalog, load_collection
from simulok.denoising import _denoise, _resolve_denoising_config

RATE = 8_000
RAVEN_HEADER = "Selection\tView\tChannel\tBegin Time (s)\tEnd Time (s)"
EXPECTED_COLUMNS = (
    "call_id species individual_id individual_id_origin audio_path original_audio_path "
    "active_interval_origin original_start_s original_end_s low_freq_hz high_freq_hz "
    "original_sample_rate duration_s pre_margin_actual_s post_margin_actual_s "
    "denoising_applied denoising_reason rms_before_normalization_dbfs "
    "rms_after_normalization_dbfs peak_dbfs"
).split()


def write_wav(root, relative, samples, *, rate=RATE):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(samples, dtype=np.float32), rate, subtype="FLOAT")
    return path


def write_raven(wav, *rows, frequencies=False, table=1):
    path = wav.with_name(f"{wav.stem}.Table.{table}.selections.txt")
    header = RAVEN_HEADER + ("\tLow Freq (Hz)\tHigh Freq (Hz)" if frequencies else "")
    path.write_text("\n".join((header, *rows)) + "\n", encoding="utf-8")
    return path


def annotate_whole(wav, frames, rate=RATE):
    return write_raven(wav, f"1\tSpectrogram\t1\t0\t{frames / rate}")


def rms(samples):
    return math.sqrt(np.mean(samples.astype(np.float64) ** 2))


def test_discovery_selection_and_provisional_identities(tmp_path):
    root = tmp_path / "birds"
    names = (
        "Tits/M01/z.wav", "Tits/M01/a.wav", "Owls/M01/owl.wav",
        "Tits/unknown/z.WAV", "Tits/unknown/a.wav", "Tits/unknown_001/named.wav",
        "Tits~M01/ID%07/portable.wav",
    )
    for name in names:
        # Invalid bytes demonstrate that inspection does not load audio.
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"filename only")

    collection = load_collection(root)
    calls = {call.audio_path.relative_to(root).as_posix(): call for call in collection.list_calls()}
    assert collection.list_species() == ("Owls", "Tits", "Tits~M01")
    assert ("Owls", "M01") in collection.list_individuals()
    assert ("Tits", "M01") in collection.list_individuals()
    assert calls[names[1]].call_id == "Tits~M01~001"
    assert calls[names[0]].call_id == "Tits~M01~002"
    assert calls[names[4]].individual_id == "unknown_002"
    assert calls[names[3]].individual_id == "unknown_003"
    assert calls[names[4]].individual_id_origin == "generated"
    assert calls[names[5]].individual_id_origin == "provided"
    assert calls[names[6]].call_id == "Tits%7EM01~ID%2507~001"

    with pytest.raises(ValueError, match="Ambiguous individual"):
        collection.select(individual_ids=["M01"])
    selected = collection.select(
        species=["Tits", "Owls"],
        individual_ids=[("Tits", "M01")],
        call_ids=["Tits~M01~002", "Owls~M01~001"],
    )
    assert selected.list_calls() == (calls[names[0]],)
    assert len(collection.select(species=["Tits"], individual_ids=["M01"]).list_calls()) == 2
    assert not collection.select(species=["Tits"], individual_ids=[("Owls", "M01")]).list_calls()
    for filters in (
        {"species": ["Absent"]}, {"individual_ids": ["Absent"]}, {"call_ids": ["Absent"]},
    ):
        with pytest.raises(ValueError, match="Unknown"):
            collection.select(**filters)
    with pytest.raises(ValueError, match="empty selection"):
        build_call_catalog(collection.select(species=[]), tmp_path / "empty")


def test_prepares_selected_stereo_call_and_loads_catalog_after_moving(tmp_path):
    root = tmp_path / "birds"
    first_channel = np.concatenate((
        np.full(12, 0.625), np.full(12, 0.25), np.zeros(24),
        np.full(12, -0.25), np.full(20, -0.625),
    ))
    wav = write_wav(root, "Tits/M01/a.wav", np.column_stack((first_channel, np.ones(80))))
    table = write_raven(
        wav,
        "1\tWaveform\t2\t0\t0.01\t0\t4000",
        "1\tWaveform\t1\t0.0015\t0.0075\t\t",
        "1\tSpectrogram\t1\t0.0015\t0.0075\t120\t2400",
        frequencies=True,
    )
    invalid = wav.with_name("b.wav")
    invalid.write_bytes(b"invalid WAV outside the selection")
    invalid.with_name("b.Table.1.selections.txt").write_text("bad annotation", encoding="utf-8")
    original = {path: path.read_bytes() for path in (wav, table, invalid)}

    collection = load_collection(root)
    selection = collection.select(call_ids=["Tits~M01~001"])
    destination = tmp_path / "catalog"
    catalog = build_call_catalog(selection=selection, output_dir=destination, sample_rate=12_000)
    call = catalog.get_call("Tits~M01~001")
    audio, rate = call.load_audio()
    retained = resample_poly(first_channel, 3, 2)[18:90]

    assert rate == catalog.sample_rate == 12_000
    assert audio.dtype == np.float32 and audio.ndim == 1
    np.testing.assert_allclose(audio, retained * 10 ** (-15 / 20) / rms(retained), atol=1e-7)
    assert abs(audio[36]) < np.max(np.abs(audio)) / 10
    assert call.duration_s == len(retained) / rate
    assert call.rms_before_normalization_dbfs == pytest.approx(20 * math.log10(rms(retained)))
    assert call.rms_after_normalization_dbfs == pytest.approx(-15)
    assert call.peak_dbfs == pytest.approx(20 * math.log10(np.max(np.abs(audio))))
    assert call.original_sample_rate == RATE
    assert (call.pre_margin_actual_s, call.post_margin_actual_s) == (12 / RATE, 20 / RATE)
    assert (call.original_start_s, call.original_end_s) == (12 / RATE, 60 / RATE)
    assert (call.low_freq_hz, call.high_freq_hz, call.active_interval_origin) == (120, 2400, "raven")
    assert not call.denoising_applied and call.denoising_reason is None
    assert all(path.read_bytes() == data for path, data in original.items())

    with (destination / "calls.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == EXPECTED_COLUMNS
        row, = reader
    assert row["audio_path"] == "audio/Tits/M01/Tits~M01~001.wav"
    assert row["original_audio_path"] == "Tits/M01/a.wav"
    assert row["denoising_reason"] == ""
    assert (catalog.metadata["n_species"], catalog.metadata["n_individuals"], catalog.metadata["n_calls"]) == (1, 1, 1)
    assert Path(catalog.metadata["collection_path"]) == root

    root.rename(tmp_path / "originals-unavailable")
    moved = destination.rename(tmp_path / "relocated")
    reloaded = CallCatalog.load(moved)
    np.testing.assert_array_equal(reloaded.get_call(call.call_id).load_audio()[0], audio)
    assert sf.info(moved / row["audio_path"]).subtype == "FLOAT"


@pytest.mark.parametrize("rows, reason", [
    ((), "empty or has no channel-1"),
    (("1\tSpectrogram\t2\t0\t0.005\t\t",), "no channel-1"),
    (("1\tSpectrogram\t1\t0\t0.02\t\t",), "within the WAV"),
    (("1\tSpectrogram\t1\tnan\t0.005\t\t",), "finite"),
    (("1\tSpectrogram\t1\t0\t0.005\t0\tNaN",), "frequency range"),
    (("1\tSpectrogram\t1\t0\t0.005\t0\t4100",), "frequency range"),
    (("1\tSpectrogram\t1\t0\t0.005\t900\t100",), "exceeds High Freq"),
    (("1\tWaveform\t1\t0\t0.005\t0\t100",
      "1\tSpectrogram\t1\t0\t0.005\t0\t200"), "conflicting"),
    (("1\tSpectrogram\t1\t0\t0.005\t\t",
      "2\tSpectrogram\t1\t0\t0.005\t\t"), "exactly one distinct"),
])
def test_invalid_raven_table_blocks_catalog(tmp_path, rows, reason):
    root = tmp_path / "birds"
    wav = write_wav(root, "Owls/O01/clip.wav", np.ones(80))
    write_raven(wav, *rows, frequencies=True)
    out = tmp_path / "catalog"
    with pytest.raises(ValueError, match=reason) as exc:
        build_call_catalog(load_collection(root), out)
    assert "Owls~O01~001" in str(exc.value)
    assert not out.exists()


@pytest.mark.parametrize("issue, message", [
    ("empty", "empty Raven table"),
    ("several", "Multiple Raven tables"),
])
def test_existing_raven_files_are_never_treated_as_missing(tmp_path, issue, message):
    root = tmp_path / "birds"
    wav = write_wav(root, "Owls/O01/clip.wav", np.ones(80))
    table = annotate_whole(wav, 80)
    if issue == "empty":
        table.write_text("", encoding="utf-8")
    else:
        write_raven(wav, "1\tSpectrogram\t1\t0\t0.01", table=2)
    with pytest.raises(ValueError, match=message):
        build_call_catalog(load_collection(root), tmp_path / "catalog")


def test_missing_raven_uses_full_wav_and_reports_denoising_omission(tmp_path):
    root = tmp_path / "birds"
    write_wav(root, "Owls/O01/clip.wav", np.full(2048, 0.25))
    with pytest.warns(RuntimeWarning) as recorded:
        catalog = build_call_catalog(load_collection(root), tmp_path / "catalog", denoising={})
    assert len(recorded) == 2
    assert "whole WAV" in str(recorded[0].message)
    assert "denoising skipped" in str(recorded[1].message)
    call, = catalog.list_calls()
    assert call.active_interval_origin == "full_audio"
    assert (call.original_start_s, call.original_end_s) == (0, 2048 / RATE)
    assert (call.pre_margin_actual_s, call.post_margin_actual_s) == (0, 0)
    assert call.low_freq_hz is None and call.high_freq_hz is None
    assert not call.denoising_applied and call.denoising_reason == "insufficient_noise_windows"
    assert catalog.sample_rate == 192_000
    assert call.duration_s == 2048 / RATE

    with pytest.raises(ValueError, match="outside the input collection"):
        build_call_catalog(load_collection(root), root / "nested")
    with pytest.raises(FileExistsError):
        build_call_catalog(load_collection(root), catalog.path)


def test_denoising_uses_native_rate_and_real_background_before_cropping(tmp_path):
    root = tmp_path / "birds"
    signal = np.random.default_rng(37).uniform(-0.02, 0.02, 7200).astype(np.float32)
    first, stop = 2600, 4600
    signal[first:stop] += 0.15
    wav = write_wav(root, "Owls/O01/clip.wav", signal)
    write_raven(wav, f"1\tSpectrogram\t1\t{first / RATE}\t{stop / RATE}")
    request = {"nperseg": 128, "nfft": 128, "hop_length": 32}
    catalog = build_call_catalog(
        load_collection(root), tmp_path / "catalog", sample_rate=16_000,
        pre_margin_s=0.1, post_margin_s=0.2, denoising=request,
    )
    call, = catalog.list_calls()
    assert call.denoising_applied and call.denoising_reason is None
    processed, result = _denoise(
        signal[1800:6200].astype(np.float64), RATE, [(0.1, 0.35)],
        _resolve_denoising_config(request),
    )
    assert result["status"] == "applied"
    retained = resample_poly(processed, 2, 1)[1600:5600]
    audio, _ = call.load_audio()
    np.testing.assert_allclose(audio, retained * 10 ** (-15 / 20) / rms(retained), atol=1e-7)
    assert catalog.preparation["denoising"]["method"] == "spectral_gating"

    with pytest.raises(ValueError, match="Unknown denoising method"):
        build_call_catalog(load_collection(root), tmp_path / "invalid", denoising={"method": "invalid"})


@pytest.mark.parametrize("strategy, expected", [
    ("mean", (0.125 + 0.25 + 0.5) / 3), ("median", 0.25), ("p95", 0.475),
])
def test_group_targets_use_only_selected_linear_rms(tmp_path, strategy, expected):
    root = tmp_path / "birds"
    for index, level in enumerate((0.125, 0.25, 0.5)):
        wav = write_wav(root, f"Owls/O01/{index}.wav", np.full(32, level))
        annotate_whole(wav, 32)
    unselected = write_wav(root, "Tits/P01/other.wav", np.full(32, 0.875))
    annotate_whole(unselected, 32)
    catalog = build_call_catalog(
        load_collection(root).select(species=["Owls"]), tmp_path / "catalog",
        sample_rate=RATE, normalization_strategy=strategy,
    )
    assert catalog.metadata["n_calls"] == 3
    assert catalog.target_rms_dbfs == pytest.approx(20 * math.log10(expected))
    for call, source_rms in zip(catalog.list_calls(), (0.125, 0.25, 0.5), strict=True):
        assert rms(call.load_audio()[0]) == pytest.approx(expected)
        assert call.rms_before_normalization_dbfs == pytest.approx(20 * math.log10(source_rms))


@pytest.mark.parametrize("samples,bounds,rate,error", [
    (np.zeros(32), (0, 32 / RATE), RATE, "positive RMS"),
    (np.ones(32), (0, 0.1 / RATE), RATE, "no samples at the input rate"),
    (np.ones(32), (0, 1 / RATE), 1_000, "no retained samples"),
])
def test_non_normalizable_call_leaves_no_partial_catalog(tmp_path, samples, bounds, rate, error):
    root = tmp_path / "birds"
    first = write_wav(root, "Owls/O01/a.wav", np.ones(32))
    annotate_whole(first, 32)
    second = write_wav(root, "Owls/O01/b.wav", samples)
    write_raven(second, f"1\tSpectrogram\t1\t{bounds[0]}\t{bounds[1]}")
    out = tmp_path / "catalog"
    with pytest.raises(ValueError, match=error) as exc:
        build_call_catalog(load_collection(root), out, sample_rate=rate)
    assert "Owls~O01~002" in str(exc.value)
    assert set(tmp_path.iterdir()) == {root}


def test_float_storage_preserves_peaks_outside_nominal_range(tmp_path):
    root = tmp_path / "birds"
    wav = write_wav(root, "Owls/O01/peaky.wav", [1.0, *([0.0] * 63)])
    annotate_whole(wav, 64)
    catalog = build_call_catalog(
        load_collection(root), tmp_path / "catalog", sample_rate=RATE,
    )
    call, = catalog.list_calls()
    assert call.load_audio()[0][0] > 1
    assert call.peak_dbfs > 0
    assert call.rms_after_normalization_dbfs == pytest.approx(-15)

    sf.write(call.audio_path, np.zeros(64), RATE, subtype="PCM_16")
    with pytest.raises(ValueError, match="mono FLOAT WAV"):
        CallCatalog.load(catalog.path)
