"""Integrity checks for finalized vocalization catalogs."""

import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from simulok.audio_preparation import prepare_catalog
from simulok.call import Call
from simulok.call_catalog import CallCatalog


@pytest.fixture
def original(tmp_path):
    source = tmp_path / "stereo.wav"
    audio = np.column_stack((np.full(128, 0.1), np.full(128, 0.2)))
    sf.write(source, audio, 8000, subtype="FLOAT")
    annotation = tmp_path / "selection.txt"
    annotation.write_text("Raven annotation", encoding="utf-8")
    catalog = CallCatalog("original", tmp_path / "original")
    catalog.add_call(Call("C01", source, species="Test bird"))
    catalog.add_annotation("C01", annotation)
    catalog.finalize()
    return catalog


@pytest.mark.parametrize("kind", ["audio", "annotation"])
def test_finalized_catalog_rejects_modified_stored_assets(original, kind):
    path = original.catalog_path / "catalog.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    wav_name = metadata["calls"][0]["audio_path"]
    annotation_name = metadata["annotations"]["C01"]
    manifest = metadata["file_sha256"]
    assert metadata["schema_version"] == 2
    assert set(manifest) == {wav_name, annotation_name}
    for filename, expected in manifest.items():
        assert hashlib.sha256((original.catalog_path / filename).read_bytes()).hexdigest() == expected

    catalog = CallCatalog.load(original.catalog_path)
    catalog.validate()
    if kind == "audio":
        file = original.catalog_path / wav_name
        wave, rate = sf.read(file)
        assert wave.ndim == 1
        sf.write(file, -wave, rate, subtype="FLOAT")
        expected_path = wav_name
    else:
        file = original.catalog_path / annotation_name
        file.write_text("Altered annotation", encoding="utf-8")
        expected_path = annotation_name

    with pytest.raises(ValueError, match=f"SHA-256 mismatch for {expected_path}"):
        catalog.validate()
    assert json.loads(path.read_text(encoding="utf-8"))["file_sha256"] == manifest


def test_prepared_catalog_keeps_its_own_digests_without_original(original, tmp_path):
    prepared = prepare_catalog(original, tmp_path / "prepared", "prepared", sample_rate=16000,
                               normalization="global_rms")
    original_json = json.loads((original.catalog_path / "catalog.json").read_text(encoding="utf-8"))
    prepared_json = json.loads((prepared.catalog_path / "catalog.json").read_text(encoding="utf-8"))
    source_file = original_json["calls"][0]["audio_path"]
    output_file = prepared_json["calls"][0]["audio_path"]
    actual = hashlib.sha256((prepared.catalog_path / output_file).read_bytes()).hexdigest()
    assert prepared_json["file_sha256"][output_file] == actual
    assert actual != original_json["file_sha256"][source_file]

    original.catalog_path.rename(tmp_path / "moved-original")
    catalog = CallCatalog.load(prepared.catalog_path)
    catalog.validate()
    assert catalog.source_catalog["catalog_id"] == "original"
    assert catalog.get_call("C01").sample_rate == 16000
    with pytest.raises(FileNotFoundError):
        catalog.verify_source_catalog()
