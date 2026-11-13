
"""Tests for CSV call manifest loading."""

import csv
import pytest
import shutil

import numpy as np
import soundfile as sf

from simulok.catalog_builder import load_call_manifest
from simulok.catalog_builder import build_call_catalog
from simulok.call_catalog import CallCatalog


FIELDNAMES = [
    "call_id",
    "dataset_id",
    "species",
    "audio_path",
    "annotation_path",
]


@pytest.fixture
def manifest_setup(tmp_path):
    datasets_dir = tmp_path / "datasets"
    dataset_dir = datasets_dir / "test_birds"
    audio_dir = dataset_dir / "extracted" / "audio"
    annotation_dir = dataset_dir / "extracted" / "active_annotations"

    audio_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)

    audio_path = audio_dir / "call_001.wav"
    audio_path.write_bytes(b"test audio")

    annotation_path = annotation_dir / "call_001.txt"
    annotation_path.write_text("test annotation", encoding="utf-8")

    row = {
        "call_id": "call_001",
        "dataset_id": "test_birds",
        "species": "Parus major",
        "audio_path": "extracted/audio/call_001.wav",
        "annotation_path": "extracted/active_annotations/call_001.txt",
    }

    manifest_path = tmp_path / "selection.csv"

    def write_manifest(rows, columns=FIELDNAMES):
        with manifest_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=columns,
                extrasaction="ignore",
            )
            writer.writeheader()
            writer.writerows(rows)

    return datasets_dir, manifest_path, row, write_manifest


def test_load_valid_manifest(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    write_manifest([row])

    records = load_call_manifest(manifest_path, datasets_dir)

    assert len(records) == 1
    assert records[0]["call_id"] == "call_001"
    assert records[0]["species"] == "Parus major"
    assert records[0]["audio_path"].is_file()
    assert records[0]["annotation_path"].is_file()


def test_missing_columns(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    write_manifest([row], columns=FIELDNAMES[:-1])

    with pytest.raises(ValueError, match="Missing required manifest columns"):
        load_call_manifest(manifest_path, datasets_dir)


def test_missing_audio(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    row["audio_path"] = "missing.wav"
    write_manifest([row])

    with pytest.raises(FileNotFoundError):
        load_call_manifest(manifest_path, datasets_dir)


def test_duplicate_call_id(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    write_manifest([row, row])

    with pytest.raises(ValueError, match="Duplicate call_id"):
        load_call_manifest(manifest_path, datasets_dir)


def test_optional_annotations(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    row["annotation_path"] = ""
    write_manifest([row])

    records = load_call_manifest(manifest_path, datasets_dir)

    assert records[0]["annotation_path"] is None


def test_invalid_dataset_id(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    row["dataset_id"] = "../other_dataset"
    write_manifest([row])

    with pytest.raises(ValueError, match="Invalid dataset_id"):
        load_call_manifest(manifest_path, datasets_dir)


def test_path_outside_dataset(manifest_setup):
    datasets_dir, manifest_path, row, write_manifest = manifest_setup
    row["audio_path"] = "../../outside.wav"
    write_manifest([row])

    with pytest.raises(ValueError, match="Invalid relative path"):
        load_call_manifest(manifest_path, datasets_dir)



def test_build_and_load_catalog(tmp_path):
    datasets_dir = tmp_path / "datasets"
    dataset_dir = datasets_dir / "birds"
    dataset_dir.mkdir(parents=True)

    audio_path = dataset_dir / "call.wav"
    sf.write(audio_path, np.zeros(1600), 16000)

    annotation_path = dataset_dir / "call.txt"
    annotation_path.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.01\t0.05\n",
        encoding="utf-8",
    )

    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "call_id,dataset_id,species,audio_path,annotation_path\n"
        "call_001,birds,Parus major,call.wav,call.txt\n",
        encoding="utf-8",
    )

    output_dir = tmp_path / "catalog"

    catalog = build_call_catalog(
        manifest_path, datasets_dir, output_dir, "test_catalog"
    )

    assert catalog.list_calls() == ["call_001"]
    assert catalog.get_call("call_001").active_intervals == [(0.01, 0.05)]
    assert catalog.get_annotation("call_001").is_file()
    assert catalog.get_call("call_001").audio_path.read_bytes() == audio_path.read_bytes()
    assert catalog.get_annotation("call_001").read_bytes() == annotation_path.read_bytes()

    loaded = CallCatalog.load(output_dir)
    loaded.validate()

    assert loaded.get_call("call_001").active_intervals == [(0.01, 0.05)]

    portable_dir = tmp_path / "relocated_catalog"
    shutil.copytree(output_dir, portable_dir)

    portable = CallCatalog.load(portable_dir)
    portable.validate()

    assert portable.get_call("call_001").audio_path.is_relative_to(portable_dir)
    assert portable.get_annotation("call_001").is_relative_to(portable_dir)


def test_build_without_annotations(tmp_path):
    datasets_dir = tmp_path / "datasets"
    dataset_dir = datasets_dir / "birds"
    dataset_dir.mkdir(parents=True)

    sf.write(dataset_dir / "call.wav", np.zeros(1600), 16000)

    manifest_path = tmp_path / "manifest.csv"
    manifest_path.write_text(
        "call_id,dataset_id,species,audio_path,annotation_path\n"
        "call_001,birds,Parus major,call.wav,\n",
        encoding="utf-8",
    )

    catalog = build_call_catalog(
        manifest_path, datasets_dir, tmp_path / "catalog", "test_catalog"
    )

    assert catalog.get_call("call_001").active_intervals is None


def test_build_refuses_existing_catalog(tmp_path):
    output_dir = tmp_path / "existing_catalog"
    output_dir.mkdir()

    with pytest.raises(FileExistsError):
        build_call_catalog(
            tmp_path / "manifest.csv",
            tmp_path / "datasets",
            output_dir,
            "test_catalog",
        )
