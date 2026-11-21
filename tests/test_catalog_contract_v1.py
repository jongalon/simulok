"""Regression tests for schema-v1 Call and CallCatalog contracts."""

import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.catalog_builder import load_call_manifest, build_call_catalog
from simulok.audio_preparation import prepare_catalog


SPECIES = "Athene noctua"


def write_wav(path, *, stereo=False, sr=8000, subtype="PCM_16"):
    t = np.arange(sr, dtype=float) / sr
    first = 0.1 * np.sin(2 * np.pi * 600 * t)
    second = -0.2 * np.cos(2 * np.pi * 300 * t)
    samples = np.column_stack((first, second)) if stereo else first
    sf.write(path, samples, sr, subtype=subtype)
    return path


def call(path, call_id="call_A", *, individual_id=None, species=SPECIES, origin=None):
    return Call(
        call_id, path, species=species, individual_id=individual_id,
        individual_id_origin=origin,
        active_intervals=[(0.1, 0.4)],
        provenance={"dataset_id": "test"},
        metadata={"quality": "A"},
    )


def test_new_call_requires_species(tmp_path):
    with pytest.raises(ValueError, match="species"):
        Call("a", tmp_path / "a.wav")
    with pytest.raises(ValueError, match="species"):
        Call("a", tmp_path / "a.wav", species=" ")


def test_provided_origin_is_inferred_and_validated(tmp_path):
    c = Call("a", tmp_path / "a.wav", species=SPECIES, individual_id="owl1")
    assert c.individual_id_origin == "provided"
    with pytest.raises(ValueError, match="requires individual_id"):
        Call("a", tmp_path / "a.wav", species=SPECIES, individual_id_origin="generated")


def test_mono_input_is_copied_bitwise(tmp_path):
    source = write_wav(tmp_path / "mono.wav")
    original = source.read_bytes()
    catalog = CallCatalog("one", tmp_path / "catalog")
    catalog.add_call(call(source))
    stored = catalog.get_call("call_A")
    assert stored.audio_path.read_bytes() == original
    assert source.read_bytes() == original
    assert stored.sample_rate == 8000
    assert stored.provenance["catalog_ingestion"]["source_channels"] == 1
    assert stored.provenance["catalog_ingestion"]["selected_channel"] == 0


def test_stereo_import_selects_first_channel_only(tmp_path):
    source = write_wav(tmp_path / "stereo.wav", stereo=True, sr=16000)
    original_bytes = source.read_bytes()
    first, second = sf.read(source)[0].T
    catalog = CallCatalog("one", tmp_path / "catalog")
    catalog.add_call(call(source))
    stored = catalog.get_call("call_A")
    samples, rate = stored.load_audio()
    assert samples.ndim == 1
    assert rate == 16000
    assert sf.info(stored.audio_path).channels == 1
    assert sf.info(stored.audio_path).subtype == sf.info(source).subtype
    np.testing.assert_array_equal(samples, first)
    assert not np.array_equal(samples, second)
    assert source.read_bytes() == original_bytes
    assert stored.provenance["catalog_ingestion"]["source_channels"] == 2
    assert stored.provenance["catalog_ingestion"]["selected_channel"] == 0


def test_generated_ids_are_unique_per_species(tmp_path):
    c = CallCatalog("one", tmp_path / "catalog")
    for index in range(3):
        wav = write_wav(tmp_path / f"a_{index}.wav")
        c.add_call(call(wav, call_id=f"c{index}"))
    assert [c.get_call(i).individual_id for i in c.list_calls()] == [
        f"{SPECIES}_1", f"{SPECIES}_2", f"{SPECIES}_3"
    ]
    assert all(c.get_call(i).individual_id_origin == "generated" for i in c.list_calls())


def test_provided_identity_grouping(tmp_path):
    c = CallCatalog("one", tmp_path / "catalog")
    for index in range(2):
        wav = write_wav(tmp_path / f"a_{index}.wav")
        c.add_call(call(wav, call_id=f"c{index}", individual_id="owl_A"))
    assert c.get_call("c0").individual_id == c.get_call("c1").individual_id
    assert c.get_call("c0").individual_id_origin == "provided"


def test_identity_cannot_span_species(tmp_path):
    c = CallCatalog("one", tmp_path / "catalog")
    c.add_call(call(write_wav(tmp_path / "a.wav"), individual_id="same"))
    with pytest.raises(ValueError, match="another species"):
        c.add_call(call(write_wav(tmp_path / "b.wav"), call_id="b", individual_id="same", species="Parus major"))


def test_provided_identity_reserves_number(tmp_path):
    c = CallCatalog("one", tmp_path / "catalog")
    c.add_call(call(write_wav(tmp_path / "a.wav"), individual_id=f"{SPECIES}_1"))
    c.add_call(call(write_wav(tmp_path / "b.wav"), call_id="b"))
    assert c.get_call("b").individual_id == f"{SPECIES}_2"


def test_round_trip_metadata_and_portability(tmp_path):
    c = CallCatalog("one", tmp_path / "first")
    source = write_wav(tmp_path / "source.wav", stereo=True)
    c.add_call(call(source, individual_id="owl_A"))
    annotation = tmp_path / "annotation.txt"
    annotation.write_text("reference", encoding="utf-8")
    c.add_annotation("call_A", annotation)
    c.finalize()
    data = json.loads((c.catalog_path / "catalog.json").read_text(encoding="utf-8"))
    assert data["schema_version"] == 1
    assert data["catalog_type"] == "original"
    assert data["status"] == "finalized"
    assert data["parent_catalog_id"] is None
    assert data["calls"][0]["individual_id_origin"] == "provided"
    assert data["calls"][0]["provenance"]["catalog_ingestion"]["selected_channel"] == 0
    assert not Path(data["calls"][0]["audio_path"]).is_absolute()
    relocated_path = tmp_path / "relocated"
    shutil.copytree(c.catalog_path, relocated_path)
    loaded = CallCatalog.load(relocated_path)
    loaded.validate()
    assert loaded.get_call("call_A").active_intervals == [(0.1, 0.4)]
    assert loaded.get_call("call_A").metadata == {"quality": "A"}
    assert loaded.get_annotation("call_A").read_text() == "reference"


def test_finalized_catalog_is_protected(tmp_path):
    c = CallCatalog("one", tmp_path / "catalog")
    c.add_call(call(write_wav(tmp_path / "a.wav")))
    c.finalize()
    previous_bytes = (c.catalog_path / "catalog.json").read_bytes()
    with pytest.raises(RuntimeError, match="read-only"):
        c.save()
    with pytest.raises(RuntimeError, match="read-only"):
        c.add_call(call(write_wav(tmp_path / "b.wav"), call_id="b"))
    with pytest.raises(RuntimeError, match="read-only"):
        c.add_annotation("a", tmp_path / "a.wav")
    with pytest.raises(FileExistsError):
        CallCatalog("one", c.catalog_path)
    # Modifying a returned object must not modify finalized catalog state.
    obtained = c.get_call("call_A")
    obtained.species = "Other species"
    obtained.provenance["dataset_id"] = "malicious"
    assert c.get_call("call_A").species == SPECIES
    assert c.get_call("call_A").provenance["dataset_id"] == "test"
    assert (c.catalog_path / "catalog.json").read_bytes() == previous_bytes


def test_new_version_preserves_existing_id_without_renumbering(tmp_path):
    c = CallCatalog("original", tmp_path / "old")
    c.add_call(call(write_wav(tmp_path / "a.wav"), call_id="z"))
    c.add_call(call(write_wav(tmp_path / "b.wav"), call_id="y"))
    c.finalize()
    next_c = c.new_version("next", tmp_path / "new")
    assert next_c.status == "draft"
    assert next_c.parent_catalog_id == "original"
    assert [next_c.get_call(x).individual_id for x in ("z", "y")] == [
        f"{SPECIES}_1", f"{SPECIES}_2"
    ]
    next_c.add_call(call(write_wav(tmp_path / "c.wav"), call_id="a"))
    assert next_c.get_call("a").individual_id == f"{SPECIES}_3"
    next_c.finalize()
    assert CallCatalog.load(tmp_path / "old").list_calls() == ["z", "y"]
    assert CallCatalog.load(tmp_path / "new").parent_catalog_id == "original"
    with pytest.raises(FileExistsError):
        c.new_version("third", tmp_path / "new")


def test_draft_save_load_and_finalize(tmp_path):
    c = CallCatalog("one", tmp_path / "draft")
    c.add_call(call(write_wav(tmp_path / "a.wav")))
    c.save()
    loaded = CallCatalog.load(tmp_path / "draft")
    assert loaded.status == "draft"
    loaded.add_call(call(write_wav(tmp_path / "b.wav"), call_id="b"))
    loaded.finalize()
    assert CallCatalog.load(tmp_path / "draft").status == "finalized"


def test_prepared_catalog_loads_without_source_metadata(tmp_path):
    original = CallCatalog("original", tmp_path / "original")
    original.add_call(call(write_wav(tmp_path / "a.wav")))
    original.finalize()
    prepared = CallCatalog(
        "prepared", tmp_path / "prepared", catalog_type="prepared",
        source_catalog={"catalog_id": "original", "relative_path": "../original"},
        preparation_config={"sample_rate": 192000, "normalization": "active_rms"},
    )
    prepared.add_call(call(write_wav(tmp_path / "b.wav", sr=192000, subtype="FLOAT")))
    prepared.finalize()
    loaded = CallCatalog.load(tmp_path / "prepared")
    assert loaded.source_catalog["catalog_id"] == "original"
    assert loaded.preparation_config["sample_rate"] == 192000
    # Move the source catalog alone: the prepared reference is no longer valid.
    (tmp_path / "original" / "catalog.json").rename(tmp_path / "hidden.json")
    loaded = CallCatalog.load(tmp_path / "prepared")
    loaded.validate()

    with pytest.raises(FileNotFoundError, match="Source catalog metadata missing"):
        loaded.verify_source_catalog()


def test_legacy_load_read_only_with_missing_species(tmp_path):
    root = tmp_path / "legacy"
    (root / "audio").mkdir(parents=True)
    write_wav(root / "audio" / "000001.wav")
    data = {
        "catalog_id": "legacy",
        "calls": [{
            "call_id": "old", "audio_path": "audio/000001.wav", "species": None,
            "individual_id": None, "source_recording_id": None,
            "active_intervals": None, "provenance": None, "metadata": None,
        }],
        "annotations": {},
    }
    (root / "catalog.json").write_text(json.dumps(data), encoding="utf-8")
    loaded = CallCatalog.load(root)
    assert loaded.schema_version == 0
    assert loaded.status == "finalized"
    assert loaded.get_call("old").species is None
    with pytest.raises(RuntimeError):
        loaded.save()
    with pytest.raises(RuntimeError):
        loaded.new_version("next", tmp_path / "next")


def write_manifest(path, records, *, identity_column=True):
    import csv
    fields = ["call_id", "dataset_id", "species", "audio_path", "annotation_path"]
    if identity_column:
        fields.append("individual_id")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def test_builder_assigns_ids_independent_of_manifest_order(tmp_path):
    dataset = tmp_path / "datasets" / "birds"
    dataset.mkdir(parents=True)
    for name in ("a", "b", "z"):
        write_wav(dataset / f"{name}.wav")
    rows = [
        {"call_id": name, "dataset_id": "birds", "species": SPECIES,
         "audio_path": f"{name}.wav", "annotation_path": "",
         "individual_id": f"{SPECIES}_1" if name == "z" else ""}
        for name in ("a", "b", "z")
    ]
    one_manifest = tmp_path / "one.csv"
    two_manifest = tmp_path / "two.csv"
    write_manifest(one_manifest, rows)
    write_manifest(two_manifest, list(reversed(rows)))
    a = build_call_catalog(one_manifest, tmp_path / "datasets", tmp_path / "a", "A")
    b = build_call_catalog(two_manifest, tmp_path / "datasets", tmp_path / "b", "B")
    expected = {"a": f"{SPECIES}_2", "b": f"{SPECIES}_3", "z": f"{SPECIES}_1"}
    assert {x: a.get_call(x).individual_id for x in a.list_calls()} == expected
    assert {x: b.get_call(x).individual_id for x in b.list_calls()} == expected
    assert a.get_call("z").individual_id_origin == "provided"
    assert a.get_call("a").individual_id_origin == "generated"
    assert a.status == "finalized"


def test_builder_accepts_old_manifest_without_identity_column(tmp_path):
    dataset = tmp_path / "datasets" / "birds"
    dataset.mkdir(parents=True)
    write_wav(dataset / "a.wav")
    manifest = tmp_path / "manifest.csv"
    rows = [{"call_id": "a", "dataset_id": "birds", "species": SPECIES,
             "audio_path": "a.wav", "annotation_path": ""}]
    write_manifest(manifest, rows, identity_column=False)
    assert load_call_manifest(manifest, tmp_path / "datasets")[0]["individual_id"] is None
    cat = build_call_catalog(manifest, tmp_path / "datasets", tmp_path / "catalog", "one")
    assert cat.get_call("a").individual_id == f"{SPECIES}_1"


def test_builder_rejects_cross_species_id(tmp_path):
    dataset = tmp_path / "datasets" / "birds"
    dataset.mkdir(parents=True)
    write_wav(dataset / "a.wav")
    write_wav(dataset / "b.wav")
    manifest = tmp_path / "manifest.csv"
    rows = [
        {"call_id": "a", "dataset_id": "birds", "species": SPECIES, "audio_path": "a.wav", "annotation_path": "", "individual_id": "same"},
        {"call_id": "b", "dataset_id": "birds", "species": "Parus major", "audio_path": "b.wav", "annotation_path": "", "individual_id": "same"},
    ]
    write_manifest(manifest, rows)
    with pytest.raises(ValueError, match="spans multiple species"):
        build_call_catalog(manifest, tmp_path / "datasets", tmp_path / "catalog", "one")
    assert not (tmp_path / "catalog").exists()


def test_legacy_schema_stereo_load_for_migration_review(tmp_path):
    root = tmp_path / "legacy"
    (root / "audio").mkdir(parents=True)
    write_wav(root / "audio" / "000001.wav", stereo=True)
    data = {"catalog_id": "old", "calls": [{
        "call_id": "a", "audio_path": "audio/000001.wav", "species": SPECIES,
        "individual_id": None, "active_intervals": None, "provenance": None,
        "metadata": None, "source_recording_id": None,
    }]}
    (root / "catalog.json").write_text(json.dumps(data), encoding="utf-8")
    loaded = CallCatalog.load(root)
    assert loaded.schema_version == 0
    assert loaded.get_call("a").load_audio()[0].ndim == 2



def test_preparation_on_new_original_catalog(tmp_path):
    """Verify stereo ingestion and persistent mono preparation."""
    source = write_wav(tmp_path / "a.wav", stereo=True)

    original = CallCatalog("one", tmp_path / "catalog")
    original.add_call(call(source))
    original.finalize()

    # Stereo input must become mono during catalog ingestion.
    original_call = original.get_call("call_A")
    assert sf.info(original_call.audio_path).channels == 1
    assert (
        original_call.provenance["catalog_ingestion"]["selected_channel"]
        == 0
    )

    prepared = prepare_catalog(
        original,
        output_dir=tmp_path / "prepared",
        catalog_id="prepared",
        sample_rate=16000,
    )

    loaded = CallCatalog.load(prepared.catalog_path)
    loaded.validate()

    stored = loaded.get_call("call_A")
    audio, sample_rate = stored.load_audio()

    assert audio.ndim == 1
    assert sample_rate == 16000
    assert sf.info(stored.audio_path).subtype == "FLOAT"
    assert stored.species == original_call.species
    assert stored.individual_id == original_call.individual_id
    assert stored.active_intervals == original_call.active_intervals

    original.validate()



def test_provisional_identity_cannot_be_silently_grouped(tmp_path):
    catalog = CallCatalog("one", tmp_path / "catalog")
    catalog.add_call(call(write_wav(tmp_path / "first.wav")))
    provisional = catalog.get_call("call_A").individual_id
    with pytest.raises(ValueError, match="Provisional individual ID collision"):
        catalog.add_call(call(
            write_wav(tmp_path / "second.wav"), call_id="b",
            individual_id=provisional,
        ))


def test_explicit_identity_grouping_after_versioned_correction(tmp_path):
    catalog = CallCatalog("one", tmp_path / "original")
    catalog.add_call(call(write_wav(tmp_path / "a.wav")))
    catalog.finalize()
    edited = catalog.new_version("two", tmp_path / "corrected")
    first = edited.get_call("call_A")
    first.individual_id = "known_owl"
    first.individual_id_origin = "provided"
    edited.add_call(call(
        write_wav(tmp_path / "b.wav"), call_id="b", individual_id="known_owl"
    ))
    edited.finalize()
    assert CallCatalog.load(tmp_path / "corrected").get_call("b").individual_id == "known_owl"
    assert CallCatalog.load(tmp_path / "original").get_call("call_A").individual_id_origin == "generated"


def test_reject_modified_call_id_in_draft(tmp_path):
    catalog = CallCatalog("one", tmp_path / "catalog")
    catalog.add_call(call(write_wav(tmp_path / "a.wav")))
    catalog.get_call("call_A").call_id = "wrong"
    with pytest.raises(ValueError, match="changed after registration"):
        catalog.finalize()


def test_prepared_source_reference_rejects_wrong_catalog_id(tmp_path):
    original = CallCatalog("one", tmp_path / "one")
    original.add_call(call(write_wav(tmp_path / "a.wav")))
    original.finalize()
    prepared = CallCatalog(
        "prepared", tmp_path / "prepared", catalog_type="prepared",
        source_catalog={"catalog_id": "not_one", "relative_path": "../one"},
        preparation_config={"sample_rate": 16000},
    )
    prepared.add_call(call(write_wav(tmp_path / "b.wav", sr=16000, subtype="FLOAT")))
    prepared.finalize()

    with pytest.raises(ValueError, match="does not match"):
        prepared.verify_source_catalog()


def test_loading_unknown_schema_version_rejected(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "catalog.json").write_text(json.dumps({
        "catalog_id": "one", "schema_version": 999, "calls": []
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported catalog"):
        CallCatalog.load(root)


def test_loading_path_traversal_rejected(tmp_path):
    root = tmp_path / "catalog"
    root.mkdir()
    (root / "catalog.json").write_text(json.dumps({
        "catalog_id": "one", "calls": [{
            "call_id": "a", "audio_path": "../outside.wav", "species": SPECIES,
            "individual_id": None, "active_intervals": None,
        }]
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid catalog-relative path"):
        CallCatalog.load(root)


def test_builder_stereo_and_active_raven_intervals(tmp_path):
    dataset = tmp_path / "datasets" / "birds"
    dataset.mkdir(parents=True)
    wav = write_wav(dataset / "a.wav", stereo=True)
    original = wav.read_bytes()
    (dataset / "activity.txt").write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.1\t0.2\n"
        "2\t0.3\t0.5\n", encoding="utf-8"
    )
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, [{
        "call_id": "a", "dataset_id": "birds", "species": SPECIES,
        "audio_path": "a.wav", "annotation_path": "activity.txt",
        "individual_id": "known_owl",
    }])
    catalog = build_call_catalog(
        manifest, tmp_path / "datasets", tmp_path / "catalog", "one"
    )
    stored = catalog.get_call("a")
    assert stored.active_intervals == [(0.1, 0.2), (0.3, 0.5)]
    assert stored.individual_id == "known_owl"
    assert sf.info(stored.audio_path).channels == 1
    assert wav.read_bytes() == original
    assert catalog.get_annotation("a").is_file()


def test_cannot_overwrite_finalized_from_stale_draft_instance(tmp_path):
    folder = tmp_path / "catalog"
    first = CallCatalog("one", folder)
    stale = CallCatalog("one", folder)
    first.add_call(call(write_wav(tmp_path / "a.wav")))
    first.finalize()
    previous = (folder / "catalog.json").read_bytes()
    with pytest.raises(FileExistsError, match="finalized"):
        stale.save()
    with pytest.raises(FileExistsError, match="finalized"):
        stale.add_call(call(write_wav(tmp_path / "b.wav"), call_id="b"))
    assert (folder / "catalog.json").read_bytes() == previous


def test_prepared_reference_fails_if_source_audio_missing(tmp_path):
    original = CallCatalog("one", tmp_path / "one")
    original.add_call(call(write_wav(tmp_path / "a.wav")))
    original.finalize()
    prepared = CallCatalog(
        "prepared", tmp_path / "prepared", catalog_type="prepared",
        source_catalog={"catalog_id": "one", "relative_path": "../one"},
        preparation_config={"sample_rate": 192000},
    )
    prepared.add_call(call(write_wav(tmp_path / "b.wav", sr=192000, subtype="FLOAT")))
    original.get_call("call_A").audio_path.unlink()
    prepared.finalize()

    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        prepared.verify_source_catalog()


def test_prepared_version_rebases_original_reference(tmp_path):
    original = CallCatalog("one", tmp_path / "original")
    original.add_call(call(write_wav(tmp_path / "a.wav")))
    original.finalize()
    prepared = CallCatalog(
        "prep1", tmp_path / "old" / "prepared", catalog_type="prepared",
        source_catalog={"catalog_id": "one", "relative_path": "../../original"},
        preparation_config={"sample_rate": 16000},
    )
    prepared.add_call(call(write_wav(tmp_path / "b.wav", sr=16000, subtype="FLOAT")))
    prepared.finalize()
    next_prep = prepared.new_version("prep2", tmp_path / "new" / "versions" / "prepared")
    next_prep.validate()
    assert next_prep.source_catalog["catalog_id"] == "one"
    next_prep.finalize()
    assert CallCatalog.load(next_prep.catalog_path).status == "finalized"
