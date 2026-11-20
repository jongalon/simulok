
import pytest
import numpy as np
import soundfile as sf
import shutil

from simulok.call import Call
from simulok.call_catalog import CallCatalog


def test_create_empty_catalog(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path)

    assert catalog.catalog_id == "test_catalog"
    assert catalog.catalog_path == tmp_path
    assert catalog.list_calls() == []


def test_add_and_retrieve_call(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")
    source_path = make_wav("bird.wav")
    call = Call("call_001", source_path, species="Parus major")

    catalog.add_call(call)

    stored_call = catalog.get_call("call_001")

    assert stored_call is not call
    assert stored_call.call_id == call.call_id
    assert stored_call.species == call.species
    assert stored_call.audio_path.is_file()
    assert stored_call.audio_path != source_path


def test_add_multiple_calls(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    catalog.add_call(Call("call_001", make_wav("bird_1.wav"), species="Parus major"))
    catalog.add_call(Call("call_002", make_wav("bird_2.wav"), species="Parus major"))

    assert catalog.list_calls() == ["call_001", "call_002"]
    assert len(list((catalog.catalog_path / "audio").glob("*.wav"))) == 2


def test_reject_duplicate_call_id(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    catalog.add_call(Call("call_001", make_wav("bird_1.wav"), species="Parus major"))

    with pytest.raises(ValueError, match="Duplicate call_id"):
        catalog.add_call(Call("call_001", make_wav("bird_2.wav"), species="Parus major"))


def test_get_missing_call(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path)

    with pytest.raises(KeyError):
        catalog.get_call("missing")


@pytest.mark.parametrize("catalog_id", ["", "   ", None, 123])
def test_reject_invalid_catalog_id(tmp_path, catalog_id):
    with pytest.raises((TypeError, ValueError)):
        CallCatalog(catalog_id, tmp_path)



@pytest.fixture
def make_wav(tmp_path):
    """Create test WAV files in a temporary directory."""
    def _make_wav(filename):
        path = tmp_path / filename
        sf.write(path, np.zeros(8000), 8000)
        return path

    return _make_wav




def test_wav_copy_is_identical(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")
    source_path = make_wav("original.wav")

    catalog.add_call(Call("call_001", source_path, species="Parus major"))
    stored_path = catalog.get_call("call_001").audio_path

    assert source_path.read_bytes() == stored_path.read_bytes()


def test_add_missing_audio(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")
    call = Call("call_001", tmp_path / "missing.wav", species="Parus major")

    with pytest.raises(FileNotFoundError):
        catalog.add_call(call)

    assert catalog.list_calls() == []



def test_save_and_load_catalog(tmp_path, make_wav):
    catalog_path = tmp_path / "catalog"
    catalog = CallCatalog("test_catalog", catalog_path)

    call = Call(
        call_id="call_001",
        audio_path=make_wav("bird.wav"),
        species="Parus major",
        individual_id="bird_01",
        source_recording_id="recording_01",
        active_intervals=[(0.2, 0.5), (0.8, 0.9)],
        provenance={"dataset": "test"},
        metadata={"quality": "A"},
    )

    catalog.add_call(call)
    catalog.save()

    loaded_catalog = CallCatalog.load(catalog_path)
    loaded_call = loaded_catalog.get_call("call_001")

    assert loaded_catalog.catalog_id == "test_catalog"
    assert loaded_call.species == "Parus major"
    assert loaded_call.individual_id == "bird_01"
    assert loaded_call.source_recording_id == "recording_01"
    assert loaded_call.active_intervals == [(0.2, 0.5), (0.8, 0.9)]
    assert loaded_call.provenance["dataset"] == "test"

    ingestion = loaded_call.provenance["catalog_ingestion"]
    assert ingestion["selected_channel"] == 0
    assert ingestion["source_channels"] == 1
    assert loaded_call.metadata == {"quality": "A"}
    assert loaded_call.audio_path.is_file()


@pytest.mark.parametrize("intervals", [None, []])
def test_preserve_interval_semantics(tmp_path, make_wav, intervals):
    catalog_path = tmp_path / "catalog"
    catalog = CallCatalog("test_catalog", catalog_path)

    catalog.add_call(
        Call("call_001", make_wav("bird.wav"), active_intervals=intervals, species="Parus major")
    )
    catalog.save()

    loaded_call = CallCatalog.load(catalog_path).get_call("call_001")

    assert loaded_call.active_intervals == intervals


def test_save_empty_catalog(tmp_path):
    catalog_path = tmp_path / "catalog"
    catalog = CallCatalog("empty_catalog", catalog_path)

    catalog.save()
    loaded_catalog = CallCatalog.load(catalog_path)

    assert loaded_catalog.catalog_id == "empty_catalog"
    assert loaded_catalog.list_calls() == []


def test_catalog_portability(tmp_path, make_wav):
    """Verify that a catalog works after moving to another directory."""
    original_path = tmp_path / "original_catalog"
    relocated_path = tmp_path / "relocated_catalog"

    catalog = CallCatalog("test_catalog", original_path)

    call = Call(
        call_id="call_001",
        audio_path=make_wav("bird.wav"),
        species="Parus major",
        active_intervals=[(0.2, 0.5)],
    )

    catalog.add_call(call)
    catalog.save()

    # Copy the entire catalog to a different location.
    shutil.copytree(original_path, relocated_path)

    # Load the catalog from its new location.
    relocated_catalog = CallCatalog.load(relocated_path)
    relocated_call = relocated_catalog.get_call("call_001")

    assert relocated_catalog.catalog_id == "test_catalog"
    assert relocated_call.audio_path.is_file()
    assert relocated_call.audio_path.parent == relocated_path / "audio"
    assert relocated_call.active_intervals == [(0.2, 0.5)]

    # Verify that the audio remains accessible.
    audio, sample_rate = relocated_call.load_audio()

    assert sample_rate == 8000
    assert len(audio) == 8000


def test_add_and_restore_annotation(tmp_path):
    catalog_path = tmp_path / "catalog"
    catalog = CallCatalog("test_catalog", catalog_path)

    source_annotation = tmp_path / "original_raven.txt"
    source_annotation.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.2\t0.5\n",
        encoding="utf-8",
    )

    catalog.add_annotation("raven_001", source_annotation)
    catalog.save()

    loaded_catalog = CallCatalog.load(catalog_path)
    stored_path = loaded_catalog._annotations["raven_001"]

    assert stored_path.is_file()
    assert stored_path.read_bytes() == source_annotation.read_bytes()


def test_reject_duplicate_annotation_id(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    annotation = tmp_path / "raven.txt"
    annotation.write_text("Test annotation", encoding="utf-8")

    catalog.add_annotation("raven_001", annotation)

    with pytest.raises(ValueError, match="Duplicate annotation_id"):
        catalog.add_annotation("raven_001", annotation)


def test_get_annotation(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    annotation_path = tmp_path / "original_raven.txt"
    annotation_path.write_text("Test Raven annotation", encoding="utf-8")

    catalog.add_annotation("raven_001", annotation_path)

    stored_path = catalog.get_annotation("raven_001")

    assert stored_path.is_file()
    assert stored_path.read_bytes() == annotation_path.read_bytes()


def test_get_missing_annotation(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    with pytest.raises(KeyError):
        catalog.get_annotation("missing")


def test_calls_share_annotation(tmp_path, make_wav):
    catalog_path = tmp_path / "catalog"
    catalog = CallCatalog("test_catalog", catalog_path)

    annotation_path = tmp_path / "original_raven.txt"
    annotation_path.write_text("Test Raven annotation", encoding="utf-8")

    catalog.add_annotation("raven_001", annotation_path)

    for index in (1, 2):
        call = Call(
            call_id=f"call_{index:03d}",
            audio_path=make_wav(f"bird_{index}.wav"),
            provenance={"annotation_id": "raven_001"},
         species="Parus major")
        catalog.add_call(call)

    catalog.save()

    loaded_catalog = CallCatalog.load(catalog_path)

    for call_id in ("call_001", "call_002"):
        loaded_call = loaded_catalog.get_call(call_id)
        annotation_id = loaded_call.provenance["annotation_id"]

        assert annotation_id == "raven_001"
        assert loaded_catalog.get_annotation(annotation_id).is_file()


def test_validate_empty_catalog(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    assert catalog.validate() is None


def test_validate_catalog_with_audio(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    catalog.add_call(Call("call_001", make_wav("bird.wav"), species="Parus major"))

    assert catalog.validate() is None


def test_validate_missing_audio(tmp_path, make_wav):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    catalog.add_call(Call("call_001", make_wav("bird.wav"), species="Parus major"))

    stored_path = catalog.get_call("call_001").audio_path
    stored_path.unlink()

    with pytest.raises(FileNotFoundError, match="Audio file not found"):
        catalog.validate()


def test_validate_missing_annotation(tmp_path):
    catalog = CallCatalog("test_catalog", tmp_path / "catalog")

    annotation_path = tmp_path / "raven.txt"
    annotation_path.write_text("Test annotation", encoding="utf-8")

    catalog.add_annotation("raven_001", annotation_path)

    stored_path = catalog.get_annotation("raven_001")
    stored_path.unlink()

    with pytest.raises(FileNotFoundError, match="Annotation file not found"):
        catalog.validate()
