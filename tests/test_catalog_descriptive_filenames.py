import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog


def make_wav(path):
    """Create a small mono WAV file for testing."""
    sf.write(path, np.full(8000, 0.1), 8000, subtype="FLOAT")
    return path


def test_descriptive_filenames_survive_persistence(tmp_path):
    source = make_wav(tmp_path / "source.wav")
    annotation = tmp_path / "selections.txt"
    annotation.write_text("Example annotation", encoding="utf-8")

    catalog = CallCatalog("original", tmp_path / "catalog")

    catalog.add_call(
        Call(
            "call_001",
            source,
            species="Parus major",
            individual_id="bird01",
        ),
        filename="GreatTit_bird01_call001.wav",
    )

    catalog.add_annotation(
        "call_001",
        annotation,
        filename="GreatTit_bird01_call001.txt",
    )

    catalog.finalize()

    loaded = CallCatalog.load(catalog.catalog_path)
    loaded.validate()

    assert loaded.get_call("call_001").audio_path.name == (
        "GreatTit_bird01_call001.wav"
    )
    assert loaded.get_annotation("call_001").name == (
        "GreatTit_bird01_call001.txt"
    )
    assert loaded.get_call("call_001").individual_id == "bird01"


@pytest.mark.parametrize(
    "filename",
    [
        "../outside.wav",
        "nested/audio.wav",
        "CON.wav",
        "audio.mp3",
    ],
)
def test_invalid_descriptive_audio_filenames(tmp_path, filename):
    source = make_wav(tmp_path / "source.wav")
    catalog = CallCatalog("original", tmp_path / "catalog")

    with pytest.raises(ValueError):
        catalog.add_call(
            Call("call_001", source, species="Parus major"),
            filename=filename,
        )


def test_duplicate_descriptive_filename_rejected(tmp_path):
    first = make_wav(tmp_path / "first.wav")
    second = make_wav(tmp_path / "second.wav")

    catalog = CallCatalog("original", tmp_path / "catalog")

    catalog.add_call(
        Call("call_001", first, species="Parus major"),
        filename="GreatTit_bird01_call001.wav",
    )

    with pytest.raises(FileExistsError):
        catalog.add_call(
            Call("call_002", second, species="Parus major"),
            filename="GreatTit_bird01_call001.wav",
        )


def test_invalid_annotation_filename_rejected(tmp_path):
    annotation = tmp_path / "selections.txt"
    annotation.write_text("Example annotation", encoding="utf-8")

    catalog = CallCatalog("original", tmp_path / "catalog")

    with pytest.raises(ValueError):
        catalog.add_annotation(
            "call_001",
            annotation,
            filename="../outside.txt",
        )