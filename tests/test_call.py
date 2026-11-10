from pathlib import Path
import pytest
from simulok.call import Call



def test_call_id():
    call = Call("call_001", "bird.wav")
    assert call.call_id == "call_001"


def test_call_id_invalid_type():
    with pytest.raises(TypeError):
        Call(123, "bird.wav")


@pytest.mark.parametrize("call_id", ["", "   "])
def test_call_id_invalid_value(call_id):
    with pytest.raises(ValueError):
        Call(call_id, "bird.wav")
        

@pytest.mark.parametrize(
    "audio_path",
    ["bird.wav", "bird.WAV", Path("bird.wav")]
)
def test_audio_path_valid(audio_path):
    call = Call("call_001", audio_path)

    assert isinstance(call.audio_path, Path)
    assert call.audio_path == Path(audio_path)


@pytest.mark.parametrize(
    "audio_path, expected_exception",
    [
        ("bird.mp3", ValueError),
        ("", ValueError),
        (123, TypeError),
    ],
)
def test_audio_path_invalid(audio_path, expected_exception):
    with pytest.raises(expected_exception):
        Call("call_001", audio_path)

def test_species_provided():
    call = Call("call_001", "bird.wav", species="Parus major")
    assert call.species == "Parus major"

def test_species_default():
    call = Call("call_001", "bird.wav")
    assert call.species is None

@pytest.mark.parametrize("species", [123,["Parusmajor"]])
def test_species_invalid_type(species):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", species=species)  

@pytest.mark.parametrize("species", ["", "   "])
def test_species_invalid_value(species):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", species=species)


def test_individual_id_provided():
    call = Call("call_001", "bird.wav", individual_id="bird_01")
    assert call.individual_id == "bird_01"


def test_individual_id_default():
    call = Call("call_001", "bird.wav")
    assert call.individual_id is None


@pytest.mark.parametrize("individual_id", [123,["bird_01"]])
def test_individual_id_invalid_type(individual_id):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", individual_id=individual_id)


@pytest.mark.parametrize("individual_id", ["", "   "])
def test_individual_id_invalid_value(individual_id):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", individual_id=individual_id)


def test_source_recording_id_provided():
    call = Call(
        "call_001",
        "bird.wav",
        source_recording_id="recording_001"
    )
    assert call.source_recording_id == "recording_001"


def test_source_recording_id_default():
    call = Call("call_001", "bird.wav")
    assert call.source_recording_id is None


@pytest.mark.parametrize("source_recording_id", [123,["recording_001"]])
def test_source_recording_id_invalid_type(source_recording_id):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", source_recording_id=source_recording_id)


@pytest.mark.parametrize("source_recording_id", ["", "   "])
def test_source_recording_id_invalid_value(source_recording_id):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", source_recording_id=source_recording_id)
