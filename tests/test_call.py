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