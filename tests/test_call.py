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


def test_active_intervals_provided():
    intervals = [
        (0.20, 0.55),
        (0.80, 1.15),
        (1.40, 1.75),
    ]

    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=intervals,
    )

    assert call.active_intervals == intervals


def test_active_intervals_default():
    call = Call("call_001", "bird.wav")
    assert call.active_intervals is None


@pytest.mark.parametrize(
    "active_intervals, expected_exception",
    [
        (123, TypeError),
        ("0.2, 0.5", TypeError),
        ([(0.2,)], ValueError),
        ([(0.2, 0.5, 0.8)], ValueError),
        (["0.2, 0.5"], ValueError),
    ],
)
def test_active_intervals_invalid_structure(active_intervals, expected_exception):
    with pytest.raises(expected_exception):
        Call("call_001", "bird.wav", active_intervals=active_intervals)


def test_active_intervals_overlapping():
    intervals = [
        (0.20, 0.70),
        (0.50, 0.90),
    ]

    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=intervals,
    )

    assert call.active_intervals == intervals


def test_active_intervals_unordered():
    intervals = [
        (1.40, 1.75),
        (0.20, 0.55),
        (0.80, 1.15),
    ]

    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=intervals,
    )

    assert call.active_intervals == intervals


@pytest.mark.parametrize(
    "interval",
    [
        ("start", 0.55),
        (0.20, "end"),
        (True, 0.55),
        (0.20, False),
    ],
)
def test_active_intervals_invalid_numeric_type(interval):
    with pytest.raises(TypeError):
        Call(
            "call_001",
            "bird.wav",
            active_intervals=[interval],
        )


@pytest.mark.parametrize(
    "interval",
    [
        (float("nan"), 0.55),
        (0.20, float("nan")),
        (float("inf"), 0.55),
        (0.20, float("inf")),
        (0.20, float("-inf")),
    ],
)
def test_active_intervals_non_finite(interval):
    with pytest.raises(ValueError):
        Call(
            "call_001",
            "bird.wav",
            active_intervals=[interval],
        )


@pytest.mark.parametrize(
    "interval",
    [
        (-0.10, 0.50),
        (-0.50, -0.10),
        (0.50, 0.50),
        (0.80, 0.20),
    ],
)
def test_active_intervals_invalid_time_range(interval):
    with pytest.raises(ValueError):
        Call(
            "call_001",
            "bird.wav",
            active_intervals=[interval],
        )


def test_active_intervals_empty_list():
    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=[],
    )

    assert call.active_intervals == []
    assert call.active_intervals is not None


def test_active_intervals_independent_copy():
    intervals = [(0.20, 0.55)]

    call = Call("call_001", "bird.wav", active_intervals=intervals)

    intervals.append((0.80, 1.15))

    assert call.active_intervals == [(0.20, 0.55)]


def test_metadata_empty_dictionary():
    call = Call("call_001", "bird.wav", metadata={})
    assert call.metadata == {}


def test_metadata_independent_copy():
    original_metadata = {"quality": "A"}

    call = Call(
        "call_001",
        "bird.wav",
        metadata=original_metadata,
    )

    original_metadata["quality"] = "B"
    assert call.metadata["quality"] == "A"


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
def test_optional_dictionary_default(attribute):
    call = Call("call_001", "bird.wav")

    assert getattr(call, attribute) is None


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
@pytest.mark.parametrize("value", [123, "invalid", ["item"]])
def test_optional_dictionary_invalid_type(attribute, value):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", **{attribute: value})


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
def test_optional_dictionary_independent_copy(attribute):
    original_dict = {"key": "value"}

    call = Call(
        "call_001",
        "bird.wav",
        **{attribute: original_dict},
    )

    original_dict["key"] = "new_value"
    assert getattr(call, attribute)["key"] == "value"


