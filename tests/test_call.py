import numpy as np
import soundfile as sf
import pytest
from pathlib import Path
from simulok.call import Call



def test_call_id():
    call = Call("call_001", "bird.wav", species="Parus major")
    assert call.call_id == "call_001"


def test_call_id_invalid_type():
    with pytest.raises(TypeError):
        Call(123, "bird.wav", species="Parus major")


@pytest.mark.parametrize("call_id", ["", "   "])
def test_call_id_invalid_value(call_id):
    with pytest.raises(ValueError):
        Call(call_id, "bird.wav", species="Parus major")
        

@pytest.mark.parametrize(
    "audio_path",
    ["bird.wav", "bird.WAV", Path("bird.wav")]
)
def test_audio_path_valid(audio_path):
    call = Call("call_001", audio_path, species="Parus major")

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
        Call("call_001", audio_path, species="Parus major")

def test_species_provided():
    call = Call("call_001", "bird.wav", species="Parus major")
    assert call.species == "Parus major"

def test_species_required():
    with pytest.raises(ValueError, match="species"):
        Call("call_001", "bird.wav")

@pytest.mark.parametrize("species", [123,["Parusmajor"]])
def test_species_invalid_type(species):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", species=species)  

@pytest.mark.parametrize("species", ["", "   "])
def test_species_invalid_value(species):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", species=species)


def test_individual_id_provided():
    call = Call("call_001", "bird.wav", individual_id="bird_01", species="Parus major")
    assert call.individual_id == "bird_01"


def test_individual_id_default():
    call = Call("call_001", "bird.wav", species="Parus major")
    assert call.individual_id is None


@pytest.mark.parametrize("individual_id", [123,["bird_01"]])
def test_individual_id_invalid_type(individual_id):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", individual_id=individual_id, species="Parus major")


@pytest.mark.parametrize("individual_id", ["", "   "])
def test_individual_id_invalid_value(individual_id):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", individual_id=individual_id, species="Parus major")


def test_source_recording_id_provided():
    call = Call(
        "call_001",
        "bird.wav",
        source_recording_id="recording_001"
    , species="Parus major")
    assert call.source_recording_id == "recording_001"


def test_source_recording_id_default():
    call = Call("call_001", "bird.wav", species="Parus major")
    assert call.source_recording_id is None


@pytest.mark.parametrize("source_recording_id", [123,["recording_001"]])
def test_source_recording_id_invalid_type(source_recording_id):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", source_recording_id=source_recording_id, species="Parus major")


@pytest.mark.parametrize("source_recording_id", ["", "   "])
def test_source_recording_id_invalid_value(source_recording_id):
    with pytest.raises(ValueError):
        Call("call_001", "bird.wav", source_recording_id=source_recording_id, species="Parus major")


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
     species="Parus major")

    assert call.active_intervals == intervals


def test_active_intervals_default():
    call = Call("call_001", "bird.wav", species="Parus major")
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
        Call("call_001", "bird.wav", active_intervals=active_intervals, species="Parus major")


def test_active_intervals_overlapping():
    intervals = [
        (0.20, 0.70),
        (0.50, 0.90),
    ]

    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=intervals,
     species="Parus major")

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
     species="Parus major")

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
         species="Parus major")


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
         species="Parus major")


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
         species="Parus major")


def test_active_intervals_empty_list():
    call = Call(
        "call_001",
        "bird.wav",
        active_intervals=[],
     species="Parus major")

    assert call.active_intervals == []
    assert call.active_intervals is not None


def test_active_intervals_independent_copy():
    intervals = [(0.20, 0.55)]

    call = Call("call_001", "bird.wav", active_intervals=intervals, species="Parus major")

    intervals.append((0.80, 1.15))

    assert call.active_intervals == [(0.20, 0.55)]


def test_metadata_empty_dictionary():
    call = Call("call_001", "bird.wav", metadata={}, species="Parus major")
    assert call.metadata == {}


def test_metadata_independent_copy():
    original_metadata = {"quality": "A"}

    call = Call(
        "call_001",
        "bird.wav",
        metadata=original_metadata,
     species="Parus major")

    original_metadata["quality"] = "B"
    assert call.metadata["quality"] == "A"


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
def test_optional_dictionary_default(attribute):
    call = Call("call_001", "bird.wav", species="Parus major")

    assert getattr(call, attribute) is None


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
@pytest.mark.parametrize("value", [123, "invalid", ["item"]])
def test_optional_dictionary_invalid_type(attribute, value):
    with pytest.raises(TypeError):
        Call("call_001", "bird.wav", **{attribute: value}, species="Parus major")


@pytest.mark.parametrize("attribute", ["provenance", "metadata"])
def test_optional_dictionary_independent_copy(attribute):
    original_dict = {"key": "value"}

    call = Call(
        "call_001",
        "bird.wav",
        **{attribute: original_dict},
     species="Parus major")

    original_dict["key"] = "new_value"
    assert getattr(call, attribute)["key"] == "value"


def test_sample_rate(tmp_path):
    sample_rate = 8000
    audio = np.zeros(sample_rate)

    audio_path = tmp_path / "test.wav"
    sf.write(audio_path, audio, sample_rate)

    call = Call("call_001", audio_path, species="Parus major")

    assert call.sample_rate == sample_rate


def test_duration(tmp_path):
    sample_rate = 8000
    duration = 2.5

    audio = np.zeros(int(sample_rate * duration))

    audio_path = tmp_path / "test.wav"
    sf.write(audio_path, audio, sample_rate)

    call = Call("call_001", audio_path, species="Parus major")

    assert call.duration == duration


def test_load_audio(tmp_path):
    sample_rate = 8000
    original_audio = np.array([0.0, 0.25, -0.25, 0.5])

    audio_path = tmp_path / "test.wav"
    sf.write(audio_path, original_audio, sample_rate, subtype="FLOAT")

    call = Call("call_001", audio_path, species="Parus major")

    loaded_audio, loaded_sample_rate = call.load_audio()

    assert loaded_sample_rate == sample_rate
    np.testing.assert_allclose(loaded_audio, original_audio)

def test_load_audio_stereo(tmp_path):
    sample_rate = 8000

    audio = np.array([
        [0.10, -0.10],
        [0.20, -0.20],
        [0.30, -0.30],
    ])

    audio_path = tmp_path / "stereo.wav"
    sf.write(audio_path, audio, sample_rate, subtype="FLOAT")

    call = Call("call_001", audio_path, species="Parus major")

    loaded_audio, loaded_sample_rate = call.load_audio()

    assert loaded_sample_rate == sample_rate
    assert loaded_audio.shape == (3, 2)
    np.testing.assert_allclose(loaded_audio, audio)


def test_load_audio_missing_file(tmp_path):
    audio_path = tmp_path / "missing.wav"

    call = Call("call_001", audio_path, species="Parus major")

    assert not audio_path.exists()

    with pytest.raises(sf.SoundFileError):
        call.load_audio()

def test_load_audio_empty_file(tmp_path):
    audio_path = tmp_path / "empty.wav"

    sf.write(audio_path, np.array([]), 8000)

    call = Call("call_001", audio_path, species="Parus major")

    with pytest.raises(ValueError, match="at least one sample"):
        call.load_audio()


def test_load_audio_invalid_file(tmp_path):
    audio_path = tmp_path / "invalid.wav"

    audio_path.write_text("This is not a WAV file")

    call = Call("call_001", audio_path, species="Parus major")

    with pytest.raises(sf.SoundFileError):
        call.load_audio()

@pytest.mark.parametrize("bad_sample", [float("nan"), float("inf"), float("-inf")])
def test_load_audio_rejects_nonfinite_samples(tmp_path, bad_sample):
    path = tmp_path / "nonfinite.wav"
    sf.write(path, np.array([0.1, bad_sample]), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="must be finite"):
        Call("call_001", path, species="Parus major").load_audio()


def test_load_audio_rejects_nonfinite_stereo_sample(tmp_path):
    path = tmp_path / "nonfinite_stereo.wav"
    sf.write(path, np.array([[0.1, 0.2], [0.3, float("nan")]]), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="must be finite"):
        Call("call_001", path, species="Parus major").load_audio()


def test_load_audio_rejects_out_of_range_intervals(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(8000), 8000)
    call = Call("call_001", path, active_intervals=[(0.2, 1.01)], species="Parus major")
    with pytest.raises(ValueError, match="exceeds the WAV duration"):
        call.load_audio()


def test_load_audio_accepts_intervals_at_duration_boundary(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(8000), 8000)
    call = Call("call_001", path, active_intervals=[(0.8, 1.0), (0.1, 0.9)], species="Parus major")
    audio, rate = call.load_audio()
    assert audio.shape == (8000,)
    assert rate == 8000


def test_validate_audio_success(tmp_path):
    path = tmp_path / "valid.wav"
    sf.write(path, np.zeros(80), 8000)
    assert Call("call_001", path, active_intervals=[(0, 0.01)], species="Parus major").validate_audio() is None


def test_validate_audio_rejects_empty_wav(tmp_path):
    path = tmp_path / "empty.wav"
    sf.write(path, np.array([]), 8000)
    with pytest.raises(ValueError, match="at least one sample"):
        Call("call_001", path, species="Parus major").validate_audio()


def test_validate_audio_rejects_out_of_range_interval(tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, np.zeros(80), 8000)
    with pytest.raises(ValueError, match="exceeds the WAV duration"):
        Call("call_001", path, active_intervals=[(0, 0.02)], species="Parus major").validate_audio()


def test_constructor_does_not_require_existing_wav(tmp_path):
    call = Call("call_001", tmp_path / "later.wav", species="Parus major")
    assert not call.audio_path.exists()
