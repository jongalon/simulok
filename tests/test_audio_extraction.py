
"""Tests for audio extraction utilities."""

import numpy as np
import pytest

from simulok.audio_extraction import select_channel
from simulok.audio_extraction import load_raven_selections
from simulok.audio_extraction import extract_audio
from simulok.audio_extraction import extract_audio_segments


def test_select_first_channel():
    audio = np.array([
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0],
    ])

    result = select_channel(audio, channel=0)

    np.testing.assert_array_equal(result, [1.0, 2.0, 3.0])


def test_select_second_channel():
    audio = np.array([
        [1.0, 4.0],
        [2.0, 5.0],
        [3.0, 6.0],
    ])

    result = select_channel(audio, channel=1)

    np.testing.assert_array_equal(result, [4.0, 5.0, 6.0])


def test_select_mono_channel():
    audio = np.array([1.0, 2.0, 3.0])

    result = select_channel(audio)

    np.testing.assert_array_equal(result, audio)


def test_invalid_channel():
    audio = np.zeros((100, 2))

    with pytest.raises(IndexError):
        select_channel(audio, channel=2)


def test_negative_channel():
    audio = np.zeros((100, 2))

    with pytest.raises(IndexError):
        select_channel(audio, channel=-1)


def test_invalid_audio_shape():
    audio = np.zeros((2, 3, 4))

    with pytest.raises(ValueError):
        select_channel(audio)


def test_empty_audio():
    audio = np.array([])

    with pytest.raises(ValueError):
        select_channel(audio)


def test_non_integer_channel():
    audio = np.zeros((100, 2))

    with pytest.raises(TypeError):
        # Deliberately pass an invalid type to verify runtime validation.
        select_channel(audio, channel=0.5)  # pyright: ignore[reportArgumentType]



def test_load_raven_selections(tmp_path):
    raven_file = tmp_path / "selections.txt"

    raven_file.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\tLow Freq (Hz)\n"
        "1\t1.5\t2.5\t1000\n"
        "3\t4.0\t5.2\t2000\n",
        encoding="utf-8",
    )

    selections = load_raven_selections(raven_file)

    assert selections == [
        {"selection": 1, "start_time": 1.5, "end_time": 2.5},
        {"selection": 3, "start_time": 4.0, "end_time": 5.2},
    ]


def test_raven_missing_columns(tmp_path):
    raven_file = tmp_path / "invalid.txt"

    raven_file.write_text(
        "Selection\tBegin Time (s)\n"
        "1\t1.5\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Missing required"):
        load_raven_selections(raven_file)


def test_raven_invalid_interval(tmp_path):
    raven_file = tmp_path / "invalid.txt"

    raven_file.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t5.0\t3.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid selection time"):
        load_raven_selections(raven_file)


def test_raven_nonfinite_time(tmp_path):
    raven_file = tmp_path / "invalid.txt"

    raven_file.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\tNaN\t3.0\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="must be finite"):
        load_raven_selections(raven_file)


def test_raven_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raven_selections(tmp_path / "missing.txt")



def test_raven_duplicate_views(tmp_path):
    raven_file = tmp_path / "selections.txt"

    raven_file.write_text(
        "Selection\tView\tBegin Time (s)\tEnd Time (s)\n"
        "1\tWaveform 1\t1.0\t2.0\n"
        "1\tSpectrogram 1\t1.0\t2.0\n"
        "2\tWaveform 1\t3.0\t4.0\n"
        "2\tSpectrogram 1\t3.0\t4.0\n",
        encoding="utf-8",
    )

    selections = load_raven_selections(raven_file)

    assert selections == [
        {"selection": 1, "start_time": 1.0, "end_time": 2.0},
        {"selection": 2, "start_time": 3.0, "end_time": 4.0},
    ]






def test_extract_audio_correct_samples():
    audio = np.arange(10)

    result = extract_audio(
        audio,
        sample_rate=10,
        start_time=0.2,
        end_time=0.6,
    )

    np.testing.assert_array_equal(result, [2, 3, 4, 5])


def test_extract_audio_full_signal():
    audio = np.arange(100)

    result = extract_audio(
        audio,
        sample_rate=100,
        start_time=0.0,
        end_time=1.0,
    )

    np.testing.assert_array_equal(result, audio)


def test_extract_audio_preserves_dtype():
    audio = np.arange(20, dtype=np.float32)

    result = extract_audio(
        audio,
        sample_rate=10,
        start_time=0.5,
        end_time=1.5,
    )

    assert result.dtype == audio.dtype


def test_extract_audio_invalid_interval():
    audio = np.arange(100)

    with pytest.raises(ValueError, match="Invalid segment"):
        extract_audio(audio, 100, 0.8, 0.2)


def test_extract_audio_out_of_bounds():
    audio = np.arange(100)

    with pytest.raises(ValueError, match="exceeds audio duration"):
        extract_audio(audio, 100, 0.5, 1.5)


def test_extract_audio_zero_length_after_rounding():
    audio = np.arange(100)

    with pytest.raises(ValueError, match="contains no samples"):
        extract_audio(audio, 100, 0.001, 0.002)


def test_extract_audio_rejects_stereo():
    audio = np.zeros((100, 2))

    with pytest.raises(ValueError, match="1D NumPy array"):
        extract_audio(audio, 100, 0.1, 0.5)


def test_extract_audio_invalid_sample_rate():
    audio = np.arange(100)

    with pytest.raises(ValueError, match="sample_rate must be positive"):
        extract_audio(audio, 0, 0.1, 0.5)



def test_extract_audio_segments(tmp_path):
    import soundfile as sf

    audio_path = tmp_path / "recording.wav"
    raven_path = tmp_path / "selections.txt"
    output_dir = tmp_path / "extracted"

    # Create a two-channel test recording.
    audio = np.column_stack([
        np.arange(100) / 200,
        -np.arange(100) / 200,
    ])

    sf.write(audio_path, audio, 100, subtype="PCM_16")

    raven_path.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.1\t0.3\n"
        "3\t0.5\t0.8\n",
        encoding="utf-8",
    )

    records = extract_audio_segments(
        audio_path,
        raven_path,
        output_dir,
        channel=1,
    )

    assert len(records) == 2
    assert records[0]["raven_selection"] == 1
    assert records[1]["raven_selection"] == 3

    assert (output_dir / "recording_call_001.wav").exists()
    assert (output_dir / "recording_call_003.wav").exists()
    assert (output_dir / "extraction_manifest.csv").exists()

    # Compare saved samples against the decoded source channel.
    source, _ = sf.read(audio_path)
    segment, sr = sf.read(output_dir / "recording_call_001.wav")

    np.testing.assert_array_equal(segment, source[10:30, 1])
    assert sr == 100
    assert sf.info(output_dir / "recording_call_001.wav").subtype == "PCM_16"


def test_extract_audio_segments_no_overwrite(tmp_path):
    import soundfile as sf

    audio_path = tmp_path / "recording.wav"
    raven_path = tmp_path / "selections.txt"
    output_dir = tmp_path / "extracted"

    sf.write(audio_path, np.zeros(100), 100)

    raven_path.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.1\t0.3\n",
        encoding="utf-8",
    )

    extract_audio_segments(audio_path, raven_path, output_dir)

    with pytest.raises(FileExistsError):
        extract_audio_segments(audio_path, raven_path, output_dir)


def test_extract_audio_segments_duplicate_selection(tmp_path):
    import soundfile as sf

    audio_path = tmp_path / "recording.wav"
    raven_path = tmp_path / "selections.txt"
    output_dir = tmp_path / "extracted"

    sf.write(audio_path, np.zeros(100), 100)

    raven_path.write_text(
        "Selection\tBegin Time (s)\tEnd Time (s)\n"
        "1\t0.1\t0.3\n"
        "1\t0.5\t0.8\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate output filename"):
        extract_audio_segments(audio_path, raven_path, output_dir)

    assert not output_dir.exists()
