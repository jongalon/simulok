
"""Utilities for extracting audio segments from annotated recordings."""

import numpy as np
import csv
import math
import soundfile as sf
from pathlib import Path


def select_channel(audio: np.ndarray, channel: int = 0) -> np.ndarray:
    """Select one channel from a mono or multichannel audio signal.

    Parameters
    ----------
    audio : numpy.ndarray
        Audio samples with shape (samples,) or (samples, channels).
    channel : int, default 0
        Zero-based channel index.

    Returns
    -------
    numpy.ndarray
        One-dimensional array containing the selected channel.

    Raises
    ------
    TypeError
        If the channel index is not an integer.
    ValueError
        If the audio shape is invalid.
    IndexError
        If the channel index is out of range.
    """
    if not isinstance(channel, (int, np.integer)) or isinstance(channel, (bool, np.bool_)):
        raise TypeError("channel must be an integer")

    if audio.ndim not in (1, 2):
        raise ValueError("audio must be a 1D or 2D array")

    if audio.size == 0:
        raise ValueError("audio cannot be empty")

    if audio.ndim == 1:
        if channel != 0:
            raise IndexError("mono audio only has channel 0")
        return audio

    if channel < 0 or channel >= audio.shape[1]:
        raise IndexError("channel index is out of range")

    return audio[:, channel]


def load_raven_selections(file_path: str | Path) -> list[dict]:
    """Load time intervals from a Raven selection table.

    Parameters
    ----------
    file_path : str or pathlib.Path
        Path to a tab-delimited Raven selection table.

    Returns
    -------
    list of dict
        Selection identifiers and start/end times in seconds.

    Raises
    ------
    ValueError
        If required columns are missing or intervals are invalid.
    """
    required_columns = {
        "Selection",
        "Begin Time (s)",
        "End Time (s)",
    }

    selections = []
    seen_selections = set()

    with Path(file_path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Missing required Raven columns")

        for row in reader:
            try:
                selection_id = int(row["Selection"])
                start_time = float(row["Begin Time (s)"])
                end_time = float(row["End Time (s)"])
            except (ValueError, TypeError) as error:
                raise ValueError("Invalid Raven selection values") from error

            if selection_id < 1:
                raise ValueError("Selection identifiers must be positive")

            if not (math.isfinite(start_time) and math.isfinite(end_time)):
                raise ValueError("Selection times must be finite")

            if start_time < 0 or end_time <= start_time:
                raise ValueError("Invalid selection time interval")

            # Skip identical selections exported from multiple Raven views.
            selection_key = (selection_id, start_time, end_time)
            if selection_key in seen_selections:
                continue
            seen_selections.add(selection_key)

            selections.append({
                "selection": selection_id,
                "start_time": start_time,
                "end_time": end_time,
            })

    return selections


def extract_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_time: float,
    end_time: float,
) -> np.ndarray:
    """Extract an audio segment using a time interval in seconds.

    Parameters
    ----------
    audio : numpy.ndarray
        One-dimensional audio signal.
    sample_rate : int
        Sampling frequency in Hz.
    start_time : float
        Segment start time in seconds.
    end_time : float
        Segment end time in seconds.

    Returns
    -------
    numpy.ndarray
        Extracted audio samples, without signal processing.

    Raises
    ------
    TypeError
        If sample_rate is not an integer.
    ValueError
        If the audio, sample rate, or interval is invalid.
    """
    if not isinstance(audio, np.ndarray) or audio.ndim != 1:
        raise ValueError("audio must be a 1D NumPy array")

    if audio.size == 0:
        raise ValueError("audio cannot be empty")

    if not isinstance(sample_rate, (int, np.integer)) or isinstance(
        sample_rate, (bool, np.bool_)
    ):
        raise TypeError("sample_rate must be an integer")

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")

    if not (math.isfinite(start_time) and math.isfinite(end_time)):
        raise ValueError("Segment times must be finite")

    if start_time < 0 or end_time <= start_time:
        raise ValueError("Invalid segment time interval")

    duration = len(audio) / sample_rate

    if end_time > duration:
        raise ValueError("Segment exceeds audio duration")

    start_sample = round(start_time * sample_rate)
    end_sample = round(end_time * sample_rate)

    if start_sample >= end_sample:
        raise ValueError("Segment contains no samples")

    return audio[start_sample:end_sample]


def extract_audio_segments(
    audio_path: str | Path,
    raven_path: str | Path,
    output_dir: str | Path,
    channel: int = 0,
) -> list[dict]:
    """Extract Raven selections into individual mono WAV files.

    Preserve the original sample rate and WAV subtype.
    Generate a CSV manifest containing extraction provenance.

    Parameters
    ----------
    audio_path : str or pathlib.Path
        Original WAV recording.
    raven_path : str or pathlib.Path
        Raven selection table.
    output_dir : str or pathlib.Path
        Directory for extracted WAV files and manifest.
    channel : int, default 0
        Zero-based channel index.

    Returns
    -------
    list of dict
        Extraction records included in the CSV manifest.
    """
    audio_path = Path(audio_path).resolve()
    raven_path = Path(raven_path).resolve()
    output_dir = Path(output_dir).resolve()

    # Read source metadata and audio.
    audio_info = sf.info(audio_path)
    audio, sample_rate = sf.read(audio_path)

    mono_audio = select_channel(audio, channel)
    selections = load_raven_selections(raven_path)

    manifest_path = output_dir / "extraction_manifest.csv"

    fieldnames = [
        "output_file",
        "source_file",
        "raven_file",
        "raven_selection",
        "start_s",
        "end_s",
        "start_sample",
        "end_sample",
        "channel",
        "sample_rate",
        "subtype",
    ]

    # Prepare and validate all segments before writing files.
    records = []
    segments = []
    output_paths = set()

    for selection in selections:
        selection_id = selection["selection"]
        start_time = selection["start_time"]
        end_time = selection["end_time"]

        segment = extract_audio(
            mono_audio,
            sample_rate,
            start_time,
            end_time,
        )

        start_sample = round(start_time * sample_rate)
        end_sample = round(end_time * sample_rate)

        filename = f"{audio_path.stem}_call_{selection_id:03d}.wav"
        destination = output_dir / filename

        if destination in output_paths:
            raise ValueError(f"Duplicate output filename: {filename}")

        if destination.exists():
            raise FileExistsError(f"Output file already exists: {destination}")

        output_paths.add(destination)

        records.append({
            "output_file": filename,
            "source_file": str(audio_path),
            "raven_file": str(raven_path),
            "raven_selection": selection_id,
            "start_s": start_time,
            "end_s": end_time,
            "start_sample": start_sample,
            "end_sample": end_sample,
            "channel": channel,
            "sample_rate": sample_rate,
            "subtype": audio_info.subtype,
        })

        segments.append((destination, segment))

    if manifest_path.exists():
        raise FileExistsError(f"Manifest already exists: {manifest_path}")

    # Write individual WAV files.
    output_dir.mkdir(parents=True, exist_ok=True)

    for destination, segment in segments:
        sf.write(
            destination,
            segment,
            sample_rate,
            format="WAV",
            subtype=audio_info.subtype,
        )

    # Write the extraction manifest.
    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    return records



def load_raven_interval(file_path, *, duration_s, sample_rate):
    """Read one distinct channel-1 selection from a paired Raven table.

    Rows for the same selection in different views may supply complementary
    frequency bounds. Conflicting bounds are rejected.
    """
    required = {"Selection", "Channel", "Begin Time (s)", "End Time (s)"}
    selection_key = None
    bounds = {"Low Freq (Hz)": None, "High Freq (Hz)": None}
    with Path(file_path).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file, delimiter="\t")
        columns = reader.fieldnames or []
        if not required.issubset(columns) or len(set(columns)) != len(columns):
            raise ValueError(f"{file_path}: empty Raven table or invalid column headers")

        for row in reader:
            try:
                channel = int(row["Channel"])
                if channel < 1:
                    raise ValueError("Channel must be positive")
                if channel != 1:
                    continue
                if None in row:
                    raise ValueError("malformed channel-1 row")

                selection = int(row["Selection"])
                start = float(row["Begin Time (s)"])
                end = float(row["End Time (s)"])
                if selection < 1:
                    raise ValueError("Selection must be positive")
                if not (
                    math.isfinite(start) and math.isfinite(end)
                    and 0 <= start < end <= duration_s
                ):
                    raise ValueError("expected finite, ordered selection times within the WAV")
                key = (selection, start, end)
                if selection_key is not None and key != selection_key:
                    raise ValueError("provide exactly one distinct channel-1 selection")
                selection_key = key

                for field, previous in bounds.items():
                    raw = (row.get(field) or "").strip()
                    if not raw:
                        continue
                    frequency = float(raw)
                    if not math.isfinite(frequency) or not 0 <= frequency <= sample_rate / 2:
                        raise ValueError(f"{field} must be within the WAV's frequency range")
                    if previous is not None and frequency != previous:
                        raise ValueError(f"conflicting {field} values across Raven views")
                    bounds[field] = frequency
            except (TypeError, ValueError) as error:
                raise ValueError(f"{file_path}, line {reader.line_num}: {error}") from error

    if selection_key is None:
        raise ValueError(f"{file_path}: Raven table is empty or has no channel-1 selection")
    low, high = bounds.values()
    if low is not None and high is not None and low > high:
        raise ValueError(f"{file_path}: Low Freq (Hz) exceeds High Freq (Hz)")
    return (*selection_key[1:], low, high)
