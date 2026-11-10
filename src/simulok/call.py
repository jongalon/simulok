"""Representation and validation of selected acoustic vocalizations."""

import math
from pathlib import Path

import numpy as np
import soundfile as sf


class Call:
    """Represent one selected vocalization stored in a WAV file.

    A vocalization may contain multiple notes separated by silence. The original
    audio is not modified by this class. File metadata and samples are accessed
    on demand; the file need not exist when the object is constructed.

    Parameters
    ----------
    call_id : str
        Nonempty vocalization identifier (unique within a CallCatalog).
    audio_path : str or pathlib.Path
        WAV location. Relative paths are interpreted relative to the current
        working directory when read; CallCatalog will manage portable paths.
    species, individual_id, source_recording_id : str or None
        Optional identification and origin information.
    active_intervals : list of tuple(float, float) or None
        Active time intervals in seconds relative to the selected WAV's start.
        Order and overlap are preserved. None denotes missing annotations;
        an empty list denotes explicitly empty annotations.
    provenance, metadata : dict or None
        Optional dictionaries, copied shallowly on construction.
    """

    def __init__(
        self,
        call_id,
        audio_path,
        species=None,
        individual_id=None,
        source_recording_id=None,
        active_intervals=None,
        provenance=None,
        metadata=None,
    ):
        if not isinstance(call_id, str):
            raise TypeError("call_id must be a string")
        if not call_id.strip():
            raise ValueError("call_id cannot be empty or whitespace")

        if not isinstance(audio_path, (str, Path)):
            raise TypeError("audio_path must be a string or Path object")
        path = Path(audio_path)
        if path.suffix.lower() != ".wav":
            raise ValueError("audio_path must point to a .wav file")

        for name, value in (
            ("species", species),
            ("individual_id", individual_id),
            ("source_recording_id", source_recording_id),
        ):
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"{name} must be a string or None")
                if not value.strip():
                    raise ValueError(f"{name} cannot be empty or whitespace")

        if active_intervals is not None:
            if not isinstance(active_intervals, list):
                raise TypeError("active_intervals must be a list of tuples or None")
            for interval in active_intervals:
                if not isinstance(interval, tuple) or len(interval) != 2:
                    raise ValueError(
                        "Each active interval must be a tuple of (start_time, end_time)"
                    )
                start_time, end_time = interval
                if not all(isinstance(t, (int, float)) for t in interval):
                    raise TypeError("Start and end times must be numbers")
                if any(isinstance(t, bool) for t in interval):
                    raise TypeError("Start and end times must be numbers, not boolean")
                if not math.isfinite(start_time) or not math.isfinite(end_time):
                    raise ValueError("Start and end times must be finite numbers")
                if start_time < 0:
                    raise ValueError("start_time must be non-negative")
                if start_time >= end_time:
                    raise ValueError("end_time must be greater than start_time")

        for name, value in (("provenance", provenance), ("metadata", metadata)):
            if value is not None and not isinstance(value, dict):
                raise TypeError(f"{name} must be a dictionary or None")

        self.call_id = call_id
        self.audio_path = path
        self.species = species
        self.individual_id = individual_id
        self.source_recording_id = source_recording_id
        self.active_intervals = (
            list(active_intervals) if active_intervals is not None else None
        )
        self.provenance = dict(provenance) if provenance is not None else None
        self.metadata = dict(metadata) if metadata is not None else None

    @property
    def sample_rate(self):
        """Return the WAV's sample rate (Hz) without loading its samples."""
        return sf.info(self.audio_path).samplerate

    @property
    def duration(self):
        """Return the WAV duration (seconds) without loading its samples."""
        return sf.info(self.audio_path).duration

    def _validate_intervals_against_duration(self, duration):
        """Ensure all annotated intervals fit within the actual WAV duration."""
        if self.active_intervals is None:
            return
        for start_time, end_time in self.active_intervals:
            if end_time > duration:
                raise ValueError(
                    "Active interval exceeds the WAV duration: "
                    f"({start_time}, {end_time}) > {duration} s"
                )

    def load_audio(self):
        """Load and validate WAV samples.

        Returns
        -------
        tuple[numpy.ndarray, int]
            Audio samples (mono: 1D, multichannel: 2D) and source sample rate.
            Samples use SoundFile's default floating-point representation.

        Raises
        ------
        soundfile.SoundFileError
            If the audio cannot be decoded or the file is unavailable.
        ValueError
            If the WAV is empty, contains non-finite samples, or an active
            interval extends beyond its duration.
        """
        audio, sample_rate = sf.read(self.audio_path)
        if audio.size == 0:
            raise ValueError("WAV must contain at least one sample")
        if not np.isfinite(audio).all():
            raise ValueError("WAV samples must be finite")
        self._validate_intervals_against_duration(audio.shape[0] / sample_rate)
        return audio, sample_rate

    def validate_audio(self):
        """Fully validate the referenced WAV and its active intervals.

        Reads the samples to check that the audio is nonempty and finite.
        Raises the same exceptions as :meth:`load_audio` on invalid input.
        Returns None on success.
        """
        self.load_audio()
