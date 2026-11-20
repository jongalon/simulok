"""Representation and validation of selected acoustic vocalizations."""

import copy
import math
from pathlib import Path

import numpy as np
import soundfile as sf


class Call:
    """Represent one selected vocalization stored in a WAV file.

    A Call created by a researcher requires a nonempty species name. A standalone
    Call can reference multichannel input; CallCatalog imports channel 0 into a
    separate mono WAV. Original audio is never modified.

    ``individual_id_origin`` is ``provided`` for researcher-supplied identities,
    ``generated`` for catalog-assigned provisional identities, and ``None`` for
    identities that have not yet been resolved.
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
        individual_id_origin=None,
        *,
        _allow_missing_species=False,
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

        if species is None:
            if not _allow_missing_species:
                raise ValueError("species is required")
        elif not isinstance(species, str):
            raise TypeError("species must be a string")
        elif not species.strip():
            raise ValueError("species cannot be empty or whitespace")

        for name, value in (
            ("individual_id", individual_id),
            ("source_recording_id", source_recording_id),
        ):
            if value is not None:
                if not isinstance(value, str):
                    raise TypeError(f"{name} must be a string or None")
                if not value.strip():
                    raise ValueError(f"{name} cannot be empty or whitespace")

        if individual_id_origin is not None and individual_id_origin not in (
            "provided", "generated"
        ):
            raise ValueError("individual_id_origin must be 'provided', 'generated', or None")
        if individual_id is None and individual_id_origin is not None:
            raise ValueError("individual_id_origin requires individual_id")
        if individual_id is not None and individual_id_origin is None:
            individual_id_origin = "provided"

        if active_intervals is not None:
            if not isinstance(active_intervals, list):
                raise TypeError("active_intervals must be a list of tuples or None")
            for interval in active_intervals:
                if not isinstance(interval, tuple) or len(interval) != 2:
                    raise ValueError(
                        "Each active interval must be a tuple of (start_time, end_time)"
                    )
                if not all(isinstance(t, (int, float)) for t in interval) or any(
                    isinstance(t, bool) for t in interval
                ):
                    raise TypeError("Start and end times must be numbers")
                start_time, end_time = interval
                if not (math.isfinite(start_time) and math.isfinite(end_time)):
                    raise ValueError("Start and end times must be finite numbers")
                if start_time < 0 or start_time >= end_time:
                    raise ValueError("Invalid active interval")

        for name, value in (("provenance", provenance), ("metadata", metadata)):
            if value is not None and not isinstance(value, dict):
                raise TypeError(f"{name} must be a dictionary or None")

        self.call_id = call_id
        self.audio_path = path
        self.species = species.strip() if species is not None else None
        self.individual_id = individual_id.strip() if individual_id is not None else None
        self.individual_id_origin = individual_id_origin
        self.source_recording_id = source_recording_id
        self.active_intervals = (
            list(active_intervals) if active_intervals is not None else None
        )
        self.provenance = copy.deepcopy(provenance) if provenance is not None else None
        self.metadata = copy.deepcopy(metadata) if metadata is not None else None

    @property
    def sample_rate(self):
        """Return the WAV sample rate in Hz without loading samples."""
        return sf.info(self.audio_path).samplerate

    @property
    def duration(self):
        """Return the WAV duration in seconds without loading samples."""
        return sf.info(self.audio_path).duration

    def _validate_intervals_against_duration(self, duration):
        if self.active_intervals is None:
            return
        for start_time, end_time in self.active_intervals:
            if end_time > duration:
                raise ValueError(
                    "Active interval exceeds the WAV duration: "
                    f"({start_time}, {end_time}) > {duration} s"
                )

    def load_audio(self):
        """Read samples; standalone input may be mono or multichannel."""
        audio, sample_rate = sf.read(self.audio_path)
        if audio.size == 0:
            raise ValueError("WAV must contain at least one sample")
        if not np.isfinite(audio).all():
            raise ValueError("WAV samples must be finite")
        self._validate_intervals_against_duration(audio.shape[0] / sample_rate)
        return audio, sample_rate

    def validate_audio(self):
        """Validate the referenced WAV and its active intervals."""
        self.load_audio()
