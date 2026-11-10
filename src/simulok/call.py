import math
from pathlib import Path



class Call:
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

        if species is not None: 
            if not isinstance(species, str):
                raise TypeError("species must be a string or None")
            if not species.strip():
                raise ValueError("species cannot be empty or whitespace")

        if individual_id is not None:
            if not isinstance(individual_id, str):
                raise TypeError("individual_id must be a string or None")
            if not individual_id.strip():
                raise ValueError("individual_id cannot be empty or whitespace")

        if source_recording_id is not None:
            if not isinstance(source_recording_id, str):
                raise TypeError("source_recording_id must be a string or None")
            if not source_recording_id.strip():
                raise ValueError("source_recording_id cannot be empty or whitespace")

        if active_intervals is not None:
            if not isinstance(active_intervals, list):
                raise TypeError("active_intervals must be a list of tuples or None")
            for interval in active_intervals:
                if not isinstance(interval, tuple) or len(interval) != 2:
                    raise ValueError("Each active interval must be a tuple of (start_time, end_time)")
                start_time, end_time = interval
                if not (isinstance(start_time, (int, float)) and isinstance(end_time, (int, float))):
                    raise TypeError("Start and end times must be numbers")
                if isinstance(start_time, bool) or isinstance(end_time, bool):
                    raise TypeError("Start and end times must be numbers, not boolean")
                if not math.isfinite(start_time) or not math.isfinite(end_time):
                    raise ValueError("Start and end times must be finite numbers")
                if start_time < 0:
                    raise ValueError("start_time must be non-negative")
                if start_time >= end_time:
                    raise ValueError("end_time must be greater than start_time")

        if provenance is not None:
            if not isinstance(provenance, dict):
                raise TypeError("provenance must be a dictionary or None")

        
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise TypeError("metadata must be a dictionary or None")


        self.call_id = call_id
        self.audio_path = path
        self.species = species
        self.individual_id = individual_id
        self.source_recording_id = source_recording_id
        self.active_intervals = (
            list(active_intervals) 
            if active_intervals is not None 
            else None
        )
        self.provenance = dict(provenance) if provenance is not None else None
        self.metadata = dict(metadata) if metadata is not None else None