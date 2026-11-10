from pathlib import Path

class Call:
    def __init__(self, call_id, audio_path, species=None, individual_id=None, source_recording_id=None):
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

        self.call_id = call_id
        self.audio_path = path
        self.species = species
        self.individual_id = individual_id
        self.source_recording_id = source_recording_id