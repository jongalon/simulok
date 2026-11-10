from pathlib import Path

class Call:
    def __init__(self, call_id, audio_path):
        if not isinstance(call_id, str):
            raise TypeError("call_id must be a string")

        if not call_id.strip():
            raise ValueError("call_id cannot be empty or whitespace")

        if not isinstance(audio_path, (str, Path)):
            raise TypeError("audio_path must be a string or Path object")

        path = Path(audio_path)
        if path.suffix.lower() != ".wav":
            raise ValueError("audio_path must point to a .wav file")

        self.call_id = call_id
        self.audio_path = path