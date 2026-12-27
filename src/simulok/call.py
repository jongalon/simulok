"""Prepared vocalization metadata and access to its stored waveform."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass(frozen=True)
class Call:
    """A prepared emission and the metadata used to create it."""

    call_id: str
    species: str
    individual_id: str
    individual_id_origin: str
    audio_path: Path
    original_audio_path: str
    active_interval_origin: str
    original_start_s: float
    original_end_s: float
    low_freq_hz: float | None
    high_freq_hz: float | None
    original_sample_rate: int
    duration_s: float
    pre_margin_actual_s: float
    post_margin_actual_s: float
    denoising_applied: bool
    denoising_reason: str | None
    rms_before_normalization_dbfs: float
    rms_after_normalization_dbfs: float
    peak_dbfs: float
    sample_rate: int

    def load_audio(self):
        """Read and return this call's mono float32 samples and sample rate."""
        try:
            with sf.SoundFile(self.audio_path) as wav:
                if (
                    wav.format != "WAV"
                    or wav.subtype != "FLOAT"
                    or wav.channels != 1
                    or wav.samplerate != self.sample_rate
                    or wav.frames < 1
                    or wav.frames / wav.samplerate != self.duration_s
                ):
                    raise ValueError("expected a mono FLOAT WAV matching the catalog metadata")
                audio = wav.read(dtype="float32")
                if len(audio) != wav.frames or not np.isfinite(audio).all():
                    raise ValueError("prepared waveform must contain the expected finite samples")
        except (OSError, sf.LibsndfileError, ValueError) as error:
            raise ValueError(f"{self.call_id}: {error}") from error
        return audio, self.sample_rate
