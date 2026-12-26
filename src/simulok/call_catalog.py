"""Read a portable catalog of prepared emission signals."""

import csv
import json
import math
from dataclasses import fields
from pathlib import Path

import soundfile as sf

from simulok.call import Call
from simulok.collection import _portable_component

CALL_FIELDS = tuple(field.name for field in fields(Call) if field.name != "sample_rate")
_FLOAT_FIELDS = (
    "original_start_s",
    "original_end_s",
    "duration_s",
    "pre_margin_actual_s",
    "post_margin_actual_s",
    "rms_before_normalization_dbfs",
    "rms_after_normalization_dbfs",
    "peak_dbfs",
)


def _prepared_path(species, individual_id, call_id):
    return Path(
        "audio", _portable_component(species), _portable_component(individual_id),
        _portable_component(call_id + ".wav"),
    )


def _read_call(row, root, sample_rate):
    call_id = row["call_id"]
    try:
        if not call_id or not row["original_audio_path"]:
            raise ValueError("call ID and original audio reference are required")
        relative = _prepared_path(row["species"], row["individual_id"], call_id)
        if row["audio_path"] != relative.as_posix():
            raise ValueError("audio_path must be the catalog-relative audio/species/individual WAV path")
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("audio_path resolves outside the catalog")
        row["audio_path"] = path

        for field in _FLOAT_FIELDS:
            row[field] = float(row[field])
            if not math.isfinite(row[field]):
                raise ValueError(f"{field} must be finite")
        for field in ("low_freq_hz", "high_freq_hz"):
            row[field] = float(row[field]) if row[field] else None

        row["original_sample_rate"] = int(row["original_sample_rate"])
        low, high = row["low_freq_hz"], row["high_freq_hz"]
        if (
            row["original_sample_rate"] < 1
            or not 0 <= row["original_start_s"] < row["original_end_s"]
            or min(row["pre_margin_actual_s"], row["post_margin_actual_s"]) < 0
            or any(
                bound is not None and not 0 <= bound <= row["original_sample_rate"] / 2
                for bound in (low, high)
            )
            or (low is not None and high is not None and low > high)
        ):
            raise ValueError("invalid original interval, sample rate, frequency bounds, or margins")
        if row["individual_id_origin"] not in {"provided", "generated"}:
            raise ValueError("invalid individual_id_origin")
        if row["active_interval_origin"] not in {"raven", "full_audio"}:
            raise ValueError("invalid active_interval_origin")
        if row["denoising_applied"] not in {"true", "false"}:
            raise ValueError("denoising_applied must be true or false")
        row["denoising_applied"] = row["denoising_applied"] == "true"
        row["denoising_reason"] = row["denoising_reason"] or None
        if row["denoising_applied"] and row["denoising_reason"] is not None:
            raise ValueError("applied denoising cannot have an omission reason")

        info = sf.info(path)
        if (
            info.format != "WAV" or info.subtype != "FLOAT" or info.channels != 1
            or info.samplerate != sample_rate or info.frames < 1
            or row["duration_s"] != info.frames / sample_rate
        ):
            raise ValueError("expected a nonempty mono FLOAT WAV matching the catalog rate and duration")
        return Call(**row, sample_rate=sample_rate)
    except (ValueError, KeyError, OSError, sf.LibsndfileError) as error:
        raise ValueError(f"{call_id}: {error}") from error


class CallCatalog:
    """A loaded catalog; waveform samples are read only when requested."""

    def __init__(self, path, metadata, preparation, calls):
        self.path = path
        self.metadata = metadata
        self.preparation = preparation
        self._calls = calls

    @property
    def sample_rate(self):
        """Return the common prepared-audio sample rate in Hz."""
        return self.preparation["sample_rate"]

    @property
    def target_rms_dbfs(self):
        """Return the common effective digital RMS target."""
        return self.preparation["target_rms_dbfs"]

    def list_species(self):
        """Return catalog species labels."""
        return tuple(dict.fromkeys(call.species for call in self._calls.values()))

    def list_individuals(self):
        """Return (species, individual ID) pairs."""
        return tuple(dict.fromkeys(
            (call.species, call.individual_id) for call in self._calls.values()
        ))

    def list_calls(self):
        """Return prepared call records in catalog order."""
        return tuple(self._calls.values())

    def get_call(self, call_id):
        """Look up one prepared call by its catalog ID."""
        return self._calls[call_id]

    @classmethod
    def load(cls, path):
        """Open a prepared catalog without accessing the original collection."""
        root = Path(path).resolve()
        with (root / "catalog.json").open(encoding="utf-8") as file:
            metadata = json.load(file)
        with (root / "preparation.json").open(encoding="utf-8") as file:
            preparation = json.load(file)

        if not isinstance(preparation, dict) or not isinstance(metadata, dict):
            raise ValueError(f"{root}: expected catalog and preparation JSON objects")
        sample_rate = preparation.get("sample_rate")
        target = preparation.get("target_rms_dbfs")
        if type(sample_rate) is not int or sample_rate < 1:
            raise ValueError(f"{root}: invalid catalog sample_rate")
        if type(target) not in (int, float) or not math.isfinite(target):
            raise ValueError(f"{root}: invalid catalog target_rms_dbfs")

        calls = {}
        with (root / "calls.csv").open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames != list(CALL_FIELDS):
                raise ValueError(f"{root}: calls.csv columns do not match the prepared catalog format")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{root}: malformed calls.csv row {reader.line_num}")
                call = _read_call(row, root, sample_rate)
                if call.call_id in calls:
                    raise ValueError(f"{root}: duplicate call ID {call.call_id!r}")
                calls[call.call_id] = call

        catalog = cls(root, metadata, preparation, calls)
        counts = {
            "n_species": len(catalog.list_species()),
            "n_individuals": len(catalog.list_individuals()),
            "n_calls": len(calls),
        }
        if not calls or any(metadata.get(key) != value for key, value in counts.items()):
            raise ValueError(f"{root}: catalog counts do not match the call records")
        return catalog
