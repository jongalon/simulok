
"""Utilities for preparing acoustic signals for simulation."""

import math
import numpy as np
import warnings
import copy
import os
import re
import shutil
import tempfile
from pathlib import Path
from math import gcd
from scipy.signal import resample_poly

import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import SCHEMA_VERSION, CallCatalog
from simulok.denoising import _denoise, _resolve_denoising_config


def resample_audio(audio, source_rate, target_rate):
    """Resample a mono signal using polyphase filtering.

    Returns a float64 array without modifying the input.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    for name, rate in (
        ("source_rate", source_rate),
        ("target_rate", target_rate),
    ):
        if isinstance(rate, (bool, np.bool_)) or not isinstance(
            rate, (int, np.integer)
        ) or rate <= 0:
            raise ValueError(f"{name} must be a positive integer")

    if source_rate == target_rate:
        return audio.copy()

    common_divisor = gcd(int(source_rate), int(target_rate))
    up = int(target_rate) // common_divisor
    down = int(source_rate) // common_divisor

    return resample_poly(audio, up, down)


def calculate_rms(audio, sample_rate=None, active_intervals=None):
    """Calculate global RMS or RMS over the union of active intervals.

    Intervals are expressed in seconds relative to the signal start.
    Missing or empty intervals result in global RMS.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    if active_intervals:
        if isinstance(sample_rate, (bool, np.bool_)) or not isinstance(
            sample_rate, (int, np.integer)
        ) or sample_rate <= 0:
            raise ValueError("A positive integer sample_rate is required")

        duration = audio.size / sample_rate
        mask = np.zeros(audio.size, dtype=bool)

        for start, end in active_intervals:
            if (
                not math.isfinite(start)
                or not math.isfinite(end)
                or start < 0
                or start >= end
                or end > duration
            ):
                raise ValueError("Invalid active interval")

            # Select samples whose timestamps lie within [start, end).
            first = math.ceil(start * sample_rate)
            last = math.ceil(end * sample_rate)
            mask[first:last] = True

        if not mask.any():
            raise ValueError("Active intervals contain no audio samples")

        audio = audio[mask]

    return float(np.sqrt(np.mean(np.square(audio))))


def calculate_peak(audio):
    """Calculate the maximum absolute amplitude of a mono signal."""
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    return float(np.max(np.abs(audio)))



def calculate_target_level(
    levels, strategy="fixed", target_level=0.1
):
    """Determine the target amplitude from measured signal levels."""
    valid_strategies = {"fixed", "mean", "median", "p95"}

    if strategy not in valid_strategies:
        raise ValueError(f"Invalid target strategy: {strategy}")

    if strategy == "fixed":
        if (
            isinstance(target_level, (bool, np.bool_))
            or not isinstance(target_level, (int, float, np.number))
            or not np.isfinite(target_level)
            or target_level <= 0
        ):
            raise ValueError("target_level must be positive and finite")
        return float(target_level)

    levels = np.asarray(levels, dtype=np.float64)

    if levels.ndim != 1 or levels.size == 0:
        raise ValueError("Levels must be a nonempty 1D array")

    if not np.isfinite(levels).all() or np.any(levels <= 0):
        raise ValueError("All levels must be positive and finite")

    if strategy == "mean":
        return float(np.mean(levels))
    if strategy == "median":
        return float(np.median(levels))

    return float(np.percentile(levels, 95))


def normalize_audio(audio, original_level, target_level):
    """Scale a mono signal to a target amplitude level.

    Returns the normalized float64 audio and the applied scale factor.
    No clipping or limiting is performed.
    """
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim != 1 or audio.size == 0:
        raise ValueError("Audio must be a nonempty mono signal")
    if not np.isfinite(audio).all():
        raise ValueError("Audio must contain only finite samples")

    for name, level in (
        ("original_level", original_level),
        ("target_level", target_level),
    ):
        if (
            isinstance(level, (bool, np.bool_))
            or not isinstance(level, (int, float, np.number))
            or not np.isfinite(level)
            or level <= 0
        ):
            raise ValueError(f"{name} must be positive and finite")

    factor = float(target_level / original_level)
    normalized = audio * factor

    if not np.isfinite(factor) or not np.isfinite(normalized).all():
        raise ValueError("Normalization produced non-finite values")

    return normalized, factor




def prepare_catalog(
    catalog,
    output_dir,
    catalog_id,
    sample_rate=192000,
    normalization="active_rms",
    target_strategy="fixed",
    target_level=0.1,
    *,
    denoising=None,
):
    """Create a persistent, reusable catalog of prepared mono WAV files.

    Set denoising to a dictionary to enable stationary spectral processing
    at the original sample rate before resampling and level normalization.
    None preserves the standard preparation path.

    Process one vocalization at a time. Statistical target strategies use
    a measurement pass followed by a processing and persistence pass.

    The source catalog remains unchanged. Results are published only
    after successful validation and finalization.
    """
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")

    if catalog.catalog_type != "original":
        raise ValueError("Input catalog must be original")

    if catalog.status != "finalized" or catalog.schema_version not in (1, SCHEMA_VERSION):
        raise ValueError("Input catalog must be a finalized schema-v1 or schema-v2 catalog")

    if normalization not in {"active_rms", "global_rms", "peak"}:
        raise ValueError(f"Invalid normalization method: {normalization}")

    denoising_config = _resolve_denoising_config(denoising)

    call_ids = catalog.list_calls()
    if not call_ids:
        raise ValueError("Cannot prepare an empty catalog")

    destination = Path(output_dir).resolve()

    if destination.exists():
        raise FileExistsError(f"Output catalog already exists: {destination}")

    if destination.is_relative_to(catalog.catalog_path):
        raise ValueError("Output catalog cannot be inside the source catalog")

    catalog.validate()

    def load_and_measure(call, *, warn_on_skip=False):
        """Process one vocalization at its original rate before measuring."""
        audio, source_rate = call.load_audio()
        denoising_result = None
        if denoising_config is not None:
            audio, denoising_result = _denoise(
                audio, source_rate, call.active_intervals, denoising_config
            )
            if warn_on_skip and denoising_result["status"] == "skipped":
                reason = denoising_result["reason"].replace("_", " ")
                warnings.warn(
                    f"{call.call_id}: denoising skipped ({reason})",
                    RuntimeWarning,
                    stacklevel=3,
                )

        audio = resample_audio(audio, source_rate, sample_rate)

        method = normalization
        if method == "active_rms" and not call.active_intervals:
            method = "global_rms"

        if method == "active_rms":
            level = calculate_rms(
                audio, sample_rate, call.active_intervals
            )
        elif method == "global_rms":
            level = calculate_rms(audio)
        else:
            level = calculate_peak(audio)

        if not np.isfinite(level) or level <= 0:
            raise ValueError(
                f"{call.call_id}: measured amplitude must be positive"
            )

        return audio, source_rate, method, level, denoising_result

    def safe_name(value):
        """Create a portable filename component from catalog metadata."""
        component = re.sub(
            r"[^A-Za-z0-9_-]+", "_", str(value)
        ).strip("_-")
        return component or "unknown"

    # Statistical strategies require a preliminary measurement pass.
    if target_strategy == "fixed":
        target = calculate_target_level(
            [], strategy="fixed", target_level=target_level
        )
    else:
        levels = []
        for call_id in call_ids:
            call = catalog.get_call(call_id)
            audio, _, _, level, _ = load_and_measure(call)
            levels.append(level)
            del audio

        target = calculate_target_level(
            levels,
            strategy=target_strategy,
            target_level=target_level,
        )

    destination.parent.mkdir(parents=True, exist_ok=True)

    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-",
            dir=destination.parent,
        )
    )

    published = False

    try:
        source_reference = {
            "catalog_id": catalog.catalog_id,
            "relative_path": Path(
                os.path.relpath(catalog.catalog_path, destination)
            ).as_posix(),
        }

        preparation_config = {
            "sample_rate": int(sample_rate),
            "normalization": normalization,
            "target_strategy": target_strategy,
            "target_level": float(target),
        }

        if denoising_config is not None:
            preparation_config["denoising"] = {
                name: denoising_config[name] for name in denoising
            }

        prepared = CallCatalog(
            catalog_id=catalog_id,
            catalog_path=staging,
            catalog_type="prepared",
            source_catalog=source_reference,
            preparation_config=preparation_config,
        )

        work_dir = staging / ".work"
        work_dir.mkdir()

        counters = {}
        filenames = set()
        filenames_by_call = {}

        for call_id in call_ids:
            call = catalog.get_call(call_id)

            # Emit skip warnings once, even when the target uses two passes.
            audio, source_rate, method, level, denoising_result = load_and_measure(
                call, warn_on_skip=True
            )

            if normalization == "active_rms" and method == "global_rms":
                warnings.warn(
                    f"{call_id}: no active intervals; using global RMS",
                    RuntimeWarning,
                    stacklevel=2,
                )

            if level < 1e-6:
                warnings.warn(
                    f"{call_id}: very low amplitude ({level:.3e})",
                    RuntimeWarning,
                    stacklevel=2,
                )

            normalized, factor = normalize_audio(
                audio,
                original_level=level,
                target_level=target,
            )

            normalized = normalized.astype(np.float32)

            if not np.isfinite(normalized).all():
                raise ValueError(
                    f"{call_id}: float32 conversion produced non-finite values"
                )

            if calculate_peak(normalized) > 1:
                warnings.warn(
                    f"{call_id}: normalized peak exceeds 1",
                    RuntimeWarning,
                    stacklevel=2,
                )

            identity_key = (call.species, call.individual_id)
            counters[identity_key] = counters.get(identity_key, 0) + 1

            filename = (
                f"{safe_name(call.species)}_"
                f"{safe_name(call.individual_id)}_"
                f"call{counters[identity_key]:03d}.wav"
            )

            if filename.lower() in filenames:
                raise ValueError(
                    f"Duplicate prepared filename: {filename}"
                )

            filenames.add(filename.lower())
            filenames_by_call[call_id] = filename

            metadata = copy.deepcopy(call.metadata or {})
            metadata["preparation"] = {
                "source_catalog_id": catalog.catalog_id,
                "source_call_id": call_id,
                "source_sample_rate": int(source_rate),
                "sample_rate": int(sample_rate),
                "measurement_method": method,
                "original_level": float(level),
                "target_level": float(target),
                "normalization_factor": float(factor),
            }

            if denoising_result is not None:
                metadata["preparation"]["denoising"] = denoising_result

            provenance = copy.deepcopy(call.provenance or {})

            if "catalog_ingestion" in provenance:
                provenance["source_catalog_ingestion"] = (
                    provenance.pop("catalog_ingestion")
                )

            provenance["preparation_source"] = {
                "catalog_id": catalog.catalog_id,
                "call_id": call_id,
                "audio_filename": call.audio_path.name,
            }

            temporary_wav = work_dir / "current.wav"

            try:
                sf.write(
                    temporary_wav,
                    normalized,
                    sample_rate,
                    format="WAV",
                    subtype="FLOAT",
                )

                prepared.add_call(
                    Call(
                        call_id=call.call_id,
                        audio_path=temporary_wav,
                        species=call.species,
                        individual_id=call.individual_id,
                        individual_id_origin=call.individual_id_origin,
                        source_recording_id=call.source_recording_id,
                        active_intervals=call.active_intervals,
                        provenance=provenance,
                        metadata=metadata,
                    ),
                    filename=filename,
                )
            finally:
                temporary_wav.unlink(missing_ok=True)

            stored = prepared.get_call(call_id)
            info = sf.info(stored.audio_path)

            if (
                info.channels != 1
                or info.samplerate != sample_rate
                or info.subtype != "FLOAT"
            ):
                raise ValueError(
                    f"{call_id}: invalid prepared WAV format"
                )

            del audio, normalized

        # Preserve existing annotations without creating empty files.
        for annotation_id, annotation_path in catalog._annotations.items():
            annotation_filename = None

            if annotation_id in filenames_by_call:
                stem = Path(filenames_by_call[annotation_id]).stem
                annotation_filename = f"{stem}{annotation_path.suffix}"

            prepared.add_annotation(
                annotation_id,
                annotation_path,
                filename=annotation_filename,
            )

        work_dir.rmdir()

        prepared.finalize()

        if destination.exists():
            raise FileExistsError(
                f"Output catalog already exists: {destination}"
            )

        staging.rename(destination)
        published = True

        result = CallCatalog.load(destination)
        result.validate()

        return result

    except Exception:
        if published:
            shutil.rmtree(destination, ignore_errors=True)
        else:
            shutil.rmtree(staging, ignore_errors=True)
        raise
