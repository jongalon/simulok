"""Build a prepared CallCatalog from selected collection vocalizations."""

import csv
from datetime import datetime, timezone
import json
import math
from numbers import Integral, Real
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import soundfile as sf

from simulok import __version__
from simulok.audio_extraction import load_raven_interval, select_channel
from simulok.audio_preparation import (
    calculate_peak,
    calculate_rms,
    calculate_target_level,
    normalize_audio,
    resample_audio,
)
from simulok.call_catalog import CALL_FIELDS, CallCatalog, _prepared_path
from simulok.collection import CallCollection
from simulok.denoising import _denoise, _resolve_denoising_config


def _raven_path(audio_path):
    pattern = re.compile(
        re.escape(audio_path.stem) + r"\.Table\.[0-9]+\.selections\.txt", re.IGNORECASE,
    )
    matches = sorted(
        item for item in audio_path.parent.iterdir() if pattern.fullmatch(item.name)
    )
    if len(matches) > 1:
        names = ", ".join(item.name for item in matches)
        raise ValueError(f"Multiple Raven tables match {audio_path.name}: {names}")
    return matches[0] if matches else None


def _prepare_call(call, collection_path, sample_rate, pre_margin_s, post_margin_s, denoising):
    try:
        annotation = _raven_path(call.audio_path)
        with sf.SoundFile(call.audio_path) as wav:
            if wav.format not in {"WAV", "WAVEX", "RF64"}:
                raise ValueError("input audio must be a WAV file")
            original_rate = wav.samplerate
            duration = wav.frames / original_rate
            if wav.frames < 1:
                raise ValueError("input WAV is empty")

            if annotation is None:
                warnings.warn(
                    f"{call.call_id}: Raven table is missing; treating the whole WAV as active",
                    RuntimeWarning, stacklevel=3,
                )
                start, end, low, high = 0.0, duration, None, None
                first, stop = 0, wav.frames
            else:
                start, end, low, high = load_raven_interval(
                    annotation, duration_s=duration, sample_rate=original_rate,
                )
                first, stop = round(start * original_rate), round(end * original_rate)
                if first == stop:
                    raise ValueError("active interval contains no samples at the input rate")

            before = round(min(pre_margin_s, first / original_rate) * original_rate)
            after = round(min(post_margin_s, (wav.frames - stop) / original_rate) * original_rate)
            clip_start = first - before
            clip_length = stop + after - clip_start
            wav.seek(clip_start)
            audio = select_channel(wav.read(clip_length, dtype="float64"))
            if audio.size != clip_length or not np.isfinite(audio).all():
                raise ValueError("input channel does not contain the expected finite samples")

        active_stop = stop - clip_start
        applied, reason = False, None
        if denoising is not None:
            interval = [(before / original_rate, active_stop / original_rate)]
            audio, result = _denoise(audio, original_rate, interval, denoising)
            applied = result["status"] == "applied"
            if not applied:
                reason = result["reason"]
                warnings.warn(
                    f"{call.call_id}: denoising skipped ({reason.replace('_', ' ')})",
                    RuntimeWarning, stacklevel=3,
                )

        resampled = resample_audio(audio, original_rate, sample_rate)
        first_output = round(before * sample_rate / original_rate)
        stop_output = round(active_stop * sample_rate / original_rate)
        retained = resampled[first_output:stop_output].copy()
        if not retained.size:
            raise ValueError("active interval contains no retained samples after resampling")
        rms = calculate_rms(retained)
        if not math.isfinite(rms) or rms <= 0:
            raise ValueError("retained vocalization must have a finite positive RMS")
    except (OSError, ValueError, sf.LibsndfileError) as error:
        raise ValueError(f"{call.call_id} ({call.audio_path}): {error}") from error

    row = {
        "call_id": call.call_id,
        "species": call.species,
        "individual_id": call.individual_id,
        "individual_id_origin": call.individual_id_origin,
        "audio_path": _prepared_path(call.species, call.individual_id, call.call_id).as_posix(),
        "original_audio_path": call.audio_path.relative_to(collection_path).as_posix(),
        "active_interval_origin": "raven" if annotation is not None else "full_audio",
        "original_start_s": start,
        "original_end_s": end,
        "low_freq_hz": low,
        "high_freq_hz": high,
        "original_sample_rate": original_rate,
        "duration_s": retained.size / sample_rate,
        "pre_margin_actual_s": before / original_rate,
        "post_margin_actual_s": after / original_rate,
        "denoising_applied": "true" if applied else "false",
        "denoising_reason": reason,
        "rms_before_normalization_dbfs": _dbfs(rms),
    }
    return retained, rms, row


def _dbfs(amplitude):
    return 20.0 * math.log10(amplitude)


def _write_call(root, row, audio, rms, target, sample_rate):
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            normalized, _ = normalize_audio(audio, rms, target)
            stored = normalized.astype(np.float32)
        stored_rms = calculate_rms(stored)
        if not math.isclose(stored_rms, target, rel_tol=2 * np.finfo(np.float32).eps):
            raise ValueError("the normalized RMS cannot be represented in FLOAT32")
        row["rms_after_normalization_dbfs"] = _dbfs(stored_rms)
        row["peak_dbfs"] = _dbfs(calculate_peak(stored))
        wav_path = root / row["audio_path"]
        wav_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(wav_path, stored, sample_rate, format="WAV", subtype="FLOAT")
    except (ValueError, OSError, sf.LibsndfileError) as error:
        raise ValueError(f"{row['call_id']}: {error}") from error


def _write_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, allow_nan=False, indent=2)
        file.write("\n")


def build_call_catalog(
    selection,
    output_dir,
    *,
    sample_rate=192_000,
    pre_margin_s=0.3,
    post_margin_s=0.3,
    denoising=None,
    normalization_strategy="fixed",
    target_rms_dbfs=-15.0,
):
    """Prepare the selected calls and open the resulting catalog.

    A collection view or the full collection can be used as the selection.
    Group strategies derive their target from linear RMS values. The optional
    target_rms_dbfs parameter provides the target for the fixed strategy.
    """
    if not isinstance(selection, CallCollection):
        raise TypeError("selection must come from load_collection() or collection.select()")
    calls = selection.list_calls()
    if not calls:
        raise ValueError("Cannot build a catalog from an empty selection")

    if isinstance(sample_rate, bool) or not isinstance(sample_rate, Integral) or sample_rate < 1:
        raise ValueError("sample_rate must be a positive integer")
    for name, value in (("pre_margin_s", pre_margin_s), ("post_margin_s", post_margin_s)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    if normalization_strategy not in ("fixed", "mean", "median", "p95"):
        raise ValueError("normalization_strategy must be fixed, mean, median, or p95")
    denoising_config = _resolve_denoising_config(denoising)
    sample_rate = int(sample_rate)
    pre_margin_s, post_margin_s = float(pre_margin_s), float(post_margin_s)

    target = None
    if normalization_strategy == "fixed":
        if (
            isinstance(target_rms_dbfs, bool) or not isinstance(target_rms_dbfs, Real)
            or not math.isfinite(target_rms_dbfs)
        ):
            raise ValueError("target_rms_dbfs must be finite")
        try:
            target = 10.0 ** (float(target_rms_dbfs) / 20.0)
        except OverflowError as error:
            raise ValueError("target_rms_dbfs must map to a finite positive amplitude") from error
        if not math.isfinite(target) or target <= 0:
            raise ValueError("target_rms_dbfs must map to a finite positive amplitude")

    destination = Path(output_dir)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Catalog output already exists: {destination}")
    destination = destination.resolve()
    if destination.is_relative_to(selection.path):
        raise ValueError("Catalog output must be outside the input collection")
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(prefix=".simulok-", dir=destination.parent) as temporary:
        work = Path(temporary)
        staged = work / "catalog"
        staged.mkdir()
        measurements = []
        for index, call in enumerate(calls):
            audio, rms, row = _prepare_call(
                call, selection.path, sample_rate, pre_margin_s, post_margin_s, denoising_config,
            )
            if target is None:
                # Keep the measured signal for the second pass even if the input changes.
                np.save(work / f"{index}.npy", audio, allow_pickle=False)
            else:
                _write_call(staged, row, audio, rms, target, sample_rate)
            measurements.append((rms, row))
            del audio

        if target is None:
            target = calculate_target_level(
                [rms for rms, _ in measurements], strategy=normalization_strategy,
            )
            for index, (rms, row) in enumerate(measurements):
                audio = np.load(work / f"{index}.npy", allow_pickle=False)
                _write_call(staged, row, audio, rms, target, sample_rate)
                del audio

        with (staged / "calls.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CALL_FIELDS)
            writer.writeheader()
            writer.writerows(row for _, row in measurements)

        _write_json(staged / "preparation.json", {
            "pre_margin_s": pre_margin_s,
            "post_margin_s": post_margin_s,
            "sample_rate": sample_rate,
            "denoising": denoising_config,
            "normalization_strategy": normalization_strategy,
            "target_rms_dbfs": _dbfs(target),
        })
        _write_json(staged / "catalog.json", {
            "catalog_id": destination.name,
            "collection_path": str(selection.path),
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "simulok_version": __version__,
            "n_species": len(selection.list_species()),
            "n_individuals": len(selection.list_individuals()),
            "n_calls": len(calls),
        })

        # Claim the destination exclusively and publish the catalog descriptor last.
        destination.mkdir()
        moved = []
        try:
            for name in ("audio", "calls.csv", "preparation.json", "catalog.json"):
                (staged / name).rename(destination / name)
                moved.append(name)
            return CallCatalog.load(destination)
        except BaseException:
            for name in reversed(moved):
                (destination / name).rename(staged / name)
            destination.rmdir()
            raise
