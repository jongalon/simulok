"""Sequential, reproducible execution of stationary acoustic scenarios."""

import csv
from copy import deepcopy
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np
import soundfile as sf

from simulok.noise import (calculate_noise_power, calculate_reference_power,
                           generate_white_gaussian_noise)
from simulok.propagation import calculate_free_field, apply_propagation
from simulok.scenario import (_catalog_from_reference, _override_effective,
                               validate_scenario)
from simulok.geometry import extract_recorder_geometry

RESULT_SCHEMA_VERSION = 1
_CSV_FIELDS = ("scenario_id", "event_id", "recorder_id", "source_id", "call_id",
               "individual_id", "species", "catalog_id", "source_x_m", "source_y_m",
               "recorder_x_m", "recorder_y_m", "distance_m", "gain",
               "analytic_delay_s", "applied_delay_samples", "applied_delay_s",
               "delay_error_s", "emission_start_s", "arrival_start_s",
               "sample_rate", "n_samples", "reference_power", "noise_power",
               "snr_ref_db", "noise_seed", "propagation_model", "noise_model", "sound_speed_m_s",
               "reference_distance_m", "active_intervals_received_s", "wav_path")


def _seed(base_seed, scenario_id, event_id, recorder_id):
    """Derive a stable independent seed from unambiguous JSON-encoded values."""
    payload = json.dumps([int(base_seed), scenario_id, event_id, recorder_id],
                         ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _samples(seconds, sample_rate):
    """Convert durations to samples using Python's ties-to-even rounding."""
    count = int(round(seconds * sample_rate))
    if count < 0 or count > 2**53:
        raise ValueError("Recording duration is not representable")
    return count


def _safe_id(value):
    """Permit simple filenames only, with no directory traversal."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
        raise ValueError(f"Identifier is not safe for a filename: {value!r}")
    if value in (".", "..") or ".." in value:
        raise ValueError(f"Identifier is not safe for a filename: {value!r}")
    return value


def _version():
    try:
        return version("simulok")
    except PackageNotFoundError:
        return None


def _simulate(scenario, event, catalog, geometry, sample_rate):
    """Simulate one event with previously validated scenario components."""
    event_id = event["event_id"]
    effective = _override_effective(scenario["propagation"], scenario["noise"],
                                    scenario["event_overrides"].get(event_id, {}))
    call = catalog.get_call(event["call_id"])
    original, call_rate = call.load_audio()
    if call_rate != sample_rate or original.ndim != 1:
        raise ValueError("Prepared call must be mono at scenario sample_rate")
    source_position = scenario["positions"][event["position_id"]]
    prop_config = effective["propagation"]
    propagation = calculate_free_field(source_position, geometry,
                                       prop_config["sound_speed_m_s"],
                                       prop_config["reference_distance_m"])
    received = apply_propagation(original, sample_rate, propagation)
    before = _samples(scenario["recording"]["pre_roll_s"], sample_rate)
    after = _samples(scenario["recording"]["post_roll_s"], sample_rate)
    core = received["audio"]
    n_samples = before + len(core) + after
    # Preserve the common sample origin across every receiver.
    audio = np.zeros((n_samples, len(received["recorder_ids"])), dtype=np.float64)
    audio[before:before + len(core), :] = core
    reference_power = calculate_reference_power(call)
    noise_config = effective["noise"]
    noise_power = (calculate_noise_power(reference_power, noise_config["snr_ref_db"])
                   if noise_config["model"] == "white_gaussian" else None)
    original_intervals = (deepcopy(call.active_intervals)
                          if call.active_intervals is not None else None)
    recorder_info = {}
    for col, recorder_id in enumerate(received["recorder_ids"]):
        timing = received["timing"][recorder_id]
        arrival_sample = before + timing["applied_delay_samples"]
        seed = None
        if noise_power is not None:
            seed = _seed(noise_config["seed"], scenario["scenario_id"],
                         event_id, recorder_id)
            audio[:, col] += generate_white_gaussian_noise(n_samples, noise_power, seed)
        shifted = (None if original_intervals is None else
                   [[arrival_sample / sample_rate + start,
                     arrival_sample / sample_rate + end]
                    for start, end in original_intervals])
        recorder_info[recorder_id] = {
            "position_m": list(geometry[recorder_id]),
            "distance_m": propagation["receivers"][recorder_id]["distance_m"],
            "gain": propagation["receivers"][recorder_id]["gain"],
            **timing,
            "arrival_start_sample": arrival_sample,
            "arrival_start_s": arrival_sample / sample_rate,
            "analytic_arrival_start_s": before / sample_rate + timing["analytic_delay_s"],
            "active_intervals_received_s": shifted,
            "noise_seed": seed,
            "sample_rate": sample_rate,
            "n_samples": n_samples,
            "wav_file": f"{_safe_id(recorder_id)}.wav",
            "wav_format": "WAV/FLOAT32",
        }
    if not np.isfinite(audio).all():
        raise ValueError("Simulation produced non-finite audio")
    metadata = {
        "result_schema_version": RESULT_SCHEMA_VERSION,
        "simulok_version": _version(),
        "identity": {
            "scenario_id": scenario["scenario_id"], "event_id": event_id,
            "source_id": event["source_id"], "call_id": call.call_id,
            "individual_id": call.individual_id, "species": call.species,
            "catalog_id": catalog.catalog_id,
        },
        "source": {
            "position_id": event["position_id"],
            "position_m": list(source_position),
            "call_duration_s": len(original) / sample_rate,
            "call_n_samples": len(original),
            "active_intervals_original_s": original_intervals,
        },
        "acoustics": {
            "effective_config": effective,
            "propagation_model": prop_config["model"],
            "sound_speed_m_s": prop_config["sound_speed_m_s"],
            "reference_distance_m": prop_config["reference_distance_m"],
            "noise_model": noise_config["model"],
            "snr_ref_db": noise_config.get("snr_ref_db"),
            "reference_power": reference_power,
            "expected_noise_power": noise_power,
            "noise_base_seed": noise_config.get("seed"),
        },
        "recording": {
            "sample_rate": sample_rate, "n_samples": n_samples,
            "duration_s": n_samples / sample_rate,
            "pre_roll_s_requested": scenario["recording"]["pre_roll_s"],
            "post_roll_s_requested": scenario["recording"]["post_roll_s"],
            "pre_roll_samples": before, "post_roll_samples": after,
            "emission_start_sample": before, "emission_start_s": before / sample_rate,
        },
        "recorders": recorder_info,
    }
    return {
        "scenario_id": scenario["scenario_id"], "event_id": event_id,
        "audio": audio, "recorder_ids": received["recorder_ids"],
        "sample_rate": sample_rate, "metadata": metadata,
    }


def _context(scenario):
    validate_scenario(scenario)
    catalog = _catalog_from_reference(scenario["catalog"])
    sample_rate = catalog.preparation_config["sample_rate"]
    geometry = extract_recorder_geometry(scenario["recorders"])
    return catalog, geometry, sample_rate


def simulate_event(scenario, event_id):
    """Return one synchronized event recording and its ground-truth metadata."""
    catalog, geometry, sample_rate = _context(scenario)
    if not isinstance(event_id, str):
        raise ValueError("Unknown event_id")
    event = next((e for e in scenario["events"] if e["event_id"] == event_id), None)
    if event is None:
        raise ValueError(f"Unknown event_id: {event_id}")
    return _simulate(scenario, event, catalog, geometry, sample_rate)


def _check_export_names(names, directory=None):
    """Reject nonportable names, collisions, and aliases of existing paths."""
    expected = {}
    for name in names:
        stem = name.split(".", 1)[0]
        if name.endswith(".") or re.fullmatch(
            r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", stem, re.IGNORECASE
        ):
            raise ValueError(f"Nonportable export name: {name!r}")
        key = name.casefold()
        if key in expected:
            raise ValueError(f"Export name collision: {expected[key]!r} and {name!r}")
        expected[key] = name

    if directory is not None and directory.is_dir():
        for entry in directory.iterdir():
            name = expected.get(entry.name.rstrip(" .").casefold())
            if name is not None and name != entry.name:
                raise FileExistsError(
                    f"Export name collision with existing path: {name!r} and {entry.name!r}"
                )


def _csv_rows(result, root):
    metadata = result["metadata"]
    identity = metadata["identity"]
    source = metadata["source"]
    acoustic = metadata["acoustics"]
    recording = metadata["recording"]
    for recorder_id, values in metadata["recorders"].items():
        yield {
            **identity, "recorder_id": recorder_id,
            "source_x_m": source["position_m"][0],
            "source_y_m": source["position_m"][1],
            "recorder_x_m": values["position_m"][0],
            "recorder_y_m": values["position_m"][1],
            "distance_m": values["distance_m"], "gain": values["gain"],
            "analytic_delay_s": values["analytic_delay_s"],
            "applied_delay_samples": values["applied_delay_samples"],
            "applied_delay_s": values["applied_delay_s"],
            "delay_error_s": values["delay_error_s"],
            "emission_start_s": recording["emission_start_s"],
            "arrival_start_s": values["arrival_start_s"],
            "sample_rate": recording["sample_rate"],
            "n_samples": recording["n_samples"],
            "reference_power": acoustic["reference_power"],
            "noise_power": acoustic["expected_noise_power"],
            "snr_ref_db": acoustic["snr_ref_db"],
            "noise_seed": values["noise_seed"],
            "propagation_model": acoustic["propagation_model"],
            "noise_model": acoustic["noise_model"],
            "sound_speed_m_s": acoustic["sound_speed_m_s"],
            "reference_distance_m": acoustic["reference_distance_m"],
            "active_intervals_received_s": ("" if values["active_intervals_received_s"] is None
                                            else json.dumps(values["active_intervals_received_s"])),
            "wav_path": (Path(f"event_{result['event_id']}") / values["wav_file"]).as_posix(),
        }


def _validate_result(result):
    if not isinstance(result, dict) or not {"scenario_id", "event_id", "audio", "recorder_ids", "sample_rate", "metadata"} <= set(result):
        raise ValueError("Invalid simulation result")
    a = np.asarray(result["audio"])
    ids = result["recorder_ids"]
    if a.ndim != 2 or a.shape[0] < 1 or a.shape[1] != len(ids) or not np.isfinite(a).all():
        raise ValueError("Invalid simulation audio")
    if len(set(ids)) != len(ids) or set(ids) != set(result["metadata"]["recorders"]):
        raise ValueError("Result recorder IDs disagree with metadata")
    for item in ids:
        _safe_id(item)
    _safe_id(result["scenario_id"])
    _safe_id(result["event_id"])


def save_event(result, output_dir, overwrite=False):
    """Export one event atomically as mono 32-bit float WAVs and metadata JSON.

    Existing event directories are rejected unless overwrite=True. The output
    root is user-selected; only the named event directory is replaced.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be boolean")
    _validate_result(result)
    _check_export_names(f"{rid}.wav" for rid in result["recorder_ids"])
    scenario_name = f"scenario_{_safe_id(result['scenario_id'])}"
    event_name = f"event_{_safe_id(result['event_id'])}"
    root = Path(output_dir)
    _check_export_names((scenario_name,), root)
    scenario_root = root / scenario_name
    _check_export_names((event_name,), scenario_root)
    return _write_event(result, scenario_root / event_name, overwrite)


def _write_event(result, destination, overwrite):
    if destination.exists() and (not overwrite or not destination.is_dir()):
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".simulok_", dir=destination.parent) as temp:
        staging = Path(temp) / "event"
        staging.mkdir()
        for index, recorder_id in enumerate(result["recorder_ids"]):
            sf.write(staging / f"{recorder_id}.wav", result["audio"][:, index],
                     result["sample_rate"], format="WAV", subtype="FLOAT")
        payload = json.dumps(result["metadata"], ensure_ascii=False,
                             allow_nan=False, indent=2)
        (staging / "metadata.json").write_text(payload + "\n", encoding="utf-8")
        if destination.exists():
            if not destination.is_dir():
                raise FileExistsError(destination)
            shutil.rmtree(destination)
        staging.rename(destination)
    return destination


def simulate_scenario(scenario, output_dir=None, overwrite=False):
    """Yield one event at a time, optionally exporting WAVs and a flat CSV.

    The scenario is validated only on first iteration. Each yielded result owns
    its audio array; callers may retain results explicitly if desired.
    """
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be boolean")
    catalog, geometry, sample_rate = _context(scenario)
    scenario_root = None
    csv_file = None
    if output_dir is not None:
        _check_export_names(f"{_safe_id(rid)}.wav" for rid in geometry)
        scenario_name = f"scenario_{_safe_id(scenario['scenario_id'])}"
        root = Path(output_dir)
        _check_export_names((scenario_name,), root)
        scenario_root = root / scenario_name
        csv_file = scenario_root / "recordings.csv"
        event_names = [f"event_{_safe_id(event['event_id'])}" for event in scenario["events"]]
        _check_export_names([csv_file.name, *event_names], scenario_root)
        destinations = [scenario_root / name for name in event_names]
        for path in destinations:
            if path.exists() and (not overwrite or not path.is_dir()):
                raise FileExistsError(path)
        if csv_file.exists() and (not overwrite or not csv_file.is_file()):
            raise FileExistsError(csv_file)
        scenario_root.mkdir(parents=True, exist_ok=True)
    # Open output only while the iterator is active; do not keep past audio.
    if csv_file is None:
        for event in scenario["events"]:
            yield _simulate(scenario, event, catalog, geometry, sample_rate)
    else:
        with csv_file.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=_CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for event, destination in zip(scenario["events"], destinations, strict=True):
                result = _simulate(scenario, event, catalog, geometry, sample_rate)
                _validate_result(result)
                _write_event(result, destination, overwrite)
                writer.writerows(_csv_rows(result, scenario_root))
                file.flush()
                yield result
