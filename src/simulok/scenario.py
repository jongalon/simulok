"""Portable, validated descriptions of stationary acoustic experiments."""

from copy import deepcopy
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path

from simulok.call_catalog import CallCatalog
from simulok.events import validate_events
from simulok.geometry import extract_recorder_geometry
from simulok.source_positions import validate_source_positions

SCENARIO_SCHEMA_VERSION = 3
_LEGACY_SCHEMA_VERSION = 2
_CATALOG_REFERENCE = {"catalog_id", "path"}
_FIELDS = {"scenario_id", "catalog", "sources", "positions", "events",
           "recorders", "propagation", "noise", "event_overrides", "recording"}


def _recording(config):
    """Validate nonnegative recording padding durations in seconds."""
    if not isinstance(config, dict) or set(config) != {"pre_roll_s", "post_roll_s"}:
        raise ValueError("recording requires pre_roll_s and post_roll_s")
    for key, value in config.items():
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{key} must be a real number")
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")


def _positive(name, value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _noise(config):
    if not isinstance(config, dict):
        raise TypeError("noise must be a dictionary")
    model = config.get("model")
    if model == "none":
        if set(config) != {"model"}:
            raise ValueError("noise 'none' accepts only model")
    elif model == "white_gaussian":
        if set(config) != {"model", "snr_ref_db", "seed"}:
            raise ValueError("white_gaussian requires model, snr_ref_db, and seed")
        snr = config["snr_ref_db"]
        if isinstance(snr, bool) or not isinstance(snr, Real):
            raise TypeError("snr_ref_db must be a real number")
        if not math.isfinite(snr):
            raise ValueError("snr_ref_db must be finite")
        seed = config["seed"]
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be an integer")
        if seed < 0:
            raise ValueError("seed must be nonnegative")
    else:
        raise ValueError("noise.model must be 'none' or 'white_gaussian'")


def _propagation(config):
    if not isinstance(config, dict):
        raise TypeError("propagation must be a dictionary")
    if set(config) != {"model", "sound_speed_m_s", "reference_distance_m"}:
        raise ValueError("propagation requires model, sound_speed_m_s, reference_distance_m")
    if config["model"] != "free_field":
        raise ValueError("Only free_field propagation is supported")
    _positive("sound_speed_m_s", config["sound_speed_m_s"])
    _positive("reference_distance_m", config["reference_distance_m"])


def _catalog_from_reference(reference):
    if not isinstance(reference, dict) or set(reference) not in (
        _CATALOG_REFERENCE, _CATALOG_REFERENCE | {"sha256"}
    ):
        raise ValueError("Catalog reference requires catalog_id and path, with optional sha256")
    if not isinstance(reference["catalog_id"], str) or not reference["catalog_id"].strip():
        raise ValueError("Invalid catalog_id")
    if not isinstance(reference["path"], str) or not reference["path"].strip():
        raise ValueError("Invalid catalog path")
    catalog = CallCatalog.load(reference["path"])
    if catalog.catalog_id != reference["catalog_id"]:
        raise ValueError("Catalog identity mismatch")
    if catalog.catalog_type != "prepared" or catalog.status != "finalized":
        raise ValueError("Scenario requires a finalized prepared catalog")
    if "sha256" in reference and (
        catalog._content_sha256 is None or reference["sha256"] != catalog._content_sha256
    ):
        raise ValueError(f"Catalog SHA-256 mismatch for scenario catalog {catalog.catalog_id!r}")
    catalog.validate()
    return catalog


def _recorder_config(recorders, sample_rate):
    geometry = extract_recorder_geometry(recorders)
    for recorder_id, config in recorders.items():
        if set(config) != {"position", "sample_rate", "instrument_noise"}:
            raise ValueError(f"Recorder {recorder_id} requires position, sample_rate, instrument_noise")
        rate = config["sample_rate"]
        if isinstance(rate, bool) or not isinstance(rate, Integral) or rate <= 0:
            raise ValueError(f"Recorder {recorder_id}: sample_rate must be a positive integer")
        if rate != sample_rate:
            raise ValueError(f"Recorder {recorder_id}: sample_rate differs from prepared catalog")
        if config["instrument_noise"] != {"model": "none"}:
            raise ValueError(f"Recorder {recorder_id}: only instrument_noise model 'none' is supported")
    return geometry


def _override_effective(propagation, noise, override):
    """Return merged acoustic configuration without changing inputs."""
    if not isinstance(override, dict) or not set(override) <= {"propagation", "noise"}:
        raise ValueError("Event override may contain only propagation and noise")
    effective_prop = deepcopy(propagation)
    effective_noise = deepcopy(noise)
    if "propagation" in override:
        patch = override["propagation"]
        if not isinstance(patch, dict) or not set(patch) <= {"sound_speed_m_s"}:
            raise ValueError("Only sound_speed_m_s may be overridden")
        effective_prop.update(patch)
    if "noise" in override:
        patch = override["noise"]
        if not isinstance(patch, dict) or not set(patch) <= {"model", "snr_ref_db", "seed"}:
            raise ValueError("Invalid noise override fields")
        # Only model and SNR are mutable. Seed is required when enabling
        # white noise from a globally disabled model, as explicitly approved.
        if "seed" in patch and not (noise["model"] == "none" and patch.get("model") == "white_gaussian"):
            raise ValueError("seed may only be specified when enabling white_gaussian")
        model = patch.get("model", effective_noise["model"])
        if model == "none":
            if "snr_ref_db" in patch or "seed" in patch:
                raise ValueError("Noise disabled: SNR and seed are incompatible")
            effective_noise = {"model": "none"}
        elif model == "white_gaussian":
            if effective_noise["model"] == "none":
                if set(patch) != {"model", "snr_ref_db", "seed"}:
                    raise ValueError("Enabling white_gaussian requires model, snr_ref_db and seed")
                effective_noise = deepcopy(patch)
            else:
                effective_noise.update(patch)
        else:
            raise ValueError("Unknown noise model")
    _propagation(effective_prop)
    _noise(effective_noise)
    return {"propagation": effective_prop, "noise": effective_noise}


def validate_scenario(scenario: dict) -> None:
    """Validate a scenario and all references without modifying its content."""
    _validated_inputs(scenario)


def _validated_inputs(scenario):
    """Validate and return the catalog and recorder geometry used by the run."""
    if not isinstance(scenario, dict):
        raise TypeError("scenario must be a dictionary")
    if set(scenario) != _FIELDS:
        raise ValueError(f"scenario requires exactly: {', '.join(sorted(_FIELDS))}")
    if not isinstance(scenario["scenario_id"], str) or not scenario["scenario_id"].strip():
        raise ValueError("scenario_id must be a nonempty string")
    catalog = _catalog_from_reference(scenario["catalog"])
    positions = scenario["positions"]
    validate_source_positions(positions)
    validate_events(scenario["events"], catalog, scenario["sources"], positions)
    _propagation(scenario["propagation"])
    _noise(scenario["noise"])
    _recording(scenario["recording"])
    geometry = _recorder_config(scenario["recorders"], catalog.preparation_config["sample_rate"])
    # Only positions used by events need to be physically feasible.
    for event in scenario["events"]:
        p = tuple(map(float, positions[event["position_id"]]))
        if p in geometry.values():
            raise ValueError(f"Event {event['event_id']}: source coincides with a recorder")
    overrides = scenario["event_overrides"]
    if not isinstance(overrides, dict):
        raise TypeError("event_overrides must be a dictionary")
    valid_ids = {event["event_id"] for event in scenario["events"]}
    for event_id, override in overrides.items():
        if event_id not in valid_ids:
            raise ValueError(f"Unknown event override ID: {event_id}")
        _override_effective(scenario["propagation"], scenario["noise"], override)
    return catalog, geometry


def build_scenario(scenario_id, catalog, sources, positions, events, recorders,
                   propagation, noise, event_overrides=None, recording=None) -> dict:
    """Build an independent, validated experiment description."""
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")
    if catalog.catalog_type != "prepared" or catalog.status != "finalized":
        raise ValueError("catalog must be prepared and finalized")
    scenario = {
        "scenario_id": scenario_id,
        "catalog": {"catalog_id": catalog.catalog_id, "path": str(catalog.catalog_path)},
        "sources": deepcopy(sources), "positions": deepcopy(positions),
        "events": deepcopy(events), "recorders": deepcopy(recorders),
        "propagation": deepcopy(propagation), "noise": deepcopy(noise),
        "event_overrides": deepcopy(event_overrides if event_overrides is not None else {}),
        "recording": deepcopy(recording if recording is not None else
                              {"pre_roll_s": 0.5, "post_roll_s": 0.5}),
    }
    if catalog._content_sha256 is not None:
        scenario["catalog"]["sha256"] = catalog._content_sha256
    validate_scenario(scenario)
    return scenario


def resolve_event_config(scenario, event_id) -> dict:
    """Resolve acoustic configuration for one existing event."""
    validate_scenario(scenario)
    if not isinstance(event_id, str) or event_id not in {e["event_id"] for e in scenario["events"]}:
        raise ValueError(f"Unknown event_id: {event_id}")
    return _override_effective(scenario["propagation"], scenario["noise"],
                               scenario["event_overrides"].get(event_id, {}))


def save_scenario(scenario, output_dir) -> Path:
    """Write portable scenario.json; never copy catalog audio or derived results."""
    validate_scenario(scenario)
    directory = Path(output_dir).resolve()
    target = directory / "scenario.json"
    if target.exists():
        raise FileExistsError(f"Scenario already exists: {target}")
    data = deepcopy(scenario)
    catalog_path = Path(data["catalog"]["path"]).resolve()
    data["catalog"]["path"] = Path(os.path.relpath(catalog_path, directory)).as_posix()
    version = SCENARIO_SCHEMA_VERSION if "sha256" in data["catalog"] else _LEGACY_SCHEMA_VERSION
    data = {"schema_version": version, **data}
    encoded = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)
    directory.mkdir(parents=True, exist_ok=True)
    # Do not clobber an existing file, including one created by another process.
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return target


def load_scenario(path) -> dict:
    """Load a portable scenario and restore tuple-valued 2D coordinates."""
    source = Path(path).resolve()
    if source.is_dir():
        source /= "scenario.json"
    with source.open("r", encoding="utf-8") as stream:
        data = json.load(stream)
    version = data.pop("schema_version", None) if isinstance(data, dict) else None
    if type(version) is not int or version not in (_LEGACY_SCHEMA_VERSION, SCENARIO_SCHEMA_VERSION):
        raise ValueError("Unsupported scenario schema_version")
    if set(data) != _FIELDS:
        raise ValueError("Invalid scenario fields")
    reference = data["catalog"]
    fields = (
        _CATALOG_REFERENCE | {"sha256"}
        if version == SCENARIO_SCHEMA_VERSION
        else _CATALOG_REFERENCE
    )
    if not isinstance(reference, dict) or set(reference) != fields:
        raise ValueError(f"Invalid catalog reference for scenario schema version {version}")
    relative = reference["path"]
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or "\\" in relative:
        raise ValueError("Catalog path must be relative")
    reference["path"] = str((source.parent / relative).resolve())
    for positions in (data["positions"],):
        if isinstance(positions, dict):
            data["positions"] = {key: tuple(value) if isinstance(value, list) else value
                                  for key, value in positions.items()}
    if isinstance(data["recorders"], dict):
        for recorder in data["recorders"].values():
            if isinstance(recorder, dict) and isinstance(recorder.get("position"), list):
                recorder["position"] = tuple(recorder["position"])
    validate_scenario(data)
    return data
