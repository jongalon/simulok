"""Utilities for building reproducible CallCatalog objects from CSV manifests."""

import csv
from pathlib import Path

from simulok.call import Call
from simulok.call_catalog import CallCatalog, _next_identity
from simulok.audio_extraction import load_raven_selections


def load_call_manifest(manifest_path, datasets_dir):
    """Load a CSV selection manifest with optional individual_id column.

    Missing identities remain ``None`` at this stage; the catalog builder
    resolves them deterministically before importing audio.
    """
    manifest_path = Path(manifest_path)
    datasets_dir = Path(datasets_dir).resolve()
    required_columns = {
        "call_id", "dataset_id", "species", "audio_path", "annotation_path"
    }
    records = []
    seen_ids = set()

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Missing required manifest columns")
        for row_number, row in enumerate(reader, start=2):
            call_id = (row["call_id"] or "").strip()
            dataset_id = (row["dataset_id"] or "").strip()
            species = (row["species"] or "").strip()
            individual_id = (row.get("individual_id") or "").strip() or None
            if not all((call_id, dataset_id, species)):
                raise ValueError(f"Missing required value at row {row_number}")
            if call_id in seen_ids:
                raise ValueError(f"Duplicate call_id: {call_id}")
            seen_ids.add(call_id)

            dataset_dir = (datasets_dir / dataset_id).resolve()
            if dataset_dir.parent != datasets_dir:
                raise ValueError(f"Invalid dataset_id: {dataset_id}")

            def resolve_file(value, required):
                value = (value or "").strip()
                if not value:
                    if required:
                        raise ValueError(f"Missing file path at row {row_number}")
                    return None
                relative_path = Path(value.replace("\\", "/"))
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise ValueError(f"Invalid relative path: {value}")
                path = (dataset_dir / relative_path).resolve()
                if not path.is_relative_to(dataset_dir):
                    raise ValueError(f"Path outside dataset: {value}")
                if not path.is_file():
                    raise FileNotFoundError(f"File not found: {path}")
                return path

            audio = resolve_file(row["audio_path"], required=True)
            annotation = resolve_file(row["annotation_path"], required=False)
            if audio.suffix.lower() != ".wav":
                raise ValueError(f"Audio file must be WAV: {audio}")
            records.append({
                "call_id": call_id,
                "dataset_id": dataset_id,
                "species": species,
                "audio_path": audio,
                "annotation_path": annotation,
                "individual_id": individual_id,
            })
    return records


def _resolve_identities(records):
    """Reserve provided identities, then generate IDs in stable call_id order."""
    provided_species = {}
    occupied = set()
    for record in records:
        identity = record["individual_id"]
        if identity is None:
            continue
        previous = provided_species.setdefault(identity, record["species"])
        if previous != record["species"]:
            raise ValueError(f"Individual ID {identity!r} spans multiple species")
        occupied.add(identity)
    generated = {}
    for record in sorted(records, key=lambda row: (row["species"], row["call_id"])):
        if record["individual_id"] is None:
            identity = _next_identity(record["species"], occupied)
            generated[record["call_id"]] = identity
            occupied.add(identity)
    return generated


def build_call_catalog(manifest_path, datasets_dir, output_dir, catalog_id):
    """Build and finalize a portable original catalog without overwriting data."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Catalog already exists: {output_dir}")
    records = load_call_manifest(manifest_path, datasets_dir)
    if not records:
        raise ValueError("Cannot build an empty catalog")
    generated_ids = _resolve_identities(records)

    # Validate every source before creating the output directory.
    call_inputs = []
    for record in records:
        annotation = record["annotation_path"]
        intervals = None
        if annotation is not None:
            selections = load_raven_selections(annotation)
            intervals = [(item["start_time"], item["end_time"]) for item in selections]
        provided = record["individual_id"]
        call = Call(
            call_id=record["call_id"],
            audio_path=record["audio_path"],
            species=record["species"],
            individual_id=provided or generated_ids[record["call_id"]],
            individual_id_origin="provided" if provided else "generated",
            active_intervals=intervals,
            provenance={
                "dataset_id": record["dataset_id"],
                "dataset_audio_path": record["audio_path"].relative_to(
                    (Path(datasets_dir).resolve() / record["dataset_id"])
                ).as_posix(),
                "annotation_file": annotation.name if annotation else None,
            },
        )
        call.validate_audio()
        call_inputs.append((call, annotation))

    output_dir.mkdir(parents=True, exist_ok=False)
    catalog = CallCatalog(catalog_id, output_dir)
    for call, annotation in call_inputs:
        catalog.add_call(call)
        if annotation is not None:
            catalog.add_annotation(call.call_id, annotation)
    catalog.finalize()
    loaded = CallCatalog.load(output_dir)
    loaded.validate()
    return loaded
