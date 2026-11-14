
"""Utilities for building CallCatalog objects from CSV manifests."""

import csv
from pathlib import Path


def load_call_manifest(manifest_path, datasets_dir):
    """Load and validate selected calls from a CSV manifest."""
    manifest_path = Path(manifest_path)
    datasets_dir = Path(datasets_dir).resolve()

    required_columns = {
        "call_id",
        "dataset_id",
        "species",
        "audio_path",
        "annotation_path",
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
                        raise ValueError(
                            f"Missing file path at row {row_number}"
                        )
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

            audio_path = resolve_file(row["audio_path"], required=True)
            annotation_path = resolve_file(
                row["annotation_path"], required=False
            )

            if audio_path is None:
                raise ValueError(f"Missing audio path at row {row_number}")
            
            if audio_path.suffix.lower() != ".wav":
                raise ValueError(f"Audio file must be WAV: {audio_path}")

            records.append({
                "call_id": call_id,
                "dataset_id": dataset_id,
                "species": species,
                "audio_path": audio_path,
                "annotation_path": annotation_path,
            })

    return records



def build_call_catalog(manifest_path, datasets_dir, output_dir, catalog_id):
    """Build, save, and validate a portable CallCatalog."""
    from simulok.call import Call
    from simulok.call_catalog import CallCatalog
    from simulok.audio_extraction import load_raven_selections

    output_dir = Path(output_dir)

    if output_dir.exists():
        raise FileExistsError(f"Catalog already exists: {output_dir}")

    records = load_call_manifest(manifest_path, datasets_dir)

    # Prepare and validate calls before creating the output directory.
    call_inputs = []

    for record in records:
        annotation_path = record["annotation_path"]

        active_intervals = None
        if annotation_path is not None:
            selections = load_raven_selections(annotation_path)
            active_intervals = [
                (selection["start_time"], selection["end_time"])
                for selection in selections
            ]

        call = Call(
            call_id=record["call_id"],
            audio_path=record["audio_path"],
            species=record["species"],
            active_intervals=active_intervals,
            provenance={
                "dataset_id": record["dataset_id"],
                "annotation_file": (
                    annotation_path.name if annotation_path else None
                ),
            },
        )

        call.validate_audio()
        call_inputs.append((call, annotation_path))

    # Create a new catalog without overwriting existing data.
    output_dir.mkdir(parents=True, exist_ok=False)

    catalog = CallCatalog(
        catalog_id=catalog_id,
        catalog_path=output_dir,
    )

    for call, annotation_path in call_inputs:
        catalog.add_call(call)

        if annotation_path is not None:
            catalog.add_annotation(call.call_id, annotation_path)

    catalog.save()

    loaded_catalog = CallCatalog.load(output_dir)
    loaded_catalog.validate()

    return loaded_catalog

