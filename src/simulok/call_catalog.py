
"""Collection of acoustic vocalizations."""

from pathlib import Path
from simulok.call import Call
from pathlib import Path
import shutil
import json


class CallCatalog:
    """Manage a collection of Call objects with unique identifiers."""

    def __init__(self, catalog_id, catalog_path):
        if not isinstance(catalog_id, str):
            raise TypeError("catalog_id must be a string")

        if not catalog_id.strip():
            raise ValueError("catalog_id cannot be empty or whitespace")

        self.catalog_id = catalog_id
        self.catalog_path = Path(catalog_path).resolve()
        self._calls = {}
        self._annotations = {}

    
    def add_call(self, call):
        """Copy a WAV file and register its Call in the catalog."""
        if not isinstance(call, Call):
            raise TypeError("call must be a Call object")

        if call.call_id in self._calls:
            raise ValueError(f"Duplicate call_id: {call.call_id}")

        source_path = call.audio_path.resolve()

        if not source_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {source_path}")

        audio_dir = self.catalog_path / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{len(self._calls) + 1:06d}.wav"
        destination_path = audio_dir / filename

        if destination_path.exists():
            raise FileExistsError(f"Destination already exists: {destination_path}")

        shutil.copy2(source_path, destination_path)

        stored_call = Call(
            call_id=call.call_id,
            audio_path=destination_path,
            species=call.species,
            individual_id=call.individual_id,
            source_recording_id=call.source_recording_id,
            active_intervals=call.active_intervals,
            provenance=call.provenance,
            metadata=call.metadata,
        )

        self._calls[call.call_id] = stored_call


    def get_call(self, call_id):
        """Retrieve a Call object by its identifier."""
        return self._calls[call_id]

    def list_calls(self):
        """Return the identifiers of all stored calls."""
        return list(self._calls.keys())


    def save(self):
        """Save the catalog metadata to a JSON file."""
        self.catalog_path.mkdir(parents=True, exist_ok=True)

        calls_data = []

        for call in self._calls.values():
            relative_path = call.audio_path.relative_to(self.catalog_path)

            calls_data.append({
                "call_id": call.call_id,
                "audio_path": relative_path.as_posix(),
                "species": call.species,
                "individual_id": call.individual_id,
                "source_recording_id": call.source_recording_id,
                "active_intervals": call.active_intervals,
                "provenance": call.provenance,
                "metadata": call.metadata,
            })

        annotations_data = {
            annotation_id: path.relative_to(self.catalog_path).as_posix()
            for annotation_id, path in self._annotations.items()
        }
        
        catalog_data = {
            "catalog_id": self.catalog_id,
            "calls": calls_data,
            "annotations": annotations_data,
        }

        json_path = self.catalog_path / "catalog.json"

        with json_path.open("w", encoding="utf-8") as file:
            json.dump(catalog_data, file, indent=2, ensure_ascii=False)

    
    @classmethod
    def load(cls, catalog_path):
        """Load an existing catalog from a JSON file."""
        catalog_path = Path(catalog_path).resolve()
        json_path = catalog_path / "catalog.json"

        with json_path.open("r", encoding="utf-8") as file:
            catalog_data = json.load(file)

        catalog = cls(catalog_data["catalog_id"], catalog_path)

        for call_data in catalog_data["calls"]:
            relative_path = Path(call_data["audio_path"])

            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError("Invalid relative audio path")

            audio_path = catalog_path / relative_path

            if not audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            intervals = call_data["active_intervals"]

            if intervals is not None:
                intervals = [tuple(interval) for interval in intervals]

            call = Call(
                call_id=call_data["call_id"],
                audio_path=audio_path,
                species=call_data["species"],
                individual_id=call_data["individual_id"],
                source_recording_id=call_data["source_recording_id"],
                active_intervals=intervals,
                provenance=call_data["provenance"],
                metadata=call_data["metadata"],
            )

            if call.call_id in catalog._calls:
                raise ValueError(f"Duplicate call_id: {call.call_id}")

            catalog._calls[call.call_id] = call


        for annotation_id, relative_path in catalog_data.get("annotations", {}).items():
            annotation_path = catalog_path / relative_path

            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Annotation file not found: {annotation_path}"
                )

            catalog._annotations[annotation_id] = annotation_path


        return catalog


    def add_annotation(self, annotation_id, annotation_path):
        """Copy and register an external annotation file."""
        if annotation_id in self._annotations:
            raise ValueError(f"Duplicate annotation_id: {annotation_id}")

        source_path = Path(annotation_path)

        if not source_path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {source_path}")

        annotations_dir = self.catalog_path / "annotations"
        annotations_dir.mkdir(parents=True, exist_ok=True)

        filename = f"{len(self._annotations) + 1:06d}{source_path.suffix}"
        destination_path = annotations_dir / filename

        if destination_path.exists():
            raise FileExistsError(f"Destination already exists: {destination_path}")

        shutil.copy2(source_path, destination_path)

        self._annotations[annotation_id] = destination_path


    def get_annotation(self, annotation_id):
        """Return the path of a stored annotation file."""
        return self._annotations[annotation_id]


    def validate(self):
        """Validate the catalog's audio and annotation files."""
        for call in self._calls.values():
            if not call.audio_path.is_file():
                raise FileNotFoundError(
                    f"Audio file not found: {call.audio_path}"
                )

            call.validate_audio()

        for annotation_path in self._annotations.values():
            if not annotation_path.is_file():
                raise FileNotFoundError(
                    f"Annotation file not found: {annotation_path}"
                )




