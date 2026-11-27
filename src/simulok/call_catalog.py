"""Portable, versioned catalogs of acoustic vocalizations."""

import copy
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

import soundfile as sf

from simulok.call import Call
from simulok.audio_extraction import select_channel

SCHEMA_VERSION = 2
CATALOG_TYPES = ("original", "prepared")


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _metadata_digest(data):
    canonical = json.dumps(
        data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _portable_path(base, value, *, allow_parent=False):
    """Resolve a catalog-relative file path safely."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Catalog paths must be nonempty POSIX-relative strings")
    relative = Path(value)
    if relative.is_absolute() or (not allow_parent and ".." in relative.parts):
        raise ValueError(f"Invalid catalog-relative path: {value}")
    resolved = (base / relative).resolve()
    if not allow_parent and not resolved.is_relative_to(base.resolve()):
        raise ValueError(f"Path escapes catalog: {value}")
    return resolved


def _next_identity(species, occupied):
    index = 1
    while f"{species}_{index}" in occupied:
        index += 1
    return f"{species}_{index}"

def _validate_catalog_filename(filename, suffix):
    """Validate a portable filename without directory components."""
    if (
        not isinstance(filename, str)
        or not filename
        or filename.strip() != filename
        or filename.endswith(".")
        or any(char in filename for char in '/\\:*?"<>|')
        or any(ord(char) < 32 for char in filename)
        or Path(filename).suffix.lower() != suffix.lower()
    ):
        raise ValueError(f"Invalid catalog filename: {filename!r}")

    stem = Path(filename).stem.upper()
    reserved = {"CON", "PRN", "AUX", "NUL"}
    reserved.update(f"COM{i}" for i in range(1, 10))
    reserved.update(f"LPT{i}" for i in range(1, 10))

    if stem in reserved:
        raise ValueError(f"Reserved catalog filename: {filename!r}")

    return filename

class CallCatalog:
    """Manage original or prepared vocalizations in portable directories.

    Draft catalogs can be modified and saved. ``finalize`` validates and closes
    a catalog. ``new_version`` clones a finalized catalog to a distinct path and
    identifier without changing the previous version.

    Format-0 catalogs are loaded read-only for backward compatibility.
    """

    def __init__(
        self,
        catalog_id,
        catalog_path,
        *,
        catalog_type="original",
        parent_catalog_id=None,
        source_catalog=None,
        preparation_config=None,
        _loading=False,
    ):
        if not isinstance(catalog_id, str):
            raise TypeError("catalog_id must be a string")
        if not catalog_id.strip():
            raise ValueError("catalog_id cannot be empty or whitespace")
        if catalog_type not in CATALOG_TYPES:
            raise ValueError(f"catalog_type must be one of {CATALOG_TYPES}")
        if parent_catalog_id is not None and (
            not isinstance(parent_catalog_id, str) or not parent_catalog_id.strip()
        ):
            raise ValueError("parent_catalog_id must be a nonempty string or None")
        if parent_catalog_id == catalog_id:
            raise ValueError("A catalog cannot be its own parent")
        if source_catalog is not None and not isinstance(source_catalog, dict):
            raise TypeError("source_catalog must be a dictionary or None")
        if preparation_config is not None and not isinstance(preparation_config, dict):
            raise TypeError("preparation_config must be a dictionary or None")
        if catalog_type == "original" and (source_catalog is not None or preparation_config is not None):
            raise ValueError("Original catalogs cannot specify preparation settings")
        if catalog_type == "prepared" and (source_catalog is None or preparation_config is None):
            raise ValueError("Prepared catalogs require source_catalog and preparation_config")

        self._catalog_id = catalog_id.strip()
        self._catalog_path = Path(catalog_path).resolve()
        if not _loading and (self._catalog_path / "catalog.json").exists():
            raise FileExistsError("Catalog already exists; use CallCatalog.load()")
        self._catalog_type = catalog_type
        self._parent_catalog_id = parent_catalog_id
        self._source_catalog = copy.deepcopy(source_catalog)
        self._preparation_config = copy.deepcopy(preparation_config)
        self._schema_version = SCHEMA_VERSION
        self._status = "draft"
        self._legacy = False
        self._calls = {}
        self._annotations = {}
        self._file_sha256 = None
        self._content_sha256 = None

    @property
    def catalog_id(self):
        return self._catalog_id

    @property
    def catalog_path(self):
        return self._catalog_path

    @property
    def catalog_type(self):
        return self._catalog_type

    @property
    def schema_version(self):
        return self._schema_version

    @property
    def status(self):
        return self._status

    @property
    def parent_catalog_id(self):
        return self._parent_catalog_id

    @property
    def source_catalog(self):
        return copy.deepcopy(self._source_catalog)

    @property
    def preparation_config(self):
        return copy.deepcopy(self._preparation_config)

    def _assert_writable(self):
        if self._status != "draft" or self._legacy:
            raise RuntimeError("Finalized and legacy catalogs are read-only; use new_version()")
        json_path = self.catalog_path / "catalog.json"
        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as handle:
                current = json.load(handle)
            if current.get("schema_version", 0) == 0 or current.get("status") == "finalized":
                raise FileExistsError("Refusing to overwrite a finalized catalog")
            if current.get("catalog_id") != self.catalog_id:
                raise FileExistsError("A different catalog already uses this path")

    def _identity_species(self, identity):
        """Find the species already associated with an individual identifier."""
        for call in self._calls.values():
            if call.individual_id == identity:
                return call.species
        return None

    def add_call(self, call, *, filename=None):
        """Import one Call, selecting channel 0 for multichannel WAV input."""
        self._assert_writable()
        if not isinstance(call, Call):
            raise TypeError("call must be a Call object")
        if call.call_id in self._calls:
            raise ValueError(f"Duplicate call_id: {call.call_id}")
        if call.species is None:
            raise ValueError("species is required for new catalogs")

        source_path = call.audio_path.resolve()
        if not source_path.is_file():
            raise FileNotFoundError(f"Audio file not found: {source_path}")
        call.validate_audio()
        source_info = sf.info(source_path)
        if source_info.format != "WAV":
            raise ValueError("Input audio must be a WAV file")

        identity = call.individual_id
        if identity is None:
            occupied = {item.individual_id for item in self._calls.values()}
            identity = _next_identity(call.species, occupied)
            origin = "generated"
        else:
            origin = call.individual_id_origin or "provided"
        associated_species = self._identity_species(identity)
        if associated_species is not None and associated_species != call.species:
            raise ValueError(f"Individual ID {identity!r} is associated with another species")
        # Only explicitly provided identities may be shared across calls.
        # A generated ID denotes one provisional, not-yet-grouped individual.
        if any(existing.individual_id == identity for existing in self._calls.values()):
            if origin != "provided" or any(
                existing.individual_id == identity and existing.individual_id_origin != "provided"
                for existing in self._calls.values()
            ):
                raise ValueError(f"Provisional individual ID collision: {identity}")

        audio_dir = self.catalog_path / "audio"
        if filename is None:
            filename = f"{len(self._calls) + 1:06d}.wav"
        else:
            filename = _validate_catalog_filename(filename, ".wav")
        destination = audio_dir / filename
        if destination.exists():
            raise FileExistsError(f"Destination already exists: {destination}")

        provenance = copy.deepcopy(call.provenance or {})
        provenance["catalog_ingestion"] = {
            "source_filename": source_path.name,
            "source_channels": source_info.channels,
            "selected_channel": 0,
            "source_sample_rate": source_info.samplerate,
            "source_subtype": source_info.subtype,
        }
        # Construct the stored metadata before touching the catalog directory.
        stored = Call(
            call_id=call.call_id,
            audio_path=destination,
            species=call.species,
            individual_id=identity,
            individual_id_origin=origin,
            source_recording_id=call.source_recording_id,
            active_intervals=call.active_intervals,
            provenance=provenance,
            metadata=call.metadata,
        )

        audio_dir.mkdir(parents=True, exist_ok=True)
        if source_info.channels == 1:
            shutil.copy2(source_path, destination)
        else:
            samples, source_rate = sf.read(source_path)
            mono = select_channel(samples, channel=0)
            # Explicit WAV format and original subtype preserve digital encoding.
            # Sample rate is unchanged. Arbitrary RIFF chunks are not preserved.
            with tempfile.NamedTemporaryFile(dir=audio_dir, suffix=".wav", delete=False) as temp:
                temporary_path = Path(temp.name)
            try:
                sf.write(temporary_path, mono, source_rate, format="WAV", subtype=source_info.subtype)
                if destination.exists():
                    raise FileExistsError(f"Destination already exists: {destination}")
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)

        self._calls[call.call_id] = stored

    def get_call(self, call_id):
        """Return a Call; final versions return isolated copies."""
        call = self._calls[call_id]
        return copy.deepcopy(call) if self.status == "finalized" else call

    def list_calls(self):
        return list(self._calls)

    def list_individuals(self):
        """Return individual IDs mapped to species in deterministic order.

        Individuals with multiple calls appear only once. Inconsistent catalog
        identities are rejected rather than silently choosing a species.
        """
        individuals = {}
        for call in self._calls.values():
            individual_id = call.individual_id
            species = call.species
            if not isinstance(individual_id, str) or not individual_id.strip():
                raise ValueError(f"Missing individual ID for {call.call_id}")
            if not isinstance(species, str) or not species.strip():
                raise ValueError(f"Missing species for {call.call_id}")
            if individual_id in individuals and individuals[individual_id] != species:
                raise ValueError(f"Individual {individual_id} spans multiple species")
            individuals[individual_id] = species
        return {individual_id: individuals[individual_id] for individual_id in sorted(individuals)}

    def add_annotation(self, annotation_id, annotation_path, *, filename=None):
        """Copy an external annotation into the draft catalog."""
        self._assert_writable()
        if annotation_id in self._annotations:
            raise ValueError(f"Duplicate annotation_id: {annotation_id}")
        source = Path(annotation_path)
        if not source.is_file():
            raise FileNotFoundError(f"Annotation file not found: {source}")
        annotations_dir = self.catalog_path / "annotations"
        if filename is None:
            filename = f"{len(self._annotations) + 1:06d}{source.suffix}"
        else:
            filename = _validate_catalog_filename(filename, source.suffix)
        destination = annotations_dir / filename
        if destination.exists():
            raise FileExistsError(f"Destination already exists: {destination}")
        annotations_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        self._annotations[annotation_id] = destination

    def get_annotation(self, annotation_id):
        return self._annotations[annotation_id]

    def _validate_source_reference(self):
        """Validate source catalog metadata without accessing the source."""
        if self.catalog_type != "prepared":
            return

        ref = self._source_catalog
        if not isinstance(ref, dict) or set(ref) != {
            "catalog_id", "relative_path"
        }:
            raise ValueError(
                "source_catalog requires catalog_id and relative_path"
            )

        if not isinstance(ref["catalog_id"], str) or not ref["catalog_id"].strip():
            raise ValueError("source_catalog.catalog_id must be nonempty")

        _portable_path(
            self.catalog_path,
            ref["relative_path"],
            allow_parent=True,
        )

    def verify_source_catalog(self):
        """Explicitly verify the referenced original catalog."""
        if self.catalog_type != "prepared":
            return True

        self._validate_source_reference()

        ref = self._source_catalog
        path = _portable_path(
            self.catalog_path,
            ref["relative_path"],
            allow_parent=True,
        )
        metadata_file = path / "catalog.json"

        if not metadata_file.is_file():
            raise FileNotFoundError(
                f"Source catalog metadata missing: {metadata_file}"
            )

        with metadata_file.open("r", encoding="utf-8") as file:
            data = json.load(file)

        if (
            data.get("catalog_id") != ref["catalog_id"]
            or data.get("catalog_type", "original") != "original"
        ):
            raise ValueError(
                "Prepared catalog does not match its referenced original catalog"
            )

        if data.get("status", "finalized") != "finalized":
            raise ValueError("Referenced original catalog must be finalized")

        source_catalog = CallCatalog.load(path)
        source_catalog.validate()

        return True

    def _asset_paths(self):
        """Map stored asset names to their paths within the catalog."""
        paths = [call.audio_path for call in self._calls.values()]
        paths.extend(self._annotations.values())
        return {
            path.resolve().relative_to(self.catalog_path).as_posix(): path
            for path in paths
        }

    def validate(self):
        """Validate assets, identities, and any recorded file digests."""
        identities = {}
        for key, call in self._calls.items():
            if key != call.call_id:
                raise ValueError(f"Call identifier was changed after registration: {key}")
            if not call.audio_path.is_file():
                raise FileNotFoundError(f"Audio file not found: {call.audio_path}")
            call.validate_audio()
            if not self._legacy:
                if not isinstance(call.species, str) or not call.species.strip():
                    raise ValueError(f"Missing species for {call.call_id}")
                info = sf.info(call.audio_path)

                if info.channels != 1:
                    raise ValueError(f"Catalog WAV must be mono: {call.call_id}")

                if self.catalog_type == "prepared":
                    expected_rate = self.preparation_config.get("sample_rate")

                    if (
                        info.format != "WAV"
                        or info.subtype != "FLOAT"
                        or info.samplerate != expected_rate
                    ):
                        raise ValueError(
                            f"Prepared WAV format mismatch for {call.call_id}: "
                            f"expected FLOAT WAV at {expected_rate} Hz; "
                            f"got {info.subtype} at {info.samplerate} Hz"
                        )

                if call.individual_id is None or call.individual_id_origin not in ("provided", "generated"):
                    raise ValueError(f"Unresolved individual identity for {call.call_id}")
                previous = identities.get(call.individual_id)
                if previous is None:
                    identities[call.individual_id] = (call.species, call.individual_id_origin)
                else:
                    if previous[0] != call.species:
                        raise ValueError(f"Individual ID spans species: {call.individual_id}")
                    if previous[1] != "provided" or call.individual_id_origin != "provided":
                        raise ValueError(f"Provisional individual ID collision: {call.individual_id}")
                if not call.audio_path.resolve().is_relative_to(self.catalog_path):
                    raise ValueError("Catalog audio must be inside the catalog directory")
        for annotation in self._annotations.values():
            if not annotation.is_file():
                raise FileNotFoundError(f"Annotation file not found: {annotation}")
            if not annotation.resolve().is_relative_to(self.catalog_path):
                raise ValueError("Catalog annotation must be inside the catalog directory")
        self._validate_source_reference()
        if self._file_sha256 is not None:
            paths = self._asset_paths()
            if paths.keys() != self._file_sha256.keys():
                raise ValueError("Catalog file_sha256 does not match the stored asset paths")
            for name, expected in self._file_sha256.items():
                if _file_digest(paths[name]) != expected:
                    raise ValueError(f"Catalog SHA-256 mismatch for {name}")

    def _metadata(self, status):
        calls = []
        for call in self._calls.values():
            relative = call.audio_path.resolve().relative_to(self.catalog_path)
            calls.append({
                "call_id": call.call_id,
                "audio_path": relative.as_posix(),
                "species": call.species,
                "individual_id": call.individual_id,
                "individual_id_origin": call.individual_id_origin,
                "source_recording_id": call.source_recording_id,
                "active_intervals": call.active_intervals,
                "provenance": call.provenance,
                "metadata": call.metadata,
            })
        annotations = {
            key: value.resolve().relative_to(self.catalog_path).as_posix()
            for key, value in self._annotations.items()
        }
        return {
            "catalog_id": self.catalog_id,
            "schema_version": self.schema_version,
            "catalog_type": self.catalog_type,
            "status": status,
            "parent_catalog_id": self.parent_catalog_id,
            "source_catalog": self.source_catalog,
            "preparation_config": self.preparation_config,
            "calls": calls,
            "annotations": annotations,
        }

    def _write_metadata(self, status):
        self._assert_writable()
        self.catalog_path.mkdir(parents=True, exist_ok=True)
        data = self._metadata(status)
        file_sha256 = None
        content_sha256 = None
        if status == "finalized" and self.schema_version == SCHEMA_VERSION:
            file_sha256 = {
                name: _file_digest(path) for name, path in self._asset_paths().items()
            }
            data["file_sha256"] = file_sha256
            content_sha256 = _metadata_digest(data)
        # Serialize first so unsupported metadata fails without modifying catalog.json.
        serialized = json.dumps(data, ensure_ascii=False, indent=2)
        with tempfile.NamedTemporaryFile(
            dir=self.catalog_path, prefix=".catalog_", suffix=".json", mode="w",
            encoding="utf-8", delete=False
        ) as temporary:
            temporary.write(serialized)
            temp_path = Path(temporary.name)
        try:
            self._assert_writable()
            os.replace(temp_path, self.catalog_path / "catalog.json")
        finally:
            temp_path.unlink(missing_ok=True)
        self._file_sha256 = file_sha256
        self._content_sha256 = content_sha256

    def save(self):
        """Persist draft metadata; finalized catalogs cannot be saved again."""
        self._write_metadata("draft")

    def finalize(self):
        """Validate, persist, and permanently close a draft catalog."""
        self._assert_writable()
        if not self._calls:
            raise ValueError("Cannot finalize an empty catalog")
        self.validate()
        self._write_metadata("finalized")
        self._status = "finalized"

    def new_version(self, new_catalog_id, new_catalog_path):
        """Copy a finalized version to a new, editable catalog directory.

        Existing individual IDs are retained unchanged. New IDs are allocated
        from unused suffixes as additional calls are incorporated.
        """
        if self.status != "finalized" or self._legacy:
            raise RuntimeError("new_version requires a finalized schema-v1 or schema-v2 catalog")
        if new_catalog_id == self.catalog_id:
            raise ValueError("New versions require a distinct catalog_id")
        new_path = Path(new_catalog_path).resolve()
        if new_path.exists():
            raise FileExistsError(f"Destination already exists: {new_path}")
        if new_path.is_relative_to(self.catalog_path):
            raise ValueError("A new version cannot be inside the previous catalog")
        self.validate()
        # Copy all portable assets but omit the previous immutable catalog.json.
        shutil.copytree(
            self.catalog_path, new_path,
            ignore=shutil.ignore_patterns("catalog.json"),
        )
        try:
            updated_source = self.source_catalog
            if updated_source is not None:
                source_path = (
                    self.catalog_path / updated_source["relative_path"]
                ).resolve()
                updated_source["relative_path"] = Path(
                    os.path.relpath(source_path, new_path)
                ).as_posix()
            next_catalog = CallCatalog(
                new_catalog_id, new_path,
                catalog_type=self.catalog_type,
                parent_catalog_id=self.catalog_id,
                source_catalog=updated_source,
                preparation_config=self.preparation_config,
            )
            for identifier, call in self._calls.items():
                cloned = copy.deepcopy(call)
                cloned.audio_path = new_path / call.audio_path.relative_to(self.catalog_path)
                next_catalog._calls[identifier] = cloned
            next_catalog._annotations = {
                key: new_path / path.relative_to(self.catalog_path)
                for key, path in self._annotations.items()
            }
            next_catalog.save()
        except Exception:
            shutil.rmtree(new_path)
            raise
        return next_catalog

    @classmethod
    def load(cls, catalog_path):
        """Read a portable catalog in schema version 0, 1, or 2."""
        catalog_path = Path(catalog_path).resolve()
        with (catalog_path / "catalog.json").open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        version = data.get("schema_version", 0)
        if type(version) is not int or version not in (0, 1, SCHEMA_VERSION):
            raise ValueError(f"Unsupported catalog schema_version: {version}")
        legacy = version == 0
        if not legacy and data.get("status") not in ("draft", "finalized"):
            raise ValueError("Invalid catalog status")
        catalog = cls(
            data["catalog_id"], catalog_path,
            catalog_type="original" if legacy else data["catalog_type"],
            parent_catalog_id=None if legacy else data.get("parent_catalog_id"),
            source_catalog=None if legacy else data.get("source_catalog"),
            preparation_config=None if legacy else data.get("preparation_config"),
            _loading=True,
        )
        catalog._schema_version = version
        catalog._legacy = legacy
        catalog._status = "finalized" if legacy else data["status"]
        for record in data["calls"]:
            audio = _portable_path(catalog_path, record["audio_path"])
            if not audio.is_file():
                raise FileNotFoundError(f"Audio file not found: {audio}")
            intervals = record.get("active_intervals")
            if intervals is not None:
                intervals = [tuple(interval) for interval in intervals]
            identity = record.get("individual_id")
            call = Call(
                call_id=record["call_id"],
                audio_path=audio,
                species=record.get("species"),
                individual_id=identity,
                individual_id_origin=(
                    ("provided" if identity is not None else None)
                    if legacy else record.get("individual_id_origin")
                ),
                source_recording_id=record.get("source_recording_id"),
                active_intervals=intervals,
                provenance=record.get("provenance"),
                metadata=record.get("metadata"),
                _allow_missing_species=legacy,
            )
            if call.call_id in catalog._calls:
                raise ValueError(f"Duplicate call_id: {call.call_id}")
            if not legacy and "individual_id_origin" not in record:
                raise ValueError(f"Missing individual_id_origin for {call.call_id}")
            catalog._calls[call.call_id] = call
        for annotation_id, path in data.get("annotations", {}).items():
            resolved = _portable_path(catalog_path, path)
            if not resolved.is_file():
                raise FileNotFoundError(f"Annotation file not found: {resolved}")
            catalog._annotations[annotation_id] = resolved
        catalog._validate_source_reference()
        if version == SCHEMA_VERSION and catalog.status == "finalized":
            manifest = data.get("file_sha256")
            if (
                not isinstance(manifest, dict)
                or manifest.keys() != catalog._asset_paths().keys()
                or any(
                    not isinstance(digest, str)
                    or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                    for digest in manifest.values()
                )
            ):
                raise ValueError("Invalid file_sha256 manifest for finalized catalog")
            catalog._file_sha256 = manifest
            catalog._content_sha256 = _metadata_digest(data)
        return catalog
