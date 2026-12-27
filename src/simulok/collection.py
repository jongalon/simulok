"""Inspect and select vocalizations in a species/individual directory tree."""

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from unicodedata import normalize
from urllib.parse import quote


def _name_key(name):
    return normalize("NFC", name).casefold()


def _portable_component(name):
    if (
        not name
        or name.endswith((" ", "."))
        or any(ord(char) < 32 or char in '<>:"/\\|?*' for char in name)
        or PureWindowsPath(name).is_reserved()
        or len(name.encode("utf-8")) > 255
    ):
        raise ValueError(f"Nonportable path component: {name!r}")
    return name


def _directories(path):
    directories = sorted(
        (item for item in path.iterdir() if item.is_dir()),
        key=lambda item: (_name_key(item.name), item.name),
    )
    keys = set()
    for item in directories:
        key = _name_key(_portable_component(item.name))
        if key in keys:
            raise ValueError(f"Directory names differ only by case or Unicode form in {path}")
        keys.add(key)
    return directories


def _call_id(species, individual_id, number):
    species_part = quote(species, safe="").replace("~", "%7E")
    individual_part = quote(individual_id, safe="").replace("~", "%7E")
    call_id = f"{species_part}~{individual_part}~{number:03d}"
    _portable_component(call_id + ".wav")
    return call_id


@dataclass(frozen=True)
class CollectionCall:
    """One discovered WAV and its collection identity."""

    call_id: str
    species: str
    individual_id: str
    individual_id_origin: str
    audio_path: Path


@dataclass(frozen=True)
class CallCollection:
    """A collection view containing paths and identities, with no audio samples."""

    path: Path
    _calls: tuple[CollectionCall, ...]

    def list_species(self):
        """Return species labels represented in this view."""
        return tuple(dict.fromkeys(call.species for call in self._calls))

    def list_individuals(self):
        """Return (species, individual ID) pairs represented in this view."""
        return tuple(dict.fromkeys((call.species, call.individual_id) for call in self._calls))

    def list_calls(self):
        """Return the discovered call records in deterministic order."""
        return self._calls

    def select(self, *, species=None, individual_ids=None, call_ids=None):
        """Return a view filtered by species, individuals, and/or call IDs.

        Pass a sequence for each filter. Individual labels can be local strings
        or (species, individual ID) pairs. A local label must be unambiguous
        among the species selected by this call.
        """
        species_set = None
        if species is not None:
            species_set = _selected_values(species, self.list_species(), "species")

        individuals = None
        if individual_ids is not None:
            if isinstance(individual_ids, str):
                raise TypeError("individual_ids must be a sequence of labels or pairs")
            available = self.list_individuals()
            individuals = set()
            for label in individual_ids:
                if isinstance(label, str):
                    matches = [identity for identity in available if identity[1] == label]
                    if not matches:
                        raise ValueError(f"Unknown individual: {label!r}")
                    matches = [
                        identity for identity in matches
                        if species_set is None or identity[0] in species_set
                    ]
                    if len(matches) > 1:
                        raise ValueError(f"Ambiguous individual {label!r}; use (species, individual_id)")
                    individuals.update(matches)
                elif isinstance(label, (tuple, list)) and len(label) == 2 and tuple(label) in available:
                    individuals.add(tuple(label))
                else:
                    raise ValueError(f"Unknown individual: {label!r}")

        ids = None
        if call_ids is not None:
            ids = _selected_values(call_ids, (call.call_id for call in self._calls), "call_ids")

        return CallCollection(self.path, tuple(
            call for call in self._calls
            if (species_set is None or call.species in species_set)
            and (individuals is None or (call.species, call.individual_id) in individuals)
            and (ids is None or call.call_id in ids)
        ))


def _selected_values(values, available, name):
    if isinstance(values, str):
        raise TypeError(f"{name} must be a sequence of strings")
    requested = set(values)
    missing = requested.difference(available)
    if missing:
        raise ValueError(f"Unknown {name}: {', '.join(sorted(map(repr, missing)))}")
    return requested


def load_collection(path):
    """Discover WAV paths under species/individual folders without reading audio."""
    root = Path(path).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)

    calls = []
    for species in _directories(root):
        directories = _directories(species)
        occupied = {_name_key(item.name) for item in directories}
        next_provisional = 1
        for individual in directories:
            generated = _name_key(individual.name) == "unknown"
            wavs = sorted(
                (item for item in individual.iterdir()
                 if item.is_file() and item.suffix.lower() == ".wav"),
                key=lambda item: (_name_key(item.name), item.name),
            )
            if len({_name_key(wav.stem) for wav in wavs}) != len(wavs):
                raise ValueError(f"WAV stems differ only by case or Unicode form in {individual}")
            for number, audio_path in enumerate(wavs, 1):
                if generated:
                    while True:
                        individual_id = f"unknown_{next_provisional:03d}"
                        next_provisional += 1
                        if _name_key(individual_id) not in occupied:
                            occupied.add(_name_key(individual_id))
                            break
                else:
                    individual_id = individual.name
                call_id = _call_id(species.name, individual_id, 1 if generated else number)
                calls.append(CollectionCall(
                    call_id, species.name, individual_id,
                    "generated" if generated else "provided", audio_path,
                ))

    return CallCollection(root, tuple(calls))
