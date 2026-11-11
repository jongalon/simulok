
# CallCatalog

`CallCatalog` manages a persistent collection of `Call` objects in Simulok.

It stores selected vocalizations, their metadata, active intervals, and optional external annotation files in a portable directory.

## 1. Responsibilities

- Manage vocalizations with unique `call_id` values.
- Copy WAV files without modifying their contents.
- Preserve `Call` attributes and metadata.
- Save and load catalogs using JSON.
- Store original annotation files without interpreting them.
- Support catalog relocation using relative file references.
- Validate stored audio and annotation files.

`CallCatalog` does not perform audio processing, resampling, normalization, segmentation, or Raven table parsing.

## 2. Directory structure

A saved catalog has the following structure:

```text
my_catalog/
├── catalog.json
├── audio/
│   ├── 000001.wav
│   └── 000002.wav
└── annotations/
    └── 000001.txt
```

The `audio/` and `annotations/` directories are created when files are added.

The `catalog.json` file stores catalog information, relative file paths, and the metadata needed to reconstruct `Call` objects. Audio samples are not stored in JSON.

## 3. Creating a catalog

```python
from simulok.call import Call
from simulok.call_catalog import CallCatalog

catalog = CallCatalog(
    catalog_id="birds_catalog",
    catalog_path="my_catalog",
)

call = Call(
    call_id="call_001",
    audio_path="recordings/bird.wav",
    species="Parus major",
    individual_id="bird_01",
    active_intervals=[(0.2, 0.5)],
)

catalog.add_call(call)
```

The source WAV must exist when `add_call()` is called.

The WAV is copied into the catalog without audio transformations. The original `Call` object is not modified.

## 4. Retrieving vocalizations

```python
call_ids = catalog.list_calls()
stored_call = catalog.get_call("call_001")

audio, sample_rate = stored_call.load_audio()
```

An unknown `call_id` raises `KeyError`.

Duplicate identifiers are rejected with `ValueError`.

## 5. Saving and loading

```python
catalog.save()

loaded_catalog = CallCatalog.load("my_catalog")
loaded_call = loaded_catalog.get_call("call_001")
```

`save()` writes the catalog metadata to `catalog.json`.

`load()` reconstructs `Call` objects using the stored metadata and relative audio paths. Existing WAV files are not copied again.

Active intervals preserve their order and overlap. `None` (missing annotations) remains distinct from `[]` (explicitly empty annotations).

Metadata and provenance values must be JSON-serializable.

## 6. External annotation files

Original Raven annotation tables can be stored without parsing their contents.

```python
catalog.add_annotation(
    "raven_001",
    "annotations_source/original_raven.txt",
)

annotation_path = catalog.get_annotation("raven_001")
```

Multiple calls may refer to the same annotation file through their provenance metadata:

```python
call = Call(
    call_id="call_002",
    audio_path="recordings/bird_2.wav",
    provenance={"annotation_id": "raven_001"},
)
```

The `annotation_id` field in `provenance` is a convention for associating calls with stored annotation files.

`CallCatalog` does not automatically extract intervals from Raven tables or verify the semantic relationship between their contents and individual calls.

## 7. Portability

A saved catalog can be copied to another directory or computer.

```python
import shutil

shutil.copytree("my_catalog", "relocated_catalog")

relocated = CallCatalog.load("relocated_catalog")
```

Audio and annotation paths are reconstructed relative to the new catalog location.

The complete catalog directory must be copied.

## 8. Validation

```python
catalog.validate()
```

Validation checks:

- Existence of registered WAV files.
- Audio integrity and interval boundaries through `Call.validate_audio()`.
- Existence of registered annotation files.

The method returns `None` when validation succeeds and raises an exception when a problem is detected.

Audio validation reads WAV samples into memory.

## 9. Current limitations

- No file hashes or checksums.
- No catalog versioning.
- No database backend or concurrent modification support.
- No automatic Raven table interpretation.
- No automatic audio processing.
- No advanced search or filtering.
- No transactional or atomic saving.

## 10. Testing

Run the catalog tests:

```powershell
python -m pytest tests/test_call_catalog.py -v
```

Run the complete test suite:

```powershell
python -m pytest -q
```
