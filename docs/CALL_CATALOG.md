
# CallCatalog

`CallCatalog` manages a persistent collection of `Call` objects in Simulok.

It stores selected vocalizations, their metadata, active intervals, and optional external annotation files in a portable directory.

## 1. Responsibilities

- Manage vocalizations with unique `call_id` values.
- Copy mono WAV files as stored and select the first channel from multichannel inputs.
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

A mono WAV is copied byte for byte. For multichannel input, the catalog stores the first channel as a mono WAV. The original `Call` object remains unchanged.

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

`save()` persists a draft. After adding the audio and annotations, use `finalize()` to validate and close the catalog. Finalizing a schema-2 catalog records its file hashes. Use `new_version()` to create an editable copy of a finalized schema-1 or schema-2 catalog under a new ID.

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
catalog.finalize()
catalog.validate()
```

For an existing finalized catalog, load it with `CallCatalog.load()` and call `validate()` directly.

Validation checks the stored files, the audio format and active intervals, and the file hashes recorded for a finalized schema-2 catalog. It returns `None` on success. A checksum mismatch raises `ValueError` with the affected relative path, leaving the expected digest intact.

## 9. Catalog and scenario integrity

Finalized catalog schema `2` records a `file_sha256` map in `catalog.json`. Keys are catalog-relative WAV and annotation paths. Each digest covers the exact bytes stored in that catalog. For example, the digest of a mono file produced during catalog ingestion covers that mono file. Prepared catalogs keep their own digests and can validate and run independently of their original catalog.

Scenario schema `3` adds `sha256` to the prepared catalog reference. It covers the parsed `catalog.json` serialized as UTF-8 with sorted object keys, compact separators, and unescaped Unicode. JSON whitespace and object key order do not affect this digest. Changes to metadata, asset paths or expected hashes do. Scenario loading and simulation startup check the referenced catalog and its files. Keep the catalog unchanged during a run. Verification adds a sequential read of the stored assets once per scenario execution.

Legacy catalog schemas `0` and `1` remain readable. They lack file hashes. Scenario schema `2` remains readable and stores a catalog ID and a relative path. Building and saving a scenario from a legacy prepared catalog uses schema `2`. To adopt checksums, create and finalize a new catalog version from schema `1` or rebuild a schema-`0` catalog from its inputs. Then build a new scenario against the new prepared catalog. Readers that predate the new schemas need an updated Simulok checkout to load them. Preserve existing files for comparison when a verification fails.

SHA-256 verifies bytes against an expected digest. Comparing waveform samples and establishing the authenticity of their source are separate tasks.

## 10. Testing

Run the catalog tests:

```powershell
python -m pytest tests/test_call_catalog.py -v
```

Run the complete test suite:

```powershell
python -m pytest -q
```
