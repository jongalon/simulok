# Simulok

Simulok is a Python package for generating reproducible, synchronized synthetic acoustic recordings from spatially distributed recorder arrays. It enables researchers to simulate acoustic sources at known positions, configure recorder geometries, and control sound propagation and environmental noise.

Designed primarily for bioacoustic research, Simulok facilitates the generation of datasets with known ground truth for developing, evaluating, and benchmarking acoustic source localization and individual recognition methods.

## Workflow

1. Inspect a collection of WAV files by species and individual and select vocalizations, with optional Raven annotations.
2. Prepare a portable `CallCatalog` with a common sample rate and RMS target.
3. Set up the recorder array and biological emission schedules in a `Scenario`.
4. Choose the output duration, sample rate, encoding, and seed in `SimulationConfig`.
5. Run `SimulationEngine` to produce one continuous synchronized mono recording per recorder and tables of emissions and arrivals.

The model uses stationary sources during each emission, fixed omnidirectional recorders, a 2D layout, capped free-field propagation, and continuous independent white Gaussian ambient noise. The synthetic validation exercises signal preparation, timing, attenuation, overlap, noise, and encoding. It does not measure localization performance with real recordings.

## Installation

Simulok requires Python 3.11 or later. Install version 0.3.0 from [PyPI](https://pypi.org/project/simulok/).

```console
python -m pip install simulok==0.3.0
```

To work from a local checkout, run `python -m pip install -e ".[dev]"` from the repository root.

## Examples and documentation

- Run the [synthetic Quickstart](https://github.com/jongalon/simulok/blob/v0.3.0/docs/QUICKSTART.md) to prepare a catalog and render two synchronized WAVs.
- Consult the [catalog guide](https://github.com/jongalon/simulok/blob/v0.3.0/docs/CALL_CATALOG.md), [scenario guide](https://github.com/jongalon/simulok/blob/v0.3.0/docs/SCENARIO.md), and [simulation guide](https://github.com/jongalon/simulok/blob/v0.3.0/docs/SIMULATION.md).
- Explore the [notebook index](https://github.com/jongalon/simulok/blob/v0.3.0/notebooks/README.md) for the current examples, including [scientific validation](https://github.com/jongalon/simulok/blob/v0.3.0/notebooks/scientific_validation.ipynb), the [local kiwi example](https://github.com/jongalon/simulok/blob/v0.3.0/notebooks/kiwi_seed23_call_catalog.ipynb), and the archive.

## Compatibility with 0.2.0

The release replaces event-by-event export and the original/prepared catalog workflow. The 0.3.0 simulator consumes a prepared catalog and produces one synchronized recording per recorder for the entire session. Saved catalogs, scenarios, and recording indexes from 0.2.0 use the corresponding [0.2.0 release documentation](https://github.com/jongalon/simulok/tree/v0.2.0) and software version.

## Repository layout

- `src/simulok/` — Python package source.
- `tests/` — Automated tests.
- `notebooks/` — Examples and validation experiments.
- `docs/` — Technical references, including [Call](https://github.com/jongalon/simulok/blob/v0.3.0/docs/CALL.md) and [CallCatalog](https://github.com/jongalon/simulok/blob/v0.3.0/docs/CALL_CATALOG.md).
- `simulok_data/` — Local input data and catalogs, alongside the tracked attribution records.
- `outputs/` — Generated experiment and simulation files.

## Versioning and releases

- [GitHub releases](https://github.com/jongalon/simulok/releases)
- [Versioning policy](https://github.com/jongalon/simulok/blob/v0.3.0/VERSIONING.md)
- [Release management guide](https://github.com/jongalon/simulok/blob/v0.3.0/docs/RELEASE_GUIDE.md)
- [Versioning decision matrix](https://github.com/jongalon/simulok/blob/v0.3.0/docs/VERSIONING_MATRIX.md)
- [Changelog](https://github.com/jongalon/simulok/blob/v0.3.0/CHANGELOG.md)

## Report a problem

Open a [GitHub issue](https://github.com/jongalon/simulok/issues) with the Simulok and Python versions, your operating system, and the steps and error message. Use a small synthetic input when possible and remove private paths and restricted recordings.

## Citation

Simulok was developed by **Jonathan Gallego Londoño** at the **Universidad de Antioquia**, which holds the copyright in the project's own software and documentation. Cite the software using [CITATION.cff](https://github.com/jongalon/simulok/blob/v0.3.0/CITATION.cff). For development runs, also record the exact commit and computing environment in your experiment records.

## License

Simulok's source code, original documentation, and notebook code are licensed under the [MIT License](https://github.com/jongalon/simulok/blob/v0.3.0/LICENSE). External dependencies retain their own licenses. See the [third-party notices](https://github.com/jongalon/simulok/blob/v0.3.0/THIRD_PARTY_NOTICES.md).

Third-party recordings and datasets retain their original licenses. The five Xeno-canto source recordings and the Simulok excerpts and adaptations derived from them are governed by [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [recording attribution and changes](https://github.com/jongalon/simulok/blob/v0.3.0/simulok_data/DATA_LICENSES.csv), [notebook media notices](https://github.com/jongalon/simulok/blob/v0.3.0/notebooks/README.md), and [historical data notices](https://github.com/jongalon/simulok/blob/v0.3.0/HISTORICAL_DATA_NOTICES.md).

Fully artificial datasets released by the Simulok project are offered under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the extent that applicable rights exist. A dataset containing material from different sources may have separate terms for each component.

The MIT License does not automatically apply to recordings or datasets generated using Simulok. Users are responsible for ensuring that they have the necessary rights and permissions to use, modify, and distribute their input materials and resulting datasets.
