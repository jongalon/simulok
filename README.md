# Simulok

Simulok is a Python package for generating reproducible, synchronized synthetic acoustic recordings from spatially distributed recorder arrays. It enables researchers to simulate acoustic sources at known positions, configure recorder geometries, and control sound propagation and environmental noise.

Designed primarily for bioacoustic research, Simulok facilitates the generation of datasets with known ground truth for developing, evaluating, and benchmarking acoustic source localization and individual recognition methods.

## Development status

The 0.3.0 development branch currently supports inspecting a species/individual collection, selecting vocalizations, and building a portable prepared catalog. The catalog workflow supports Raven annotations, optional native-rate spectral denoising, resampling, trimming, and RMS normalization. It also supports constructing and validating recorder arrays, biological schedules, and session output settings.

Use the [0.2.0 release documentation](https://github.com/jongalon/simulok/tree/v0.2.0) for the published event-based simulation workflow.

## Installation

Simulok requires Python 3.11 or later. Install the published release from [PyPI](https://pypi.org/project/simulok/).

```bash
python -m pip install simulok
```

For reproducibility, install a specific version.

```bash
python -m pip install simulok==0.2.0
```

Check the installation and the installed version with the following command.

```bash
python -c "import simulok; from importlib.metadata import version; print(version('simulok'))"
```

### Installation from source

For development, clone the repository and install Simulok in editable mode. The commands below use Git and Conda.

```bash
git clone https://github.com/jongalon/simulok.git
cd simulok
conda create --name simulok python=3.11
conda activate simulok
python -m pip install -e .
```

The editable installation lets you import Simulok from the Conda environment while working on the checkout.

For the test runner and notebook kernel support, install the `dev` extra from the checkout root.

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

## Run an example

Follow the [quickstart](docs/QUICKSTART.md) or open the [collection and catalog notebook](notebooks/collection_and_call_catalog.ipynb) with the `simulok` kernel. The notebook uses small synthetic inputs and demonstrates selecting calls, preparing audio, and reloading the relocated catalog.

For an example with real recordings and Raven tables, see the [kiwi catalog notebook](notebooks/kiwi_seed23_call_catalog.ipynb). Set its input path to your local copy of the collection.

See the [catalog guide](docs/CALL_CATALOG.md) for the collection layout, Raven pairing, and preparation settings.

For session setup, use the [scenario guide](docs/SCENARIO.md) or the [scenario notebook](notebooks/scenario_and_simulation_config.ipynb).

To render and inspect a continuous session, use the [simulation guide](docs/SIMULATION.md) or the [session notebook](notebooks/continuous_session.ipynb).

## Repository layout

- `src/simulok/` — Python package source.
- `tests/` — Automated tests.
- `notebooks/` — Examples and validation experiments.
- `docs/` — Technical references, including [Call](docs/CALL.md) and [CallCatalog](docs/CALL_CATALOG.md).
- `simulok_data/` — Local input data and catalogs, alongside the tracked attribution records.
- `outputs/` — Generated experiment and simulation files.

## Versioning and releases

- [GitHub releases](https://github.com/jongalon/simulok/releases)
- [Versioning policy](https://github.com/jongalon/simulok/blob/main/VERSIONING.md)
- [Release management guide](https://github.com/jongalon/simulok/blob/main/docs/RELEASE_GUIDE.md)
- [Versioning decision matrix](https://github.com/jongalon/simulok/blob/main/docs/VERSIONING_MATRIX.md)
- [Changelog](https://github.com/jongalon/simulok/blob/main/CHANGELOG.md)

## Report a problem

Open a [GitHub issue](https://github.com/jongalon/simulok/issues) with the Simulok and Python versions, your operating system, and the steps and error message. Use a small synthetic input when possible and remove private paths and restricted recordings.

## Citation

Simulok was developed by **Jonathan Gallego Londoño** at the **Universidad de Antioquia**, which holds the copyright in the project's own software and documentation. Cite the software using [CITATION.cff](https://github.com/jongalon/simulok/blob/main/CITATION.cff). For development runs, also record the exact commit and computing environment in your experiment records.

## License

Simulok's source code, original documentation, and notebook code are licensed under the [MIT License](https://github.com/jongalon/simulok/blob/main/LICENSE). External dependencies retain their own licenses. See the [third-party notices](https://github.com/jongalon/simulok/blob/main/THIRD_PARTY_NOTICES.md).

Third-party recordings and datasets retain their original licenses. The five Xeno-canto source recordings and the Simulok excerpts and adaptations derived from them are governed by [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [recording attribution and changes](https://github.com/jongalon/simulok/blob/main/simulok_data/DATA_LICENSES.csv), [notebook media notices](https://github.com/jongalon/simulok/blob/main/notebooks/README.md), and [historical data notices](https://github.com/jongalon/simulok/blob/main/HISTORICAL_DATA_NOTICES.md).

Fully artificial datasets released by the Simulok project are offered under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the extent that applicable rights exist. A dataset containing material from different sources may have separate terms for each component.

The MIT License does not automatically apply to recordings or datasets generated using Simulok. Users are responsible for ensuring that they have the necessary rights and permissions to use, modify, and distribute their input materials and resulting datasets.
