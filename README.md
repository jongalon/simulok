# Simulok

Simulok is a Python package for generating reproducible, synchronized synthetic acoustic recordings from spatially distributed recorder arrays. It enables researchers to simulate acoustic sources at known positions, configure recorder geometries, and control sound propagation and environmental noise.

Designed primarily for bioacoustic research, Simulok facilitates the generation of datasets with known ground truth for developing, evaluating, and benchmarking acoustic source localization and individual recognition methods.

## Development status

Simulok `0.2.0` adds optional denoising during catalog preparation. The project remains under active development.

- Extract vocalizations from audio using Raven selection tables. Use `Call` to represent one vocalization and `CallCatalog` to store a portable collection with metadata and annotations.
- Use `prepare_catalog()` to resample and normalize the vocalizations and save a reusable catalog of mono audio.
- Configure recorder arrays, sources, and stationary events in two-dimensional scenarios. Save scenarios and set propagation or noise overrides for individual events.
- Simulate individual events or full scenarios. Export synchronized floating-point WAV files for each recorder, event metadata as JSON, and a recording index as CSV for a full scenario export.

The current model uses stationary sources and recorders at equal heights, free-field propagation with integer-sample delays, and optional seeded white Gaussian noise. Moving sources, continuous event mixing, and reverberation are outside this release scope. See the [model assumptions and limits](https://github.com/jongalon/simulok/blob/main/docs/QUICKSTART.md#model-assumptions-and-reproducibility).

## Optional denoising

Denoising is disabled by default. When enabled, `prepare_catalog()` processes
audio at its original sample rate before resampling and normalization. The
available methods are stationary soft spectral gating, spectral Wiener filtering,
and power spectral subtraction. The default uses soft spectral gating with a
12 dB maximum attenuation per time-frequency bin. See the
[catalog preparation guide](https://github.com/jongalon/simulok/blob/main/docs/CALL_CATALOG.md#optional-denoising) for
configuration, noise-frame selection, and conditions that skip denoising.

The defaults reflect a compromise measured on synthetic signals. Results depend
on how well the estimated noise profile represents the background. Processing
can attenuate weak harmonics or introduce artifacts such as musical noise.
Performance on real vocalizations and effects on acoustic localization and
individual identification remain unvalidated.

## Installation

Simulok requires Python 3.11 or later. Install it from [PyPI](https://pypi.org/project/simulok/).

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

Follow the [quickstart](https://github.com/jongalon/simulok/blob/main/docs/QUICKSTART.md) to generate a tone, prepare a catalog, and export a complete simulation using Python. It creates its own input audio.

Open the notebooks with the `simulok` environment as the Python kernel. Start with [E01 — Free-field propagation](https://github.com/jongalon/simulok/blob/main/notebooks/E01_free_field_compact.ipynb), which generates a synthetic chirp and runs a clean simulation. Then run [E02 — Ambient noise](https://github.com/jongalon/simulok/blob/main/notebooks/E02_ambient_noise_validation.ipynb), which uses the outputs of E01 as its reference.

For a real-audio workflow, see [audio extraction](https://github.com/jongalon/simulok/blob/main/notebooks/audio_extraction.ipynb), [catalog building](https://github.com/jongalon/simulok/blob/main/notebooks/build_real_call_catalog.ipynb), and [catalog preparation](https://github.com/jongalon/simulok/blob/main/notebooks/build_real_calls_v2.ipynb). These notebooks expect local input audio or catalogs for their re-execution. A fresh clone includes the data attribution records. Input audio, local catalogs, and generated recordings are stored outside Git.

## User guides

- [Vocalizations and catalogs](https://github.com/jongalon/simulok/blob/main/docs/CALL_CATALOG.md) for Raven extraction, audio preparation, portability, and SHA-256 verification.
- [Scenarios and results](https://github.com/jongalon/simulok/blob/main/docs/QUICKSTART.md#read-the-results) for export, interpretation, and adapting the quickstart.

## Repository layout

- `src/simulok/` — Python package source.
- `tests/` — Automated tests.
- `notebooks/` — Examples and validation experiments.
- `docs/` — Technical references, including [Call](https://github.com/jongalon/simulok/blob/main/docs/CALL.md) and [CallCatalog](https://github.com/jongalon/simulok/blob/main/docs/CALL_CATALOG.md).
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
