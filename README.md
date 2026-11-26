# Simulok

**Simulok** is a Python package for generating reproducible synthetic acoustic recordings for scientific research.

## Overview

Simulok aims to provide a modular and configurable framework for preparing acoustic signals and generating synthetic recordings under controlled experimental conditions.

The project is independent of BirdLok.

## Development status

Simulok is currently under active development.

The first development stage focuses on preparing and managing acoustic vocalizations through three components:

- `Call`: Represents an individual selected vocalization.
- `CallCatalog`: Stores and manages a collection of vocalizations and their metadata.
- `CallPreparer`: Prepares audio signals for subsequent simulation stages.

## Installation

Create and activate a Conda environment with Python 3.11:

```bash
conda create --name simulok python=3.11
conda activate simulok
```

From the project root, install Simulok in editable mode:

```bash
python -m pip install -e .
```

## Project structure

- `src/simulok/`: Python package source code.
- `tests/`: Automated tests.
- `notebooks/`: Exploratory notebooks and experiments.

## License

Simulok was developed by **Jonathan Gallego Londoño** at the **Universidad de Antioquia**, which holds the copyright in the project's own software and documentation. If you use Simulok in research, see [CITATION.cff](CITATION.cff) for the recommended citation.

Simulok's source code, original documentation, and notebook code are licensed under the [MIT License](LICENSE). External dependencies retain their own licenses. See the [third-party notices](THIRD_PARTY_NOTICES.md).

Third-party recordings and datasets retain their original licenses. The five Xeno-canto source recordings and the Simulok excerpts and adaptations derived from them are governed by [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). See the [recording attribution and changes](simulok_data/DATA_LICENSES.csv), [notebook media notices](notebooks/README.md), and [historical data notices](HISTORICAL_DATA_NOTICES.md).

Fully artificial datasets released by the Simulok project are offered under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) to the extent that applicable rights exist. A dataset containing material from different sources may have separate terms for each component.

The MIT License does not automatically apply to recordings or datasets generated using Simulok. Users are responsible for ensuring that they have the necessary rights and permissions to use, modify, and distribute their input materials and resulting datasets.
