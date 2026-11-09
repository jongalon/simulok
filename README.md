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

To be determined.
