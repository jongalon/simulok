"""Tools for preparing and simulating bioacoustic recordings."""

# This is the working branch's version. Release packaging is handled separately.
__version__ = "0.3.0.dev0"

from simulok.call_catalog import CallCatalog
from simulok.catalog_builder import build_call_catalog
from simulok.collection import load_collection
from simulok.environment import Environment
from simulok.events import Event
from simulok.propagation import PropagationModel
from simulok.recorder import (
    Recorder,
    circular_array,
    linear_array,
    recorders_from_coordinates,
    rectangular_array,
)
from simulok.scenario import Scenario
from simulok.simulation import SimulationConfig, validate_simulation
from simulok.sources import Source
from simulok.simulation_engine import SimulationEngine

__all__ = [
    "CallCatalog",
    "Environment",
    "Event",
    "PropagationModel",
    "Recorder",
    "Scenario",
    "SimulationConfig",
    "SimulationEngine",
    "Source",
    "build_call_catalog",
    "circular_array",
    "linear_array",
    "load_collection",
    "recorders_from_coordinates",
    "rectangular_array",
    "validate_simulation",
]
