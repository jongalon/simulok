"""Physical and biological conditions for one acoustic session."""

from dataclasses import dataclass, field

from simulok._validation import integer_at_least
from simulok.collection import _name_key
from simulok.environment import Environment
from simulok.propagation import PropagationModel
from simulok.recorder import Recorder, _assign_recorder_ids
from simulok.sources import Source


def _check_sources(sources):
    ids = set()
    identities = set()
    for source in sources:
        if not isinstance(source, Source):
            raise TypeError("sources must contain Source objects")
        key = _name_key(source.source_id)
        if key in ids:
            raise ValueError(f"Duplicate source_id: {source.source_id!r}")
        ids.add(key)
        identity = (source.species, source.individual_id)
        if identity in identities:
            raise ValueError(f"Duplicate biological identity: {identity!r}")
        identities.add(identity)


@dataclass(frozen=True)
class Scenario:
    """A recorder array and biological activity in a shared environment."""

    recorders: list[Recorder]
    sources: list[Source] = field(default_factory=list)
    environment: Environment = field(default_factory=Environment)
    propagation_model: PropagationModel = field(default_factory=PropagationModel)
    seed: int = 42

    def __post_init__(self):
        if not isinstance(self.environment, Environment):
            raise TypeError("environment must be an Environment")
        if not isinstance(self.propagation_model, PropagationModel):
            raise TypeError("propagation_model must be a PropagationModel")
        sources = list(self.sources)
        _check_sources(sources)
        object.__setattr__(self, "recorders", _assign_recorder_ids(self.recorders))
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "seed", integer_at_least("scenario seed", self.seed, 0))
