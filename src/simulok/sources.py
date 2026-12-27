"""Biological sources and their chronological emission schedules."""

from dataclasses import dataclass, field, replace

from simulok._validation import nonempty_label, portable_id
from simulok.events import Event


@dataclass(frozen=True)
class Source:
    """One biological individual with a list of scheduled emissions."""

    source_id: str
    species: str
    individual_id: str
    event_schedule: list[Event] = field(default_factory=list)

    def __post_init__(self):
        portable_id("source_id", self.source_id)
        nonempty_label("species", self.species)
        nonempty_label("individual_id", self.individual_id)

        schedule = list(self.event_schedule)
        if not all(isinstance(event, Event) for event in schedule):
            raise TypeError(f"{self.source_id}: event_schedule must contain Event objects")
        schedule.sort(key=lambda event: event.start_time_s)
        for index, event in enumerate(schedule, 1):
            numbered = replace(event)
            object.__setattr__(numbered, "event_id", _event_id(index))
            schedule[index - 1] = numbered
        object.__setattr__(self, "event_schedule", schedule)


def _event_id(index):
    return f"E{index:03d}"
