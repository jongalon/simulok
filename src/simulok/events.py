"""Individual stationary vocalization emissions on a session timeline."""

from dataclasses import dataclass, field

from simulok._validation import finite_real, nonempty_label, position_2d


@dataclass(frozen=True)
class Event:
    """A prepared call emitted at a fixed position and a time in seconds."""

    call_id: str
    position: tuple[float, float]
    start_time_s: float
    event_id: str | None = field(default=None, init=False)

    def __post_init__(self):
        nonempty_label("call_id", self.call_id)
        object.__setattr__(self, "position", position_2d("event position", self.position))
        start = finite_real("start_time_s", self.start_time_s)
        if start < 0:
            raise ValueError("start_time_s must be nonnegative")
        object.__setattr__(self, "start_time_s", start)
