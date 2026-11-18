"""Generation of stationary acoustic event designs."""

from numbers import Integral

import numpy as np

from simulok.call_catalog import CallCatalog
from simulok.source_positions import validate_source_positions


def generate_events(
    catalog: CallCatalog,
    source_positions: dict[str, tuple[float, float]],
    call_ids: list[str] | None = None,
    positions_per_call: int | None = None,
    shared_positions: bool = False,
    seed: int | None = None,
) -> list[dict[str, str]]:
    """Generate stationary events from catalog calls and source positions.

    With ``positions_per_call=None``, return the complete factorial design.
    Otherwise sample that many distinct positions per call without replacement.
    If ``shared_positions=True``, all calls use the same sampled subset;
    otherwise each call gets an independently sampled subset.

    Event order follows the supplied call IDs (or catalog order), then the
    source-position dictionary order. Sampled subsets are restored to that
    dictionary order before event IDs are assigned.

    Each call-position pair occurs at most once. Reusing an event design with
    different acoustic simulation conditions is outside this function's scope.
    """
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")
    validate_source_positions(source_positions)

    if call_ids is None:
        selected_calls = catalog.list_calls()
    else:
        if not isinstance(call_ids, list):
            raise TypeError("call_ids must be a list or None")
        selected_calls = call_ids.copy()

    if not selected_calls:
        raise ValueError("At least one call must be selected")

    if any(not isinstance(call_id, str) or not call_id.strip()
           for call_id in selected_calls):
        raise TypeError("Every call_id must be a nonempty string")
    if len(set(selected_calls)) != len(selected_calls):
        raise ValueError("call_ids must not contain duplicates")

    available_calls = set(catalog.list_calls())
    missing = [call_id for call_id in selected_calls if call_id not in available_calls]
    if missing:
        raise ValueError(f"Unknown call_id(s): {', '.join(missing)}")

    if not isinstance(shared_positions, bool):
        raise TypeError("shared_positions must be a boolean")

    position_ids = list(source_positions)
    if positions_per_call is not None:
        if isinstance(positions_per_call, bool) or not isinstance(positions_per_call, Integral):
            raise TypeError("positions_per_call must be a positive integer or None")
        if positions_per_call <= 0 or positions_per_call > len(position_ids):
            raise ValueError("positions_per_call must be between 1 and the number of positions")

    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("seed must be a non-negative integer or None")
        if seed < 0:
            raise ValueError("seed must be non-negative")
        seed = int(seed)

    rng = np.random.default_rng(seed)
    all_indices = list(range(len(position_ids)))

    def choose_indices() -> list[int]:
        if positions_per_call is None:
            return all_indices
        indices = rng.choice(len(position_ids), size=int(positions_per_call), replace=False)
        return sorted(int(index) for index in indices)

    common_indices = choose_indices() if shared_positions else None
    pairs = []
    for call_id in selected_calls:
        indices = common_indices if common_indices is not None else choose_indices()
        pairs.extend((call_id, position_ids[index]) for index in indices)

    width = max(3, len(str(len(pairs))))
    return [
        {"event_id": f"E{index:0{width}d}", "call_id": call_id, "position_id": position_id}
        for index, (call_id, position_id) in enumerate(pairs, start=1)
    ]


def validate_events(
    events: list[dict[str, str]],
    catalog: CallCatalog,
    source_positions: dict[str, tuple[float, float]],
) -> None:
    """Validate stationary events and their catalog and position references.

    Event IDs must be unique. Repeated call-position pairs are allowed for
    manually specified designs. This function does not modify its inputs.
    """
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")
    validate_source_positions(source_positions)

    if not isinstance(events, list):
        raise TypeError("events must be a list")
    if not events:
        raise ValueError("events must not be empty")

    available_calls = set(catalog.list_calls())
    available_positions = set(source_positions)
    seen_event_ids: set[str] = set()
    required_fields = {"event_id", "call_id", "position_id"}

    for index, event in enumerate(events, start=1):
        if not isinstance(event, dict):
            raise TypeError(f"Event {index} must be a dictionary")
        if set(event) != required_fields:
            raise ValueError(
                f"Event {index} must contain exactly: "
                "event_id, call_id, position_id"
            )
        for field in ("event_id", "call_id", "position_id"):
            value = event[field]
            if not isinstance(value, str):
                raise TypeError(f"Event {index}: {field} must be a string")
            if not value.strip():
                raise ValueError(f"Event {index}: {field} must not be empty")

        event_id = event["event_id"]
        if event_id in seen_event_ids:
            raise ValueError(f"Duplicate event_id: {event_id}")
        seen_event_ids.add(event_id)

        if event["call_id"] not in available_calls:
            raise ValueError(f"Event {event_id}: unknown call_id {event['call_id']}")
        if event["position_id"] not in available_positions:
            raise ValueError(
                f"Event {event_id}: unknown position_id {event['position_id']}"
            )
