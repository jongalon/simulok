"""Generation and validation of stationary acoustic event designs."""

from numbers import Integral

from simulok.call_catalog import CallCatalog
from simulok.source_positions import validate_source_positions


def _source_index(
    catalog: CallCatalog,
    sources: dict[str, dict[str, str]],
) -> dict[str, str]:
    """Validate source identities and map each individual to one source ID."""
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")
    if not isinstance(sources, dict):
        raise TypeError("sources must be a dictionary")
    if not sources:
        raise ValueError("sources must not be empty")

    individuals = catalog.list_individuals()
    by_individual: dict[str, str] = {}
    for source_id, source in sources.items():
        if not isinstance(source_id, str):
            raise TypeError("source IDs must be strings")
        if not source_id.strip():
            raise ValueError("source IDs must not be empty")
        if not isinstance(source, dict):
            raise TypeError(f"Source {source_id}: definition must be a dictionary")
        for field in ("species", "individual_id"):
            if field not in source:
                raise ValueError(f"Source {source_id}: missing {field}")
            if not isinstance(source[field], str):
                raise TypeError(f"Source {source_id}: {field} must be a string")
            if not source[field].strip():
                raise ValueError(f"Source {source_id}: {field} must not be empty")

        individual_id = source["individual_id"]
        if individual_id not in individuals:
            raise ValueError(
                f"Source {source_id}: unknown individual_id {individual_id}"
            )
        if source["species"] != individuals[individual_id]:
            raise ValueError(
                f"Source {source_id}: species does not match individual_id "
                f"{individual_id} in catalog"
            )
        if individual_id in by_individual:
            raise ValueError(
                f"Individual {individual_id} is assigned to multiple sources: "
                f"{by_individual[individual_id]}, {source_id}"
            )
        by_individual[individual_id] = source_id
    return by_individual


def _select_ids(
    selected: list[str] | None,
    available: list[str],
    field: str,
) -> list[str]:
    """Preserve selection order while rejecting unknown or repeated IDs."""
    if selected is None:
        return available
    if not isinstance(selected, list):
        raise TypeError(f"{field} must be a list or None")
    if not selected:
        raise ValueError(f"{field} must not be empty")
    for item in selected:
        if not isinstance(item, str):
            raise TypeError(f"Every {field} entry must be a string")
        if not item.strip():
            raise ValueError(f"Every {field} entry must be nonempty")
    if len(selected) != len(set(selected)):
        raise ValueError(f"{field} must not contain duplicates")
    unknown = [item for item in selected if item not in available]
    if unknown:
        raise ValueError(f"Unknown {field}: {', '.join(unknown)}")
    return selected.copy()


def generate_events(
    catalog: CallCatalog,
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
    call_ids: list[str] | None = None,
    position_ids: list[str] | None = None,
    repetitions: int = 1,
) -> list[dict[str, str]]:
    """Generate all selected call-position combinations with source identities.

    By default, select every call whose individual has a source and every
    position. Explicit call selections must belong to a selected source.
    Order is call, then position, then repetition; input order is preserved.
    Repetitions add events but do not introduce acoustic variation.
    """
    by_individual = _source_index(catalog, sources)
    validate_source_positions(positions)

    if isinstance(repetitions, bool) or not isinstance(repetitions, Integral):
        raise TypeError("repetitions must be a positive integer")
    if repetitions <= 0:
        raise ValueError("repetitions must be a positive integer")

    available_calls = catalog.list_calls()
    if call_ids is None:
        selected_calls = [
            call_id for call_id in available_calls
            if catalog.get_call(call_id).individual_id in by_individual
        ]
    else:
        selected_calls = _select_ids(call_ids, available_calls, "call_ids")
    if not selected_calls:
        raise ValueError("No calls belong to the selected sources")

    selected_positions = _select_ids(position_ids, list(positions), "position_ids")
    assignments: list[tuple[str, str]] = []
    for call_id in selected_calls:
        call = catalog.get_call(call_id)
        source_id = by_individual.get(call.individual_id)
        if source_id is None:
            raise ValueError(
                f"Call {call_id}: individual_id {call.individual_id} "
                "has no selected source"
            )
        if call.species != sources[source_id]["species"]:
            raise ValueError(
                f"Call {call_id}: species does not match source {source_id}"
            )
        assignments.append((source_id, call_id))

    event_count = len(assignments) * len(selected_positions) * int(repetitions)
    width = max(3, len(str(event_count)))
    events: list[dict[str, str]] = []
    for source_id, call_id in assignments:
        for position_id in selected_positions:
            for _ in range(int(repetitions)):
                events.append({
                    "event_id": f"E{len(events) + 1:0{width}d}",
                    "source_id": source_id,
                    "call_id": call_id,
                    "position_id": position_id,
                })
    return events


def validate_events(
    events: list[dict[str, str]],
    catalog: CallCatalog,
    sources: dict[str, dict[str, str]],
    positions: dict[str, tuple[float, float]],
) -> None:
    """Validate manual or generated events without changing input data.

    Events need not form a factorial design. Repeated source-call-position
    combinations are valid if the event IDs are distinct.
    """
    _source_index(catalog, sources)
    validate_source_positions(positions)

    if not isinstance(events, list):
        raise TypeError("events must be a list")
    if not events:
        raise ValueError("events must not be empty")

    available_calls = set(catalog.list_calls())
    seen_event_ids: set[str] = set()
    required_fields = {"event_id", "source_id", "call_id", "position_id"}
    for index, event in enumerate(events, 1):
        if not isinstance(event, dict):
            raise TypeError(f"Event {index} must be a dictionary")
        if set(event) != required_fields:
            raise ValueError(
                f"Event {index} must contain exactly: "
                "event_id, source_id, call_id, position_id"
            )
        for field in ("event_id", "source_id", "call_id", "position_id"):
            value = event[field]
            if not isinstance(value, str):
                raise TypeError(f"Event {index}: {field} must be a string")
            if not value.strip():
                raise ValueError(f"Event {index}: {field} must not be empty")

        event_id = event["event_id"]
        if event_id in seen_event_ids:
            raise ValueError(f"Duplicate event_id: {event_id}")
        seen_event_ids.add(event_id)

        source_id = event["source_id"]
        call_id = event["call_id"]
        position_id = event["position_id"]
        if source_id not in sources:
            raise ValueError(f"Event {event_id}: unknown source_id {source_id}")
        if call_id not in available_calls:
            raise ValueError(f"Event {event_id}: unknown call_id {call_id}")
        if position_id not in positions:
            raise ValueError(f"Event {event_id}: unknown position_id {position_id}")

        call = catalog.get_call(call_id)
        source = sources[source_id]
        if (
            source["individual_id"] != call.individual_id
            or source["species"] != call.species
        ):
            raise ValueError(
                f"Event {event_id}: source {source_id} does not match "
                f"call {call_id} (species/individual_id)"
            )
