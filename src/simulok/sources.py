"""Build persistent acoustic source identities from a prepared call catalog."""

from simulok.call_catalog import CallCatalog


def build_sources(
    catalog: CallCatalog,
    individuals: str | list[str] = "all",
    source_ids: dict[str, str] | None = None,
) -> dict[str, dict[str, str]]:
    """Create one source per selected individual without storing audio or calls.

    By default, each source ID equals its catalog individual ID. A mapping in
    ``source_ids`` may override IDs for selected individuals only.
    """
    if not isinstance(catalog, CallCatalog):
        raise TypeError("catalog must be a CallCatalog")
    if catalog.catalog_type != "prepared":
        raise ValueError("catalog must be prepared")
    if catalog.status != "finalized":
        raise ValueError("catalog must be finalized")

    available = catalog.list_individuals()
    if individuals == "all":
        selected = list(available)
    elif isinstance(individuals, list):
        if not individuals:
            raise ValueError("individuals cannot be empty")
        for individual_id in individuals:
            if not isinstance(individual_id, str):
                raise TypeError("individual IDs must be strings")
            if not individual_id.strip():
                raise ValueError("individual IDs cannot be empty")
        if len(individuals) != len(set(individuals)):
            raise ValueError("individuals cannot contain duplicates")
        unknown = set(individuals) - available.keys()
        if unknown:
            raise ValueError(f"Unknown individual ID(s): {', '.join(sorted(unknown))}")
        selected = individuals
    else:
        raise TypeError("individuals must be 'all' or a list of individual IDs")

    if source_ids is None:
        source_ids = {}
    if not isinstance(source_ids, dict):
        raise TypeError("source_ids must be a dictionary or None")

    for individual_id, source_id in source_ids.items():
        if not isinstance(individual_id, str):
            raise TypeError("source_ids keys must be individual ID strings")
        if individual_id not in selected:
            raise ValueError(f"source_ids refers to an unselected individual: {individual_id}")
        if not isinstance(source_id, str):
            raise TypeError("source IDs must be strings")
        if not source_id.strip():
            raise ValueError("source IDs cannot be empty")

    sources: dict[str, dict[str, str]] = {}
    for individual_id in selected:
        source_id = source_ids.get(individual_id, individual_id)
        if source_id in sources:
            raise ValueError(f"Duplicate source_id: {source_id}")
        sources[source_id] = {
            "species": available[individual_id],
            "individual_id": individual_id,
        }
    return sources
