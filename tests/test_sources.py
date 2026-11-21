"""Focused tests for building acoustic source identities."""

import numpy as np
import pytest
import soundfile as sf

from simulok.call import Call
from simulok.call_catalog import CallCatalog
from simulok.sources import build_sources


@pytest.fixture
def prepared_catalog(tmp_path):
    """Create a finalized prepared catalog with repeated individual calls."""
    catalog = CallCatalog(
        "prepared_test",
        tmp_path / "prepared",
        catalog_type="prepared",
        source_catalog={"catalog_id": "original_test", "relative_path": "../original"},
        preparation_config={"sample_rate": 16000},
    )
    entries = [
        ("c03", "owl_12", "Athene noctua"),
        ("c01", "owl_07", "Athene noctua"),
        ("c02", "owl_07", "Athene noctua"),
        ("c04", "tit_01", "Parus major"),
    ]
    for call_id, individual_id, species in entries:
        wav = tmp_path / f"{call_id}.wav"
        sf.write(wav, np.zeros(64, dtype=np.float32), 16000, subtype="FLOAT")
        catalog.add_call(Call(call_id, wav, species=species, individual_id=individual_id))
    catalog.finalize()
    return CallCatalog.load(catalog.catalog_path)


def test_list_individuals_and_all_sources(prepared_catalog):
    expected = {"owl_07": "Athene noctua", "owl_12": "Athene noctua", "tit_01": "Parus major"}
    assert prepared_catalog.list_individuals() == expected
    assert build_sources(prepared_catalog) == {
        identity: {"species": species, "individual_id": identity}
        for identity, species in expected.items()
    }


def test_explicit_selection_and_custom_ids(prepared_catalog):
    result = build_sources(
        prepared_catalog,
        individuals=["owl_12", "owl_07"],
        source_ids={"owl_07": "buho_norte"},
    )
    assert list(result) == ["owl_12", "buho_norte"]
    assert result["buho_norte"] == {"species": "Athene noctua", "individual_id": "owl_07"}
    assert all(set(source) == {"species", "individual_id"} for source in result.values())


def test_ids_are_independent_of_catalog_order_and_new_individuals(prepared_catalog):
    original = build_sources(prepared_catalog, individuals=["owl_07", "owl_12"])
    prepared_catalog._calls = dict(reversed(list(prepared_catalog._calls.items())))
    assert build_sources(prepared_catalog, individuals=["owl_07", "owl_12"]) == original
    # Adding an unrelated individual to the catalog cannot rename existing sources.
    extra = prepared_catalog.get_call("c04")
    extra.call_id = "extra"
    extra.individual_id = "tit_02"
    prepared_catalog._calls["extra"] = extra
    assert build_sources(prepared_catalog, individuals=["owl_07", "owl_12"]) == original


@pytest.mark.parametrize("selection,custom", [
    (["missing"], None),
    (["owl_07", "owl_07"], None),
    ([], None),
    (["owl_07"], {"owl_12": "other"}),
    (["owl_07", "owl_12"], {"owl_07": "owl_12"}),
    (["owl_07"], {"owl_07": "  "}),
])
def test_reject_invalid_selections_and_source_ids(prepared_catalog, selection, custom):
    with pytest.raises(ValueError):
        build_sources(prepared_catalog, individuals=selection, source_ids=custom)


def test_reject_wrong_catalog_state_and_type(tmp_path, prepared_catalog):
    original = CallCatalog("original", tmp_path / "original")
    with pytest.raises(ValueError, match="prepared"):
        build_sources(original)
    draft = prepared_catalog.new_version("draft_prepared", tmp_path / "draft")
    with pytest.raises(ValueError, match="finalized"):
        build_sources(draft)
    with pytest.raises(TypeError):
        build_sources(None)


def test_reject_inconsistent_catalog_identity(prepared_catalog):
    wrong = prepared_catalog.get_call("c02")
    wrong.species = "Parus major"
    prepared_catalog._calls["c02"] = wrong
    with pytest.raises(ValueError, match="multiple species"):
        build_sources(prepared_catalog)
