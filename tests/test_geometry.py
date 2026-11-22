
"""Tests for two-dimensional recorder geometries."""

import math
from typing import cast
import pytest
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from matplotlib.collections import PathCollection

from simulok.geometry import (
    generate_grid,
    validate_geometry,
    plot_geometry,
)



def test_grid_recorder_count():
    geometry = generate_grid(5, 5, 20.0, 20.0)
    assert len(geometry) == 25


def test_grid_coordinates_and_order():
    geometry = generate_grid(2, 3, 20.0, 10.0)

    assert geometry == {
        "R01": (0.0, 0.0),
        "R02": (20.0, 0.0),
        "R03": (40.0, 0.0),
        "R04": (0.0, 10.0),
        "R05": (20.0, 10.0),
        "R06": (40.0, 10.0),
    }


def test_grid_spacing():
    geometry = generate_grid(3, 4, 15.0, 25.0)

    assert geometry["R02"][0] - geometry["R01"][0] == 15.0
    assert geometry["R05"][1] - geometry["R01"][1] == 25.0


def test_grid_deterministic():
    first = generate_grid(5, 5, 20.0, 20.0)
    second = generate_grid(5, 5, 20.0, 20.0)

    assert first == second


def test_grid_single_recorder():
    assert generate_grid(1, 1, 20.0, 20.0) == {
        "R01": (0.0, 0.0)
    }


def test_grid_more_than_99_recorders():
    geometry = generate_grid(10, 10, 1.0, 1.0)

    assert list(geometry)[0] == "R001"
    assert list(geometry)[-1] == "R100"


@pytest.mark.parametrize(
    "rows, cols",
    [(0, 5), (5, -1), (2.5, 5), (True, 5)],
)
def test_invalid_grid_dimensions(rows, cols):
    with pytest.raises((TypeError, ValueError)):
        generate_grid(rows, cols, 20.0, 20.0)


@pytest.mark.parametrize(
    "spacing",
    [0, -10, math.inf, math.nan, "20", True],
)
def test_invalid_grid_spacing(spacing):
    with pytest.raises((TypeError, ValueError)):
        generate_grid(2, 2, spacing, 20.0)


def test_valid_arbitrary_geometry():
    geometry = {
        "A": (-12.5, 8.0),
        "B": (0.0, 0.0),
        "C": (32.0, -4.5),
    }

    assert validate_geometry(geometry) is None


@pytest.mark.parametrize(
    "geometry",
    [
        {},
        {"R01": (0.0,)},
        {"R01": (0.0, 1.0, 2.0)},
        {"R01": (math.nan, 0.0)},
        {"R01": (math.inf, 0.0)},
        {"R01": ("10", 0.0)},
        {"R01": (True, 0.0)},
        {"": (0.0, 0.0)},
        {1: (0.0, 0.0)},
        {"R01": (0.0, 0.0), "R02": (0.0, 0.0)},
    ],
)
def test_invalid_geometry(geometry):
    with pytest.raises((TypeError, ValueError)):
        validate_geometry(geometry)


def test_geometry_must_be_dictionary():
    with pytest.raises(TypeError):
        validate_geometry(
            cast(dict[str, tuple[float, float]], [(0.0, 0.0)])
        )


def test_validation_does_not_modify_geometry():
    geometry = {"A": (0.0, 0.0), "B": (5.0, 10.0)}
    original = geometry.copy()

    validate_geometry(geometry)

    assert geometry == original


def test_plot_regular_grid():
    geometry = generate_grid(5, 5, 20.0, 20.0)

    fig, ax = plot_geometry(geometry)

    try:
        assert fig is not None
        assert ax is not None
        assert len(ax.collections) == 25
        assert len(ax.texts) == 25
        assert ax.get_aspect() == 1.0
        assert ax.get_xlabel() == "X (m)"
        assert ax.get_ylabel() == "Y (m)"
    finally:
        plt.close(fig)


def test_plot_arbitrary_geometry():
    geometry = {
        "A": (-10.0, 5.0),
        "B": (20.0, 15.0),
        "C": (5.0, -10.0),
    }

    fig, ax = plot_geometry(
        geometry,
        title="Custom geometry",
        show_grid=False,
    )

    try:
        assert len(ax.collections) == 3
        assert {text.get_text() for text in ax.texts} == {
            "A", "B", "C"
        }
        assert ax.get_title() == "Custom geometry"
        assert not ax.xaxis.get_gridlines()[0].get_visible()
        assert not ax.yaxis.get_gridlines()[0].get_visible()
    finally:
        plt.close(fig)


def test_plot_invalid_geometry():
    with pytest.raises(ValueError):
        plot_geometry({})


def test_plot_custom_style():
    geometry = generate_grid(2, 2, 20.0, 20.0)

    fig, ax = plot_geometry(
        geometry,
        marker_size=20,
        marker_color="0.65",
        label_fontsize=8,
    )

    try:
        assert len(ax.collections) == 4
        assert all(
            isinstance(collection, PathCollection)
            and collection.get_sizes()[0] == 20
            for collection in ax.collections
        )
        assert all(text.get_fontsize() == 8 for text in ax.texts)
        assert ax.get_xlim()[0] < 0
        assert ax.get_xlim()[1] > 20
    finally:
        plt.close(fig)


def test_plot_sources_inside_array():
    recorders = generate_grid(2, 2, 20, 20)
    sources = {"P001": (3.0, 7.0), "P002": (15.0, 13.0)}
    fig, ax = plot_geometry(recorders, source_positions=sources)
    try:
        assert len(ax.collections) == len(recorders) + len(sources)
        assert {text.get_text() for text in ax.texts} == set(recorders) | {"P1", "P2"}

        legend = ax.get_legend()
        assert legend is not None
        assert {text.get_text() for text in legend.get_texts()} == {"Recorders","Source positions",}
        assert ax.get_aspect() == 1.0
    finally:
        plt.close(fig)


def test_plot_sources_outside_array():
    recorders = generate_grid(2, 2, 20, 20)
    sources = {"P001": (-25.0, 55.0), "P002": (80.0, -30.0)}
    fig, ax = plot_geometry(recorders, source_positions=sources)
    try:
        xmin, xmax = ax.get_xlim()
        ymin, ymax = ax.get_ylim()
        assert xmin < -25 and xmax > 80
        assert ymin < -30 and ymax > 55
    finally:
        plt.close(fig)


def test_plot_source_coincident_with_recorder():
    recorders = {"R01": (0.0, 0.0)}
    sources = {"P001": (0.0, 0.0)}
    fig, ax = plot_geometry(recorders, source_positions=sources)
    try:
        assert len(ax.collections) == 2
    finally:
        plt.close(fig)


def test_plot_sources_invalid_input():
    with pytest.raises((TypeError, ValueError)):
        plot_geometry({"R01": (0.0, 0.0)}, source_positions={"P001": (float("nan"), 0.0)})


def test_plot_sources_empty_rejected():
    with pytest.raises(ValueError):
        plot_geometry({"R01": (0.0, 0.0)}, source_positions={})


def test_plot_none_preserves_recorder_only():
    recorders = generate_grid(2, 2, 20, 20)
    fig, ax = plot_geometry(recorders, source_positions=None)
    try:
        assert len(ax.collections) == 4
        assert len(ax.texts) == 4
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "show_recorder_labels, show_source_labels",
    [
        (True, True),
        (True, False),
        (False, True),
        (False, False),
    ],
)
def test_plot_geometry_label_visibility(
    show_recorder_labels,
    show_source_labels,
):
    recorders = generate_grid(2, 2, 20.0, 20.0)
    sources = {"P001": (5.0, 5.0), "P002": (15.0, 15.0)}

    fig, ax = plot_geometry(
        recorders,
        source_positions=sources,
        show_recorder_labels=show_recorder_labels,
        show_source_labels=show_source_labels,
    )

    try:
        expected_labels = set()

        if show_recorder_labels:
            expected_labels.update(recorders)

        if show_source_labels:
            expected_labels.update({"P1", "P2"})

        actual_labels = {text.get_text() for text in ax.texts}

        assert actual_labels == expected_labels
    finally:
        plt.close(fig)


def test_plot_full_source_labels():
    recorders = generate_grid(2, 2, 20, 20)
    sources = {"P001": (5.0, 5.0)}

    fig, ax = plot_geometry(
        recorders,
        source_positions=sources,
        compact_source_labels=False,
    )

    try:
        labels = {text.get_text() for text in ax.texts}
        assert "P001" in labels
        assert "P1" not in labels
    finally:
        plt.close(fig)