"""Round-trip tests for the GNPS workflow outputs and rebuild_gnps_graphs.

Rebuilding the GNPS graphs from the CSV matrices that `specreboot gnps` saves
must give exactly the graphs the workflow itself wrote. This only holds if the
spectrum labels survive the CSV round trip, so the tests use labels that are
not simply 1..N (as happens after filtering, or with feature IDs).
"""

import argparse
import logging
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from specreboot import rebuild_gnps_graphs
from specreboot.networking.gnps_style import (
    add_rescued_edges_to_gnps_graph,
    add_threshold_edges_to_gnps_graph,
    load_gnps_graph_and_id_map,
)
from specreboot.run_workflow_gnps import build_parser
from specreboot.run_workflow_gnps import run as run_gnps

DATA = Path(__file__).parent / "data"
XYLARIA_MGF = DATA / "test-exp-data-xylaria.mgf"
XYLARIA_GRAPHML = DATA / "test-exp-data-xylaria.graphml"

PREFIX = "rt"
GRAPH_SUFFIXES = ("_gnps_threshold.graphml", "_gnps_plus_rescued.graphml")


def _edges(path: Path) -> dict:
    """Map each undirected edge to its attributes, for order-independent comparison."""
    G = nx.read_graphml(path)
    return {tuple(sorted((str(u), str(v)))): d for u, v, d in G.edges(data=True)}


def _run_rebuild(
    monkeypatch,
    outdir: Path,
    mean_sim_csv: Path,
    edge_sup_csv: Path,
    gnps_graphml: Path,
    extra_args=(),
):
    argv = [
        "rebuild_gnps_graphs",
        "--mean-sim-csv", str(mean_sim_csv),
        "--edge-sup-csv", str(edge_sup_csv),
        "--gnps-graphml", str(gnps_graphml),
        "--outdir", str(outdir),
        "--prefix", PREFIX,
        *extra_args,
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    rebuild_gnps_graphs.main()


def _assert_same_graphs(expected_dir: Path, actual_dir: Path):
    for suffix in GRAPH_SUFFIXES:
        expected = _edges(expected_dir / f"{PREFIX}{suffix}")
        actual = _edges(actual_dir / f"{PREFIX}{suffix}")
        assert actual.keys() == expected.keys(), f"{suffix}: edge sets differ"
        for edge, attrs in expected.items():
            for key in ("weight", "bootstrap_support", "edge_class"):
                if key in attrs:
                    assert actual[edge].get(key) == pytest.approx(attrs[key]), (
                        f"{suffix}: {key} differs on edge {edge}"
                    )


# ----------------------------------------------------------------------
# Synthetic: labels that are not 1..N
# ----------------------------------------------------------------------


@pytest.fixture
def synthetic_case(tmp_path):
    """Matrices labelled like a filtered FBMN run, plus a GNPS graph on those labels."""
    rng = np.random.default_rng(7)
    labels = ["3", "8", "15", "16", "42", "57", "60", "101"]  # gaps, as after filtering
    n = len(labels)

    sim = rng.uniform(0, 1, (n, n))
    sim = (sim + sim.T) / 2
    np.fill_diagonal(sim, 1)
    sup = rng.uniform(0, 1, (n, n))
    sup = (sup + sup.T) / 2
    np.fill_diagonal(sup, 1)
    df_sim = pd.DataFrame(sim, index=labels, columns=labels)
    df_sup = pd.DataFrame(sup, index=labels, columns=labels)

    G = nx.Graph()
    G.add_nodes_from(labels)
    G.add_edge("3", "8", EdgeType="Cosine", weight=0.9)
    gnps_graphml = tmp_path / "gnps.graphml"
    nx.write_graphml(G, gnps_graphml)
    return df_sim, df_sup, gnps_graphml


def _write_like_gnps_workflow(df_sim, df_sup, gnps_graphml, outdir: Path):
    """Save the CSVs and graphs exactly as run_workflow_gnps.run does."""
    from specreboot.run_workflow_gnps import save_matrices

    outdir.mkdir()
    save_matrices(df_sim, df_sup, outdir, PREFIX)
    G, id_map = load_gnps_graph_and_id_map(str(gnps_graphml), df_sim.index, ["id"])
    add_threshold_edges_to_gnps_graph(
        G_gnps=G, df_mean_sim=df_sim, df_support=df_sup, id_map=id_map,
        sim_threshold=0.7, support_threshold=0.5, max_component_size=100,
        output_file=str(outdir / f"{PREFIX}_gnps_threshold.graphml"),
    )  # fmt: skip
    add_rescued_edges_to_gnps_graph(
        G, df_sim, df_sup, id_map,
        sim_core=0.7, support_core=0.5, sim_rescue_min=1e-5, support_rescue=0.5,
        max_component_size=100,
        output_file=str(outdir / f"{PREFIX}_gnps_plus_rescued.graphml"),
    )  # fmt: skip


def test_rebuild_preserves_non_sequential_labels(synthetic_case, tmp_path, monkeypatch):
    df_sim, df_sup, gnps_graphml = synthetic_case
    workflow_dir = tmp_path / "workflow"
    _write_like_gnps_workflow(df_sim, df_sup, gnps_graphml, workflow_dir)

    rebuild_dir = tmp_path / "rebuild"
    _run_rebuild(
        monkeypatch, rebuild_dir,
        workflow_dir / f"{PREFIX}_bootstrap_mean_similarity.csv",
        workflow_dir / f"{PREFIX}_bootstrap_edge_support.csv",
        gnps_graphml,
    )  # fmt: skip

    _assert_same_graphs(workflow_dir, rebuild_dir)


def test_rebuild_accepts_non_numeric_labels(synthetic_case, tmp_path, monkeypatch):
    """Duplicated scans become e.g. '5__1'; the rebuild must not call int() on them."""
    df_sim, df_sup, gnps_graphml = synthetic_case
    new = {"15": "15__1", "16": "15__2"}
    df_sim = df_sim.rename(index=new, columns=new)
    df_sup = df_sup.rename(index=new, columns=new)
    G = nx.read_graphml(gnps_graphml)
    nx.relabel_nodes(G, new, copy=False)
    nx.write_graphml(G, gnps_graphml)

    workflow_dir = tmp_path / "workflow"
    _write_like_gnps_workflow(df_sim, df_sup, gnps_graphml, workflow_dir)

    rebuild_dir = tmp_path / "rebuild"
    _run_rebuild(
        monkeypatch, rebuild_dir,
        workflow_dir / f"{PREFIX}_bootstrap_mean_similarity.csv",
        workflow_dir / f"{PREFIX}_bootstrap_edge_support.csv",
        gnps_graphml,
    )  # fmt: skip

    _assert_same_graphs(workflow_dir, rebuild_dir)


def test_rebuild_reads_legacy_csvs_with_label_map(
    synthetic_case, tmp_path, monkeypatch
):
    """CSVs from older runs have no labels; the label map written next to them restores them."""
    df_sim, df_sup, gnps_graphml = synthetic_case
    workflow_dir = tmp_path / "workflow"
    _write_like_gnps_workflow(df_sim, df_sup, gnps_graphml, workflow_dir)

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    df_sim.to_csv(legacy_dir / "sim.csv", index=False)
    df_sup.to_csv(legacy_dir / "sup.csv", index=False)
    pd.DataFrame({"out_label": df_sim.index}).to_csv(
        legacy_dir / "label_map.csv", index=False
    )

    rebuild_dir = tmp_path / "rebuild"
    _run_rebuild(
        monkeypatch, rebuild_dir, legacy_dir / "sim.csv", legacy_dir / "sup.csv",
        gnps_graphml, extra_args=["--label-map-csv", str(legacy_dir / "label_map.csv")],
    )  # fmt: skip

    _assert_same_graphs(workflow_dir, rebuild_dir)


# ----------------------------------------------------------------------
# Integration: the real gnps workflow on the Xylaria data
# ----------------------------------------------------------------------


def test_gnps_workflow_then_rebuild_xylaria(tmp_path, monkeypatch):
    logging.getLogger("matchms").setLevel(logging.ERROR)
    workflow_dir = tmp_path / "workflow"
    parser = argparse.ArgumentParser()
    build_parser(parser)
    args = parser.parse_args([
        "--mgf", str(XYLARIA_MGF),
        "--gnps-graphml", str(XYLARIA_GRAPHML),
        "--outdir", str(workflow_dir),
        "--prefix", PREFIX,
        "--label-mode", "scan",
        "--B", "5",
        "--n-jobs", "1",
    ])  # fmt: skip
    run_gnps(args)

    rebuild_dir = tmp_path / "rebuild"
    _run_rebuild(
        monkeypatch, rebuild_dir,
        workflow_dir / f"{PREFIX}_bootstrap_mean_similarity.csv",
        workflow_dir / f"{PREFIX}_bootstrap_edge_support.csv",
        XYLARIA_GRAPHML,
    )  # fmt: skip

    _assert_same_graphs(workflow_dir, rebuild_dir)
