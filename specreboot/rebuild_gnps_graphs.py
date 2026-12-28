# rebuild_gnps_graphs.py
import argparse
from pathlib import Path

import pandas as pd

from specreboot.networking.gnps_style import (
    add_rescued_edges_to_gnps_graph,
    add_threshold_edges_to_gnps_graph,
    load_gnps_graph_and_id_map,
)


def read_matrix(csv_path: Path, label_map_csv: Path | None = None) -> pd.DataFrame:
    """Read a square matrix saved by the gnps workflow, with its spectrum labels.

    Current runs store the labels as the first column. CSVs from older runs were
    saved without labels; for those, pass the `<prefix>_label_map.csv` written next
    to them, whose `out_label` column lists the labels in row order.
    """
    # Read everything as strings first so labels such as "007" or "5__1" survive.
    raw = pd.read_csv(csv_path, header=0, index_col=None, dtype=str)
    labelled = raw.shape[1] == raw.shape[0] + 1

    if labelled:
        df = raw.set_index(raw.columns[0])
        df.index.name = None
    else:
        df = raw
        if label_map_csv is None:
            raise ValueError(
                f"{csv_path} has no row labels (it was saved by an older SpecReBoot "
                "version). Pass the matching <prefix>_label_map.csv via --label-map-csv."
            )
        labels = pd.read_csv(label_map_csv, dtype=str)["out_label"].tolist()
        if len(labels) != len(df):
            raise ValueError(
                f"{label_map_csv} lists {len(labels)} labels, "
                f"but {csv_path} has {len(df)} rows."
            )
        df.index = labels
        df.columns = labels

    df = df.astype(float)
    df.index = df.index.astype(str)
    df.columns = df.columns.astype(str)
    if df.index.tolist() != df.columns.tolist():
        raise ValueError(f"{csv_path}: row and column labels do not match.")
    return df


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mean-sim-csv", type=Path, required=True)
    p.add_argument("--edge-sup-csv", type=Path, required=True)
    p.add_argument("--gnps-graphml", type=Path, required=True)
    p.add_argument(
        "--label-map-csv",
        type=Path,
        default=None,
        help="<prefix>_label_map.csv; only needed for CSVs saved by older versions",
    )
    p.add_argument("--outdir", type=Path, default=Path("."))
    p.add_argument("--prefix", default="Res_GNPS")
    p.add_argument("--candidate-node-attrs", nargs="+", default=["id"])
    p.add_argument("--sim-threshold", type=float, default=0.7)
    p.add_argument("--support-threshold", type=float, default=0.5)
    p.add_argument("--sim-rescue-min", type=float, default=1e-5)
    p.add_argument("--max-component-size", type=int, default=100)
    args = p.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)

    df_mean_sim = read_matrix(args.mean_sim_csv, args.label_map_csv)
    df_edge_sup = read_matrix(args.edge_sup_csv, args.label_map_csv)

    print("Index sample:", df_mean_sim.index[:5].tolist())

    gnps_network, id_map = load_gnps_graph_and_id_map(
        str(args.gnps_graphml),
        df_mean_sim.index,
        candidate_node_attrs=args.candidate_node_attrs,
    )

    if not id_map:
        raise ValueError(
            "Could not map bootstrap IDs to GNPS nodes. "
            "Try a different --candidate-node-attrs value."
        )

    print(f"Mapped {len(id_map)} bootstrap IDs to GNPS nodes.")

    add_threshold_edges_to_gnps_graph(
        G_gnps=gnps_network,
        df_mean_sim=df_mean_sim,
        df_support=df_edge_sup,
        id_map=id_map,
        sim_threshold=args.sim_threshold,
        support_threshold=args.support_threshold,
        max_component_size=args.max_component_size,
        output_file=str(args.outdir / f"{args.prefix}_gnps_threshold.graphml"),
    )

    add_rescued_edges_to_gnps_graph(
        gnps_network,
        df_mean_sim,
        df_edge_sup,
        id_map,
        sim_core=args.sim_threshold,
        support_core=args.support_threshold,
        sim_rescue_min=args.sim_rescue_min,
        support_rescue=args.support_threshold,
        max_component_size=args.max_component_size,
        output_file=str(args.outdir / f"{args.prefix}_gnps_plus_rescued.graphml"),
    )

    print("Done.")


if __name__ == "__main__":
    main()
