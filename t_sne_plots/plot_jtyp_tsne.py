#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create JTYP t-SNE comparison plots using selected genes from our model.

For each JTYP expression matrix, this script reads the model-ranked genes,
subsets the expression matrix to top-N genes, computes cell clusters, and draws
a t-SNE plot colored by the computed cluster label.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


DEFAULT_SAMPLES = ("JTYP_1", "JTYP_2", "JTYP_3", "JTYP_4", "JTYP_engorged")
DEFAULT_GENE_COUNTS = (100, 200, 300, 400, 450)


def _load_runtime_dependencies():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import scanpy as sc
    except ImportError as exc:
        raise ImportError(
            "plot_jtyp_tsne.py requires scanpy, anndata, and matplotlib. "
            "Run it in the same environment used for the model pipeline."
        ) from exc

    return sc, plt


def _parse_gene_counts(raw: str) -> tuple[int, ...]:
    counts = []
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        value = int(item)
        if value <= 0:
            raise argparse.ArgumentTypeError("gene counts must be positive integers")
        counts.append(value)
    if not counts:
        raise argparse.ArgumentTypeError("at least one gene count is required")
    return tuple(counts)


def _read_ranked_genes(results_csv: Path) -> list[str]:
    if not results_csv.exists():
        raise FileNotFoundError(f"Missing model results file: {results_csv}")

    df = pd.read_csv(results_csv)
    if "GeneName" not in df.columns:
        raise ValueError(f"{results_csv} must contain a GeneName column")

    genes = df["GeneName"].dropna().astype(str).tolist()
    if not genes:
        raise ValueError(f"No genes found in {results_csv}")
    return genes


def _prepare_topn_adata(sc, adata, ranked_genes: list[str], n_genes: int):
    top_genes = ranked_genes[:n_genes]
    valid_genes = [gene for gene in top_genes if gene in adata.var_names]
    if len(valid_genes) < 2:
        raise ValueError(f"Only {len(valid_genes)} valid genes found for top{n_genes}")

    adata_top = adata[:, valid_genes].copy()
    if "counts" in adata_top.layers:
        adata_top.X = adata_top.layers["counts"].copy()

    sc.pp.normalize_total(adata_top, target_sum=1e4)
    sc.pp.log1p(adata_top)
    return adata_top, valid_genes


def _cluster_and_tsne(sc, adata_top, n_pcs: int, perplexity: float, resolution: float) -> None:
    n_components = min(n_pcs, adata_top.n_obs - 1, adata_top.n_vars)
    if n_components < 2:
        raise ValueError("Need at least two PCA components for t-SNE plotting")

    sc.tl.pca(adata_top, n_comps=n_components, svd_solver="arpack")
    sc.pp.neighbors(adata_top, n_pcs=n_components)
    sc.tl.leiden(adata_top, resolution=resolution, key_added="cluster")
    sc.tl.tsne(adata_top, n_pcs=n_components, perplexity=perplexity, random_state=42)


def _save_outputs(sc, plt, adata_top, sample_name: str, n_genes: int, valid_genes: list[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_df = pd.DataFrame({
        "cell_barcode": adata_top.obs_names.astype(str),
        "cluster": adata_top.obs["cluster"].astype(str).to_numpy(),
        "tsne_1": adata_top.obsm["X_tsne"][:, 0],
        "tsne_2": adata_top.obsm["X_tsne"][:, 1],
    })
    if "sample" in adata_top.obs.columns:
        cluster_df["sample"] = adata_top.obs["sample"].astype(str).to_numpy()

    cluster_df.to_csv(output_dir / f"top{n_genes}_cell_clusters.csv", index=False)

    with open(output_dir / f"top{n_genes}_genes_used.txt", "w", encoding="utf-8") as f:
        for gene in valid_genes:
            f.write(f"{gene}\n")

    sc.pl.tsne(
        adata_top,
        color="cluster",
        title=f"{sample_name} top{n_genes} selected genes",
        legend_loc="right margin",
        frameon=False,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_dir / f"top{n_genes}_tsne_cluster.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_sample_tsne(
    sample_name: str,
    data_dir: Path,
    results_root: Path,
    output_root: Path,
    gene_counts: Iterable[int] = DEFAULT_GENE_COUNTS,
    n_pcs: int = 30,
    perplexity: float = 30.0,
    resolution: float = 1.0,
) -> None:
    """Create all top-N t-SNE plots for one JTYP sample."""
    sc, plt = _load_runtime_dependencies()

    h5ad_path = data_dir / f"{sample_name}.h5ad"
    results_csv = results_root / sample_name / "results_df.csv"
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Missing expression matrix: {h5ad_path}")

    ranked_genes = _read_ranked_genes(results_csv)
    adata = sc.read_h5ad(h5ad_path)
    sample_output_dir = output_root / sample_name

    for n_genes in gene_counts:
        print(f"Plotting {sample_name} top{n_genes}...")
        adata_top, valid_genes = _prepare_topn_adata(sc, adata, ranked_genes, n_genes)
        _cluster_and_tsne(sc, adata_top, n_pcs=n_pcs, perplexity=perplexity, resolution=resolution)
        _save_outputs(sc, plt, adata_top, sample_name, n_genes, valid_genes, sample_output_dir)


def plot_jtyp_tsne(
    samples: Iterable[str] = DEFAULT_SAMPLES,
    data_dir: Path = PROJECT_ROOT / "data",
    results_root: Path = PROJECT_ROOT / "results" / "JTYP",
    output_root: Path = PROJECT_ROOT / "t_sne_plots" / "JTYP",
    gene_counts: Iterable[int] = DEFAULT_GENE_COUNTS,
    n_pcs: int = 30,
    perplexity: float = 30.0,
    resolution: float = 1.0,
) -> None:
    """Create JTYP t-SNE comparison plots for all requested samples."""
    for sample_name in samples:
        plot_sample_tsne(
            sample_name=sample_name,
            data_dir=data_dir,
            results_root=results_root,
            output_root=output_root,
            gene_counts=gene_counts,
            n_pcs=n_pcs,
            perplexity=perplexity,
            resolution=resolution,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot JTYP t-SNE comparisons using top-N selected genes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--results-root", type=Path, default=PROJECT_ROOT / "results" / "JTYP")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "t_sne_plots" / "JTYP")
    parser.add_argument("--samples", type=str, default=",".join(DEFAULT_SAMPLES))
    parser.add_argument("--gene-counts", type=_parse_gene_counts, default=DEFAULT_GENE_COUNTS)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--resolution", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = tuple(sample.strip() for sample in args.samples.split(",") if sample.strip())
    plot_jtyp_tsne(
        samples=samples,
        data_dir=args.data_dir,
        results_root=args.results_root,
        output_root=args.output_root,
        gene_counts=args.gene_counts,
        n_pcs=args.n_pcs,
        perplexity=args.perplexity,
        resolution=args.resolution,
    )


if __name__ == "__main__":
    main()
