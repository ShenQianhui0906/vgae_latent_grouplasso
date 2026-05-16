#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create JTYP random-gene t-SNE comparison plots.

For each JTYP expression matrix, this script randomly samples N genes from all
genes in that matrix, computes cell clusters, and draws a t-SNE plot colored by
the computed cluster label. The workflow mirrors plot_jtyp_tsne.py so the
random baseline is comparable to the model-selected gene plots.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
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
            "plot_jtyp_ramdom_gene_tsne.py requires scanpy, anndata, matplotlib, "
            "leidenalg, and igraph. Run it in the same environment used for the "
            "model pipeline."
        ) from exc

    return sc, plt


def _parse_gene_counts(raw: str | tuple[int, ...]) -> tuple[int, ...]:
    if isinstance(raw, tuple):
        return raw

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


def _sample_random_genes(all_genes: list[str], n_genes: int, random_seed: int, sample_name: str) -> list[str]:
    if n_genes > len(all_genes):
        raise ValueError(
            f"Cannot sample random{n_genes} for {sample_name}: "
            f"only {len(all_genes)} genes are available"
        )

    # Seed is offset by sample and N so every sample/topN pair is reproducible
    # while still receiving a distinct random draw.
    seed_offset = sum(ord(ch) for ch in sample_name) + n_genes
    rng = np.random.default_rng(random_seed + seed_offset)
    indices = rng.choice(len(all_genes), size=n_genes, replace=False)
    return [all_genes[i] for i in indices]


def _prepare_random_adata(sc, adata, random_genes: list[str]):
    adata_random = adata[:, random_genes].copy()
    if "counts" in adata_random.layers:
        adata_random.X = adata_random.layers["counts"].copy()

    sc.pp.normalize_total(adata_random, target_sum=1e4)
    sc.pp.log1p(adata_random)
    return adata_random


def _cluster_and_tsne(sc, adata_random, n_pcs: int, perplexity: float, resolution: float) -> None:
    n_components = min(n_pcs, adata_random.n_obs - 1, adata_random.n_vars)
    if n_components < 2:
        raise ValueError("Need at least two PCA components for t-SNE plotting")

    sc.tl.pca(adata_random, n_comps=n_components, svd_solver="arpack")
    sc.pp.neighbors(adata_random, n_pcs=n_components)
    sc.tl.leiden(adata_random, resolution=resolution, key_added="cluster")
    sc.tl.tsne(adata_random, n_pcs=n_components, perplexity=perplexity, random_state=42)


def _save_outputs(sc, plt, adata_random, sample_name: str, n_genes: int, random_genes: list[str], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    cluster_df = pd.DataFrame({
        "cell_barcode": adata_random.obs_names.astype(str),
        "cluster": adata_random.obs["cluster"].astype(str).to_numpy(),
        "tsne_1": adata_random.obsm["X_tsne"][:, 0],
        "tsne_2": adata_random.obsm["X_tsne"][:, 1],
    })
    if "sample" in adata_random.obs.columns:
        cluster_df["sample"] = adata_random.obs["sample"].astype(str).to_numpy()

    cluster_df.to_csv(output_dir / f"random{n_genes}_cell_clusters.csv", index=False)

    with open(output_dir / f"random{n_genes}_genes_used.txt", "w", encoding="utf-8") as f:
        for gene in random_genes:
            f.write(f"{gene}\n")

    sc.pl.tsne(
        adata_random,
        color="cluster",
        title=f"{sample_name} random{n_genes} genes",
        legend_loc="right margin",
        frameon=False,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(output_dir / f"random{n_genes}_tsne_cluster.png", dpi=300, bbox_inches="tight")
    plt.close()


def plot_sample_random_tsne(
    sample_name: str,
    data_dir: Path,
    output_root: Path,
    gene_counts: Iterable[int] = DEFAULT_GENE_COUNTS,
    random_seed: int = 42,
    n_pcs: int = 30,
    perplexity: float = 30.0,
    resolution: float = 1.0,
) -> None:
    """Create all random-N t-SNE plots for one JTYP sample."""
    sc, plt = _load_runtime_dependencies()

    h5ad_path = data_dir / f"{sample_name}.h5ad"
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Missing expression matrix: {h5ad_path}")

    adata = sc.read_h5ad(h5ad_path)
    all_genes = adata.var_names.astype(str).tolist()
    sample_output_dir = output_root / sample_name

    for n_genes in gene_counts:
        print(f"Plotting {sample_name} random{n_genes}...")
        random_genes = _sample_random_genes(
            all_genes=all_genes,
            n_genes=n_genes,
            random_seed=random_seed,
            sample_name=sample_name,
        )
        adata_random = _prepare_random_adata(sc, adata, random_genes)
        _cluster_and_tsne(sc, adata_random, n_pcs=n_pcs, perplexity=perplexity, resolution=resolution)
        _save_outputs(sc, plt, adata_random, sample_name, n_genes, random_genes, sample_output_dir)


def plot_jtyp_random_tsne(
    samples: Iterable[str] = DEFAULT_SAMPLES,
    data_dir: Path = PROJECT_ROOT / "data",
    output_root: Path = PROJECT_ROOT / "t_sne_plots" / "JTYP_random",
    gene_counts: Iterable[int] = DEFAULT_GENE_COUNTS,
    random_seed: int = 42,
    n_pcs: int = 30,
    perplexity: float = 30.0,
    resolution: float = 1.0,
) -> None:
    """Create JTYP random-gene t-SNE comparison plots for all requested samples."""
    for sample_name in samples:
        plot_sample_random_tsne(
            sample_name=sample_name,
            data_dir=data_dir,
            output_root=output_root,
            gene_counts=gene_counts,
            random_seed=random_seed,
            n_pcs=n_pcs,
            perplexity=perplexity,
            resolution=resolution,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot JTYP t-SNE comparisons using random genes.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "t_sne_plots" / "JTYP_random")
    parser.add_argument("--samples", type=str, default=",".join(DEFAULT_SAMPLES))
    parser.add_argument("--gene-counts", type=_parse_gene_counts, default=DEFAULT_GENE_COUNTS)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--n-pcs", type=int, default=30)
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--resolution", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    samples = tuple(sample.strip() for sample in args.samples.split(",") if sample.strip())
    plot_jtyp_random_tsne(
        samples=samples,
        data_dir=args.data_dir,
        output_root=args.output_root,
        gene_counts=args.gene_counts,
        random_seed=args.random_seed,
        n_pcs=args.n_pcs,
        perplexity=args.perplexity,
        resolution=args.resolution,
    )


if __name__ == "__main__":
    main()
