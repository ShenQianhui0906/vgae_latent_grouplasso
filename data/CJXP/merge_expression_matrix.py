#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Merge CJXP 10x Genomics expression matrices by sample prefix.

This module only reads raw 10x folders, groups samples by prefix, merges cells
within each group, and optionally writes the merged AnnData objects to h5ad.
It intentionally does not run QC, normalization, filtering, HVG selection, or
model training.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from scipy.io import mmread

if TYPE_CHECKING:
    import anndata as ad


GROUP_ORDER = ("CJL", "CJRP", "CJYP", "CJCP")


def _require_anndata() -> Any:
    """Import anndata lazily so this file can still be inspected without it."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            "merge_expression_matrix.py requires anndata. Install anndata or "
            "scanpy in the environment used to build CJXP h5ad files."
        ) from exc
    return ad


def _read_features(features_path: Path) -> pd.DataFrame:
    features = pd.read_csv(features_path, sep="\t", header=None, compression="gzip")
    if features.shape[1] < 2:
        raise ValueError(f"{features_path} must contain at least gene_id and gene_name columns")

    var = pd.DataFrame(index=features.iloc[:, 1].astype(str).to_numpy())
    var.index.name = "gene_name"
    var["gene_id"] = features.iloc[:, 0].astype(str).to_numpy()
    if features.shape[1] > 2:
        var["feature_type"] = features.iloc[:, 2].astype(str).to_numpy()
    return var


def _read_barcodes(barcodes_path: Path, sample_name: str) -> pd.DataFrame:
    barcodes = pd.read_csv(barcodes_path, sep="\t", header=None, compression="gzip")
    raw_barcodes = barcodes.iloc[:, 0].astype(str).to_numpy()
    obs_names = [f"{sample_name}:{barcode}" for barcode in raw_barcodes]

    obs = pd.DataFrame(index=obs_names)
    obs.index.name = "cell_barcode"
    obs["sample"] = sample_name
    obs["barcode"] = raw_barcodes
    return obs


def _group_for_sample(sample_name: str) -> str | None:
    if sample_name.startswith("CJL_"):
        return "CJL"
    if sample_name.startswith("CJRP_"):
        return "CJRP"
    if sample_name.startswith("CJYP_"):
        return "CJYP"
    if sample_name.startswith("CJCP"):
        return "CJCP"
    return None


def load_10x_sample(sample_dir: str | Path) -> "ad.AnnData":
    """
    Read one CJXP 10x Genomics sample directory as cells x genes AnnData.

    Expected files are matrix.mtx.gz, features.tsv.gz, and barcodes.tsv.gz.
    The raw count matrix is kept unchanged in both X and layers["counts"].
    """
    ad = _require_anndata()
    sample_dir = Path(sample_dir)
    sample_name = sample_dir.name

    matrix_path = sample_dir / "matrix.mtx.gz"
    features_path = sample_dir / "features.tsv.gz"
    barcodes_path = sample_dir / "barcodes.tsv.gz"
    missing = [p.name for p in (matrix_path, features_path, barcodes_path) if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{sample_dir} is missing required 10x file(s): {', '.join(missing)}")

    var = _read_features(features_path)
    obs = _read_barcodes(barcodes_path, sample_name)

    # 10x mtx is genes x cells; the model expects cells x genes.
    x_counts = mmread(matrix_path).T.tocsr()
    if x_counts.shape != (len(obs), len(var)):
        raise ValueError(
            f"{sample_dir} matrix shape mismatch: got {x_counts.shape}, "
            f"expected {(len(obs), len(var))} after transpose"
        )

    adata = ad.AnnData(X=x_counts.copy(), obs=obs, var=var)
    adata.layers["counts"] = x_counts.copy()
    return adata


def merge_cjxp_groups(data_dir: str | Path = "data/CJXP") -> dict[str, "ad.AnnData"]:
    """
    Read all CJXP 10x sample folders and merge them into CJL/CJRP/CJYP/CJCP groups.
    """
    ad = _require_anndata()
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"CJXP data directory does not exist: {data_dir}")

    grouped_samples: dict[str, list[Path]] = {group: [] for group in GROUP_ORDER}
    for sample_dir in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        group = _group_for_sample(sample_dir.name)
        if group is not None:
            grouped_samples[group].append(sample_dir)

    missing_groups = [group for group, sample_dirs in grouped_samples.items() if not sample_dirs]
    if missing_groups:
        raise ValueError(f"No sample folders found for CJXP group(s): {', '.join(missing_groups)}")

    merged: dict[str, "ad.AnnData"] = {}
    for group in GROUP_ORDER:
        adatas = [load_10x_sample(sample_dir) for sample_dir in grouped_samples[group]]
        reference_genes = adatas[0].var_names.to_list()
        for adata in adatas[1:]:
            if adata.var_names.to_list() != reference_genes:
                raise ValueError(f"Gene order mismatch while merging group {group}")

        for adata in adatas:
            adata.obs["group"] = group

        merged_adata = ad.concat(
            adatas,
            axis=0,
            join="inner",
            merge="same",
            index_unique=None,
        )
        merged_adata.layers["counts"] = merged_adata.layers["counts"].copy()
        merged_adata.uns["cjxp_group"] = group
        merged_adata.uns["cjxp_samples"] = [sample_dir.name for sample_dir in grouped_samples[group]]
        merged[group] = merged_adata

    return merged


def save_grouped_h5ad(grouped: dict[str, "ad.AnnData"], output_dir: str | Path = "data") -> None:
    """Save grouped CJXP AnnData objects as data/CJXP_<group>.h5ad files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for group in GROUP_ORDER:
        if group not in grouped:
            raise KeyError(f"Missing merged AnnData for group {group}")
        output_path = output_dir / f"CJXP_{group}.h5ad"
        grouped[group].write_h5ad(output_path)
        print(f"Saved {group}: {grouped[group].n_obs} cells x {grouped[group].n_vars} genes -> {output_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_data_dir = script_dir.parent
    grouped = merge_cjxp_groups(script_dir)
    save_grouped_h5ad(grouped, project_data_dir)


if __name__ == "__main__":
    main()
