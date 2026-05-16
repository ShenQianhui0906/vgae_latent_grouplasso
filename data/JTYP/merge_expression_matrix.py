#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build JTYP AnnData expression matrices from 10x Genomics sample folders.

Each subfolder under data/JTYP is treated as one independent expression matrix.
This module only reads raw 10x files and optionally writes h5ad files. It does
not run QC, normalization, filtering, HVG selection, or model training.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
from scipy.io import mmread

if TYPE_CHECKING:
    import anndata as ad


ENGORGED_SAMPLES = ("JTYP_1", "JTYP_2", "JTYP_3")


def _require_anndata() -> Any:
    """Import anndata lazily so the module can be inspected without it."""
    try:
        import anndata as ad
    except ImportError as exc:
        raise ImportError(
            "merge_expression_matrix.py requires anndata. Install anndata or "
            "scanpy in the environment used to build JTYP h5ad files."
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


def load_10x_sample(sample_dir: str | Path) -> "ad.AnnData":
    """
    Read one JTYP 10x Genomics sample directory as cells x genes AnnData.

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


def load_jtyp_samples(data_dir: str | Path = "data/JTYP") -> dict[str, "ad.AnnData"]:
    """Read every JTYP 10x subfolder as an independent AnnData object."""
    _require_anndata()
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"JTYP data directory does not exist: {data_dir}")

    sample_dirs = sorted(
        p for p in data_dir.iterdir()
        if p.is_dir() and (p / "matrix.mtx.gz").exists()
    )
    if not sample_dirs:
        raise ValueError(f"No JTYP 10x sample folders found in {data_dir}")

    return {sample_dir.name: load_10x_sample(sample_dir) for sample_dir in sample_dirs}


def merge_jtyp_engorged(data_dir: str | Path = "data/JTYP") -> "ad.AnnData":
    """
    Merge JTYP_1/JTYP_2/JTYP_3 into one cells x genes AnnData matrix.

    The merged object keeps raw counts in X and layers["counts"]. No QC,
    normalization, filtering, or model-specific preprocessing is applied.
    """
    ad = _require_anndata()
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"JTYP data directory does not exist: {data_dir}")

    adatas = []
    for sample_name in ENGORGED_SAMPLES:
        sample_dir = data_dir / sample_name
        if not sample_dir.exists():
            raise FileNotFoundError(f"Missing JTYP engorged sample folder: {sample_dir}")
        adatas.append(load_10x_sample(sample_dir))

    reference_genes = adatas[0].var_names.to_list()
    for sample_name, adata in zip(ENGORGED_SAMPLES[1:], adatas[1:]):
        if adata.var_names.to_list() != reference_genes:
            raise ValueError(f"Gene order mismatch while merging JTYP_engorged at {sample_name}")

    for adata in adatas:
        adata.obs["group"] = "JTYP_engorged"

    merged = ad.concat(
        adatas,
        axis=0,
        join="inner",
        merge="same",
        index_unique=None,
    )
    merged.layers["counts"] = merged.layers["counts"].copy()
    merged.uns["jtyp_group"] = "JTYP_engorged"
    merged.uns["jtyp_samples"] = list(ENGORGED_SAMPLES)
    return merged


def save_sample_h5ad(samples: dict[str, "ad.AnnData"], output_dir: str | Path = "data") -> None:
    """Save JTYP sample AnnData objects as data/<sample>.h5ad files."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for sample_name in sorted(samples):
        adata = samples[sample_name]
        output_path = output_dir / f"{sample_name}.h5ad"
        adata.write_h5ad(output_path)
        print(f"Saved {sample_name}: {adata.n_obs} cells x {adata.n_vars} genes -> {output_path}")


def save_jtyp_engorged_h5ad(adata: "ad.AnnData", output_dir: str | Path = "data") -> None:
    """Save the merged JTYP_engorged AnnData object as data/JTYP_engorged.h5ad."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "JTYP_engorged.h5ad"
    adata.write_h5ad(output_path)
    print(f"Saved JTYP_engorged: {adata.n_obs} cells x {adata.n_vars} genes -> {output_path}")


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    project_data_dir = script_dir.parent
    samples = load_jtyp_samples(script_dir)
    save_sample_h5ad(samples, project_data_dir)
    engorged = merge_jtyp_engorged(script_dir)
    save_jtyp_engorged_h5ad(engorged, project_data_dir)


if __name__ == "__main__":
    main()
