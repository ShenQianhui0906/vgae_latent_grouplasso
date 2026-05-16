#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Run vgae_bigclam_gemini.py on JTYP AnnData files.

Default inputs:
  data/JTYP_engorged.h5ad
  data/JTYP_4.h5ad

Default outputs:
  results/JTYP/<sample>/
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


JTYP_SAMPLES = ("JTYP_engorged", "JTYP_4")


def _load_runtime_dependencies() -> tuple[Any, Any]:
    try:
        import scanpy as sc
    except ImportError as exc:
        raise ImportError("run_on_jtyp.py requires scanpy to read h5ad files.") from exc

    try:
        from vgae_bigclam_gemini import run_pipeline
    except ImportError as exc:
        raise ImportError("Failed to import run_pipeline from vgae_bigclam_gemini.py.") from exc

    return sc, run_pipeline


def _write_outputs(result: dict[str, Any], output_dir: Path, sample_name: str, elapsed: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    selected_genes = result["selected_genes"]
    results_df = result["results_df"]

    results_df.to_csv(output_dir / "results_df.csv", index=False)
    with open(output_dir / "selected_genes.txt", "w", encoding="utf-8") as f:
        for gene in selected_genes:
            f.write(f"{gene}\n")

    summary = {
        "sample": sample_name,
        "elapsed_seconds": round(elapsed, 2),
        "n_selected_genes": len(selected_genes),
        "top_genes_preview": selected_genes[:20],
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def run_jtyp(input_dir: Path, output_root: Path, n_final_genes: int, verbose: bool) -> None:
    sc, run_pipeline = _load_runtime_dependencies()

    output_root.mkdir(parents=True, exist_ok=True)
    for sample_name in JTYP_SAMPLES:
        h5ad_path = input_dir / f"{sample_name}.h5ad"
        if not h5ad_path.exists():
            raise FileNotFoundError(f"Missing JTYP input file: {h5ad_path}")

        output_dir = output_root / sample_name
        print("=" * 70)
        print(f"Running {sample_name}: {h5ad_path}")
        print(f"Output: {output_dir}")
        print("=" * 70)

        adata = sc.read_h5ad(h5ad_path)
        start = time.time()
        result = run_pipeline(adata, n_final_genes=n_final_genes, verbose=verbose)
        elapsed = time.time() - start

        _write_outputs(result, output_dir, sample_name, elapsed)
        print(f"Finished {sample_name} in {elapsed:.2f}s")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run vgae_bigclam_gemini.py on JTYP h5ad files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "results" / "JTYP")
    parser.add_argument("--n-final-genes", type=int, default=450)
    parser.add_argument("--quiet", action="store_true", help="Pass verbose=False to the model pipeline.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_jtyp(
        input_dir=args.input_dir,
        output_root=args.output_root,
        n_final_genes=args.n_final_genes,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
