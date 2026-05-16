# VGAE Latent Group Lasso

Code for running a VGAE + BigCLAM + latent group lasso gene-selection pipeline
on CJXP and JTYP single-cell expression matrices.

## Main Files

- `vgae_bigclam_gemini.py`: core model and gene-selection pipeline.
- `run_with_our_model/run_on_cjxp.py`: run the model on CJXP grouped h5ad files.
- `run_with_our_model/run_on_jtyp.py`: run the model on JTYP h5ad files.
- `data/CJXP/merge_expression_matrix.py`: build CJXP grouped expression matrices.
- `data/JTYP/merge_expression_matrix.py`: build JTYP expression matrices, including `JTYP_engorged`.
- `t_sne_plots/plot_jtyp_tsne.py`: t-SNE plots for model-selected genes.
- `t_sne_plots/plot_jtyp_random_gene_tsne.py`: t-SNE plots for random-gene baselines.

Large raw data files, h5ad files, model outputs, and generated plots are ignored
by Git and should be regenerated locally.
