# First-revision analyses

Code of the analyses that were added during the first revision of the manuscript. Every analysis
has a label (`R1-1` ... `R3-10`, `Supp7a`); the labels are identifiers only and are used in the
file names and in the table below. The code for the main figures is in `../reproduce/`.

The folder contains code only. Inputs are located through `../config.py` (keys in
`../paths.example.yml`), and everything the scripts write goes below `<out_dir>/revision/`
(`results/`, `figures/`), never into the repository. Patient-level tables, including the clinical
table written by `r0_build_clinical.py`, therefore stay outside the repository.

## Files

| File | Content |
|---|---|
| `_xenium_common.py`, `_visium_common.py` | path look-ups, cohort constants (subcluster groups, response groups), small helpers |
| `_firth.py` | Firth-penalised logistic regression |
| `r0_build_clinical.py` | patient-level clinical table used by the models (`results/clinical_full.csv`) |
| `r1_*.py`, `r2_*.py`, `r3_*.py` | compute steps: read the data objects, write tables (some also write images) |
| `nb_*.py` | notebook sources (percent format): read the tables, run the statistics, draw the figures |
| `build_nb.py` | converts a notebook source into an `.ipynb` file |
| `make_supp_table3.py` | workbook of the published signature gene sets (Supplementary Data 1) |

## How to run

1. **Environment.** The environments are pinned in `../envs/`. `deep` (Python 3.10) runs
   everything except the following steps.

   | Steps | Environment | Needs |
   |---|---|---|
   | `r1_05_compute_justafter_trajectory.py`, `r1_05c_per_patient_trajectory.py`, `r1_05e_fig6a_plus_justafter.py` | `stories-rsc-cuda126` | GPU (STORIES model fits) |
   | `r1_05d_blender_render.py`, `r1_05f_blender_fig6a.py` | `bpy` | Blender Cycles renders (GPU if available) |
   | `r2_02_label_transfer.py` | `pytorch_gpu` (scvi-tools 1.3.3, torch 2.5) | GPU (scVI / scANVI training) |

   `r3_06c_valis_register.py` and `r3_06h_roi_refine.py` use VALIS (`valis-wsi` 1.2.0, part of
   `deep`); `r3_06h_roi_refine.py` is run with `CUDA_VISIBLE_DEVICES=""`.

2. **Paths.** Copy `../paths.example.yml` to `../paths.yml` (or point `RCSM_PATHS` to your copy)
   and set `data_dir`, `out_dir` and the directories of the raw inputs used here (`visium_dir`,
   `xenium_runs_dir`, `phenocycler_dir`, `public_larc_dir`, `public_crc_scrna_dir`, `tcga_dir`;
   for `r1_01d_he_overlay.py` also the Space Ranger output directories of its two sections,
   `visiumhd_spaceranger_pt4_resection_dir` and `visiumhd_spaceranger_pt24_resection_dir`; for
   `r3_06a_extract_images.py` the serial numbers of the four Xenium slides and their PhenoCycler
   images, `xenium_slide<n>_serial` and `phenocycler_qptiff_slide<n>`).
   `python ../config.py` prints the resolved table. A single key can be overridden with the
   environment variable `RCSM_<KEY>`.

3. **Compute steps.** `python <script>.py`, from any directory. Run them in alphabetical order of
   the file names (`r0` first; lettered steps `a`, `b`, ... in sequence). The only exception is
   R3-6, whose order is given in the table. `r1_04_fetch_tcga.py` and `r3_10a_search_inventory.py`
   need internet access, and `r3_10b_parse_posttreatment.py` downloads the sample record of
   GSE190826 if `raw/GSE190826_gsm.txt` is absent.

4. **Notebooks.** A notebook is run after the compute steps of its label and of the labels it
   reads from (see the table). Executed notebooks print per-sample tables, so they are written to
   the output directory and not into the repository:

   ```bash
   cd revision
   NB=$(python -c "import sys; sys.path.insert(0, '..'); import config; print(config.out_dir('revision', 'notebooks'))")
   python build_nb.py nb_r1_06_distance_emt.py "$NB/R1-6_distance_emt.ipynb"
   PYTHONPATH=$PWD jupyter nbconvert --to notebook --execute --inplace "$NB/R1-6_distance_emt.ipynb"
   ```

## Analyses

Outputs are relative to `<out_dir>/revision/`: tables in `results/`, images in `figures/`. The
status column is explained under "Release check" below.

| Label | Steps, in order | Inputs (config keys) | Main outputs | In the manuscript | Status |
|---|---|---|---|---|---|
| R0 | `r0_build_clinical.py` | `clinical_metadata_txt` | `clinical_full.csv` | covariates of the models below | verified |
| R1-1 | `r1_01_compute_visiumhd.py`, `r1_01b_annotation_qc.py`, `r1_01c_marker_spatial.py`, `r1_01d_he_overlay.py`, `r1_01e_boundary_sensitivity.py` → `nb_r1_01_visiumhd_validation.py` | `visiumhd_integrated_h5ad`, `visiumhd_spaceranger_dir`, `visiumhd_spaceranger_pt4_resection_dir`, `visiumhd_spaceranger_pt24_resection_dir`, `hallmark_gmt` | `visiumhd_{A,B,C,D}_*.csv`, `R1-1b_*`, `R1-1c_*`, `R1-1d_*`, `R1-1e_*`, `R1-1_stats{A,B,C,D}_*.csv`; figures `R1-1_*` | Supplementary Fig. 8a (`R1-1_H_he_overlay`), 8b (`R1-1_B_NR_vs_pCR_stroma`), 8c (`R1-1_C_hallmark_dotplot`); Visium HD tables of Supplementary Fig. 12 | `r1_01`: verified in chunks; `r1_01d`, notebook: verified (notes 1, 2); `r1_01b`, `r1_01c`, `r1_01e`: not run (mem) |
| R1-2 | `r1_02_compute_xenium_composition.py` → `nb_r1_02_multivariable.py` | `xenium_annotated_h5ad`, `cell_area_txt`, `cell_count_txt` | `xenium_subcluster_{counts,abundance}.csv`, `R1-2_*.csv`; figures `R1-2_*` | supporting analysis, not shown | verified |
| R1-3 | `r1_03_compute_xenium_markers.py` → `nb_r1_03_marker_comparison.py` (reads R1-1) | `xenium_annotated_h5ad` | `xenium_marker_metrics.csv`, `xenium_compartment_fraction.csv`, `xenium_patient_caf_expression.csv`, `R1-3_*.csv`; figures `R1-3_*` | supporting analysis, not shown | notebook: verified; `r1_03`: not run (mem) |
| R1-4 | `r1_04_compute_prognostic.py` (reads R1-3), `r1_04_fetch_tcga.py` → `nb_r1_04_prognostic.py` | `xenium_annotated_h5ad`, `cell_area_txt`, `cell_count_txt`, `tcga_colon_postn_txt`, `tcga_rectum_postn_txt`; cBioPortal API | `xenium_prognostic_predictors.csv`, `postn_caf_signature.txt`, `tcga_coadread_{expression,clinical}.csv`, `R1-4_*.csv`; figures `R1-4_*` | supporting analysis, not shown | notebook: verified; `r1_04_compute`: not run (mem); `r1_04_fetch`: not run (net) |
| R1-5 | `r1_05_compute_justafter_trajectory.py`, `r1_05b_axis_residual.py` → `nb_r1_05_justafter_trajectory.py` | `xenium_caf_h5ad`, `xenium_tumor_h5ad`, `tumor_bed_pt22_csv`, `tumor_bed_pt24_csv` | `trajectory_justafter_{cells,summary}.csv`, `trajectory_axis_residual.csv`, `R1-5_*.csv`; figures `R1-5_*` | supporting analysis, not shown | `r1_05b`, notebook: verified; `r1_05`: not run (GPU) |
| R1-5c/d | `r1_05c_per_patient_trajectory.py`, `r1_05d_blender_render.py` → `nb_r1_05c_per_patient_trajectory.py` | `xenium_caf_h5ad`, `xenium_tumor_h5ad` | `perpatient_trajectory_{cells,summary}.csv`, `R1-5c_*.csv`; figures `R1-5d_trajectory_*.png` (renders), `R1-5c_*` | Supplementary Fig. 10d (renders `R1-5d_trajectory_<patient>_tumour_adjacent_axisbasis_view270.png`, colour legend of `R1-5c_potential`) | notebook: verified; `r1_05c`: not run (GPU); `r1_05d`: tumour-adjacent renders run without a GPU (note 8) |
| R1-5e/f | `r1_05e_fig6a_plus_justafter.py`, `r1_05f_blender_fig6a.py` | as R1-5 | `fig6a_justafter_{cells,summary}.csv`; renders | supporting analysis, not shown | not run (GPU, render) |
| R1-6, R1-7, R3-8 | `r1_06_compute_xenium_distance.py` (reads R1-3) → `nb_r1_06_distance_emt.py` | `xenium_annotated_h5ad`, `hallmark_gmt` | `xenium_distance_strata.csv`, `xenium_nearest_caf.csv`, `xenium_postn_high_low.csv`, `R1-6_gradients.csv`, `R3-8_distance_matched.csv`, `R1-7_postn_high_low.csv`; figures `R1-6_*`, `R3-8_*`, `R1-7_*` | Xenium tables of Supplementary Fig. 12 | `r1_06`: verified in chunks; notebook: verified |
| R1-combined | `nb_r1_combined_emt_distance.py` (reads R1-1, R1-6) | – | figure `R1-combined_EMT_distance` | Supplementary Fig. 12 and its three P values in the Results | verified |
| R2-2 | `r2_02_build_references.py`, `r2_02_label_transfer.py` → `nb_r2_02_label_transfer.py`, `make_supp_table3.py` | `xenium_annotated_h5ad`, `public_crc_scrna_dir` | `R2-2_signature_scores.csv`, `R2-2_scanvi_*.csv`, `R2-2_pseudobulk_correlation.csv`, `R2-2_consensus.csv`, `Supplementary_Table_3.xlsx`; figures `R2-2_*` | Supplementary Fig. 3 (`R2-2_signatures`), Supplementary Data 1 (workbook) | notebook, workbook: verified; `r2_02_label_transfer`: signature scores verified (note 9), label transfer not run (GPU, mem); `r2_02_build_references`: not run (feeds the label transfer only) |
| R3-2, R3-3 | `r3_02_compute_adjacency.py`, `r3_03_compute_boundary_qc.py` → `nb_r3_02_nrcaf_definition.py` (reads R1-2, R1-6) | `xenium_annotated_h5ad`, `cell_area_txt`, `cell_count_txt` | `xenium_adjacency_by_population.csv`, `xenium_boundary_qc.csv`, `R3-2_*.csv`; figures `R3-2_decomposition`, `R3-3_boundary_qc` | supporting analysis, not shown | `r3_02`, notebook: verified; `r3_03`: not run (mem) |
| R3-4 | `nb_r3_04_statistics.py` (reads R1-2, R1-6) | – | `R3-4_*.csv`; figures `R3-4_*` | supporting analysis, not shown | verified |
| R3-6 | `r3_06a_extract_images.py`, `r3_06b_locate_sections.py`, `r3_06c_valis_register.py`, `r3_06i_shift_correction.py`, `r3_06d_quantify.py`, `r3_06j_registration_accuracy.py`, `r3_06e_qc_plots.py`, `r3_06f_fig4d_roi.py`, `r3_06g_section_overview.py`, `r3_06k_roi_quantification.py` → `nb_r3_06_phenocycler.py`; `r3_06h_roi_refine.py` is an optional test of an ROI-level registration | `xenium_slide<n>_serial`, `phenocycler_qptiff_slide<n>` (n = 1-4), `xenium_runs_nr_dir`, `xenium_runs_mpr_dir`, `registration_dir`, `xenium_annotated_h5ad` | `phenocycler_cell_intensities.parquet`, `phenocycler_subcluster_summary.csv`, `R3-6_*.csv`; figures `R3-6_*` | Supplementary Fig. 6a (`R3-6_fig4d_Pt-1_Resection.jpg`, the field of Fig. 4d), 6b,c (`R3-6_roi_quantification`); P values of the PhenoCycler comparison in the Results | `r3_06d`, `e`, `f`, `g`, `j`, `k`, notebook: verified (notes 3, 4); `r3_06a`, `b`, `c`, `h`, `i`: not run (reg) |
| R3-9 | `r3_09a_build_signature.py`, `r3_09b_parse_geo.py`, `r3_09c_score_and_test.py`, `r3_09d_deconvolution.py`, `r3_09e_deconv_benchmark.py`, `r3_09f_paired_pre_post.py`, `r3_09g_selfcheck.py` → `nb_r3_09_public_validation.py` | `xenium_annotated_h5ad`, `xenium_full_h5ad`, `public_larc_dir`, `public_larc_parsed_dir` | `R3-9_*.csv`, `R3-9_signatures.gmt`; figure `R3-9_public_validation` | supporting analysis, not shown | `r3_09b`, `c`, `d`, `f`, notebook: verified (note 5); `r3_09a`, `e`, `g`: not run (mem) |
| R3-10 | `r3_10a_search_inventory.py`, `r3_10b_parse_posttreatment.py`, `r3_10c_posttreatment_survival.py`, `r3_10d_posttreatment_pooled.py` → `nb_r3_10_posttreatment_prognosis.py` (reads R3-9) | `public_larc_dir`, `public_larc_parsed_dir`, `xena_probemap_tsv` | `R3-10_*.csv`; figure `R3-10_posttreatment_prognosis` | supporting analysis, not shown | `r3_10b`, `c`, `d`, notebook: verified (note 5); `r3_10a`: not run (net) |
| Supp7a | `nb_supp07a_neighbor_map.py` | `xenium_annotated_h5ad` | `Supp7a_neighbor_counts.csv`; figure `Supp7a_NR_CAF_neighbor_map` | Supplementary Fig. 11a | verified |

## Notes

1. **Supplementary Fig. 8c.** `r1_01_compute_visiumhd.py` keeps every distance stratum
   (`MIN_STRATUM_BINS = 1`), which is the table behind Supplementary Fig. 12. The dot plot of
   Supplementary Fig. 8c was drawn from the same table restricted to strata with at least 50 bins.
   With the released setting the statistics behind the dot plot include the smaller strata, so
   the values and the row order drawn by `nb_r1_01_visiumhd_validation.py` differ from the
   published panel; restricted to strata with at least 50 bins, the table and the dot plot are
   identical to the published ones.
2. **Supplementary Fig. 8b.** The points of the strip plot are jittered without a fixed seed, so
   their horizontal positions change between runs; the box plots and the statistics
   (`R1-1_statsB_NR_vs_pCR.csv`) do not.
3. **Supplementary Fig. 6a.** The panel is written by
   `python r3_06f_fig4d_roi.py --roi Pt-1_Resection 2750 1950 500 --rot180`. Fig. 4d itself was
   assembled in Xenium Explorer and QuPath and is not produced by this code.
4. **R3-6 order.** `r3_06i_shift_correction.py` updates the registered cell positions written by
   `r3_06c_valis_register.py`; `r3_06d_quantify.py` and all later steps use the corrected
   positions. `nb_r3_06_phenocycler.py` expects the images of `r3_06e_qc_plots.py` and of the
   command in note 3.
5. **R3-9 / R3-10 order.** The scoring steps loop over every cohort present in
   `public_larc_parsed_dir`. `r3_09c` to `r3_09g` are run when it holds the eight cohorts written
   by `r3_09b_parse_geo.py`; `r3_10b_parse_posttreatment.py` then adds two cohorts for R3-10.
6. **Public inputs.** `public_larc_dir` holds the GEO series matrices
   (`<GSE>_series_matrix.txt.gz`; accessions in `r3_09b_parse_geo.py` and
   `r3_10b_parse_posttreatment.py`), the platform annotation files (`platforms/`) and the
   per-sample count tables of GSE190826 (`raw/gse190826/`). `public_crc_scrna_dir` holds the
   processed files of GSE178341, GSE132465 and GSE144735 named in `r2_02_build_references.py`,
   which also writes its two reference objects there. These files are downloaded from GEO by
   hand; no download script is provided for them.
7. **Memory.** The steps marked "mem" read a complete object (the Visium HD object or the
   annotated Xenium object, about 7-9 GB in memory before any computation) and need a multiple
   of that. Peak memory of the steps that were run in the release check:
   `nb_r1_01_visiumhd_validation.py` 11 GB, `r3_09d_deconvolution.py` 7 GB,
   `r2_02_label_transfer.py` (signature scores, note 9) 5.5 GB, `r3_06d_quantify.py` 5 GB, all
   others below 4 GB.
8. **Renders of Supplementary Fig. 10d.** `python r1_05d_blender_render.py tumour_adjacent` was
   run on the saved model output without a GPU (`CUDA_VISIBLE_DEVICES=""`, about 15 s per image
   on 16 cores). The six images have the size and the outline of the original renders, which
   were made on a GPU; fewer than 1 % of their pixels differ (path-tracing noise), so they are
   not pixel-identical. The `all_CAF` renders, which the notebook does not use, were not
   regenerated.
9. **Signature scores of Supplementary Fig. 3.** `r2_02_label_transfer.py` writes
   `R2-2_signature_scores.csv` before the label transfer and skips a reference object that is
   absent. It was run, unchanged, on an object reduced to the CAF and myeloid cells (the cells
   it keeps after loading) and without the reference objects; the score table is identical to
   the original one. The label transfer and the pseudobulk correlation (`R2-2_scanvi_*.csv`,
   `R2-2_pseudobulk_correlation.csv`) were not run.

## Release check

Before release, the code in this folder was run against the study data and its outputs were
compared with the tables and figures of the original analysis.

- **verified** - the step was run and every table it writes is identical to the original one
  (maximum absolute difference 0; below 1e-15 for the cell table that `r1_05b_axis_residual.py`
  rewrites); its PNG/JPG figures are pixel-identical. Exceptions: note 2;
  the figure title of `R3-2_decomposition`, which was reworded for the release; and the
  per-section images `R3-6_qc_spatial_*.jpg` (not used in the manuscript), which are written but
  differ from the saved ones.
  `r1_01d_he_overlay.py` was run on an object reduced to the two sections it uses.
- **verified in chunks** - the step reads a complete object but treats every section
  independently. It was run, unchanged, on consecutive subsets of sections; the concatenated
  tables are identical to the original ones.
- **not run** - code provided, not executed in this check: GPU (model fit on a GPU), mem (reads a
  complete object), net (download), reg (image registration), render (Blender).

A step downstream of a step that was not run read the saved tables of that step from the
original analysis; R3-6 was run from the saved registration.

The P values printed in the manuscript for Supplementary Fig. 12 (panel titles of
`R1-combined_EMT_distance`) and for the PhenoCycler comparison (`R3-6_roi_caf_stats.csv`,
`R3-6_roi_myeloid_stats.csv`) are recomputed by these steps. The three values of Supplementary
Fig. 12 and eight of the ten values of the PhenoCycler comparison printed in the Results equal
the recomputed values at the printed precision; for the other two the recomputed value differs in
the last printed digit (podoplanin, NR CAF vs other CAF: 5.25 × 10⁻⁶, printed 5.3 × 10⁻⁶; αSMA,
NR CAF vs other TME cells: 1.15 × 10⁻¹⁹, printed 1.2 × 10⁻¹⁹).

Compared with the working copies used during the revision, the files of this folder differ in
the path look-ups (`config.path(...)` and `config.raw(...)` instead of fixed locations, directory names and slide serial numbers), the output location, comments
and docstrings, the markdown cells of the notebook sources, and printed messages (translated into
English). The only output that changed is the title text of the figure `R3-2_decomposition`.
