# Figure-to-code map

Panel -> script -> inputs -> outputs -> validation status, for main Figs. 1-7, Supplementary Figs. 1-13 and the analyses added during revision. Inputs are keys of `paths.example.yml`; outputs are relative to `out_dir`. Environments: main = `environment.yml` / `envs/deep.*`; the others are named as in `envs/`. Numbers behind each status are in `VALIDATION.md`.

Status terms:

- **validated**: the script was run and its result was compared with the published Source Data (`tests/validate_main_figures.py`), with a table or picture saved by the original analysis, or with the values printed in the published panel; the row names the comparison.
- **run, compared by eye**: the script was run and its figure was compared by eye with the output stored in the original notebook; there is no table to compare with.
- **from saved table**: the panel is drawn from a table written by the original notebook; the step that produced the table was not repeated.
- **code provided, not run** / **not validated**: the code is the original cell or script, but it was not run for this release, or a run did not return the published values; the row says which.
- **no code**: image panel, schematic or experimental result.

## Main figures

### Fig. 1 - Study design, sampling time points and data sets

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a, b | schematics | - | - | - | no code |
| c | patient characteristics and availability of each modality | `reproduce/fig1/fig1c_sample_inventory.py` | `xenium_full_h5ad` | `fig1/fig1c_xenium_inventory.tsv` | Xenium row validated (time points and cells per patient equal the Source Data); the panel was assembled by hand, the other rows come from the clinical table and the sample inventory |

### Fig. 2 - Clustering and annotation of cell populations

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | UMAP of 2,829,869 cells, major cell types | `reproduce/fig2/fig2a_umap.py` | `xenium_full_h5ad` | `fig2/fig2a_umap_major_cluster.png` | run, compared by eye; cell and sample numbers equal the legend |
| b | H&E images | - | - | - | no code |
| c | spatial maps of the major cell types, 52 samples | `reproduce/fig2/fig2c_spatial_maps.py` | `xenium_full_h5ad`, `xenium_tumor_normal_h5ad` | `fig2/fig2c_spatial_maps.png` | run, compared by eye (scale bars were added during figure assembly) |
| d | cell number and composition per sample | `reproduce/fig2/fig2def_composition.py` | `xenium_full_h5ad` | `fig2/fig2d_cell_number.*`, `fig2/fig2d_cell_proportion.*`, `fig2/fig2d_cells_per_sample.tsv` | validated |
| e | tumor cells by response (Mann-Whitney U) | same script | same | `fig2/fig2e_tumor_cells_by_response.*` | validated |
| f | stromal cells by time point (Mann-Whitney U) | same script | same | `fig2/fig2f_stromal_cells_by_timepoint.*` | validated |

### Fig. 3 - Treatment-associated T-cell, CAF and myeloid subclusters

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | UMAPs of the T-cell, myeloid and stromal subclusters | `reproduce/fig3/fig3a_subcluster_umap.py` | `xenium_annotated_h5ad` | `fig3/fig3a_subcluster_umap.png` | run, compared by eye |
| b | UMAP density by time point and response | `reproduce/fig3/fig3b_umap_density.py` | `xenium_annotated_h5ad` | `fig3/fig3b_umap_density_*.png` | reconstruction: the cell that drew the published panel is not in the saved notebook; run, not compared with the published panel; the dashed outlines of the panel were drawn by hand |
| c | density of six subclusters over time (paired t test) | `reproduce/fig3/fig3c_subcluster_density_timecourse.py` | `xenium_annotated_h5ad`, `cell_area_txt`, `cell_count_txt` | `fig3/fig3c/*_density.png`, `fig3/fig3c_density_per_sample.tsv`, `fig3/fig3c_tests.tsv` | validated; the 41 pictures are pixel-identical to the files written by the notebook |
| d | spatial maps of selected subclusters | - | - | - | no code (image panel; no plotting cell in the analysis notebooks) |

### Fig. 4 - CAFs and myeloid cells in the tumor-adjacent microenvironment

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | cells adjacent to tumor cells per subcluster, eight NR patients | `reproduce/fig4/fig4a_tumor_adjacency.py` | `xenium_annotated_h5ad` | `fig4/fig4a_tumor_adjacent_counts.tsv`, `fig4/fig4a_tumor_adjacency.*` | validated; two subclusters with the same median are drawn in the opposite order in the published panel |
| b | schematic | - | - | - | no code |
| c | neighbourhood heatmap within 30 um of the tumor contour | `reproduce/fig4/skny_tumor_grids.py` (`skny`), then `reproduce/fig4/fig4c_neighborhood_heatmap.py` | `xenium_annotated_h5ad`, `skny_tumor_grid_h5ad`; comparison: `neighbor_average_txt` | grid files (`skny_tumor_grid_h5ad`), `fig4/fig4c_mean_adjacency_proportion.tsv`, `fig4/fig4c_neighborhood_heatmap.*`, `fig4/fig4c_neighborhood_heatmap_annotation_bars.*` | validated (regenerated grids identical to the original grid files; matrix equals the Source Data) |
| d, e | Xenium and PhenoCycler images | - | - | - | no code |

### Fig. 5 - Molecular characteristics of NR CAFs

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | NR CAF density within 30 um of normal epithelium and tumor (Wilcoxon signed-rank) | `reproduce/fig5/fig5a_grid_density.py` (`skny`) | `xenium_caf_h5ad`, `xenium_tumor_normal_h5ad` | `fig5/grid/grid_obs_<patient>.tsv.gz` (`fig5a_grid_obs_tsv`), `fig5/fig5a_grid_fractions.tsv`, `fig5/fig5a_nr_caf_density.*` | validated; the H&E images of the panel have no code |
| b | map of the grid squares classified as tumor, normal epithelium, NR CAF and fibroblast (Pt-7) | `reproduce/fig5/fig5b_spatial_map.py` (`skny`), after `fig5a_grid_density.py` | `fig5a_grid_obs_tsv` | `fig5/fig5b_spatial_map_Pt-7.png`, `fig5/fig5b_squares_per_class.tsv` | run; picture equal to the output stored in the notebook (same size, pixel values within 4 of 255); the published panel is this picture rotated by 90 degrees |
| c | schematic | - | - | - | no code |
| d | H&E, Xenium and PhenoCycler images | - | - | - | no code |
| e | volcano plot, NR CAFs versus fibroblasts (10-um squares) | `reproduce/fig5/fig5e_volcano_nrcaf_vs_fibroblast.py` | `xenium_caf_h5ad`, `xenium_tumor_normal_h5ad`, `fig5a_grid_obs_tsv`; comparison: `nr_caf_vs_fibroblast_deg_tsv` | `fig5/fig5e_deg_nrcaf_vs_fibroblast.tsv`, `fig5/fig5e_group_sizes.tsv`, `fig5/fig5e_volcano.*` | validated |
| f | volcano plot, NR CAFs versus pCR CAFs (10% subsample, seed 0) | `reproduce/fig5/fig5f_volcano_nrcaf_vs_pcrcaf.py` | `xenium_caf_h5ad` | `fig5/fig5f_deg_nrcaf_vs_pcrcaf.tsv`, `fig5/fig5f_volcano.*` | validated |
| g | Reactome enrichment dot plot | `reproduce/fig5/fig5g_reactome_dotplot.py` | `reactome_nr_caf_vs_fibroblast_tsv`, `reactome_fibroblast_tsv`, `reactome_nr_caf_vs_pcr_caf_tsv`, `reactome_pcr_caf_tsv` | `fig5/fig5g_enrichment_plotted.tsv`, `fig5/fig5g_reactome_dotplot.*` | from saved tables (Enrichr answers); adjusted P values and plotted values validated; `--query-enrichr` not run |
| h | H&E and Xenium images | - | - | - | no code |
| i | Kaplan-Meier, relapse-free survival by total POSTN expression | `reproduce/fig5/fig5i_km_postn_cohort.py` | `xenium_annotated_h5ad`, `clinical_metadata_txt` | `fig5/fig5i_km_POSTN.*`, `fig5/fig5i_patient_table_POSTN.tsv` | validated |
| j | Kaplan-Meier, overall survival by POSTN, TCGA | `reproduce/fig5/fig5j_km_postn_tcga.py` | `tcga_colon_postn_txt`, `tcga_rectum_postn_txt` | `fig5/fig5j_km_tcga_postn.*`, `fig5/fig5j_sample_table.tsv` | validated (notebook cell with one correction, stated in the header of the script: every sample is analysed with its own survival record) |

### Fig. 6 - Trajectory of CAFs

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | Isomap embedding with the STORIES potential | `reproduce/fig6/fig6_stories_trajectory.py` (`stories-rsc-cuda126`, GPU) | `xenium_caf_h5ad`, `xenium_tumor_h5ad`, `tumor_bed_pt22_csv`, `tumor_bed_pt24_csv`; comparison: `fate_probability_tsv`, `stories_potential_csv` | `fig6/rerun/potential_isomap.csv`, `fig6/rerun/isomap_*.png` | re-run on the workstation of the original analysis: potential equal to the saved table of the published session; velocity plot compared by eye with the notebook output |
| b | schematic | - | - | - | no code |
| c | maps of the fate probabilities of pre-treatment CAFs | `reproduce/fig6/fig6cd_fate_probability.py` | `fate_probability_tsv` (or the table of a re-run, `--table`), `xenium_caf_h5ad`, `xenium_tumor_h5ad` | `fig6/fig6c_fate_map_{NR,CR}_CAF.png` | run, compared by eye |
| d | fate probabilities, NR versus pCR patients (Mann-Whitney U) | same script | `fate_probability_tsv` | `fig6/fig6d_fate_probability.*` | validated, from the saved table and from the table of the re-run |
| e | transcription-factor enrichment along the two branches (TRRUST) | `reproduce/fig6/fig6_stories_trajectory.py` | as panel a, `trrust_tsv` | `fig6/rerun/tf_enrich_{NR,pCR}_branch.tsv`, `fig6/rerun/tf_enrich_*.png` | re-run: the 20 transcription factors of each branch equal the published bars, in the same order; the published values were not saved by the original session; the Venn diagram of the panel is not drawn |

### Fig. 7 - Tumor cells adjacent to NR CAFs

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | schematic of the classification of tumor cells | - | - | - | no code |
| b | volcano plot, tumor cells adjacent versus not adjacent to NR CAFs | `reproduce/fig7/fig7bd_tumor_adjacent_to_nrcaf.py` | `xenium_annotated_v1_h5ad` | `fig7/fig7b_group_sizes.tsv`, `fig7/fig7b_deg_neighbor_vs_nonneighbor.tsv`, `fig7/fig7b_volcano.*` | validated |
| c | H&E and Xenium images | - | - | - | no code |
| d | Hallmark enrichment per NR patient | same script | `xenium_annotated_v1_h5ad`, `hallmark_enrichr_per_patient_tsv` | `fig7/fig7d_per_patient_up_genes.tsv`, `fig7/fig7d_enrichment_plotted.tsv`, `fig7/fig7d_hallmark_dotplot.*` | gene lists recomputed and validated; enrichment from the saved table (Enrichr answers), adjusted P values validated; `--query-enrichr` not run |
| e | ligand-receptor heatmap | `reproduce/fig7/fig7e_ligand_receptor_heatmap.py` | `lr_significant_spots_txt`, `lr_pvalue_txt` | `fig7/fig7e_values.tsv`, `fig7/fig7e_ligand_receptor_heatmap.*` | from saved tables; values, adjusted P values and stars validated; the drawing is a reconstruction |
| e (analysis) | stLearn ligand-receptor analysis | `reproduce/fig7/fig7e_stlearn_ligand_receptor.py` (`skny`) | `caf_tumor_integrate_h5ad` | `fig7/rerun/lr_*.tsv` | code provided, not validated (settings of the published run not recorded; unseeded; a test run for one patient did not return the saved values) |
| f | in-vitro co-culture RNA-seq: EMT score and seven genes | `reproduce/fig7/fig7f_invitro_emt_analysis.py`, then `reproduce/fig7/fig7f_invitro_panel.py --annot-time --hallmark-gsea --tight` (in-vitro environment) | `invitro_counts_tsv`, `invitro_tpm_tsv`, `invitro_hallmark_gmt` | `fig7/invitro/*` | validated (all tables equal the original results; panel values equal the Source Data) |
| f (upstream) | FASTQ to count and TPM matrices | `reproduce/fig7/invitro_upstream/02_reference.sh`, `03_sample.sh`, `04_aggregate.sh` | FASTQ files, GENCODE v50 | count and TPM matrices | code provided, not run (record of the run on an HPC cluster) |
| g | clonogenic survival | - | - | - | no code (experimental data) |

## Supplementary figures

Scripts of `reproduce/supp/` write to `<out_dir>/supp/sfigNN/`; scripts of `revision/` write to `<out_dir>/revision/results/` (tables) and `<out_dir>/revision/figures/` (images). The labels in brackets (R1-1 ... R3-10, Supp7a) are the identifiers used in `revision/README.md`.

### Supplementary Fig. 1 - Marker genes, H&E images, patient distribution, genomic alterations, pathway scores

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | UMAPs of eight marker genes, 2,829,869 cells | `reproduce/supp/sfig01a_marker_umaps.py` | `xenium_full_h5ad` | `sfig01a_marker_umaps.png` | validated against the output stored in the notebook (correlation of the eight panels 0.996-0.998; same number of cells) |
| b | H&E images | - | - | - | no code |
| c | UMAPs of six cell types coloured by patient | `reproduce/supp/sfig01c_patient_umaps.py` (GPU: rapids-singlecell; `--cpu` not run) | `xenium_tcell_h5ad`, `xenium_myeloid_h5ad`, `xenium_caf_h5ad`, `xenium_tumor_h5ad`, `xenium_full_h5ad`, `xenium_tumor_normal_h5ad` | `sfig01c_patient_umaps.png`, `sfig01c_patient_colors.tsv` | validated against the published panel for the four stored embeddings (correlation 0.996-0.999); the B-cell and normal-epithelium embeddings are recomputed on the GPU and agree in shape, not point by point (0.83, 0.98) |
| d | tumor UMAP by KRAS, PIK3CA and mismatch-repair status | `reproduce/supp/sfig01d_genomic_alterations.py` | `xenium_tumor_h5ad`, `exome_txt` | `sfig01d_genomic_alterations.png` | validated against the output stored in the notebook (correlation 0.997 for the three panels; same legend entries) |
| e | hypoxia and DNA-repair scores of tumor cells per patient (Mann-Whitney U) | `reproduce/supp/sfig01e_pathway_scores.py` | `xenium_tumor_h5ad`, `hallmark_gmt` | `sfig01e_<timepoint>_<pathway>.png`, `sfig01e_mean_score_per_patient.tsv`, `sfig01e_tests.tsv`, `sfig01e_scores_per_cell.tsv.gz` | validated: U and P of the four hypoxia comparisons equal the values stored in the notebook; the two hypoxia plots are pixel-identical to the stored outputs when drawn at their resolution; the DNA-repair plots (no stored output) were compared by eye with the published panel; all eight comparisons "ns" as published |

### Supplementary Fig. 2 - Subclusters: UMAPs and marker dot plots

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | UMAPs of the T-cell, myeloid and stromal subclusters (Leiden names) | `reproduce/supp/sfig02_subcluster_umaps_dotplots.py` | `xenium_tcell_h5ad`, `xenium_myeloid_h5ad`, `xenium_caf_h5ad` | `sfig02a_subcluster_umaps.png` | validated by overlay on the published panel (correlation 0.95); the plotted state is not stored in the notebook and was established from the published panel |
| b-d | dot plots of the top differentially expressed genes per subcluster and of 17 marker genes | same script | same | `sfig02b_tcell_dotplot.png`, `sfig02c_myeloid_dotplot.png`, `sfig02d_stromal_dotplot.png`, `sfig02_top_degs.tsv` | validated against the published panels: 66, 65 and 68 top genes and the 17 markers equal in name and order; dot areas and colours correlate at 0.985-0.999 |
| e | dot plot of T-cell marker and immune-checkpoint genes | same script | `xenium_tcell_h5ad` | `sfig02e_tcell_marker_dotplot.png` | validated against the published panel (132 dots: area 0.998, colour 0.995); the gene lists are read from the published panel, the executed cell is not stored in the notebook |

### Supplementary Fig. 3 - Scores of published CAF and macrophage programmes

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| all | mean score of seven published programmes per CAF and myeloid subcluster (R2-2) | `revision/r2_02_label_transfer.py` (scoring part), `revision/nb_r2_02_label_transfer.py` | `xenium_annotated_h5ad`, `public_crc_scrna_dir` | `R2-2_signature_scores.csv`, `R2-2_signatures.png` | validated: score table and figure identical to the saved ones (script run on an object reduced to the CAF and myeloid cells, without the reference objects) |
| Supplementary Data 1 | workbook of the signature gene sets and mean scores | `revision/make_supp_table3.py` | `R2-2_signature_scores.csv` | `Supplementary_Table_3.xlsx` | validated: four sheets identical to the submitted workbook |

### Supplementary Fig. 4 - Subcluster abundance over time

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | proportion per sample, Pre versus Resection | `reproduce/supp/sfig04_subcluster_abundance.py` | `xenium_annotated_h5ad`, `cell_area_txt`, `cell_count_txt` | `sfig04a_proportion_<subcluster>.png`, `sfig04_per_sample.tsv`, `sfig04_tests.tsv` | validated: 18 of 18 P values printed in the published panel |
| b | cell number per sample | same script | same | `sfig04b_count_<subcluster>.png` | validated: 18 of 18 printed P values |
| c | density per sample | same script | same | `sfig04c_density_<subcluster>.png` | validated: 49 of 49 printed P values; the seven pictures are pixel-identical to the files written by the notebook |

### Supplementary Fig. 5 - NR CAFs and NR myeloid cells: generality and ligand-receptor analysis

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | proportion by response group at resection (Mann-Whitney U) | `reproduce/supp/sfig05ab_nr_populations.py` | `xenium_annotated_h5ad` | `sfig05a_*.png`, `sfig05a_fraction_per_patient.tsv`, `sfig05a_tests.tsv` | validated: 6 of 6 printed P values |
| b | proportion by distance from the tumor (Wilcoxon signed-rank) | same script | `skny_tumor_grid_h5ad` | `sfig05b_*.png`, `sfig05b_fraction_per_bin.tsv`, `sfig05b_tests.tsv` | validated: 8 of 8 printed P values |
| c | cell-cell interaction networks per patient (CrossTalkeR) | `reproduce/supp/sfig05cd_ligand_receptor.py` | `skny_tumor_grid_h5ad`, grids with the expression per square (`reproduce/fig4/skny_tumor_grids.py --with-expression`, not run; the grid files of the original analysis were used) | `sfig05c_network_<sample>.png`, `sfig05c_network_legends.tsv` | validated: the eight pictures are pixel-identical to the outputs stored in the notebook; the legend numbers equal those of the published panel |
| d | ligand-receptor dot plot (LIANA) | same script | same | `sfig05d_lr_dotplot.png`, `sfig05d_generality_median.tsv` | validated: pixel-identical to the output stored in the notebook when drawn at its resolution; 15 ligand-receptor pairs and 9 cell pairs in the published order |

### Supplementary Fig. 6 - PhenoCycler-Xenium registration and protein quantification (R3-6)

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| registration | registration of the PhenoCycler images to the Xenium sections | `revision/r3_06a_extract_images.py`, `r3_06b_locate_sections.py`, `r3_06c_valis_register.py`, `r3_06i_shift_correction.py`; `r3_06j_registration_accuracy.py` | `xenium_slide<n>_serial`, `phenocycler_qptiff_slide<n>` (n = 1-4), `xenium_runs_nr_dir`, `xenium_runs_mpr_dir`, `registration_dir` | contents of `registration_dir`, `R3-6_shift_correction.csv` | code provided, not run (image registration with VALIS; the later steps were run from the saved registration); `r3_06j`: table identical to the saved one |
| a | PhenoCycler images of the field of Fig. 4d | `revision/r3_06f_fig4d_roi.py --roi Pt-1_Resection 2750 1950 500 --rot180` | `registration_dir`, `xenium_annotated_h5ad` | `R3-6_fig4d_Pt-1_Resection.jpg` | validated: pixel-identical to the saved panel |
| b, c | protein intensities of NR CAFs and NR myeloid cells against other cells (Mann-Whitney U); P values printed for Fig. 4d, e | `revision/r3_06d_quantify.py`, `r3_06k_roi_quantification.py`, `nb_r3_06_phenocycler.py` | `registration_dir`, `xenium_annotated_h5ad` | `phenocycler_cell_intensities.parquet`, `R3-6_roi_*.csv`, `R3-6_roi_quantification.png` | validated: intensity table, five ROI tables and figure identical to the saved ones; 8 of the 10 P values printed in the article equal at the printed precision, 2 differ in the last printed digit |

### Supplementary Fig. 7 - Maps of NR CAFs and fibroblasts, six NR patients

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| all | maps of the grid squares classified as tumor, normal epithelium, NR CAF and fibroblast | `reproduce/supp/sfig07_nrcaf_fibroblast_maps.py` (`skny`), after `reproduce/fig5/fig5a_grid_density.py` | `fig5a_grid_obs_tsv` | `sfig07_map_<patient>.png`, `sfig07_squares_per_class.tsv` | validated against the six published pictures (correlation 0.998-0.999); two label assignments of this state are not in the saved cells and were established from the published pictures |

### Supplementary Fig. 8 - Visium HD validation (R1-1)

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | H&E image with the bin annotation, one NR and one pCR resection | `revision/r1_01d_he_overlay.py`, `nb_r1_01_visiumhd_validation.py` | `visiumhd_integrated_h5ad`, `visiumhd_spaceranger_dir`, `visiumhd_spaceranger_pt4_resection_dir`, `visiumhd_spaceranger_pt24_resection_dir` | `R1-1d_he_*`, `R1-1_H_he_overlay.png` | validated: tables and figure identical to the saved ones (`r1_01d` run on an object reduced to its two sections) |
| b | CAF marker genes in stromal bins, NR versus pCR | `revision/r1_01_compute_visiumhd.py`, `nb_r1_01_visiumhd_validation.py` | `visiumhd_integrated_h5ad`, `hallmark_gmt` | `visiumhd_B_pseudobulk_stroma.csv`, `R1-1_statsB_NR_vs_pCR.csv`, `R1-1_B_NR_vs_pCR_stroma.png` | validated: tables identical (`r1_01` run in nine section chunks covering the 52 sections); the horizontal positions of the points are jittered without a seed and differ between runs |
| c | Hallmark scores of tumor bins by distance to POSTN+ stroma | same scripts | same | `visiumhd_C_emt_gradient.csv`, `R1-1_statsC_hallmark_distance.csv`, `R1-1_C_hallmark_dotplot.png` | validated in two versions: with the released setting (every distance stratum kept) the table and dot plot equal the saved current version, which is not the published panel; restricted to strata of at least 50 bins they equal the published panel (`revision/README.md`, note 1) |

### Supplementary Fig. 9 - POSTN immunohistochemistry and immunofluorescence

Images (Human Protein Atlas; immunofluorescence): no code.

### Supplementary Fig. 10 - Trajectory: branches, gene trends, patient-wise landscapes

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | velocity on the Isomap embedding, coloured by branch | `reproduce/fig6/fig6_stories_trajectory.py` (`stories-rsc-cuda126`, GPU) | as Fig. 6a | `fig6/rerun/sfig10a_velocity_branch*.png` | validated by comparison of pictures (re-run of the model): the cell as saved gives the output stored in the notebook (NR branch blue, CR branch orange); with the categories in alphabetical order it gives the published panel (NR branch orange, CR branch blue). Both pictures are written |
| b, c | gene trends along the potential, NR branch and pCR branch | same script | same | `fig6/rerun/sfig10bc_gene_trends_{NR,pCR}_branch.png`, `fig6/rerun/sfig10bc_driver_genes.tsv` | validated: the 30 genes of each panel equal the published panel in name and order; pictures compared with the published ones (same trends). The parameters of the published panels (n_stages = 6, n_genes = 5) are not in the saved cells and were established from the published gene lists |
| d | patient-wise potential landscapes including the biopsies taken just after chemoradiotherapy, three patients (R1-5c/d) | `revision/r1_05c_per_patient_trajectory.py` (`stories-rsc-cuda126`, GPU), `r1_05d_blender_render.py` (`bpy`), `nb_r1_05c_per_patient_trajectory.py` | `xenium_caf_h5ad`, `xenium_tumor_h5ad` | `perpatient_trajectory_{cells,summary}.csv`, `R1-5d_trajectory_<patient>_tumour_adjacent_axisbasis_view270.png`, `R1-5c_potential.png` | model fits (`r1_05c`): code provided, not run. Renders (`r1_05d`): run from the saved model output on a CPU; same size and outline as the saved renders, 0.3-0.4% of the pixels differ (path tracing). Notebook: tables and figures identical on the saved model output |

### Supplementary Fig. 11 - Tumor cells adjacent to NR CAFs

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a | maps of tumor cells adjacent / not adjacent to NR CAFs (Supp7a) | `revision/nb_supp07a_neighbor_map.py` | `xenium_annotated_h5ad` | `Supp7a_neighbor_counts.csv`, `Supp7a_NR_CAF_neighbor_map.png` | validated: table and figure identical to the saved ones, run from the primary data |
| b | non-canonical WNT enrichment per patient | - | - | - | no script: the Enrichr result table of the notebook cell (30 libraries queried online) was not saved; the gene lists could be recomputed (tumor-extraction notebook, cells 55-63 and 118) |
| c | stLearn ligand-receptor network plots | - | - | - | no script: permutation analysis whose settings (patient, grid, seed) are not recorded in the notebook; see Fig. 7e (analysis) |

### Supplementary Fig. 12 - EMT score by distance to POSTN+ CAFs (R1-combined)

| Panel | Content | Script | Inputs | Outputs | Status |
|-------|---------|--------|--------|---------|--------|
| a, b | EMT score of residual tumor by distance to POSTN+ CAFs (Xenium) and to POSTN+ stroma (Visium HD), NR resections; three P values in the Results | `revision/r1_06_compute_xenium_distance.py`, `r1_01_compute_visiumhd.py`, `nb_r1_combined_emt_distance.py` | `xenium_annotated_h5ad`, `visiumhd_integrated_h5ad`, `hallmark_gmt` | `xenium_*.csv`, `visiumhd_*.csv`, `R1-combined_EMT_distance.png` | validated: tables and figure identical to the saved ones (compute steps run in section chunks); the three printed P values are reproduced. `r1_06` reads `xenium_marker_metrics.csv` of `r1_03`, which was not run (saved table) |

### Supplementary Fig. 13 - Graphical summary

Schematic: no code.

## Analyses added during revision that are not shown in a figure

Details, order of the steps, inputs and notes: `revision/README.md`.

| Label | Content | Scripts | Status |
|-------|---------|---------|--------|
| R0 | clinical covariate table of the models (written to the output directory only) | `r0_build_clinical.py` | validated: table identical to the saved one |
| R1-1, other outputs | annotation QC, marker gradients and boundary sensitivity of the Visium HD data | `r1_01b_annotation_qc.py`, `r1_01c_marker_spatial.py`, `r1_01e_boundary_sensitivity.py`, `nb_r1_01_visiumhd_validation.py` | compute steps: code provided, not run (each reads the complete Visium HD object); notebook validated on their saved tables (4 tables, 11 figures identical) |
| R1-2 | multivariable models of subcluster abundance and response | `r1_02_compute_xenium_composition.py`, `nb_r1_02_multivariable.py` | validated from the primary data (11 tables, 3 figures identical) |
| R1-3 | comparison of candidate marker genes | `r1_03_compute_xenium_markers.py`, `nb_r1_03_marker_comparison.py` | compute step: code provided, not run; notebook validated on the saved tables |
| R1-4 | prognostic read-outs in the cohort and in TCGA | `r1_04_compute_prognostic.py`, `r1_04_fetch_tcga.py`, `nb_r1_04_prognostic.py` | compute and download steps: code provided, not run; notebook validated on the saved tables |
| R1-5 | cells of the biopsies taken just after chemoradiotherapy on the cohort-level trajectory | `r1_05_compute_justafter_trajectory.py` (GPU), `r1_05b_axis_residual.py`, `nb_r1_05_justafter_trajectory.py` | model fit: code provided, not run; `r1_05b` and notebook validated on the saved model output |
| R1-5e/f | landscape of Fig. 6a with these cells added (not a panel of the article; the published Fig. 6a is not produced by these scripts) | `r1_05e_fig6a_plus_justafter.py` (GPU), `r1_05f_blender_fig6a.py` (`bpy`) | code provided, not run |
| R1-6, R1-7, R3-8 | distance analyses in the Xenium data | `r1_06_compute_xenium_distance.py`, `nb_r1_06_distance_emt.py` | validated (compute step in section chunks; 6 tables, 5 figures identical) |
| R2-2, label transfer | correspondence of the subclusters to published CAF and macrophage subtypes | `r2_02_build_references.py`, `r2_02_label_transfer.py` (`pytorch_gpu`, GPU), `nb_r2_02_label_transfer.py` | label transfer: code provided, not run (scVI / scANVI training); notebook validated on the saved tables |
| R3-2, R3-3 | components of the NR CAF definition; QC of the boundary clusters | `r3_02_compute_adjacency.py`, `r3_03_compute_boundary_qc.py`, `nb_r3_02_nrcaf_definition.py` | `r3_02` and notebook validated (tables identical; one figure differs in its title, which was reworded for the release); `r3_03`: code provided, not run |
| R3-4 | multiple testing, covariate adjustment, mixed models | `nb_r3_04_statistics.py` | validated (5 tables, 2 figures identical) |
| R3-6, QC outputs | registration QC and marker specificity of the PhenoCycler data | `r3_06e_qc_plots.py`, `r3_06g_section_overview.py`, `nb_r3_06_phenocycler.py` | validated, except four per-section QC images that differ from the saved ones |
| R3-9 | public cohorts: signature scores and response, deconvolution, paired samples | `r3_09a` ... `r3_09g`, `nb_r3_09_public_validation.py` | `r3_09b`, `c`, `d`, `f` and notebook validated; `r3_09a`, `e`, `g`: code provided, not run |
| R3-10 | public post-treatment resections and outcome | `r3_10a` ... `r3_10d`, `nb_r3_10_posttreatment_prognosis.py` | `r3_10b`, `c`, `d` and notebook validated; `r3_10a`: code provided, not run (online query) |
