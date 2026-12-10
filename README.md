# Rectal Cancer Spatial Multiomics

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25030001.svg)](https://doi.org/10.5281/zenodo.25030001)

Code repository for: *Single-cell spatial multiomics identifies POSTN+ CAFs mediating chemoradiotherapy resistance in rectal cancer*

![Graphical Abstract](images/ST25c108b_v3.png)

Analysis code for a Xenium spatial transcriptomics study of 24 patients with locally advanced rectal cancer sampled before and after neoadjuvant chemoradiotherapy, and for the accompanying in-vitro co-culture RNA-seq experiment. The repository contains code only: no patient-level or cell-level data, no result tables and no third-party data files.

- `reproduce/` holds the code of record: one script per figure panel group that recomputes the numbers and redraws the plot from the processed data.
- `figure_notebooks/` holds one executed notebook per figure: it runs these scripts panel by panel and shows the pictures they write.
- `FIGURE_MAP.md` lists, for every panel of main Figs. 1-7 and Supplementary Figs. 1-13, the script, its inputs and outputs and its validation status.
- `VALIDATION.md` records what was re-run on the analysis workstation, what it was compared with, and the result.

## Cohort

- **Platform**: 10x Xenium spatial transcriptomics (5,001 genes)
- **Patients**: 24 patients with rectal cancer
- **Time points**: Pre (before chemoradiotherapy), JustAfter (within 2 weeks after chemoradiotherapy; Pt-3, Pt-5, Pt-11, Pt-13 only), Resection
- **Samples**: 52 (24 Pre, 4 JustAfter, 24 Resection); 2,829,869 cells in the integrated data set

### Response groups

| Group | Patients | Label in the data objects | Description |
|-------|----------|---------------------------|-------------|
| NR | Pt-1 to Pt-8 | `SD` | No response |
| MPR | Pt-9 to Pt-16 | `MPR` | Major pathological response |
| pCR | Pt-17 to Pt-24 | `CR` | Pathological complete response |

## Repository layout

```
rectal-cancer-spatial-multiomics/
├── config.py, paths.example.yml    path registry: the single place that names every input file
├── reproduce/                      code of record
│   ├── common.py                   readers (obs-only access to .h5ad files), figure and summary helpers
│   ├── skny_distance.py            distance of grid squares from a region contour (grid analyses)
│   ├── fig1/ ... fig7/             main figures, one script per panel group (fig7/invitro_style.py: plot style of Fig. 7f)
│   └── supp/                       supplementary figures (_supp_common.py: readers shared by these scripts)
├── figure_notebooks/               executed notebooks, one per figure: run the scripts of reproduce/ and show the pictures
├── revision/                       analyses added during peer review
├── tests/validate_main_figures.py  compares the recomputed values with the published Source Data
├── envs/                           exports of the software environments that were used
├── environment.yml, requirements.txt   main environment, exact versions of the core packages
├── FIGURE_MAP.md, VALIDATION.md
├── images/                         graphical abstract
├── LICENSE, CITATION.cff, .zenodo.json
└── data/, results/, figures/       empty placeholders (contents not tracked)
```

## Data

### Access

| Data | Availability |
|------|--------------|
| Raw Xenium and Visium HD data | Controlled access: Japanese Genotype-phenotype Archive, study JGAS000945, dataset JGAD001089 (NBDC Human Database hum0461) |
| Processed count matrices and cell-level annotations (the `.h5ad` objects below) and the tables written by the original notebooks | To be released at publication; repository to be announced |
| Clinical table, per-patient genomic annotations | Controlled access, with the raw data; never distributed with this repository |
| PhenoCycler images | As stated in the Data availability statement of the article |
| In-vitro co-culture RNA-seq (count and TPM matrices) | Accession to be announced |
| TCGA / Human Protein Atlas, TRRUST, MSigDB, Enrichr libraries | Public downloads, see "Public resources" |

### Input files

Every input is named once, in `paths.example.yml` (key, default file name). The scripts read the processed objects; they do not start from the raw Xenium output (see "What is and is not reproducible").

| Key | Default file | Content | Used for |
|-----|--------------|---------|----------|
| `xenium_full_h5ad` | `integrate_adata_filtered.h5ad` | all QC-passed cells with major cell types | Figs. 1c, 2 |
| `xenium_tumor_h5ad` | `integrate_adata_filtered_tumor.h5ad` | tumor cells | Fig. 6 |
| `xenium_tumor_normal_h5ad` | `integrate_adata_filtered_tumor_normal.h5ad` | tumor and normal epithelial cells | Figs. 2c, 5a, 5e |
| `xenium_caf_h5ad` | `integrate_adata_filtered_caf.h5ad` | stromal cells with Leiden subclusters | Figs. 5a, 5e, 5f, 6 |
| `xenium_tcell_h5ad`, `xenium_myeloid_h5ad` | `integrate_adata_filtered_tcell.h5ad`, `integrate_adata_filtered_mye.h5ad` | T cells, myeloid cells with Leiden subclusters | supplementary figures |
| `xenium_annotated_h5ad` | `bicrc_integrated_annotated_.h5ad` | tumor, stromal, T and myeloid cells with the final subcluster names | Figs. 3, 4, 5i |
| `xenium_annotated_v1_h5ad` | `bicrc_integrated_annotated.h5ad` | same cells with the earlier subcluster names | Fig. 7b, 7d |
| `skny_tumor_grid_h5ad` | `BICRC_SKNY_tumor_{sample}.h5ad` | 10-um grids with the distance from the tumor contour; written by `reproduce/fig4/skny_tumor_grids.py` (with the expression per square: `--with-expression`) | Fig. 4c, Supplementary Fig. 5b; with expression: Supplementary Fig. 5c, d |
| `caf_tumor_integrate_h5ad` | `caf_tumor_integrate.h5ad` | NR resection samples: NR CAFs, pCR CAFs, tumor cells adjacent / not adjacent to NR CAFs, fibroblast squares; object written by the original notebook | Fig. 7e (analysis) |
| `cell_area_txt`, `cell_count_txt` | `cell_area.txt`, `cell_count.txt` | segmented cell area and number of cells per sample (Xenium run metrics) | Fig. 3c |
| `clinical_metadata_txt` | `bicrc_metadata.txt` | clinical table (relapse-free survival) | Fig. 5i |
| `exome_txt` | `exome.txt` | per-patient genomic annotations (KRAS, PIK3CA, mismatch-repair status) | Supplementary Fig. 1d |
| `tumor_bed_pt22_csv`, `tumor_bed_pt24_csv` | `tumor_bed_pt22.csv`, `tumor_bed_pt24.csv` | cell IDs inside the annotated tumor bed (Xenium Explorer selection) | Fig. 6 |
| `tcga_colon_postn_txt`, `tcga_rectum_postn_txt` | `crc_postn.txt`, `rect_postn.txt` | POSTN expression and survival, TCGA colon / rectum (public) | Fig. 5j |
| `trrust_tsv` | `trrust_rawdata.human.tsv` | TRRUST v2 (public) | Fig. 6e |
| `hallmark_gmt` | `MSigDB_Hallmark_2020.gmt` | Enrichr library MSigDB_Hallmark_2020 (public) | Supplementary Fig. 1e, revision analyses |
| `invitro_counts_tsv`, `invitro_tpm_tsv` | `gene_counts_featureCounts.tsv`, `gene_tpm_featureCounts.tsv` | in-vitro RNA-seq, gene counts and TPM of 36 samples | Fig. 7f |
| `invitro_hallmark_gmt` | `h.all.v2025.1.Hs.symbols.gmt` | MSigDB Hallmark v2025.1 (public) | Fig. 7f |
| `source_data_xlsx` | `Source_Data_main_figures.xlsx` | Source Data file published with the article | `tests/` |

Tables written by the original notebooks. Some published panels show results of steps that the scripts do not repeat (queries to the Enrichr web service, a permutation analysis) or that were saved by the original session; these tables are inputs:

| Key | Default file | Content | Used for |
|-----|--------------|---------|----------|
| `reactome_*_tsv` (4 files) | `reactome_NR_CAF_vs_Fibroblast.tsv`, `reactome_Fibroblast.tsv`, `reactome_NR_CAF_vs_pCR_CAF.tsv`, `reactome_pCR_CAF.tsv` | Enrichr results (Reactome_Pathways_2024) | Fig. 5g |
| `hallmark_enrichr_per_patient_tsv` | `individual_pathway_neighbor.tsv` | Enrichr results (MSigDB_Hallmark_2020, KEGG_2021_Human) per NR patient | Fig. 7d |
| `lr_significant_spots_txt`, `lr_pvalue_txt` | `all_lr_each_patients.txt`, `all_lr_each_p_patients.txt` | stLearn ligand-receptor result (significant spots, P values) | Fig. 7e |
| `fate_probability_tsv` | `fate_prob.tsv` | fate probabilities of the published trajectory session | Fig. 6c, 6d |
| `stories_potential_csv`, `neighbor_average_txt`, `nr_caf_vs_fibroblast_deg_tsv` | `umap_potential_sd_cr.csv`, `neghbor_ave.txt`, `NR_CAF_vs_Fibro.tsv` | tables used only to compare a recomputation with the original session | Figs. 6a, 4c, 5e |

The inputs of every supplementary panel are listed in `FIGURE_MAP.md`. The analyses added during revision read further inputs (the integrated Visium HD object and Space Ranger outputs, the Xenium output bundles, the PhenoCycler whole-slide images, public bulk and single-cell cohorts); their keys form the last block of `paths.example.yml` and are described in `revision/README.md`.

### Public resources

- **TCGA POSTN tables** (`crc_postn.txt`, `rect_postn.txt`): Human Protein Atlas (https://www.proteinatlas.org), gene POSTN, cancer section; the per-sample tables of the TCGA colon adenocarcinoma and rectum adenocarcinoma cohorts, saved as tab-separated text with the columns `Sample`, `Description` (age, sex, stage, vital status, follow-up in days) and `TPM`.
- **TRRUST v2** (`trrust_rawdata.human.tsv`): human TF-target table from https://www.grnpedia.org/trrust/.
- **Enrichr library** `MSigDB_Hallmark_2020` in GMT format from the Enrichr library page (https://maayanlab.cloud/Enrichr/#libraries).
- **MSigDB Hallmark v2025.1** (`h.all.v2025.1.Hs.symbols.gmt`) from https://www.gsea-msigdb.org/gsea/msigdb (registration required).
- **GENCODE v50** (GRCh38 primary assembly) for the upstream processing of the in-vitro RNA-seq; downloaded by `reproduce/fig7/invitro_upstream/02_reference.sh`.

## Installation

The analysis was run in several conda environments on one workstation (Ubuntu under WSL2, 32 cores, 62 GB RAM, one NVIDIA RTX 4090 with 24 GB). `envs/` holds the exports of these environments (`conda env export --no-builds` and the installed pip packages with their versions). Removed from the exports: the `prefix:` line of each conda export, and the entries of two of the authors' own packages (in the main environment, editable installs from development repositories), which no script of this repository imports.

| Environment | Files | Python | Used by | GPU |
|-------------|-------|--------|---------|-----|
| main (`deep`) | `environment.yml` (curated), `envs/deep.conda.yml`, `envs/deep.pip.txt` | 3.10.16 | `reproduce/` except the scripts below, `tests/`, most of `revision/` | only `reproduce/supp/sfig01c_patient_umaps.py` (two embeddings with rapids-singlecell 0.11.1; `--cpu` uses scanpy and was not run) |
| `skny` | `envs/skny.conda.yml`, `envs/skny.pip.txt` | 3.8.20 | `reproduce/fig4/skny_tumor_grids.py`, `reproduce/fig5/fig5a_grid_density.py`, `reproduce/fig5/fig5b_spatial_map.py`, `reproduce/fig7/fig7e_stlearn_ligand_receptor.py`, `reproduce/supp/sfig07_nrcaf_fibroblast_maps.py` (stlearn 0.4.12, skny 0.2.20, squidpy 1.2.3) | not needed |
| `stories-rsc-cuda126` | `envs/stories-rsc-cuda126.conda.yml`, `envs/stories-rsc-cuda126.pip.txt` | 3.10.19 | `reproduce/fig6/fig6_stories_trajectory.py` (also Supplementary Fig. 10a-c), `revision/r1_05_*.py`, `r1_05c_*.py`, `r1_05e_*.py` (stories-jax 0.1.1, jax 0.4.26, cellrank 2.0.7, rapids-singlecell 0.13.1) | CUDA 12 GPU (see below) |
| in-vitro RNA-seq | `envs/invitro.pip.txt` | 3.12.4 | `reproduce/fig7/fig7f_invitro_*.py` (gseapy 1.3.1, pydeseq2 0.5.4) | not needed |
| `bpy` | `envs/bpy.conda.yml`, `envs/bpy.pip.txt` | 3.11.14 | `revision/r1_05d_blender_render.py`, `r1_05f_blender_fig6a.py` (bpy 4.5.4) | optional |
| `pytorch_gpu` | `envs/pytorch_gpu.conda.yml`, `envs/pytorch_gpu.pip.txt` | 3.10.16 | label transfer of `revision/r2_02_label_transfer.py` (scvi-tools 1.3.3, torch 2.5.0) | CUDA GPU |
| `spatial_cuda` | `envs/spatial_cuda.conda.yml`, `envs/spatial_cuda.pip.txt` | see file | environment in which parts of the original notebooks were executed; no script of this repository needs it | CUDA GPU |

```bash
conda env create -f environment.yml     # main environment, exact versions of the core packages
conda activate rcsm
```

`environment.yml` was written from the export of the main environment and has not been test-installed on a clean machine; `envs/deep.pip.txt` is the complete record.

GPU requirements. The trajectory model (Fig. 6) is fitted with JAX on a CUDA GPU (about 12 min on the RTX 4090) and uses the GPU Leiden clustering of rapids-singlecell; JAX also runs on a CPU (slow) and `--leiden scanpy` replaces the GPU clustering by scanpy's, which does not give the same clusters. `reproduce/supp/sfig01c_patient_umaps.py` recomputes two embeddings with rapids-singlecell on the GPU (a few seconds; `--cpu` uses scanpy instead and was not run). The original notebooks used rapids-singlecell on the GPU for PCA, neighbour graphs, Leiden clustering and UMAP of the full data set. All other scripts of `reproduce/` run on a CPU; the largest needs about 7 GB of memory, because the `.h5ad` files are read column- or row-wise instead of being loaded whole. GPU steps of `revision/`: see `revision/README.md`.

## Configuration

```bash
cp paths.example.yml paths.yml     # git-ignored
# edit data_dir (processed objects and tables) and out_dir (everything written by the scripts)
python config.py                   # prints every key with its resolved path and whether the file exists
```

Alternatively set `RCSM_PATHS=/path/to/your/paths.yml`. A single entry can be overridden with an environment variable `RCSM_<KEY>` (for example `RCSM_XENIUM_FULL_H5AD`). No script contains a path of its own.

## Reproducing the figures

Each script is run from the repository root, writes its figures and tables to `<out_dir>/<figure>/` and a small summary (test, n, statistic, P value, run time) to `<out_dir>/summary/<panel>.json`:

```bash
python reproduce/fig2/fig2def_composition.py
python tests/validate_main_figures.py       # compares the outputs with the published Source Data
```

Run times and peak memory measured on the workstation above:

| Script | Panels | Environment | Run time | Peak memory |
|--------|--------|-------------|----------|-------------|
| `fig1/fig1c_sample_inventory.py` | 1c (Xenium row) | main | 9 s | 0.8 GB |
| `fig2/fig2a_umap.py` | 2a | main | 21 s | 1.9 GB |
| `fig2/fig2c_spatial_maps.py` | 2c | main | 89 s | 2.2 GB |
| `fig2/fig2def_composition.py` | 2d, 2e, 2f | main | 16 s | 1.4 GB |
| `fig3/fig3a_subcluster_umap.py` | 3a | main | 12 s | 1.2 GB |
| `fig3/fig3b_umap_density.py` | 3b | main | 9 min | 2.5 GB |
| `fig3/fig3c_subcluster_density_timecourse.py` | 3c | main | 24 s | 1.1 GB |
| `fig4/fig4a_tumor_adjacency.py` | 4a | main | 3.5 min | 1.7 GB |
| `fig4/skny_tumor_grids.py` | grids for 4c | `skny` | 17 min | 1.6 GB |
| `fig4/fig4c_neighborhood_heatmap.py` | 4c | main | 1 min | 1.5 GB |
| `fig5/fig5a_grid_density.py` | 5a | `skny` | 10 min | 2.0 GB |
| `fig5/fig5b_spatial_map.py` | 5b | `skny` | 5 s | 0.4 GB |
| `fig5/fig5e_volcano_nrcaf_vs_fibroblast.py` | 5e | main or `skny` | 53 s | 1.3 GB |
| `fig5/fig5f_volcano_nrcaf_vs_pcrcaf.py` | 5f | main | 18 s | 2.9 GB |
| `fig5/fig5g_reactome_dotplot.py` | 5g | main | 2 s | 0.2 GB |
| `fig5/fig5i_km_postn_cohort.py` | 5i | main | 22 s | 1.8 GB |
| `fig5/fig5j_km_postn_tcga.py` | 5j | main | 2 s | 0.3 GB |
| `fig6/fig6_stories_trajectory.py` | 6a, 6e (model; table of 6c, 6d); Supplementary Fig. 10a-c | `stories-rsc-cuda126`, GPU | 36-41 min | 16.5 GB |
| `fig6/fig6cd_fate_probability.py` | 6c, 6d | main | 6 s | 0.8 GB |
| `fig7/fig7bd_tumor_adjacent_to_nrcaf.py` | 7b, 7d | main | 8 min | 4.1 GB |
| `fig7/fig7e_ligand_receptor_heatmap.py` | 7e | main | 3 s | 0.3 GB |
| `fig7/fig7e_stlearn_ligand_receptor.py` | 7e (analysis; one patient) | `skny` | 49 s | 3.5 GB |
| `fig7/fig7f_invitro_emt_analysis.py` | 7f (analysis) | in-vitro | 3.7 min | 6.7 GB |
| `fig7/fig7f_invitro_panel.py --annot-time --hallmark-gsea --tight` | 7f | in-vitro | 8 s | 0.3 GB |
| `supp/sfig01a_marker_umaps.py` | S1a | main | 1.5 min | 2.9 GB |
| `supp/sfig01c_patient_umaps.py` | S1c | main, GPU | 30 s | 3.7 GB |
| `supp/sfig01d_genomic_alterations.py` | S1d | main | 10 s | 1.2 GB |
| `supp/sfig01e_pathway_scores.py --workers 12` | S1e | main | 33 min (6.5 CPU-hours) | 0.8 GB per process |
| `supp/sfig02_subcluster_umaps_dotplots.py` | S2a-e | main | 7-10 min | 4.6 GB |
| `supp/sfig04_subcluster_abundance.py` | S4a-c | main | 22 s | 1.2 GB |
| `supp/sfig05ab_nr_populations.py` | S5a, b | main | 15 s | 1.0 GB |
| `supp/sfig05cd_ligand_receptor.py` | S5c, d | main | 5-11 min | 5.7 GB |
| `supp/sfig07_nrcaf_fibroblast_maps.py` | S7 | `skny` | 11 s | 0.5 GB |

Order: `skny_tumor_grids.py` before `fig4c_neighborhood_heatmap.py` and `supp/sfig05ab_nr_populations.py`; `fig5a_grid_density.py` before `fig5b_spatial_map.py`, `fig5e_volcano_nrcaf_vs_fibroblast.py` and `supp/sfig07_nrcaf_fibroblast_maps.py` (per-square tables); `fig7f_invitro_emt_analysis.py` before `fig7f_invitro_panel.py`. `supp/sfig05cd_ligand_receptor.py` needs the grids with the expression per square (`skny_tumor_grids.py --with-expression`, about 32 GB of memory; not run for this release, the grid files of the original analysis were used). The scripts of the analyses added during revision are listed in `revision/README.md`, their run times in `VALIDATION.md`.

### Figure notebooks

`figure_notebooks/Fig1.ipynb` to `Fig7.ipynb` and `Supplementary_Figures.ipynb` run the scripts above panel by panel and are stored with their outputs (run time, summary of each script, pictures reduced to a width of 1,300 pixels). To run them, start Jupyter in the main environment from `figure_notebooks/`; the names of the other conda environments are read from the environment variables listed in `figure_notebooks/nbhelper.py`.

`figure_notebooks/Supplementary_Fig3_*.ipynb`, `Fig6_*`, `Fig8_*`, `Fig10d_*`, `Fig11a_*` and `Fig12_*` are executed copies of the notebook sources of `revision/` (`revision/README.md` describes how they are run). Only the pictures of the published supplementary panels are stored in them; the tables these notebooks print hold values per sample and are left out.

## What is and is not reproducible

**Recomputed and equal to the published values** (details and numbers in `VALIDATION.md`): Figs. 1c (Xenium row), 2d-f, 3c, 4a, 4c, 5a, 5e, 5f, 5i, 5j, 6d, 7b and 7f. The scripts follow the original notebook cells (same functions, parameters, seeds, thresholds and order of operations); the header of each script names the working notebook and the cells it follows, and states every difference from a cell, such as reading only the columns that are needed (Fig. 5j: the pairing of samples and survival records was corrected). The working notebooks themselves, whose stored outputs show values per patient, are not part of this repository.

**Redrawn and compared with the output stored in the original notebook**: Figs. 2a, 2c, 3a (by eye) and 5b (pixel values). Fig. 3b is a reconstruction (the cell that drew the published panel is not in the saved notebook).

**Drawn from tables saved by the original notebooks** (the step behind the table is not repeated):

- Figs. 5g and 7d: the enrichment tables are answers of the Enrichr web service (gseapy.enrichr). The scripts recompute the gene lists and read the saved answers; `--query-enrichr` submits the lists again and was not run for this release, because the service and its libraries change over time.
- Fig. 7e: the heatmap is drawn from the two tables written by the stLearn ligand-receptor analysis. The list of pairs and the number of permutations of the run that produced these tables are not recorded, and the analysis draws random pairs and permutations without a seed. `fig7e_stlearn_ligand_receptor.py` holds the cell as it was saved; a test run for one patient did not return the published values (`VALIDATION.md`).

**Trajectory analysis (Fig. 6, Supplementary Fig. 10a-c)**: `fig6_stories_trajectory.py` re-runs the model. On the workstation of the original analysis (same GPU, same environment) the re-run returned the potential and the fate probabilities of the published session, and two runs gave identical tables (`VALIDATION.md`); on other hardware or library versions small numerical differences are expected, and the P values of Fig. 6d depend on differences of the order of 1e-5 between fate probabilities close to 1. The enrichment table behind Fig. 6e was not saved by the original session; the re-run returned the 20 transcription factors of each branch in the published order, and the genes of Supplementary Fig. 10b, c in the published order.

**Supplementary figures**: Supplementary Figs. 1a, 1c-e, 2, 4, 5 and 7 are redrawn by `reproduce/supp/` and were compared with the published panels, with the pictures stored in the original notebooks or with the P values printed in the panels (`VALIDATION.md`, section 5). For some panels the plotted state of the notebook was not saved and was established from the published picture (Supplementary Figs. 2a, 2e, 7 and 10a-c); this is stated in the header of the script. Supplementary Figs. 3, 6, 8, 10d, 11a and 12 are produced by `revision/`. There is no script for Supplementary Fig. 11b (answers of the Enrichr web service that were not saved) and 11c (stLearn analysis whose settings are not recorded).

**Not reproducible from this repository**:

- Fig. 7g (clonogenic survival): experimental data, not an output of code.
- Image panels (H&E, PhenoCycler and Xenium images: Figs. 2b, 3d, 4d, 4e, 5a images, 5d, 5h, 7c) were exported from image viewers (Xenium Explorer, QuPath) and arranged in PowerPoint; schematics (Figs. 1a, 1b, 4b, 5c, 6b, 7a) were drawn by hand; the rows of Fig. 1c other than the Xenium row come from the clinical table and the sample inventory.
- Processing from the raw Xenium output to the processed objects (quality control, integration, GPU-accelerated clustering, annotation) is not part of this release; the scripts start from the processed objects named above.
- Upstream processing of the in-vitro RNA-seq (FASTQ to count and TPM matrices) is recorded in `reproduce/fig7/invitro_upstream/` as it was run on an HPC cluster; it was not re-run for this release.

## Analyses added during revision

`revision/` contains the analyses that were added during peer review: validation in the Visium HD data, PhenoCycler protein quantification, comparison with published CAF and macrophage programmes, patient-wise trajectories, statistical models and public bulk cohorts. `revision/README.md` lists the steps of every analysis, their inputs and how to run them; `FIGURE_MAP.md` maps them to Supplementary Figs. 3, 6, 8, 10d, 11a and 12; the comparison with the saved result tables is in `VALIDATION.md`, section 6. Of 44 scripts, 23 were run for this release and 21 were not (GPU model fits, image registration, steps that hold a complete object in memory, downloads); the steps downstream of these were run on the tables saved by the original analysis.

## License and citation

MIT License (see `LICENSE`). Citation metadata: `CITATION.cff`. Version 1.0.0 of this repository is archived at Zenodo (https://doi.org/10.5281/zenodo.25030001) and is referenced in the article.

## Contributors

- [Shunsuke A Sakai](https://github.com/shusakai)
