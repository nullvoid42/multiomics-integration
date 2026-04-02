# Multi-Omics Integration Pipeline: Transcriptomics + Metabolomics

> 🔬 Day 7 of Omics Case Study Week | Integrated Multi-Omics Analysis

## Overview

A comprehensive Python pipeline for integrated analysis of transcriptomics and metabolomics data. Supports:

- **Data normalization**: CPM/TPM (RNA-seq), TIC/median (metabolomics)
- **Differential analysis**: t-test with BH correction (DEGs + DAMs)
- **Correlation analysis**: Pearson/Spearman gene-metabolite correlations
- **Integration**: PLS-DA, PCA of combined data
- **Network analysis**: Gene-metabolite correlation networks
- **Visualization**: Volcano plots, heatmaps, PCA, networks, HTML reports

## Installation

```bash
# Create conda environment
conda env create -n multiomics -f environment.yml
conda activate multiomics

# Or with pip
pip install pandas numpy scipy scikit-learn matplotlib seaborn statsmodels networkx
```

## Quick Start

```bash
# Run with example data structure
python multiomics_pipeline.py \
    --rnaseq data/rnaseq_counts.csv \
    --metabolomics data/metabolomics_abundance.csv \
    --metadata data/metadata.tsv \
    --group-column group \
    --group1 control \
    --group2 treatment \
    --output results/
```

## Input Data Format

### RNA-seq Count Matrix (CSV/TSV)
```
            Sample1  Sample2  Sample3  ...
GENE1       1234     2345     4567     ...
GENE2       567      890      1234     ...
...
```

### Metabolomics Abundance Matrix (CSV/TSV)
```
            Sample1  Sample2  Sample3  ...
Metabolite1 123.45   234.56   456.78  ...
Metabolite2 67.89    45.67     89.01   ...
...
```

### Metadata (CSV/TSV)
```
            group  age  sex
Sample1     control  25    M
Sample2     control  30    F
Sample3     treatment 28   M
...
```

## Output Structure

```
results/
├── figures/
│   ├── pca_combined.png           # Combined PCA
│   ├── volcano_rnaseq.png         # RNA-seq volcano
│   ├── volcano_metabolomics.png  # Metabolomics volcano
│   ├── correlation_heatmap.png    # Top correlations
│   └── correlation_network.png    # Network visualization
├── tables/
│   ├── rnaseq_normalized.csv
│   ├── metabolomics_normalized.csv
│   ├── rnaseq_differential.csv
│   ├── metabolomics_differential.csv
│   ├── correlations_all.csv
│   ├── correlations_significant.csv
│   └── correlation_network.graphml
├── multiomics_report.html        # Summary HTML report
└── pipeline_log.txt
```

## Workflow

```
┌─────────────────────────────────────────────────────────────┐
│              Multi-Omics Integration Pipeline                │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  [1] Data Loading                                            │
│      • RNA-seq: raw counts                                  │
│      • Metabolomics: peak abundances                        │
│      • Metadata: sample annotations                          │
│          ↓                                                    │
│  [2] Normalization                                           │
│      • RNA-seq: CPM, TPM, VST                               │
│      • Metabolomics: TIC, median, PQNorm                     │
│          ↓                                                    │
│  [3] Differential Analysis                                   │
│      • DEGs: t-test + BH correction                          │
│      • DAMs: t-test + BH correction                          │
│          ↓                                                    │
│  [4] Correlation Analysis                                    │
│      • Gene-Metabolite: Spearman/Pearson                    │
│      • FDR-corrected p-values                               │
│          ↓                                                    │
│  [5] Integration                                             │
│      • PLS-DA (Partial Least Squares)                       │
│      • Combined PCA                                          │
│      • VIP scores                                            │
│          ↓                                                    │
│  [6] Network Analysis                                        │
│      • Correlation network (Gene-Metabolite)                │
│      • Hub node identification                               │
│          ↓                                                    │
│  [7] Visualization & Report                                  │
│      • Volcano plots, heatmaps, PCA, networks               │
│      • HTML summary report                                   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--corr-method` | spearman | Correlation method |
| `--corr-threshold` | 0.7 | Correlation threshold |
| `--norm-rna` | cpm | RNA-seq normalization |
| `--norm-metab` | tic | Metabolomics normalization |

## Methods Explained

### PLS-DA (Partial Least Squares Discriminant Analysis)

PLS-DA finds latent components that maximize separation between groups while modeling the relationship between X (features) and Y (group labels).

**VIP (Variable Importance in Projection)**: Measures feature importance in PLS-DA. VIP > 1 is typically considered significant.

### Correlation Network

Gene-metabolite correlations form a bipartite network where:
- Nodes: genes or metabolites
- Edges: significant correlations (|r| > threshold)
- Edge weight: correlation magnitude
- Edge color: red (positive), blue (negative)

Hub nodes (high degree) represent key regulatory molecules.

## Example Analysis

See `examples/` directory for synthetic example data and walkthrough.

## Dependencies

- Python 3.8+
- pandas, numpy, scipy
- scikit-learn
- matplotlib, seaborn
- statsmodels (for p-value adjustment)
- networkx (for network analysis)

## References

- Chong J, et al. (2018). MetaboAnalyst 4.0: towards more transparent and integrative metabolomics analysis. NAR.
- Rohart F, et al. (2017). mixOmics: An R package for omics feature selection and multiple data integration. PLOS Comput Biol.

---

🦞 **Author**: GavinClaw  
📅 **Date**: 2026-04-02
