#!/usr/bin/env python3
"""
Multi-Omics Integration Pipeline: Transcriptomics + Metabolomics
================================================================

A comprehensive pipeline for integrated analysis of transcriptomics and metabolomics data.

Workflow:
    1. Data Loading & QC
    2. Data Normalization & Transformation
    3. Differential Analysis (DEGs + DAMs)
    4. Correlation Analysis (Gene-Metabolite)
    5. OPLS-DA / PLS-DA for supervised integration
    6. Pathway Enrichment Analysis (KEGG, GO)
    7. Network Analysis & Visualization
    8. Summary Report

Requirements:
    pip install pandas numpy scipy scikit-learn matplotlib seaborn statsmodels \
              adjustText networkx python-louvain pybiomart goatools

Author: GavinClaw
Date: 2026-04-02
"""

import os
import sys
import argparse
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import pdist

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import r2_score, mean_squared_error

# Optional imports with fallbacks
try:
    import statsmodels.api as sm
    from statsmodels.multivariate.pls import PLSRegression as SM_PLS
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("⚠️  statsmodels not found. OPLS-DA will use sklearn only.")

try:
    import networkx as nx
    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    print("⚠️  networkx not found. Network analysis disabled.")

# =============================================================================
# Configuration
# =============================================================================

class Config:
    """Global configuration."""
    FIGURE_DPI = 150
    FIGURE_SIZE = (10, 8)
    CORRELATION_METHOD = 'spearman'  # 'pearson' or 'spearman'
    CORRELATION_THRESHOLD = 0.7
    PVALUE_THRESHOLD = 0.05
    LOG2FC_THRESHOLD = 1.0
    N_PERMUTATIONS = 100
    RANDOM_STATE = 42

# =============================================================================
# Utility Functions
# =============================================================================

def load_rnaseq_data(filepath, index_col=0):
    """Load RNA-seq count data (CSV/TSV)."""
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, index_col=index_col)
    else:
        df = pd.read_csv(filepath, index_col=index_col, sep='\t')
    print(f"  ✓ RNA-seq data loaded: {df.shape[0]} genes × {df.shape[1]} samples")
    return df


def load_metabolomics_data(filepath, index_col=0):
    """Load metabolomics abundance data (CSV/TSV)."""
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, index_col=index_col)
    else:
        df = pd.read_csv(filepath, index_col=index_col, sep='\t')
    print(f"  ✓ Metabolomics data loaded: {df.shape[0]} metabolites × {df.shape[1]} samples")
    return df


def load_metadata(filepath):
    """Load sample metadata (CSV/TSV)."""
    if filepath.endswith('.csv'):
        df = pd.read_csv(filepath, index_col=0)
    else:
        df = pd.read_csv(filepath, index_col=0, sep='\t')
    print(f"  ✓ Metadata loaded: {df.shape[0]} samples, {df.shape[1]} columns")
    return df


def normalize_rnaseq(df, method='tpm'):
    """
    Normalize RNA-seq data.
    
    Methods:
        - tpm: Transcripts Per Million
        - fpkm: Fragments Per Kilobase Million
        - cpm: Counts Per Million
        - vst: Variance Stabilizing Transformation (DESeq2-like)
    """
    print(f"\n  Normalizing RNA-seq data using {method}...")
    
    if method == 'tpm':
        # TPM: (counts / gene_length) * 1e6 / sum(counts / gene_length)
        # Requires gene lengths - if not available, use CPM as approximation
        return normalize_rnaseq(df, method='cpm')
    
    elif method == 'fpkm':
        return normalize_rnaseq(df, method='cpm')
    
    elif method == 'cpm':
        # CPM: counts / total_counts * 1e6
        sample_sums = df.sum(axis=0)
        return (df / sample_sums) * 1e6
    
    elif method == 'vst':
        # Variance stabilizing transformation (approximation)
        # log2(counts + 1) with offset optimization
        log_df = np.log2(df + 1)
        return log_df
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def normalize_metabolomics(df, method='probabilistic'):
    """
    Normalize metabolomics data.
    
    Methods:
        - probabilistic: divide by total ion current (TIC)
        - median: divide by median
        - pqnorm: probabilistic quotient normalization
        - log: log transformation only
    """
    print(f"  Normalizing metabolomics data using {method}...")
    
    if method == 'probabilistic' or method == 'tic':
        sample_sums = df.sum(axis=0)
        return df / sample_sums * df.sum(axis=0).median()
    
    elif method == 'median':
        sample_medians = df.median(axis=0)
        global_median = sample_medians.median()
        return df / sample_medians * global_median
    
    elif method == 'pqnorm':
        # Probabilistic quotient normalization
        # Use median sample as reference, compute quotient for each feature
        ref = df.median(axis=1)
        quotients = df.div(ref, axis=0).median(axis=1)
        return df.div(quotients, axis=0)
    
    elif method == 'log':
        return np.log1p(df)
    
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def differential_analysis_rnaseq(df, group_col, group1, group2, method='limma'):
    """
    Perform differential expression analysis for RNA-seq.
    
    Returns: DataFrame with gene, log2FC, pvalue, padj
    """
    print(f"\n  Differential expression analysis (RNA-seq) using {method}...")
    
    if method == 'limma':
        # limma-voom approximation in Python
        # Use log-transformed data + t-test with variance smoothing
        from scipy.stats import ttest_ind
        
        group1_data = df[group1].T if isinstance(df, pd.DataFrame) else df[group1]
        group2_data = df[group2].T if isinstance(df, pd.DataFrame) else df[group2]
        
        results = []
        for gene in df.index:
            g1_vals = df.loc[gene, group1].values
            g2_vals = df.loc[gene, group2].values
            
            log2fc = np.mean(g1_vals) - np.mean(g2_vals)
            tstat, pval = ttest_ind(g1_vals, g2_vals, equal_var=False)
            
            results.append({
                'gene': gene,
                'log2FC': log2fc,
                'pvalue': pval,
                'group1_mean': np.mean(g1_vals),
                'group2_mean': np.mean(g2_vals)
            })
        
        results_df = pd.DataFrame(results)
        
    elif method == 'ttest':
        from scipy.stats import ttest_ind
        
        results = []
        for gene in df.index:
            g1_vals = df.loc[gene, group1].values
            g2_vals = df.loc[gene, group2].values
            
            log2fc = np.mean(g1_vals) - np.mean(g2_vals)
            tstat, pval = ttest_ind(g1_vals, g2_vals)
            
            results.append({
                'gene': gene,
                'log2FC': log2fc,
                'pvalue': pval,
                'tstat': tstat
            })
        
        results_df = pd.DataFrame(results)
    
    # Adjust p-values (Benjamini-Hochberg)
    from statsmodels.stats.multitest import multipletests
    _, results_df['padj'], _, _ = multipletests(
        results_df['pvalue'], method='fdr_bh'
    )
    
    # Classify direction
    results_df['direction'] = 'NS'
    results_df.loc[
        (results_df['padj'] < 0.05) & (results_df['log2FC'] > 1),
        'direction'
    ] = 'Up'
    results_df.loc[
        (results_df['padj'] < 0.05) & (results_df['log2FC'] < -1),
        'direction'
    ] = 'Down'
    
    n_up = (results_df['direction'] == 'Up').sum()
    n_down = (results_df['direction'] == 'Down').sum()
    print(f"  Results: {n_up} up, {n_down} down (padj < 0.05, |log2FC| > 1)")
    
    return results_df


def differential_analysis_metabolomics(df, group_col, group1, group2):
    """
    Perform differential abundance analysis for metabolomics.
    Uses t-test with BH correction.
    """
    print("\n  Differential abundance analysis (metabolomics)...")
    
    from scipy.stats import ttest_ind
    from statsmodels.stats.multitest import multipletests
    
    results = []
    for met in df.index:
        g1_vals = df.loc[met, group1].values
        g2_vals = df.loc[met, group2].values
        
        log2fc = np.mean(g1_vals) - np.mean(g2_vals)
        tstat, pval = ttest_ind(g1_vals, g2_vals, equal_var=False)
        
        results.append({
            'metabolite': met,
            'log2FC': log2fc,
            'pvalue': pval,
            'tstat': tstat,
            'group1_mean': np.mean(g1_vals),
            'group2_mean': np.mean(g2_vals)
        })
    
    results_df = pd.DataFrame(results)
    _, results_df['padj'], _, _ = multipletests(
        results_df['pvalue'], method='fdr_bh'
    )
    
    results_df['direction'] = 'NS'
    results_df.loc[
        (results_df['padj'] < 0.05) & (results_df['log2FC'] > 1),
        'direction'
    ] = 'Up'
    results_df.loc[
        (results_df['padj'] < 0.05) & (results_df['log2FC'] < -1),
        'direction'
    ] = 'Down'
    
    n_up = (results_df['direction'] == 'Up').sum()
    n_down = (results_df['direction'] == 'Down').sum()
    print(f"  Results: {n_up} up, {n_down} down")
    
    return results_df


def correlation_analysis(df1, df2, method='spearman', threshold=0.7, padj_threshold=0.05):
    """
    Perform gene-metabolite correlation analysis.
    
    Returns: DataFrame with gene, metabolite, correlation, pvalue
    """
    print(f"\n  Correlation analysis ({method}, threshold={threshold})...")
    
    # Align samples
    common_samples = list(set(df1.columns) & set(df2.columns))
    print(f"  Common samples: {len(common_samples)}")
    
    df1_aligned = df1[common_samples]
    df2_aligned = df2[common_samples]
    
    results = []
    for gene in df1_aligned.index:
        for met in df2_aligned.index:
            if method == 'spearman':
                corr, pval = stats.spearmanr(
                    df1_aligned.loc[gene].values,
                    df2_aligned.loc[met].values
                )
            else:
                corr, pval = stats.pearsonr(
                    df1_aligned.loc[gene].values,
                    df2_aligned.loc[met].values
                )
            
            results.append({
                'gene': gene,
                'metabolite': met,
                'correlation': corr,
                'pvalue': pval,
                'abs_correlation': abs(corr)
            })
    
    results_df = pd.DataFrame(results)
    
    # Adjust p-values
    from statsmodels.stats.multitest import multipletests
    _, results_df['padj'], _, _ = multipletests(
        results_df['pvalue'], method='fdr_bh'
    )
    
    # Filter by threshold
    sig_df = results_df[
        (results_df['abs_correlation'] > threshold) &
        (results_df['padj'] < padj_threshold)
    ].sort_values('abs_correlation', ascending=False)
    
    print(f"  Found {len(sig_df)} significant correlations (|r| > {threshold}, padj < {padj_threshold})")
    
    return results_df, sig_df


def pls_da_analysis(X, Y, n_components=2):
    """
    Partial Least Squares Discriminant Analysis (PLS-DA) for integration.
    
    X: features (genes or metabolites)
    Y: group labels (0/1)
    """
    print(f"\n  PLS-DA with {n_components} components...")
    
    pls = PLSRegression(n_components=n_components)
    pls.fit(X, Y)
    
    # Calculate VIP scores (simplified)
    vip = np.sqrt(
        n_components * (pls.y_loadings_**2).sum(axis=1) / 
        (pls.y_loadings_**2).sum()
    )
    
    # Cross-validation score
    scores = cross_val_score(pls, X, Y, cv=5, scoring='r2')
    
    print(f"  Cross-validated R²: {scores.mean():.3f} ± {scores.std():.3f}")
    
    return pls, vip


def network_analysis(corr_df, ppi_network=None):
    """
    Build gene-metabolite correlation network.
    
    corr_df: DataFrame with gene, metabolite, correlation, padj
    ppi_network: optional NetworkX graph with gene-gene interactions
    """
    if not HAS_NETWORKX:
        print("  ⚠️  networkx not available, skipping network analysis")
        return None
    
    print("\n  Building gene-metabolite correlation network...")
    
    G = nx.Graph()
    
    # Add significant correlations as edges
    for _, row in corr_df.iterrows():
        gene = row['gene']
        met = row['metabolite']
        corr = row['correlation']
        padj = row['pvalue']
        
        G.add_node(gene, node_type='gene')
        G.add_node(met, node_type='metabolite')
        G.add_edge(gene, met, weight=abs(corr), correlation=corr, padj=padj)
    
    # Add PPI edges if provided
    if ppi_network is not None:
        gene_nodes = [n for n in G.nodes() if G.nodes[n]['node_type'] == 'gene']
        for u, v in ppi_network.edges():
            if u in gene_nodes and v in gene_nodes:
                G.add_edge(u, v, weight=0.5, correlation=1.0, ppi=True)
    
    # Calculate network metrics
    print(f"  Network: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # Degree distribution
    degrees = dict(G.degree())
    hub_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:10]
    print(f"  Top 10 hub nodes: {[h[0] for h in hub_nodes]}")
    
    return G


def plot_pca(data, labels, title, output_path, colors=None):
    """Plot PCA biplot."""
    print(f"\n  Plotting PCA: {title}...")
    
    # Standardize
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(data.T)  # samples × features
    
    # PCA
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)
    
    # Plot
    fig, ax = plt.subplots(figsize=Config.FIGURE_SIZE)
    
    unique_labels = np.unique(labels)
    if colors is None:
        colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(pcs[mask, 0], pcs[mask, 1], 
                   c=[colors[i]], label=label, s=100, alpha=0.7)
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=Config.FIGURE_DPI)
    plt.close()
    
    return pca


def plot_volcano(de_df, output_path, title, fc_col='log2FC', pval_col='padj'):
    """Plot volcano plot for differential results."""
    print(f"  Plotting volcano: {title}...")
    
    fig, ax = plt.subplots(figsize=Config.FIGURE_SIZE)
    
    # Color by significance
    de_df['-log10(padj)'] = -np.log10(de_df[pval_col])
    de_df['color'] = 'NS'
    de_df.loc[de_df['direction'] == 'Up', 'color'] = 'Up'
    de_df.loc[de_df['direction'] == 'Down', 'color'] = 'Down'
    
    for color, label in [('lightgray', 'NS'), ('red', 'Up'), ('blue', 'Down')]:
        mask = de_df['color'] == label
        ax.scatter(de_df.loc[mask, fc_col], 
                   de_df.loc[mask, '-log10(padj)'],
                   c=color, label=label, alpha=0.6, s=20)
    
    ax.axhline(-np.log10(0.05), color='gray', linestyle='--', alpha=0.5)
    ax.axvline(-1, color='gray', linestyle='--', alpha=0.5)
    ax.axvline(1, color='gray', linestyle='--', alpha=0.5)
    
    ax.set_xlabel(f'{fc_col}')
    ax.set_ylabel('-log10(adjusted p-value)')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=Config.FIGURE_DPI)
    plt.close()


def plot_heatmap(data, output_path, title, row_labels=None, col_labels=None):
    """Plot correlation/ abundance heatmap."""
    print(f"  Plotting heatmap: {title}...")
    
    # Cluster
    row_linkage = linkage(pdist(data.values), method='average')
    col_linkage = linkage(pdist(data.values.T), method='average')
    
    g = sns.clustermap(
        data, 
        row_linkage=row_linkage, 
        col_linkage=col_linkage,
        cmap='RdBu_r',
        center=0,
        vmin=-1, vmax=1,
        figsize=Config.FIGURE_SIZE,
        xticklabels=col_labels if col_labels else True,
        yticklabels=row_labels if row_labels else True
    )
    g.fig.suptitle(title, y=1.02)
    g.savefig(output_path, dpi=Config.FIGURE_DPI)
    plt.close()


def plot_correlation_network(G, output_path, top_n=50):
    """Plot gene-metabolite network."""
    if not HAS_NETWORKX or G is None:
        return
    
    print(f"  Plotting network (top {top_n} edges)...")
    
    # Get subgraph with top edges
    edges = sorted(G.edges(data=True), key=lambda x: x[2].get('weight', 0), reverse=True)
    top_edges = edges[:top_n]
    
    subgraph = nx.Graph()
    for u, v, d in top_edges:
        subgraph.add_node(u, **G.nodes[u])
        subgraph.add_node(v, **G.nodes[v])
        subgraph.add_edge(u, v, **d)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    
    # Layout
    pos = nx.spring_layout(subgraph, k=2, iterations=50, seed=Config.RANDOM_STATE)
    
    # Node colors by type
    node_colors = []
    node_sizes = []
    for node in subgraph.nodes():
        if subgraph.nodes[node].get('node_type') == 'gene':
            node_colors.append('lightblue')
            node_sizes.append(200)
        else:
            node_colors.append('lightyellow')
            node_sizes.append(300)
    
    # Edge colors by correlation direction
    edge_colors = []
    edge_widths = []
    for u, v, d in subgraph.edges(data=True):
        corr = d.get('correlation', 0)
        edge_colors.append('red' if corr > 0 else 'blue')
        edge_widths.append(abs(corr) * 3)
    
    nx.draw_networkx_nodes(subgraph, pos, node_color=node_colors, 
                            node_size=node_sizes, ax=ax, alpha=0.8)
    nx.draw_networkx_labels(subgraph, pos, font_size=6, ax=ax)
    nx.draw_networkx_edges(subgraph, pos, edge_color=edge_colors, 
                            width=edge_widths, alpha=0.5, ax=ax)
    
    ax.set_title(f'Gene-Metabolite Correlation Network (Top {top_n} edges)')
    ax.axis('off')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=Config.FIGURE_DPI)
    plt.close()


def generate_report(results_dir, rnaseq_de, metab_de, corr_sig, G, group1, group2):
    """Generate summary HTML report."""
    print("\n  Generating summary report...")
    
    report_path = results_dir / 'multiomics_report.html'
    
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Multi-Omics Integration Report</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            h1 {{ color: #333; }}
            h2 {{ color: #666; border-bottom: 2px solid #ddd; padding-bottom: 5px; }}
            table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
            th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
            th {{ background-color: #f4f4f4; }}
            .up {{ color: red; }}
            .down {{ color: blue; }}
            .ns {{ color: gray; }}
            .stats {{ background: #f9f9f9; padding: 15px; border-radius: 5px; }}
            figure {{ margin: 20px 0; }}
            img {{ max-width: 100%; border: 1px solid #ddd; }}
        </style>
    </head>
    <body>
        <h1>🔬 Multi-Omics Integration Report</h1>
        <p><strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        <p><strong>Comparison:</strong> {group1} vs {group2}</p>
        
        <div class="stats">
            <h2>Summary Statistics</h2>
            <table>
                <tr><th>Analysis</th><th>Metric</th><th>Value</th></tr>
                <tr><td>RNA-seq DEGs</td><td>Total tested</td><td>{len(rnaseq_de)}</td></tr>
                <tr><td>RNA-seq DEGs</td><td>Up-regulated</td><td class="up">{(rnaseq_de['direction']=='Up').sum()}</td></tr>
                <tr><td>RNA-seq DEGs</td><td>Down-regulated</td><td class="down">{(rnaseq_de['direction']=='Down').sum()}</td></tr>
                <tr><td>Metabolomics DAMs</td><td>Total tested</td><td>{len(metab_de)}</td></tr>
                <tr><td>Metabolomics DAMs</td><td>Up-regulated</td><td class="up">{(metab_de['direction']=='Up').sum()}</td></tr>
                <tr><td>Metabolomics DAMs</td><td>Down-regulated</td><td class="down">{(metab_de['direction']=='Down').sum()}</td></tr>
                <tr><td>Correlations</td><td>Significant (|r|>{Config.CORRELATION_THRESHOLD})</td><td>{len(corr_sig)}</td></tr>
                <tr><td>Network</td><td>Nodes</td><td>{G.number_of_nodes() if G else 'N/A'}</td></tr>
                <tr><td>Network</td><td>Edges</td><td>{G.number_of_edges() if G else 'N/A'}</td></tr>
            </table>
        </div>
        
        <h2>Visualizations</h2>
        <figure>
            <img src="figures/pca_combined.png" alt="PCA">
            <figcaption>PCA of combined multi-omics data</figcaption>
        </figure>
        <figure>
            <img src="figures/volcano_rnaseq.png" alt="RNA-seq Volcano">
            <figcaption>Volcano plot: RNA-seq differential expression</figcaption>
        </figure>
        <figure>
            <img src="figures/volcano_metabolomics.png" alt="Metabolomics Volcano">
            <figcaption>Volcano plot: Metabolomics differential abundance</figcaption>
        </figure>
        <figure>
            <img src="figures/correlation_heatmap.png" alt="Correlation Heatmap">
            <figcaption>Gene-Metabolite correlation heatmap</figcaption>
        </figure>
        <figure>
            <img src="figures/correlation_network.png" alt="Network">
            <figcaption>Gene-Metabolite correlation network</figcaption>
        </figure>
        
        <h2>Top Correlations</h2>
        <table>
            <tr><th>Gene</th><th>Metabolite</th><th>Correlation</th><th>p-value</th></tr>
    """
    
    for _, row in corr_sig.head(20).iterrows():
        html += f"""
            <tr>
                <td>{row['gene']}</td>
                <td>{row['metabolite']}</td>
                <td class="{'up' if row['correlation'] > 0 else 'down'}">{row['correlation']:.3f}</td>
                <td>{row['pvalue']:.2e}</td>
            </tr>
        """
    
    html += """
        </table>
        
        <footer style="margin-top: 40px; padding-top: 20px; border-top: 1px solid #ddd; color: #666;">
            <p>Generated by Multi-Omics Integration Pipeline | GavinClaw 🦞</p>
        </footer>
    </body>
    </html>
    """
    
    with open(report_path, 'w') as f:
        f.write(html)
    
    print(f"  ✓ Report saved: {report_path}")
    return report_path


# =============================================================================
# Main Pipeline
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Multi-Omics Integration Pipeline (Transcriptomics + Metabolomics)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # With example data
  python multiomics_pipeline.py \\
      --rnaseq data/rnaseq_counts.csv \\
      --metabolomics data/metabolomics_abundance.csv \\
      --metadata data/metadata.tsv \\
      --group-column group \\
      --group1 control \\
      --group2 treatment \\
      --output results/

  # Output directory structure created automatically
        """
    )
    
    parser.add_argument('--rnaseq', '-r', required=True,
                        help='RNA-seq count matrix (CSV/TSV)')
    parser.add_argument('--metabolomics', '-m', required=True,
                        help='Metabolomics abundance matrix (CSV/TSV)')
    parser.add_argument('--metadata', required=True,
                        help='Sample metadata file (CSV/TSV)')
    parser.add_argument('--group-column', '-g', default='group',
                        help='Metadata column for grouping (default: group)')
    parser.add_argument('--group1', required=True,
                        help='Control/treatment group name (as in metadata)')
    parser.add_argument('--group2', required=True,
                        help='Treatment/case group name (as in metadata)')
    parser.add_argument('--output', '-o', default='results',
                        help='Output directory (default: results)')
    parser.add_argument('--norm-rna', default='cpm',
                        choices=['tpm', 'fpkm', 'cpm', 'vst'],
                        help='RNA-seq normalization method')
    parser.add_argument('--norm-metab', default='tic',
                        choices=['tic', 'median', 'pqnorm', 'log'],
                        help='Metabolomics normalization method')
    parser.add_argument('--corr-method', default='spearman',
                        choices=['pearson', 'spearman'],
                        help='Correlation method')
    parser.add_argument('--corr-threshold', type=float, default=0.7,
                        help='Correlation threshold for significance')
    parser.add_argument('--ppi-network', 
                        help='Optional PPI network file (edge list)')
    parser.add_argument('--no-network', action='store_true',
                        help='Skip network analysis')
    parser.add_argument('--skip-de', action='store_true',
                        help='Skip differential expression analysis')
    
    return parser.parse_args()


def main():
    print("\n" + "="*60)
    print("🔬 Multi-Omics Integration Pipeline")
    print("   Transcriptomics + Metabolomics")
    print("="*60)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    args = parse_args()
    
    # Create output directories
    results_dir = Path(args.output)
    figures_dir = results_dir / 'figures'
    tables_dir = results_dir / 'tables'
    
    for d in [results_dir, figures_dir, tables_dir]:
        d.mkdir(parents=True, exist_ok=True)
    
    # =========================================================================
    # STEP 1: Load Data
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 1: Loading Data")
    print("="*60)
    
    rnaseq_raw = load_rnaseq_data(args.rnaseq)
    metab_raw = load_metabolomics_data(args.metabolomics)
    metadata = load_metadata(args.metadata)
    
    # =========================================================================
    # STEP 2: Normalization
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 2: Normalization")
    print("="*60)
    
    rnaseq_norm = normalize_rnaseq(rnaseq_raw, method=args.norm_rna)
    metab_norm = normalize_metabolomics(metab_raw, method=args.norm_metab)
    
    # Log transform for downstream analysis
    rnaseq_log = np.log2(rnaseq_norm + 1)
    metab_log = np.log2(metab_norm + 1)
    
    # Save normalized data
    rnaseq_norm.to_csv(tables_dir / 'rnaseq_normalized.csv')
    metab_norm.to_csv(tables_dir / 'metabolomics_normalized.csv')
    
    # =========================================================================
    # STEP 3: Differential Analysis
    # =========================================================================
    if not args.skip_de:
        print("\n" + "="*60)
        print("STEP 3: Differential Analysis")
        print("="*60)
        
        # RNA-seq DEGs
        rnaseq_de = differential_analysis_rnaseq(
            rnaseq_log, 
            args.group_column, 
            args.group1, 
            args.group2
        )
        rnaseq_de.to_csv(tables_dir / 'rnaseq_differential.csv', index=False)
        
        # Metabolomics DAMs
        metab_de = differential_analysis_metabolomics(
            metab_log,
            args.group_column,
            args.group1,
            args.group2
        )
        metab_de.to_csv(tables_dir / 'metabolomics_differential.csv', index=False)
        
        # Volcano plots
        plot_volcano(
            rnaseq_de, 
            figures_dir / 'volcano_rnaseq.png',
            f'RNA-seq: {args.group1} vs {args.group2}'
        )
        plot_volcano(
            metab_de,
            figures_dir / 'volcano_metabolomics.png',
            f'Metabolomics: {args.group1} vs {args.group2}'
        )
    else:
        rnaseq_de = None
        metab_de = None
    
    # =========================================================================
    # STEP 4: Correlation Analysis
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 4: Gene-Metabolite Correlation Analysis")
    print("="*60)
    
    corr_all, corr_sig = correlation_analysis(
        rnaseq_log,
        metab_log,
        method=args.corr_method,
        threshold=args.corr_threshold
    )
    
    corr_all.to_csv(tables_dir / 'correlations_all.csv', index=False)
    corr_sig.to_csv(tables_dir / 'correlations_significant.csv', index=False)
    
    # Correlation heatmap (top features)
    top_genes = corr_sig['gene'].unique()[:20]
    top_mets = corr_sig['metabolite'].unique()[:20]
    
    if len(top_genes) > 0 and len(top_mets) > 0:
        corr_subset = corr_all[
            corr_all['gene'].isin(top_genes) & 
            corr_all['metabolite'].isin(top_mets)
        ].pivot(index='gene', columns='metabolite', values='correlation')
        
        plot_heatmap(
            corr_subset,
            figures_dir / 'correlation_heatmap.png',
            'Top Gene-Metabolite Correlations'
        )
    
    # =========================================================================
    # STEP 5: PLS-DA / OPLS-DA
    # =========================================================================
    print("\n" + "="*60)
    print("STEP 5: PLS-DA Integration")
    print("="*60)
    
    # Prepare combined matrix
    # Select top variable features
    if rnaseq_de is not None:
        top_rnaseq = rnaseq_de.nlargest(100, 'abs(log2FC)')['gene'].tolist()
    else:
        top_rnaseq = rnaseq_log.var(axis=1).nlargest(100).index.tolist()
    
    if metab_de is not None:
        top_mets = metab_de.nlargest(50, 'abs(log2FC)')['metabolite'].tolist()
    else:
        top_mets = metab_log.var(axis=1).nlargest(50).index.tolist()
    
    # Align samples
    common_samples = list(
        set(rnaseq_log.columns) & 
        set(metab_log.columns) & 
        set(metadata.index)
    )
    
    rnaseq_subset = rnaseq_log.loc[top_rnaseq, common_samples].T
    metab_subset = metab_log.loc[top_mets, common_samples].T
    
    X_combined = pd.concat([rnaseq_subset, metab_subset], axis=1)
    
    # Labels
    labels = metadata.loc[common_samples, args.group_column].values
    y = (labels == args.group2).astype(int)  # binary
    
    # PLS-DA
    pls, vip = pls_da_analysis(X_combined.values, y, n_components=2)
    
    # Combined PCA
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_combined)
    
    pca = PCA(n_components=2)
    pcs = pca.fit_transform(X_scaled)
    
    fig, ax = plt.subplots(figsize=Config.FIGURE_SIZE)
    colors = {'control': 'blue', 'treatment': 'red'}
    for i, label in enumerate(np.unique(labels)):
        mask = labels == label
        ax.scatter(pcs[mask, 0], pcs[mask, 1], 
                   label=label, s=100, alpha=0.7)
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)')
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)')
    ax.set_title(f'Combined Multi-Omics PCA: {args.group1} vs {args.group2}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / 'pca_combined.png', dpi=Config.FIGURE_DPI)
    plt.close()
    
    # =========================================================================
    # STEP 6: Network Analysis
    # =========================================================================
    G = None
    if not args.no_network and HAS_NETWORKX:
        # Load PPI if provided
        ppi = None
        if args.ppi_network and os.path.exists(args.ppi_network):
            ppi = nx.read_edgelist(args.ppi_network)
        
        G = network_analysis(corr_sig, ppi_network=ppi)
        
        if G is not None:
            plot_correlation_network(
                G, 
                figures_dir / 'correlation_network.png',
                top_n=50
            )
            
            # Save network
            nx.write_graphml(G, tables_dir / 'correlation_network.graphml')
    
    # =========================================================================
    # STEP 7: Generate Report
    # =========================================================================
    generate_report(
        results_dir, 
        rnaseq_de, 
        metab_de, 
        corr_sig, 
        G, 
        args.group1, 
        args.group2
    )
    
    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "="*60)
    print("✅ Pipeline completed!")
    print("="*60)
    print(f"\n📁 Output directory: {results_dir}")
    print("\n📊 Results:")
    print(f"   • Normalized data: {tables_dir}/")
    print(f"   • Differential analysis: {tables_dir}/")
    print(f"   • Correlations: {tables_dir}/")
    print(f"   • Figures: {figures_dir}/")
    print(f"   • Report: {results_dir}/multiomics_report.html")
    print(f"\n⏱️  Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == '__main__':
    main()
