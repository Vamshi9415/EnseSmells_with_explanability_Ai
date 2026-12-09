"""
Gate Fusion Analysis Visualization Generator

Creates comprehensive visualizations from gate fusion analysis results:
1. Stacked bar chart (semantic vs structural by smell × embedding)
2. Heatmap of semantic contributions
3. Distribution comparison plots
4. Smelly vs non-smelly comparison
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

def load_all_results(base_dir="gate_fusion_reports"):
    """Load all gate_analysis.json files"""
    results = {}
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    for smell in smell_types:
        results[smell] = {}
        for embedding in embedding_types:
            json_file = os.path.join(base_dir, f"{smell}_{embedding}", "gate_analysis.json")
            if os.path.exists(json_file):
                with open(json_file, 'r') as f:
                    results[smell][embedding] = json.load(f)
                print(f"✓ Loaded: {smell} × {embedding}")
            else:
                print(f"✗ Missing: {smell} × {embedding}")
    
    return results

def create_stacked_bar_chart(results, output_path="gate_fusion_reports/stacked_bar_chart.png"):
    """Create stacked bar chart showing semantic vs structural contributions"""
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    # Prepare data
    semantic_data = []
    structural_data = []
    labels = []
    
    for smell in smell_types:
        for embedding in embedding_types:
            if embedding in results[smell]:
                sem = results[smell][embedding]["overall_stats"]["semantic_mean"] * 100
                struct = results[smell][embedding]["overall_stats"]["structural_mean"] * 100
                semantic_data.append(sem)
                structural_data.append(struct)
                labels.append(f"{smell}\n{embedding}")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(16, 8))
    
    x = np.arange(len(labels))
    width = 0.8
    
    # Create bars
    p1 = ax.bar(x, semantic_data, width, label='Semantic (Code Embeddings)', 
                color='#3498db', alpha=0.8)
    p2 = ax.bar(x, structural_data, width, bottom=semantic_data,
                label='Structural (Metrics)', color='#e74c3c', alpha=0.8)
    
    # Customize
    ax.set_ylabel('Contribution Percentage (%)', fontsize=12, fontweight='bold')
    ax.set_xlabel('Smell Type × Embedding Type', fontsize=12, fontweight='bold')
    ax.set_title('Gate Fusion Branch Contributions Across All Combinations', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.set_ylim([0, 100])
    
    # Add percentage labels
    for i, (sem, struct) in enumerate(zip(semantic_data, structural_data)):
        # Semantic label
        if sem > 5:
            ax.text(i, sem/2, f'{sem:.1f}%', ha='center', va='center', 
                   fontweight='bold', fontsize=8, color='white')
        # Structural label
        if struct > 5:
            ax.text(i, sem + struct/2, f'{struct:.1f}%', ha='center', va='center',
                   fontweight='bold', fontsize=8, color='white')
    
    # Add vertical lines to separate smell types
    for i in [3.5, 7.5, 11.5]:
        ax.axvline(x=i, color='gray', linestyle='--', linewidth=1, alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def create_heatmap(results, output_path="gate_fusion_reports/semantic_heatmap.png"):
    """Create heatmap of semantic contributions"""
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    # Prepare data matrix
    data = np.zeros((len(smell_types), len(embedding_types)))
    
    for i, smell in enumerate(smell_types):
        for j, embedding in enumerate(embedding_types):
            if embedding in results[smell]:
                data[i, j] = results[smell][embedding]["overall_stats"]["semantic_mean"] * 100
            else:
                data[i, j] = np.nan
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create heatmap
    sns.heatmap(data, annot=True, fmt='.1f', cmap='RdYlGn', 
                xticklabels=embedding_types, yticklabels=smell_types,
                cbar_kws={'label': 'Semantic Contribution (%)'}, 
                vmin=0, vmax=100, ax=ax, linewidths=2, linecolor='white')
    
    ax.set_title('Semantic Branch Contribution Heatmap\n(Higher = More Code-Pattern Driven)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xlabel('Embedding Type', fontsize=12, fontweight='bold')
    ax.set_ylabel('Smell Type', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def create_distribution_comparison(results, output_path="gate_fusion_reports/distribution_comparison.png"):
    """Create box plots comparing semantic contributions across embeddings for each smell"""
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, smell in enumerate(smell_types):
        ax = axes[idx]
        
        # Prepare data for box plot
        data_to_plot = []
        labels_to_plot = []
        
        for embedding in embedding_types:
            if embedding in results[smell]:
                stats = results[smell][embedding]["overall_stats"]
                percentiles = results[smell][embedding]["percentiles"]
                
                # Create box plot data from percentiles and mean
                mean_val = stats["semantic_mean"] * 100
                p25 = percentiles["semantic_25"] * 100
                p50 = percentiles["semantic_50"] * 100
                p75 = percentiles["semantic_75"] * 100
                min_val = stats["semantic_min"] * 100
                max_val = stats["semantic_max"] * 100
                
                data_to_plot.append([min_val, p25, p50, p75, max_val, mean_val])
                labels_to_plot.append(embedding)
        
        # Create box plot manually from percentile data
        positions = np.arange(1, len(labels_to_plot) + 1)
        
        for i, (data, label) in enumerate(zip(data_to_plot, labels_to_plot)):
            min_val, p25, p50, p75, max_val, mean_val = data
            
            # Draw box
            ax.plot([positions[i], positions[i]], [min_val, max_val], 'k-', linewidth=1)
            box = plt.Rectangle((positions[i] - 0.3, p25), 0.6, p75 - p25, 
                                facecolor='lightblue', edgecolor='black', linewidth=1.5)
            ax.add_patch(box)
            
            # Draw median line
            ax.plot([positions[i] - 0.3, positions[i] + 0.3], [p50, p50], 
                   'r-', linewidth=2, label='Median' if i == 0 else "")
            
            # Draw mean point
            ax.plot(positions[i], mean_val, 'go', markersize=8, 
                   label='Mean' if i == 0 else "")
        
        ax.set_xticks(positions)
        ax.set_xticklabels(labels_to_plot, rotation=45, ha='right')
        ax.set_ylabel('Semantic Contribution (%)', fontweight='bold')
        ax.set_title(f'{smell}', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([-5, 105])
        
        if idx == 0:
            ax.legend(loc='upper right', fontsize=9)
    
    fig.suptitle('Semantic Contribution Distribution by Smell Type', 
                 fontsize=14, fontweight='bold', y=1.0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def create_smelly_vs_nonsmelly_comparison(results, output_path="gate_fusion_reports/smelly_vs_nonsmelly.png"):
    """Compare semantic contributions between smelly and non-smelly samples"""
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, smell in enumerate(smell_types):
        ax = axes[idx]
        
        smelly_means = []
        nonsmelly_means = []
        labels = []
        
        for embedding in embedding_types:
            if embedding in results[smell]:
                by_label = results[smell][embedding]["by_true_label"]
                smelly_means.append(by_label["smelly_samples"]["semantic_mean"] * 100)
                nonsmelly_means.append(by_label["non_smelly_samples"]["semantic_mean"] * 100)
                labels.append(embedding)
        
        x = np.arange(len(labels))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, smelly_means, width, label='Smelly Samples', 
                      color='#e74c3c', alpha=0.8)
        bars2 = ax.bar(x + width/2, nonsmelly_means, width, label='Non-Smelly Samples',
                      color='#2ecc71', alpha=0.8)
        
        # Add value labels on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
        
        ax.set_ylabel('Semantic Contribution (%)', fontweight='bold')
        ax.set_title(f'{smell}', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.legend(loc='best', fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 100])
    
    fig.suptitle('Semantic Contribution: Smelly vs Non-Smelly Samples', 
                 fontsize=14, fontweight='bold', y=1.0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def create_summary_table(results, output_path="gate_fusion_reports/summary_table.png"):
    """Create a summary table visualization"""
    
    smell_types = ["DataClass", "FeatureEnvy", "GodClass", "LongMethod"]
    embedding_types = ["CodeBERT", "code2vec", "CuBERT", "TokenIndexing"]
    
    # Prepare table data
    table_data = []
    
    for smell in smell_types:
        for embedding in embedding_types:
            if embedding in results[smell]:
                stats = results[smell][embedding]["overall_stats"]
                dist = results[smell][embedding]["distribution"]
                
                row = [
                    f"{smell}",
                    f"{embedding}",
                    f"{stats['semantic_mean']*100:.1f}%",
                    f"{stats['structural_mean']*100:.1f}%",
                    f"{dist['semantic_dominance_pct']:.1f}%",
                    results[smell][embedding]["total_samples"]
                ]
                table_data.append(row)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.axis('tight')
    ax.axis('off')
    
    # Create table
    columns = ['Smell', 'Embedding', 'Semantic\nMean', 'Structural\nMean', 
               'Samples with\nSemantic>50%', 'Total\nSamples']
    
    table = ax.table(cellText=table_data, colLabels=columns, 
                    cellLoc='center', loc='center',
                    colWidths=[0.15, 0.15, 0.13, 0.13, 0.15, 0.12])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Style header
    for i in range(len(columns)):
        cell = table[(0, i)]
        cell.set_facecolor('#3498db')
        cell.set_text_props(weight='bold', color='white')
    
    # Color rows by smell type
    colors = {'DataClass': '#ffe6e6', 'FeatureEnvy': '#e6f3ff', 
              'GodClass': '#e6ffe6', 'LongMethod': '#fff3e6'}
    
    for i, row in enumerate(table_data):
        smell = row[0]
        for j in range(len(columns)):
            cell = table[(i+1, j)]
            cell.set_facecolor(colors.get(smell, 'white'))
            
            # Bold high semantic values
            if j == 2:  # Semantic mean column
                val = float(row[j].strip('%'))
                if val > 50:
                    cell.set_text_props(weight='bold', color='#27ae60')
    
    plt.title('Comprehensive Gate Fusion Analysis Summary', 
             fontsize=14, fontweight='bold', pad=20)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_path}")
    plt.close()

def main():
    """Generate all visualizations"""
    print("\n" + "="*80)
    print("GATE FUSION VISUALIZATION GENERATOR")
    print("="*80 + "\n")
    
    # Load all results
    print("Loading analysis results...")
    results = load_all_results()
    
    print("\nGenerating visualizations...")
    print("-" * 80)
    
    # Create visualizations
    create_stacked_bar_chart(results)
    create_heatmap(results)
    create_distribution_comparison(results)
    create_smelly_vs_nonsmelly_comparison(results)
    create_summary_table(results)
    
    print("\n" + "="*80)
    print("VISUALIZATION GENERATION COMPLETE")
    print("="*80)
    print("\nGenerated files:")
    print("  1. stacked_bar_chart.png - Overall contribution comparison")
    print("  2. semantic_heatmap.png - Heatmap of semantic contributions")
    print("  3. distribution_comparison.png - Distribution across embeddings")
    print("  4. smelly_vs_nonsmelly.png - Smelly vs non-smelly comparison")
    print("  5. summary_table.png - Comprehensive summary table")
    print("\nAll files saved in: gate_fusion_reports/")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()
