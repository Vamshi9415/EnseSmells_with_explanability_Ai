"""
Visualization Tools for Explainability Analysis

Generates publication-quality plots for:
1. Gate value distributions
2. Gate evolution during training
3. Modality preference by smell type
4. Attention sparsity analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
from pathlib import Path


def plot_gate_distribution(gate_values, smell_type=None, save_path=None):
    """
    Plot distribution of gate values (semantic vs structural preference).
    
    Args:
        gate_values: Array of gate values (0=structural, 1=semantic)
        smell_type: Optional smell type for title
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Histogram
    axes[0].hist(gate_values, bins=50, edgecolor='black', alpha=0.7)
    axes[0].axvline(0.5, color='red', linestyle='--', label='Balanced')
    axes[0].axvline(0.4, color='orange', linestyle=':', label='Thresholds')
    axes[0].axvline(0.6, color='orange', linestyle=':')
    axes[0].set_xlabel('Gate Value (0=Structural, 1=Semantic)')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'Gate Distribution{f" - {smell_type}" if smell_type else ""}')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Box plot
    axes[1].boxplot(gate_values, vert=True, patch_artist=True)
    axes[1].axhline(0.5, color='red', linestyle='--', label='Balanced')
    axes[1].axhline(0.4, color='orange', linestyle=':')
    axes[1].axhline(0.6, color='orange', linestyle=':')
    axes[1].set_ylabel('Gate Value')
    axes[1].set_title('Gate Value Statistics')
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print statistics
    print(f"\n📊 Gate Statistics:")
    print(f"  Mean: {gate_values.mean():.3f}")
    print(f"  Std: {gate_values.std():.3f}")
    print(f"  Median: {np.median(gate_values):.3f}")
    print(f"  Min: {gate_values.min():.3f}, Max: {gate_values.max():.3f}")
    print(f"\n📈 Preference Distribution:")
    print(f"  Semantic-dominant (>0.6): {(gate_values > 0.6).mean() * 100:.1f}%")
    print(f"  Balanced (0.4-0.6): {((gate_values >= 0.4) & (gate_values <= 0.6)).mean() * 100:.1f}%")
    print(f"  Structural-dominant (<0.4): {(gate_values < 0.4).mean() * 100:.1f}%")


def plot_gate_evolution(gate_history, save_path=None):
    """
    Plot how gate statistics evolve during training.
    
    Args:
        gate_history: Dict with 'train' and 'val' gate statistics per epoch
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    train_epochs = [x['epoch'] for x in gate_history['train']]
    val_epochs = [x['epoch'] for x in gate_history['val']]
    
    # 1. Mean gate value over time
    ax = axes[0, 0]
    ax.plot(train_epochs, [x['mean'] for x in gate_history['train']], 
            label='Train', marker='o', alpha=0.7)
    ax.plot(val_epochs, [x['mean'] for x in gate_history['val']], 
            label='Val', marker='s', alpha=0.7)
    ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Balanced')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Mean Gate Value')
    ax.set_title('Gate Mean Evolution\n(0=Structural, 1=Semantic)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 2. Gate standard deviation (diversity)
    ax = axes[0, 1]
    ax.plot(train_epochs, [x['std'] for x in gate_history['train']], 
            label='Train', marker='o', alpha=0.7)
    ax.plot(val_epochs, [x['std'] for x in gate_history['val']], 
            label='Val', marker='s', alpha=0.7)
    ax.axhline(0.1, color='orange', linestyle=':', alpha=0.5, label='Low variance warning')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Gate Std Dev')
    ax.set_title('Gate Diversity\n(Higher = More Sample-Specific)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 3. Modality dominance percentages
    ax = axes[1, 0]
    width = 0.25
    x = np.array(train_epochs)
    ax.bar(x - width, [x['semantic_dominant_pct'] for x in gate_history['train']], 
           width, label='Semantic-dom (>0.6)', alpha=0.7)
    ax.bar(x, [x['balanced_pct'] for x in gate_history['train']], 
           width, label='Balanced (0.4-0.6)', alpha=0.7)
    ax.bar(x + width, [x['structural_dominant_pct'] for x in gate_history['train']], 
           width, label='Structural-dom (<0.4)', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Modality Preference Distribution (Train)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    # 4. Validation modality dominance
    ax = axes[1, 1]
    ax.bar(x - width, [x['semantic_dominant_pct'] for x in gate_history['val']], 
           width, label='Semantic-dom (>0.6)', alpha=0.7)
    ax.bar(x, [x['balanced_pct'] for x in gate_history['val']], 
           width, label='Balanced (0.4-0.6)', alpha=0.7)
    ax.bar(x + width, [x['structural_dominant_pct'] for x in gate_history['val']], 
           width, label='Structural-dom (<0.4)', alpha=0.7)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Modality Preference Distribution (Val)')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_modality_preference_by_smell(smell_gate_dict, save_path=None):
    """
    Compare gate values across different smell types.
    
    Args:
        smell_gate_dict: Dict mapping smell_type -> array of gate values
        save_path: Path to save figure
        
    Example:
        smell_gates = {
            'GodClass': np.array([0.65, 0.72, 0.58, ...]),
            'LongMethod': np.array([0.45, 0.38, 0.52, ...]),
            'DataClass': np.array([0.55, 0.61, 0.48, ...]),
        }
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    smell_types = list(smell_gate_dict.keys())
    gate_values = [smell_gate_dict[smell] for smell in smell_types]
    
    # 1. Box plot comparison
    ax = axes[0]
    bp = ax.boxplot(gate_values, labels=smell_types, patch_artist=True)
    ax.axhline(0.5, color='red', linestyle='--', alpha=0.5, label='Balanced')
    ax.axhline(0.6, color='orange', linestyle=':', alpha=0.5)
    ax.axhline(0.4, color='orange', linestyle=':', alpha=0.5)
    ax.set_ylabel('Gate Value (0=Structural, 1=Semantic)')
    ax.set_title('Modality Preference by Smell Type')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    # Color boxes
    colors = plt.cm.Set3(range(len(smell_types)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    
    # 2. Stacked bar chart showing percentages
    ax = axes[1]
    x = np.arange(len(smell_types))
    width = 0.6
    
    semantic_pcts = [(gates > 0.6).mean() * 100 for gates in gate_values]
    balanced_pcts = [((gates >= 0.4) & (gates <= 0.6)).mean() * 100 for gates in gate_values]
    structural_pcts = [(gates < 0.4).mean() * 100 for gates in gate_values]
    
    ax.bar(x, semantic_pcts, width, label='Semantic-dominant', color='skyblue')
    ax.bar(x, balanced_pcts, width, bottom=semantic_pcts, 
           label='Balanced', color='lightgreen')
    ax.bar(x, structural_pcts, width, 
           bottom=np.array(semantic_pcts) + np.array(balanced_pcts),
           label='Structural-dominant', color='salmon')
    
    ax.set_xticks(x)
    ax.set_xticklabels(smell_types)
    ax.set_ylabel('Percentage (%)')
    ax.set_title('Modality Preference Distribution by Smell')
    ax.legend()
    ax.grid(alpha=0.3, axis='y')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print comparative statistics
    print("\n📊 Smell-Specific Gate Analysis:\n")
    for smell, gates in smell_gate_dict.items():
        print(f"{smell}:")
        print(f"  Mean: {gates.mean():.3f} (std: {gates.std():.3f})")
        print(f"  Semantic: {(gates > 0.6).mean() * 100:.1f}%, "
              f"Balanced: {((gates >= 0.4) & (gates <= 0.6)).mean() * 100:.1f}%, "
              f"Structural: {(gates < 0.4).mean() * 100:.1f}%")


def plot_attention_sparsity(attention_weights, title="Attention Sparsity", save_path=None):
    """
    Visualize attention sparsity (how focused the attention is).
    
    Args:
        attention_weights: Array of attention weights (samples x seq_len)
        title: Plot title
        save_path: Path to save figure
    """
    # Compute entropy for each sample (measure of attention spread)
    eps = 1e-8
    entropies = -(attention_weights * np.log(attention_weights + eps)).sum(axis=1)
    
    # Compute Gini coefficient (another sparsity measure)
    def gini(x):
        x_sorted = np.sort(x)
        n = len(x)
        index = np.arange(1, n + 1)
        return (2 * np.sum(index * x_sorted)) / (n * np.sum(x_sorted)) - (n + 1) / n
    
    gini_coeffs = np.array([gini(attn) for attn in attention_weights])
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # 1. Entropy distribution
    axes[0].hist(entropies, bins=30, edgecolor='black', alpha=0.7)
    axes[0].set_xlabel('Entropy')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'{title} - Entropy\n(Lower = More Focused)')
    axes[0].grid(alpha=0.3)
    
    # 2. Gini coefficient
    axes[1].hist(gini_coeffs, bins=30, edgecolor='black', alpha=0.7, color='orange')
    axes[1].set_xlabel('Gini Coefficient')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'{title} - Gini\n(Higher = More Sparse)')
    axes[1].grid(alpha=0.3)
    
    # 3. Example attention patterns
    # Show 5 random samples
    sample_indices = np.random.choice(len(attention_weights), min(5, len(attention_weights)), replace=False)
    for idx in sample_indices:
        axes[2].plot(attention_weights[idx], alpha=0.6)
    axes[2].set_xlabel('Position')
    axes[2].set_ylabel('Attention Weight')
    axes[2].set_title('Sample Attention Patterns')
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\n📊 Attention Sparsity Statistics:")
    print(f"  Mean Entropy: {entropies.mean():.3f} (std: {entropies.std():.3f})")
    print(f"  Mean Gini: {gini_coeffs.mean():.3f} (std: {gini_coeffs.std():.3f})")


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    # Example 1: Plot gate distribution from saved checkpoint
    checkpoint = torch.load('best_model.pth')
    if 'gate_history' in checkpoint:
        gate_history = checkpoint['gate_history']
        
        # Evolution plot
        plot_gate_evolution(gate_history, save_path='gate_evolution.png')
        
        # Final distribution
        final_gates = np.array([x['mean'] for x in gate_history['val']])
        plot_gate_distribution(final_gates, save_path='gate_distribution.png')
    
    # Example 2: Compare smells (requires collecting gates per smell during validation)
    # smell_gates = {
    #     'GodClass': god_class_gate_values,
    #     'LongMethod': long_method_gate_values,
    #     'DataClass': data_class_gate_values,
    # }
    # plot_modality_preference_by_smell(smell_gates, save_path='smell_comparison.png')
    
    # Example 3: Attention sparsity analysis
    # (Collect attention weights during validation)
    # semantic_attention = np.array([...])  # (num_samples, seq_len)
    # plot_attention_sparsity(semantic_attention, 
    #                        title="Semantic Attention",
    #                        save_path='attention_sparsity.png')
