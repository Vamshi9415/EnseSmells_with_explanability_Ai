"""
Analyze Gate Fusion Contributions Across All Code Smells
This script analyzes how much each branch (semantic vs structural) contributes
to the final predictions across all samples in the dataset.
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from Ensemble_module.EnseSmells import EnseSmells
from Training_Module.Train.config import TrainingConfig
from Training_Module.Train.data_loader import load_and_prepare_data


def analyze_gate_contributions(model, dataloader, device):
    """
    Calculate average gate contributions across all samples
    
    Returns:
        dict: Statistics about semantic and structural contributions
    """
    model.eval()
    semantic_weights = []
    structural_weights = []
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            embeddings = batch['embedding'].to(device)
            metrics = batch['metrics'].to(device)
            labels = batch['label'].to(device)
            
            # Get features from both branches
            sem_feat, _ = model.semantic(embeddings)
            str_feat, _ = model.structural(metrics)
            
            # Calculate gate weights
            cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
            gate_weight = model.fusion.gate_net(cat_inputs)  # z values
            
            # Store weights
            semantic_weights.extend(gate_weight.cpu().numpy().flatten())
            structural_weights.extend((1 - gate_weight).cpu().numpy().flatten())
            
            # Also get predictions for analysis
            prediction, _, _ = model(embeddings, metrics)
            predictions.extend(torch.sigmoid(prediction).cpu().numpy().flatten())
            true_labels.extend(labels.cpu().numpy().flatten())
    
    # Convert to numpy arrays
    semantic_weights = np.array(semantic_weights)
    structural_weights = np.array(structural_weights)
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    
    # Calculate statistics
    results = {
        'overall_stats': {
            'semantic_mean': float(semantic_weights.mean()),
            'semantic_std': float(semantic_weights.std()),
            'semantic_median': float(np.median(semantic_weights)),
            'structural_mean': float(structural_weights.mean()),
            'structural_std': float(structural_weights.std()),
            'structural_median': float(np.median(structural_weights)),
        },
        'by_prediction': {
            'smelly_samples': {
                'count': int((true_labels == 1).sum()),
                'semantic_mean': float(semantic_weights[true_labels == 1].mean()) if (true_labels == 1).sum() > 0 else 0,
                'structural_mean': float(structural_weights[true_labels == 1].mean()) if (true_labels == 1).sum() > 0 else 0,
            },
            'non_smelly_samples': {
                'count': int((true_labels == 0).sum()),
                'semantic_mean': float(semantic_weights[true_labels == 0].mean()) if (true_labels == 0).sum() > 0 else 0,
                'structural_mean': float(structural_weights[true_labels == 0].mean()) if (true_labels == 0).sum() > 0 else 0,
            }
        },
        'distribution': {
            'semantic_dominance_count': int((semantic_weights > 0.5).sum()),
            'structural_dominance_count': int((structural_weights > 0.5).sum()),
            'semantic_dominance_pct': float((semantic_weights > 0.5).mean() * 100),
            'structural_dominance_pct': float((structural_weights > 0.5).mean() * 100),
        }
    }
    
    return results, semantic_weights, structural_weights, predictions, true_labels


def print_results(smell_type, embedding_type, results):
    """Print formatted results"""
    print(f"\n{'='*80}")
    print(f"GATE FUSION CONTRIBUTION ANALYSIS")
    print(f"Code Smell: {smell_type}")
    print(f"Embedding: {embedding_type}")
    print(f"{'='*80}")
    
    overall = results['overall_stats']
    print(f"\n📊 OVERALL CONTRIBUTION (Across All Samples):")
    print(f"  Semantic Branch:   {overall['semantic_mean']:.4f} ± {overall['semantic_std']:.4f} (median: {overall['semantic_median']:.4f})")
    print(f"  Structural Branch: {overall['structural_mean']:.4f} ± {overall['structural_std']:.4f} (median: {overall['structural_median']:.4f})")
    print(f"\n  → Semantic contributes {overall['semantic_mean']*100:.2f}% on average")
    print(f"  → Structural contributes {overall['structural_mean']*100:.2f}% on average")
    
    dist = results['distribution']
    print(f"\n🎯 DOMINANCE ANALYSIS:")
    print(f"  Samples where Semantic dominates (>50%):   {dist['semantic_dominance_count']} ({dist['semantic_dominance_pct']:.2f}%)")
    print(f"  Samples where Structural dominates (>50%): {dist['structural_dominance_count']} ({dist['structural_dominance_pct']:.2f}%)")
    
    by_pred = results['by_prediction']
    print(f"\n🔍 CONTRIBUTION BY TRUE LABEL:")
    print(f"  Smelly Samples (n={by_pred['smelly_samples']['count']}):")
    print(f"    - Semantic:   {by_pred['smelly_samples']['semantic_mean']:.4f} ({by_pred['smelly_samples']['semantic_mean']*100:.2f}%)")
    print(f"    - Structural: {by_pred['smelly_samples']['structural_mean']:.4f} ({by_pred['smelly_samples']['structural_mean']*100:.2f}%)")
    
    print(f"  Non-Smelly Samples (n={by_pred['non_smelly_samples']['count']}):")
    print(f"    - Semantic:   {by_pred['non_smelly_samples']['semantic_mean']:.4f} ({by_pred['non_smelly_samples']['semantic_mean']*100:.2f}%)")
    print(f"    - Structural: {by_pred['non_smelly_samples']['structural_mean']:.4f} ({by_pred['non_smelly_samples']['structural_mean']*100:.2f}%)")


def analyze_smell(smell_type, embedding_type, data_path, model_checkpoint_path=None):
    """Analyze gate contributions for a specific smell and embedding type"""
    
    print(f"\n{'#'*80}")
    print(f"Processing: {smell_type} - {embedding_type}")
    print(f"{'#'*80}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading dataset...")
    try:
        train_dataset, val_dataset, test_dataset, embedding_dim, input_metrics = load_and_prepare_data(
            data_path=data_path,
            test_size=0.2,
            val_size=0.1,
            random_state=42
        )
    except Exception as e:
        print(f"Error loading data: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Create dataloader (using all data - train + test)
    from torch.utils.data import ConcatDataset
    full_dataset = ConcatDataset([train_dataset, val_dataset, test_dataset])
    dataloader = DataLoader(full_dataset, batch_size=32, shuffle=False)
    
    print(f"Total samples: {len(full_dataset)} (train: {len(train_dataset)}, val: {len(val_dataset)}, test: {len(test_dataset)})")
    
    # Initialize model
    model = EnseSmells(embedding_dim=embedding_dim, input_metrics=input_metrics)
    model = model.to(device)
    
    # Load checkpoint if provided
    if model_checkpoint_path and os.path.exists(model_checkpoint_path):
        print(f"Loading checkpoint: {model_checkpoint_path}")
        checkpoint = torch.load(model_checkpoint_path, map_location=device)
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("⚠️  No checkpoint loaded - using random weights (results may not be meaningful)")
    
    # Analyze contributions
    print("\nAnalyzing gate fusion contributions...")
    results, sem_weights, str_weights, predictions, true_labels = analyze_gate_contributions(model, dataloader, device)
    
    # Print results
    print_results(smell_type, embedding_type, results)
    
    return results, sem_weights, str_weights


def main():
    """Main analysis function"""
    
    print("="*80)
    print("GATE FUSION CONTRIBUTION ANALYSIS FOR ENSESMELLS")
    print("="*80)
    
    # Configuration - UPDATE THESE PATHS
    BASE_DATA_PATH = r"D:\0_final_project\DeepEnsemble\dataset-source\embedding-dataset\combine-Embedding&Metrics"
    
    # Example: Specify which smell and embedding to analyze
    smell_type = 'LongMethod'  # Use proper case
    embedding_type = 'CodeBERT'
    
    # Build data path based on training data structure
    # Format: {BASE_DATA_PATH}/{SmellType}/{SmellType}_{embedding}_metrics.pkl
    suffix_map = {
        'CodeBERT': '_CodeBERT_CLS_metrics.pkl',
        'code2vec': '_code2vec_metrics.pkl',
        'CuBERT': '_CuBERT_metrics.pkl',
        'TokenIndexing': '_TokenIndexing_metrics.pkl'
    }
    
    data_path = os.path.join(BASE_DATA_PATH, smell_type, f"{smell_type}{suffix_map[embedding_type]}")
    
    data_path = os.path.join(BASE_DATA_PATH, smell_type, f"{smell_type}{suffix_map[embedding_type]}")
    
    if not os.path.exists(data_path):
        print(f"\n⚠️  Data file not found at {data_path}")
        print("Please verify the BASE_DATA_PATH is correct")
        
        # List available data
        print("\nSearching for available data files...")
        if os.path.exists(BASE_DATA_PATH):
            for smell_dir in os.listdir(BASE_DATA_PATH):
                smell_path = os.path.join(BASE_DATA_PATH, smell_dir)
                if os.path.isdir(smell_path):
                    print(f"\n  {smell_dir}/")
                    for file in os.listdir(smell_path):
                        if file.endswith('.pkl'):
                            print(f"    - {file}")
        return
    
    print(f"\n✓ Using data: {data_path}")
    
    # Checkpoint path
    checkpoint_path = "checkpoints/best_model.pth"
    
    if os.path.exists(checkpoint_path):
        print(f"✓ Found checkpoint: {checkpoint_path}")
    else:
        print(f"⚠️  No checkpoint found at {checkpoint_path}")
        print("Results will use random weights (not meaningful)")
    
    # Run analysis
    print(f"\nAnalyzing: {smell_type} with {embedding_type}")
    results, sem_w, str_w = analyze_smell(smell_type, embedding_type, data_path, checkpoint_path)
    
    # Save results to file
    if results:
        output_file = f"gate_contribution_{smell_type}_{embedding_type}.txt"
        with open(output_file, 'w') as f:
            f.write("="*80 + "\n")
            f.write(f"GATE FUSION CONTRIBUTION ANALYSIS\n")
            f.write(f"Code Smell: {smell_type}\n")
            f.write(f"Embedding: {embedding_type}\n")
            f.write("="*80 + "\n\n")
            
            overall = results['overall_stats']
            f.write(f"OVERALL CONTRIBUTION (Across All Samples):\n")
            f.write(f"  Semantic Branch:   {overall['semantic_mean']:.4f} ± {overall['semantic_std']:.4f}\n")
            f.write(f"  Structural Branch: {overall['structural_mean']:.4f} ± {overall['structural_std']:.4f}\n")
            f.write(f"\n  Semantic contributes {overall['semantic_mean']*100:.2f}%\n")
            f.write(f"  Structural contributes {overall['structural_mean']*100:.2f}%\n")
        
        print(f"\n✓ Results saved to: {output_file}")


if __name__ == "__main__":
    main()
