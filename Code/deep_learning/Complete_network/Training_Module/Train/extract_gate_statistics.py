"""
Extract and save gate statistics from trained model checkpoints.

This script loads trained models and computes gate statistics for explainability analysis.
"""

import os
import torch
import pandas as pd
import json
from pathlib import Path
import sys

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
complete_network_dir = os.path.dirname(os.path.dirname(current_dir))
if complete_network_dir not in sys.path:
    sys.path.insert(0, complete_network_dir)

from Ensemble_module.EnseSmells import EnseSmells


def extract_gate_stats_from_checkpoint(checkpoint_path):
    """
    Extract gate statistics from a saved checkpoint if available.
    
    Args:
        checkpoint_path: Path to the model checkpoint
        
    Returns:
        dict with gate statistics or None
    """
    if not os.path.exists(checkpoint_path):
        return None
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Check if gate stats are in the checkpoint
        if 'val_gate_stats' in checkpoint:
            return checkpoint['val_gate_stats']
        
        # Check if history contains gate stats
        if 'history' in checkpoint and 'val_gate_stats' in checkpoint['history']:
            # Return the last epoch's gate stats
            gate_stats = checkpoint['history']['val_gate_stats']
            if len(gate_stats) > 0:
                return gate_stats[-1]  # Last epoch
        
        return None
    except Exception as e:
        print(f"Error loading checkpoint {checkpoint_path}: {e}")
        return None


def scan_and_extract_gate_stats(base_dir):
    """
    Scan all model directories and extract gate statistics.
    
    Args:
        base_dir: Base directory containing model results
        
    Returns:
        DataFrame with gate statistics for all models
    """
    results = []
    
    # Model types and smell types
    models = ['code2vec', 'CodeBERT', 'CuBERT', 'TokenIndexing']
    smells = ['DataClass', 'FeatureEnvy', 'GodClass', 'LongMethod']
    
    for model_name in models:
        for smell in smells:
            # Construct path to checkpoint
            results_dir = os.path.join(base_dir, model_name, f"results_{smell.lower()}")
            checkpoint_path = os.path.join(results_dir, 'best_model.pth')
            
            if not os.path.exists(checkpoint_path):
                print(f"[SKIP] No checkpoint found: {checkpoint_path}")
                continue
            
            # Extract gate stats
            gate_stats = extract_gate_stats_from_checkpoint(checkpoint_path)
            
            if gate_stats:
                results.append({
                    'Model': model_name,
                    'Smell': smell,
                    'Gate_Mean': gate_stats['mean'],
                    'Gate_Std': gate_stats['std'],
                    'Gate_Min': gate_stats['min'],
                    'Gate_Max': gate_stats['max'],
                    'Semantic_Dominant_%': gate_stats['semantic_dominant_pct'],
                    'Balanced_%': gate_stats['balanced_pct'],
                    'Structural_Dominant_%': gate_stats['structural_dominant_pct']
                })
                print(f"[OK] Extracted gate stats for {model_name} - {smell}")
            else:
                print(f"[INFO] No gate stats in checkpoint for {model_name} - {smell}")
                print(f"      (Model needs to be retrained with updated code)")
    
    return pd.DataFrame(results) if results else None


def main():
    base_dir = r"D:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Training_Module"
    
    print("\n" + "="*80)
    print("EXTRACTING GATE STATISTICS FROM TRAINED MODELS")
    print("="*80)
    
    df = scan_and_extract_gate_stats(base_dir)
    
    if df is not None and not df.empty:
        print("\n" + "="*80)
        print("GATE STATISTICS SUMMARY")
        print("="*80)
        print(df.to_string(index=False, float_format=lambda x: "{:.4f}".format(x)))
        
        # Save to CSV
        output_path = os.path.join(base_dir, 'gate_statistics_summary.csv')
        df.to_csv(output_path, index=False)
        print(f"\n✅ Gate statistics saved to: {output_path}")
        
        # Analysis
        print("\n" + "="*80)
        print("ANALYSIS BY SMELL TYPE")
        print("="*80)
        for smell in df['Smell'].unique():
            smell_df = df[df['Smell'] == smell]
            print(f"\n{smell}:")
            print(f"  Average Gate Mean: {smell_df['Gate_Mean'].mean():.3f}")
            print(f"  Average Semantic Dominance: {smell_df['Semantic_Dominant_%'].mean():.1f}%")
            print(f"  Average Structural Dominance: {smell_df['Structural_Dominant_%'].mean():.1f}%")
            print(f"  Average Balanced: {smell_df['Balanced_%'].mean():.1f}%")
    else:
        print("\n⚠️  No gate statistics found in any checkpoints!")
        print("\nThis means your models were trained with the OLD code.")
        print("To get gate statistics, you need to RETRAIN with the updated code.")
        print("\nRun: python train_all_smells.py")


if __name__ == "__main__":
    main()
