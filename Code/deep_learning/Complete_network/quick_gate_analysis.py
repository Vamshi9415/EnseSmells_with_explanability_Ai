"""
Quick Gate Fusion Analysis from Checkpoint
Analyzes the gate fusion contributions using the best_model.pth checkpoint
"""

import os
import torch
import torch.nn as nn
import numpy as np
import sys
from pathlib import Path

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from Ensemble_module.EnseSmells import EnseSmells


def analyze_checkpoint_gate_weights(checkpoint_path):
    """
    Analyze the learned gate network weights from a checkpoint
    This gives insight into the structural bias of the gating mechanism
    """
    
    print(f"\n{'='*80}")
    print(f"GATE FUSION WEIGHT ANALYSIS FROM CHECKPOINT")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path}\n")
    
    # Load checkpoint
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model state
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    print("🔍 GATE NETWORK ARCHITECTURE:")
    print("-" * 80)
    
    # Analyze gate network weights
    gate_keys = [k for k in state_dict.keys() if 'fusion.gate_net' in k]
    
    for key in sorted(gate_keys):
        weight = state_dict[key]
        print(f"\n{key}:")
        print(f"  Shape: {weight.shape}")
        print(f"  Mean: {weight.mean().item():.6f}")
        print(f"  Std:  {weight.std().item():.6f}")
        print(f"  Min:  {weight.min().item():.6f}")
        print(f"  Max:  {weight.max().item():.6f}")
    
    # Analyze projection layers
    print(f"\n{'='*80}")
    print("📊 PROJECTION LAYER ANALYSIS:")
    print("-" * 80)
    
    projection_keys = [k for k in state_dict.keys() if 'fusion.project' in k]
    
    for key in sorted(projection_keys):
        weight = state_dict[key]
        print(f"\n{key}:")
        print(f"  Shape: {weight.shape}")
        print(f"  Norm: {torch.norm(weight).item():.6f}")
    
    # Key insight: Look at the first layer of gate_net
    # It concatenates semantic (100) + structural (24) features
    if 'fusion.gate_net.0.weight' in state_dict:
        gate_layer1 = state_dict['fusion.gate_net.0.weight']  # Shape: (hidden_dim, 124)
        
        print(f"\n{'='*80}")
        print("🎯 GATE INPUT SENSITIVITY ANALYSIS:")
        print("-" * 80)
        
        # Split into semantic and structural parts
        semantic_weights = gate_layer1[:, :100]  # First 100 columns for semantic
        structural_weights = gate_layer1[:, 100:]  # Last 24 columns for structural
        
        # Calculate importance metrics
        semantic_norm = torch.norm(semantic_weights).item()
        structural_norm = torch.norm(structural_weights).item()
        total_norm = semantic_norm + structural_norm
        
        semantic_mean_abs = torch.abs(semantic_weights).mean().item()
        structural_mean_abs = torch.abs(structural_weights).mean().item()
        
        print(f"\nSemantic Input Weights (first 100 dims):")
        print(f"  L2 Norm:          {semantic_norm:.4f}")
        print(f"  Mean Abs Weight:  {semantic_mean_abs:.6f}")
        print(f"  Contribution:     {(semantic_norm/total_norm)*100:.2f}%")
        
        print(f"\nStructural Input Weights (last 24 dims):")
        print(f"  L2 Norm:          {structural_norm:.4f}")
        print(f"  Mean Abs Weight:  {structural_mean_abs:.6f}")
        print(f"  Contribution:     {(structural_norm/total_norm)*100:.2f}%")
        
        print(f"\n{'='*80}")
        print("📈 INTERPRETATION:")
        print("-" * 80)
        
        if semantic_norm > structural_norm * 1.2:
            print("✓ Gate network shows STRONGER sensitivity to semantic features")
            print("  → Model relies more on code embeddings for gating decisions")
        elif structural_norm > semantic_norm * 1.2:
            print("✓ Gate network shows STRONGER sensitivity to structural features")
            print("  → Model relies more on metrics for gating decisions")
        else:
            print("✓ Gate network shows BALANCED sensitivity")
            print("  → Model uses both sources approximately equally for gating")
    
    # Analyze final layer bias
    if 'fusion.gate_net.2.bias' in state_dict:
        final_bias = state_dict['fusion.gate_net.2.bias'].item()
        
        print(f"\n{'='*80}")
        print("🔧 GATE OUTPUT BIAS:")
        print("-" * 80)
        print(f"Final sigmoid bias: {final_bias:.6f}")
        
        # After sigmoid
        base_gate = torch.sigmoid(torch.tensor(final_bias)).item()
        print(f"Base gate value (z): {base_gate:.4f}")
        print(f"\nDefault branch contributions (without input influence):")
        print(f"  Semantic:   {base_gate:.4f} ({base_gate*100:.2f}%)")
        print(f"  Structural: {1-base_gate:.4f} ({(1-base_gate)*100:.2f}%)")
        
        if base_gate > 0.55:
            print(f"\n→ Model has a BASE BIAS toward SEMANTIC branch")
        elif base_gate < 0.45:
            print(f"\n→ Model has a BASE BIAS toward STRUCTURAL branch")
        else:
            print(f"\n→ Model starts with BALANCED default")
    
    print(f"\n{'='*80}")
    
    return state_dict


def simulate_gate_behavior(checkpoint_path, num_samples=1000):
    """
    Simulate gate behavior with random inputs to understand its tendencies
    """
    
    print(f"\n{'='*80}")
    print(f"SIMULATING GATE BEHAVIOR WITH RANDOM INPUTS")
    print(f"{'='*80}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create a dummy model to access the gate
    model = EnseSmells(embedding_dim=768, input_metrics=13)  # Standard dimensions
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    gate_values = []
    
    with torch.no_grad():
        for _ in range(num_samples):
            # Random semantic and structural features
            sem_feat = torch.randn(1, 100).to(device)
            str_feat = torch.randn(1, 24).to(device)
            
            # Calculate gate
            cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
            z = model.fusion.gate_net(cat_inputs)
            gate_values.append(z.item())
    
    gate_values = np.array(gate_values)
    
    print(f"\nGate Statistics (n={num_samples} random samples):")
    print(f"  Mean gate value (z):     {gate_values.mean():.4f}")
    print(f"  Std deviation:           {gate_values.std():.4f}")
    print(f"  Median:                  {np.median(gate_values):.4f}")
    print(f"  Min:                     {gate_values.min():.4f}")
    print(f"  Max:                     {gate_values.max():.4f}")
    
    print(f"\nAverage Branch Contributions:")
    print(f"  Semantic:   {gate_values.mean():.4f} ({gate_values.mean()*100:.2f}%)")
    print(f"  Structural: {(1-gate_values.mean()):.4f} ({(1-gate_values.mean())*100:.2f}%)")
    
    print(f"\nDominance Distribution:")
    semantic_dominant = (gate_values > 0.5).sum()
    structural_dominant = (gate_values <= 0.5).sum()
    print(f"  Semantic dominant (z > 0.5):  {semantic_dominant} ({semantic_dominant/num_samples*100:.1f}%)")
    print(f"  Structural dominant (z ≤ 0.5): {structural_dominant} ({structural_dominant/num_samples*100:.1f}%)")
    
    print(f"\n{'='*80}")


def main():
    checkpoint_path = "checkpoints/best_model.pth"
    
    if not os.path.exists(checkpoint_path):
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        print("Please ensure you have a trained model checkpoint.")
        return
    
    # Analyze the learned weights
    analyze_checkpoint_gate_weights(checkpoint_path)
    
    # Simulate behavior
    try:
        simulate_gate_behavior(checkpoint_path, num_samples=1000)
    except Exception as e:
        print(f"\n⚠️  Could not simulate gate behavior: {e}")
        print("This is expected if model architecture doesn't match checkpoint.")
    
    print("\n✅ Analysis complete!")


if __name__ == "__main__":
    main()
