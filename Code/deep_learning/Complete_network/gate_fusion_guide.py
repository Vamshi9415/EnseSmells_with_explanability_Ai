"""
Gate Fusion Contribution Analysis - Theory and Implementation
This script explains how the gate fusion mechanism determines branch contributions
"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt


def explain_gate_fusion_mechanism():
    """
    Explain how the gate fusion mechanism works and how contributions are calculated
    """
    
    print("="*80)
    print("GATE FUSION MECHANISM: HOW BRANCH CONTRIBUTIONS ARE DETERMINED")
    print("="*80)
    
    print("\n📚 ARCHITECTURE OVERVIEW:")
    print("-" * 80)
    print("""
The EnseSmells model uses a Gated Fusion mechanism to combine:
  • Semantic Branch:   100 features from code embeddings (CodeBERT, code2vec, etc.)
  • Structural Branch:  24 features from code metrics

The fusion process:
    """)
    
    print("1️⃣  SEMANTIC BRANCH produces h_a (100-dim features)")
    print("    ├─ Input: Code embeddings (e.g., 768-dim CodeBERT)")
    print("    ├─ Processing: LSTM + Attention + Batch Norm")
    print("    └─ Output: 100 semantic features")
    
    print("\n2️⃣  STRUCTURAL BRANCH produces h_b (24-dim features)")
    print("    ├─ Input: Code metrics (e.g., LOC, complexity)")
    print("    ├─ Processing: FC layers + Attention")
    print("    └─ Output: 24 structural features")
    
    print("\n3️⃣  GATE NETWORK calculates weight 'z' ∈ [0, 1]")
    print("    ├─ Input: Concatenate [h_a, h_b] → 124 dimensions")
    print("    ├─ Network: FC(124→64) → ReLU → FC(64→1) → Sigmoid")
    print("    └─ Output: z (gate weight)")
    
    print("\n4️⃣  WEIGHTED FUSION")
    print("    ├─ Project h_a and h_b to 64-dim hidden space")
    print("    ├─ Fused = z × h_a' + (1-z) × h_b'")
    print("    └─ Output: 64 fused features → Classifier")
    
    print("\n" + "="*80)
    print("🎯 CONTRIBUTION CALCULATION")
    print("="*80)
    
    print("""
For each sample, the gate network outputs a value z:

  z = σ(Gate_Network([semantic_features, structural_features]))

Where σ is the sigmoid function, ensuring z ∈ [0, 1]

INTERPRETATION:
  • z = 0.7 means: 70% semantic, 30% structural
  • z = 0.3 means: 30% semantic, 70% structural  
  • z = 0.5 means: 50% semantic, 50% structural (balanced)

The contributions are:
  Semantic Contribution    = z
  Structural Contribution  = 1 - z
    """)
    
    print("\n" + "="*80)
    print("📊 WHAT DETERMINES THE GATE VALUE?")
    print("="*80)
    
    print("""
The gate network learns to weight branches based on:

1. CODE CHARACTERISTICS:
   - Complex code → May rely more on semantic understanding
   - Simple code → May rely more on structural metrics
   
2. SMELL TYPE:
   - Long Method: Metrics (LOC) might be more important
   - God Class: Balance of code structure and metrics
   - Data Class: Structural metrics might dominate
   - Feature Envy: Semantic relationships more important
   
3. TRAINING DATA PATTERNS:
   - The gate learns which features are more predictive
   - Adapts per-sample based on feature values
   - Not a fixed weight - it's dynamic!
    """)


def simulate_gate_examples():
    """
    Simulate how different inputs affect gate values
    """
    
    print("\n" + "="*80)
    print("💡 SIMULATION: GATE BEHAVIOR EXAMPLES")
    print("="*80)
    
    # Create a simplified gate network
    torch.manual_seed(42)
    gate_net = torch.nn.Sequential(
        torch.nn.Linear(124, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1),
        torch.nn.Sigmoid()
    )
    
    print("\nSimulating gate values for different feature scenarios:")
    print("-" * 80)
    
    scenarios = [
        ("Strong semantic signal, weak structural", 
         torch.randn(1, 100) * 2.0, torch.randn(1, 24) * 0.5),
        ("Weak semantic signal, strong structural",
         torch.randn(1, 100) * 0.5, torch.randn(1, 24) * 2.0),
        ("Balanced signals",
         torch.randn(1, 100), torch.randn(1, 24)),
        ("Both strong signals",
         torch.randn(1, 100) * 2.0, torch.randn(1, 24) * 2.0),
        ("Both weak signals",
         torch.randn(1, 100) * 0.3, torch.randn(1, 24) * 0.3),
    ]
    
    for scenario_name, sem_feat, str_feat in scenarios:
        cat_input = torch.cat([sem_feat, str_feat], dim=1)
        z = gate_net(cat_input).item()
        
        print(f"\n{scenario_name}:")
        print(f"  Gate value (z):          {z:.4f}")
        print(f"  Semantic contribution:   {z*100:.2f}%")
        print(f"  Structural contribution: {(1-z)*100:.2f}%")


def analyze_typical_distributions():
    """
    Analyze typical distribution of gate values across many samples
    """
    
    print("\n\n" + "="*80)
    print("📈 TYPICAL GATE VALUE DISTRIBUTIONS")
    print("="*80)
    
    # Simulate gate values for different scenarios
    torch.manual_seed(42)
    gate_net = torch.nn.Sequential(
        torch.nn.Linear(124, 64),
        torch.nn.ReLU(),
        torch.nn.Linear(64, 1),
        torch.nn.Sigmoid()
    )
    
    n_samples = 1000
    gate_values = []
    
    for _ in range(n_samples):
        sem = torch.randn(1, 100)
        str = torch.randn(1, 24)
        cat = torch.cat([sem, str], dim=1)
        z = gate_net(cat).item()
        gate_values.append(z)
    
    gate_values = np.array(gate_values)
    
    print(f"\nStatistics over {n_samples} simulated samples:")
    print("-" * 80)
    print(f"Mean gate value:       {gate_values.mean():.4f}")
    print(f"Standard deviation:    {gate_values.std():.4f}")
    print(f"Median:                {np.median(gate_values):.4f}")
    print(f"Min:                   {gate_values.min():.4f}")
    print(f"Max:                   {gate_values.max():.4f}")
    
    print(f"\nAverage Contributions:")
    print(f"  Semantic:   {gate_values.mean()*100:.2f}%")
    print(f"  Structural: {(1-gate_values.mean())*100:.2f}%")
    
    # Distribution analysis
    semantic_dominant = (gate_values > 0.5).sum()
    structural_dominant = (gate_values <= 0.5).sum()
    
    print(f"\nDominance Distribution:")
    print(f"  Samples where semantic dominates (z > 0.5):   {semantic_dominant} ({semantic_dominant/n_samples*100:.1f}%)")
    print(f"  Samples where structural dominates (z ≤ 0.5): {structural_dominant} ({structural_dominant/n_samples*100:.1f}%)")
    
    # Create histogram
    plt.figure(figsize=(10, 6))
    plt.hist(gate_values, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(0.5, color='red', linestyle='--', linewidth=2, label='Balanced (0.5)')
    plt.axvline(gate_values.mean(), color='green', linestyle='-', linewidth=2, label=f'Mean ({gate_values.mean():.3f})')
    plt.xlabel('Gate Value (z)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Gate Values (Simulated)', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gate_distribution_simulation.png', dpi=150)
    print(f"\n✓ Saved histogram to: gate_distribution_simulation.png")


def provide_recommendations():
    """
    Provide recommendations for analyzing trained models
    """
    
    print("\n\n" + "="*80)
    print("🔧 HOW TO ANALYZE TRAINED MODEL CONTRIBUTIONS")
    print("="*80)
    
    print("""
To get ACTUAL contributions from YOUR trained model, you need to:

OPTION 1: Analyze During Inference
─────────────────────────────────
  1. Load your trained model checkpoint
  2. Run inference on your test/validation dataset
  3. For each sample, extract the gate value 'z'
  4. Calculate statistics:
     - Mean z across all samples
     - Mean z for smelly vs non-smelly samples
     - Distribution of z values
     
  Code snippet:
  ```python
  with torch.no_grad():
      sem_feat, _ = model.semantic(embeddings)
      str_feat, _ = model.structural(metrics)
      cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
      z = model.fusion.gate_net(cat_inputs)  # Gate value
      
      semantic_contrib = z.mean().item()
      structural_contrib = (1 - z).mean().item()
  ```

OPTION 2: Use Explainability Module
───────────────────────────────────
  Your model already has get_explanations() method:
  ```python
  explanations = model.get_explanations(embeddings, metrics)
  semantic_contrib = explanations['semantic_contribution']
  structural_contrib = explanations['structural_contribution']
  ```

OPTION 3: Aggregate Over Dataset
────────────────────────────────
  Run inference on entire dataset and aggregate:
  - Average semantic contribution across all samples
  - Average by smell type
  - Average by prediction outcome (TP, TN, FP, FN)
    """)


def main():
    print("\n" + "█"*80)
    print("█" + " "*78 + "█")
    print("█" + " "*20 + "GATE FUSION ANALYSIS GUIDE" + " "*32 + "█")
    print("█" + " "*78 + "█")
    print("█"*80 + "\n")
    
    # Explain the mechanism
    explain_gate_fusion_mechanism()
    
    # Simulate examples
    simulate_gate_examples()
    
    # Analyze distributions
    analyze_typical_distributions()
    
    # Provide recommendations
    provide_recommendations()
    
    print("\n" + "="*80)
    print("✅ SUMMARY")
    print("="*80)
    print("""
KEY INSIGHTS:

1. Gate value 'z' determines PER-SAMPLE contributions (not global)
2. z ∈ [0, 1] where:
   - z = semantic contribution
   - (1-z) = structural contribution
   
3. To get OVERALL contributions, compute:
   - Average z across all samples in your dataset
   
4. The gate is ADAPTIVE - it changes based on input features

5. For meaningful analysis, use TRAINED model on REAL data
   (not random weights/simulations)
    """)
    
    print("\n💡 NEXT STEPS:")
    print("   1. Run analyze_gate_contributions.py with your trained checkpoint")
    print("   2. Use model.get_explanations() on your test data")
    print("   3. Aggregate gate values to get overall statistics")
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
