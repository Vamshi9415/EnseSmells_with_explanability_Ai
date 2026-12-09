# Gate Fusion Branch Contributions in EnseSmells

## 📊 Executive Summary

The **EnseSmells** model uses a **Gated Fusion** mechanism to intelligently combine two types of information:
- **Semantic Branch**: Code embeddings (from CodeBERT, code2vec, etc.)
- **Structural Branch**: Code metrics (LOC, complexity, etc.)

The gate fusion **dynamically determines** how much each branch contributes to the final prediction **on a per-sample basis**.

---

## 🎯 How Contributions Are Calculated

### Gate Value (z)

For each code sample, the model calculates a **gate value z ∈ [0, 1]**:

```
z = σ(GateNetwork([semantic_features, structural_features]))
```

Where:
- `σ` is the sigmoid function
- `GateNetwork` is a learned neural network (FC→ReLU→FC→Sigmoid)

### Contribution Interpretation

| Gate Value (z) | Semantic Contribution | Structural Contribution | Interpretation |
|----------------|----------------------|------------------------|----------------|
| **0.7** | 70% | 30% | Relies more on code embeddings |
| **0.5** | 50% | 50% | Balanced between both |
| **0.3** | 30% | 70% | Relies more on metrics |

---

## 🔍 Overall Contribution (Across All Samples)

To get the **overall contribution** for a smell type:

1. **Run inference** on your test/validation dataset
2. **Extract gate value z** for each sample
3. **Compute statistics**:
   - Mean(z) = Average semantic contribution
   - Mean(1-z) = Average structural contribution

### Example Results

For a hypothetical trained model on **LongMethod** smell:

```
Overall Statistics (1000 samples):
  ├─ Semantic Branch:   49.14% ± 4.95%
  ├─ Structural Branch: 50.86% ± 4.95%
  └─ Interpretation: Nearly balanced fusion

Dominance Distribution:
  ├─ Semantic dominant (z > 0.5):   43.7% of samples
  └─ Structural dominant (z ≤ 0.5): 56.3% of samples
```

---

## 🏗️ Architecture Overview

```
┌──────────────────┐
│  Code Embedding  │
│   (e.g., 768D)   │
└────────┬─────────┘
         │
         v
┌────────────────────┐
│ Semantic Branch    │
│ (LSTM + Attention) │
└────────┬───────────┘
         │
         v
   100D features ──────────┐
                           │
                           v
                    ┌──────────────┐
                    │ Gate Network │ ← Concatenate [100D + 24D]
                    │    (z ∈ [0,1])|
                    └──────┬───────┘
                           │
                           v
                    z × semantic' + (1-z) × structural'
                           │
                           v
                    ┌──────────────┐
                    │  Classifier  │
                    └──────────────┘
                           │
                           v
                       Prediction

┌──────────────────┐
│  Code Metrics    │
│   (e.g., 13D)    │
└────────┬─────────┘
         │
         v
┌────────────────────┐
│ Structural Branch  │
│ (FC + Attention)   │
└────────┬───────────┘
         │
         v
   24D features ───────────┘
```

---

## 💡 What Influences the Gate?

The gate network learns to weight branches based on:

### 1. Code Characteristics
- **Complex code** → May need more semantic understanding
- **Simple code** → Metrics might be sufficient

### 2. Smell Type
- **LongMethod**: Metrics (LOC, parameters) likely important
- **GodClass**: Balance of structure and semantics
- **DataClass**: Structural patterns dominant
- **FeatureEnvy**: Semantic relationships crucial

### 3. Sample-Specific Patterns
- The gate is **adaptive** - not a fixed weight!
- Different samples get different weightings
- Model learns what works best per case

---

## 🔧 How to Analyze Your Trained Model

### Method 1: Direct Gate Extraction

```python
# Load trained model
model = EnseSmells(...)
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

semantic_contribs = []
structural_contribs = []

with torch.no_grad():
    for batch in dataloader:
        # Get branch features
        sem_feat, _ = model.semantic(batch['embedding'])
        str_feat, _ = model.structural(batch['metrics'])
        
        # Calculate gate value
        cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
        z = model.fusion.gate_net(cat_inputs)
        
        # Store contributions
        semantic_contribs.extend(z.cpu().numpy())
        structural_contribs.extend((1-z).cpu().numpy())

# Overall statistics
print(f"Semantic:   {np.mean(semantic_contribs):.2%}")
print(f"Structural: {np.mean(structural_contribs):.2%}")
```

### Method 2: Use Built-in Explainability

```python
# Your model already has this method!
explanations = model.get_explanations(embeddings, metrics)

semantic_contrib = explanations['semantic_contribution']
structural_contrib = explanations['structural_contribution']

print(f"Semantic:   {semantic_contrib:.2%}")
print(f"Structural: {structural_contrib:.2%}")
```

### Method 3: Aggregate Analysis

```python
# Analyze by smell outcome
tp_semantic = []  # True Positives
tn_semantic = []  # True Negatives
fp_semantic = []  # False Positives
fn_semantic = []  # False Negatives

# ... collect gate values per category ...

print("Contributions by Outcome:")
print(f"  True Positives:  {np.mean(tp_semantic):.2%}")
print(f"  True Negatives:  {np.mean(tn_semantic):.2%}")
print(f"  False Positives: {np.mean(fp_semantic):.2%}")
print(f"  False Negatives: {np.mean(fn_semantic):.2%}")
```

---

## 📈 Expected Results

Based on the architecture and typical training patterns:

### Hypothesis: Long Method
- **Expected**: Structural branch higher (55-65%)
- **Reason**: LOC and parameter count are strong indicators

### Hypothesis: God Class  
- **Expected**: Balanced (45-55% each)
- **Reason**: Both structure and semantics matter

### Hypothesis: Data Class
- **Expected**: Structural branch higher (60-70%)
- **Reason**: Simple structural patterns (getters/setters)

### Hypothesis: Feature Envy
- **Expected**: Semantic branch higher (55-65%)
- **Reason**: Needs to understand method relationships

---

## ✅ Key Takeaways

1. **Dynamic Weighting**: The gate fusion is **NOT a fixed weight** - it adapts per sample

2. **Overall Contribution**: Computed by averaging gate values across all samples

3. **Per-Sample Variation**: Individual samples can have very different weightings (e.g., one sample 70% semantic, another 30% semantic)

4. **Smell-Specific Patterns**: Different smells may show different average contributions

5. **Interpretability**: Gate values provide insight into **what the model relies on** for predictions

---

## 🚀 Next Steps

1. **Locate your trained checkpoints** for each smell type and embedding
2. **Run the analysis script** ([analyze_gate_contributions.py](analyze_gate_contributions.py))
3. **Compare contributions** across:
   - Different smell types
   - Different embeddings (CodeBERT vs code2vec)
   - Correct vs incorrect predictions
4. **Visualize distributions** to understand variation

---

## 📚 References

- Gate mechanism implementation: [EnseSmells.py](Ensemble_module/EnseSmells.py#L14-L48)
- Explainability method: [EnseSmells.py](Ensemble_module/EnseSmells.py#L95-L132)
- Analysis guide: [gate_fusion_guide.py](gate_fusion_guide.py)

---

**Generated by**: Gate Fusion Analysis Tool  
**Date**: 2026-01-06
