# Quick Reference: Using the Updated Model

## Basic Usage (No Changes Needed)

```python
# Standard forward pass (backward compatible)
predictions, sem_attn, str_attn = model(embeddings, metrics)
```

---

## Explainability-Aware Training

```python
# Get gate values during training
predictions, sem_attn, str_attn, gates = model(
    embeddings, metrics, return_explanations=True
)

# Optional: Add regularization for better interpretability
loss = criterion(predictions, labels)
loss += 0.01 * model.attention_entropy_loss(sem_attn)
loss += 0.001 * model.gate_regularization_loss(gates)
```

---

## Monitoring During Training

```python
# Every N epochs
if epoch % 5 == 0:
    stats = model.compute_gate_statistics(val_loader, device)
    print(f"Mean gate: {stats['mean']:.3f}")
    print(f"Semantic-dominant: {stats['semantic_dominant_pct']:.1f}%")
    print(f"Structural-dominant: {stats['structural_dominant_pct']:.1f}%")
    
    # Warnings
    if stats['std'] < 0.1:
        print("⚠️ Gates have low variance - fusion may not be learning!")
```

---

## Getting Explanations (Inference)

```python
# Single forward pass, faithful to decision path
explanations = model.get_explanations(embeddings, metrics, threshold=0.1)

print(f"Prediction: {explanations['prediction']:.3f}")
print(f"Semantic contribution: {explanations['semantic_contribution']:.1%}")
print(f"Structural contribution: {explanations['structural_contribution']:.1%}")

# Important code positions
for pos, weight in explanations['important_code_positions']:
    print(f"  Position {pos}: {weight:.3f}")

# Important metrics
for idx, weight in explanations['important_metrics']:
    print(f"  Metric {idx}: {weight:.3f}")
```

---

## Visualization

```python
from visualize_training_explainability import *

# Gate evolution plot
plot_gate_evolution(gate_history, save_path='results/gate_evolution.png')

# Distribution by smell type
plot_modality_preference_by_smell(
    {
        'GodClass': god_class_gates,
        'LongMethod': long_method_gates,
        'DataClass': data_class_gates,
    },
    save_path='results/smell_comparison.png'
)

# Attention sparsity
plot_attention_sparsity(
    semantic_attention_weights,
    title="Semantic Attention Sparsity",
    save_path='results/attention_sparsity.png'
)
```

---

## Common Patterns

### Pattern 1: Training Loop
```python
for epoch in range(num_epochs):
    model.train()
    for batch in train_loader:
        predictions, _, _, gates = model(x, y, return_explanations=True)
        loss = criterion(predictions, labels)
        loss += alpha * model.attention_entropy_loss(sem_attn)
        loss.backward()
        optimizer.step()
    
    # Validate + monitor
    if epoch % 5 == 0:
        stats = model.compute_gate_statistics(val_loader, device)
        log_gate_statistics(stats, epoch)
```

### Pattern 2: Debugging Specific Sample
```python
from training_with_explainability import analyze_sample_explanation

sample = {
    'embeddings': sample_embeddings,
    'metrics': sample_metrics
}
explanations = analyze_sample_explanation(model, sample, device)
```

### Pattern 3: Ablation Study
```python
# Without regularization
model_baseline = EnseSmells(...)
train_model(model_baseline, use_attention_reg=False)

# With regularization
model_reg = EnseSmells(...)
train_model(model_reg, use_attention_reg=True, attention_reg_weight=0.01)

# Compare explanation quality
baseline_sparsity = compute_sparsity(model_baseline, test_loader)
reg_sparsity = compute_sparsity(model_reg, test_loader)
print(f"Sparsity improvement: {reg_sparsity - baseline_sparsity:.3f}")
```

---

## Parameter Recommendations

| Parameter | Recommended Value | Notes |
|-----------|-------------------|-------|
| `attention_reg_weight` | 0.001 - 0.01 | Start with 0.01, decrease if accuracy drops |
| `gate_reg_weight` | 0.0001 - 0.001 | Much smaller than attention weight |
| `threshold` (explanations) | 0.1 | Lower = more positions highlighted |
| `log_gates_every` | 5 | Every 5 epochs is usually enough |

---

## Troubleshooting

### Issue: Gates always near 0.5 (not learning)
**Solution:** Increase gate network capacity or learning rate for gate network specifically

### Issue: Gates saturate to 0 or 1 (one modality ignored)
**Solution:** 
1. Add gate regularization: `gate_reg_weight=0.001`
2. Check input normalization (one modality may have much larger values)

### Issue: Attention very diffuse (not sparse)
**Solution:** Increase `attention_reg_weight` from 0.01 to 0.02 or 0.03

### Issue: Accuracy drops with regularization
**Solution:** Decrease regularization weights by 10x

---

## What to Report in Paper

### Minimum
- Table: Gate statistics (mean, std) for each smell type
- Figure: Gate distribution histogram

### Recommended
- Figure: Gate evolution during training
- Table: Modality preference percentages by smell
- Ablation: With/without regularization

### Advanced
- Figure: Attention sparsity comparison
- Analysis: Attention pattern examples
- Consistency: Explanation stability across runs

---

## Performance Tips

1. **Only enable `return_explanations=True` when needed**
   - Always during validation
   - During training only if using regularization

2. **Batch gate statistics computation**
   - Don't compute every epoch (every 5 is fine)
   - Use full val set, not train set

3. **Cache explanations for test set**
   - Compute once, save to file
   - Reuse for visualization

---

## File Organization

```
Ensemble_module/
├── EnseSmells.py                          # Core model (UPDATED)
├── training_with_explainability.py         # Training examples (NEW)
├── visualize_training_explainability.py    # Visualization tools (NEW)
├── EXPLAINABILITY_DURING_TRAINING.md       # Conceptual guide (NEW)
├── MIGRATION_GUIDE.md                      # Step-by-step migration (NEW)
├── SUMMARY.md                              # Overall summary (NEW)
└── QUICK_REFERENCE.md                      # This file (NEW)
```

---

## One-Liner Checklist

- [ ] Read SUMMARY.md for overview
- [ ] Read EXPLAINABILITY_DURING_TRAINING.md for concepts
- [ ] Follow MIGRATION_GUIDE.md to update training code
- [ ] Use this file as quick reference during implementation
- [ ] Use visualize_training_explainability.py for paper figures

---

**Remember:** The model API is backward compatible. You can adopt these features incrementally without breaking existing code.
