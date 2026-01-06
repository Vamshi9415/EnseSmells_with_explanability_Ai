# Quick Start Guide - Explainability Module

## ✅ Setup Complete!

The explainability module is now ready to use. Here's how to run it:

---

## 📋 Prerequisites

Make sure you have trained models first:
- Models should be in: `Training_Module/{model_name}/results_{smell}/fold_{n}/best_model.pth`
- Data files should be in your dataset directory

---

## 🚀 How to Run

### Method 1: Explain ONE Specific Model (Recommended)

```bash
cd "d:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Explainability"
python explain_predictions.py
```

**To customize which model to explain**, edit `explain_predictions.py` at the bottom:

```python
if __name__ == "__main__":
    explain_best_model(
        model_name='CodeBERT',      # Change to: 'code2vec', 'CuBERT', 'TokenIndexing'
        smell_type='LongMethod',    # Change to: 'DataClass', 'FeatureEnvy', 'GodClass'
        fold=1,                     # Which fold (1-5)
        max_samples=20              # How many test samples to explain
    )
```

### Method 2: Python Interactive

```python
from Explainability.explain_predictions import explain_best_model

# Explain CodeBERT on LongMethod
explanations, summary = explain_best_model(
    model_name='CodeBERT',
    smell_type='LongMethod',
    fold=1,
    max_samples=20
)

# Check results
print(f"Accuracy: {summary['accuracy']:.2%}")
print(f"Semantic Contribution: {summary['average_semantic_contribution']:.2%}")
print(f"Structural Contribution: {summary['average_structural_contribution']:.2%}")
```

### Method 3: Batch Process Multiple Models

Edit `explain_predictions.py` and uncomment at the bottom:

```python
if __name__ == "__main__":
    # Explain specific combinations
    explain_all_models(
        smell_types=['LongMethod', 'GodClass'],
        model_types=['CodeBERT', 'code2vec'],
        fold=1,
        max_samples=10
    )
    
    # Or ALL combinations (WARNING: Takes time!)
    # explain_all_models(fold=1, max_samples=15)
```

---

## 📂 Output Location

After running, find results in:
```
Training_Module/{model_name}/results_{smell}/fold_{n}/explanations/
```

For example:
```
Training_Module/CodeBERT/results_longmethod/fold_1/explanations/
├── summary.json              ← Overall statistics
├── sample_1/
│   ├── explanation.json      ← Full explanation data
│   ├── report.txt            ← Human-readable text
│   ├── dashboard.png         ← 4-panel visualization
│   └── attention.png         ← Attention heatmaps
├── sample_2/
└── ...
```

---

## 🎯 What You Get

For each explained sample:

1. **explanation.json** - Complete data structure with:
   - Prediction probability & confidence
   - Semantic vs Structural branch contributions
   - Top attended code positions
   - Top contributing metrics

2. **report.txt** - Human-readable explanation like:
   ```
   PREDICTION SUMMARY
   ------------------
   Detected Class    : Code Smell
   Probability       : 87.35%
   Confidence Level  : 74.70%
   
   MODEL DECISION BREAKDOWN
   ------------------------
   Branch Contributions:
     → Semantic (Code Pattern) : 65.2%
     → Structural (Metrics)    : 34.8%
   ```

3. **dashboard.png** - Comprehensive 4-panel visualization
4. **attention.png** - Side-by-side attention heatmaps

5. **summary.json** - Overall statistics:
   ```json
   {
     "total_samples": 20,
     "accuracy": 0.90,
     "average_semantic_contribution": 0.62,
     "average_structural_contribution": 0.38
   }
   ```

---

## ✅ Test First (Optional)

Verify everything works:

```bash
cd "d:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Explainability"
python test_explainability.py
```

You should see:
```
🎉 All tests passed! Explainability module is ready to use.
```

---

## 📝 Common Use Cases

### 1. Quick check of one model
```python
explain_best_model('CodeBERT', 'LongMethod', fold=1, max_samples=5)
```

### 2. Deep analysis with many samples
```python
explain_best_model('CodeBERT', 'LongMethod', fold=1, max_samples=50)
```

### 3. Compare all models on one smell
```python
explain_all_models(
    smell_types=['GodClass'],
    model_types=['CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing'],
    fold=1,
    max_samples=20
)
```

### 4. Generate explanations for best performing fold
```python
# If fold 3 performed best in training:
explain_best_model('CodeBERT', 'LongMethod', fold=3, max_samples=20)
```

---

## 🔍 Understanding Results

**High Semantic Contribution (>60%)**
- Model relies more on code patterns/structure
- Attention focuses on specific code tokens

**High Structural Contribution (>60%)**  
- Model relies more on software metrics
- Specific metrics (LOC, CYCLO, etc.) drive decision

**Balanced (~50/50)**
- Model uses both branches effectively
- Best for complex smell detection

---

## 💡 Tips

1. **Start small**: Use `max_samples=5` first to verify it works
2. **Check accuracy**: Compare `summary.json` accuracy with test metrics
3. **Analyze patterns**: Look at which metrics are consistently important
4. **Compare models**: Run all 4 embedding types to see differences
5. **Use visualizations**: Dashboards are great for presentations/papers

---

## ❓ Troubleshooting

**Error: "Model checkpoint not found"**
→ Make sure you've trained the model first using `train_all_smells.py`

**Error: "Data file not found"**  
→ Check that the data path in the script matches your dataset location

**Slow processing**
→ Reduce `max_samples` or use GPU if available

**Out of memory**
→ Process fewer samples at a time

---

## 🎉 You're Ready!

The module is fully functional and ready to use. Just run:

```bash
cd Explainability
python explain_predictions.py
```

And check the `explanations/` folders for your results!
