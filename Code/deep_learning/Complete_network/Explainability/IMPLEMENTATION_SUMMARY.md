# Explainability Implementation Summary

## ✅ Complete Generalized Explainability Module Created

### Files Created

1. **`explainability_engine.py`** - Core explainability engine
   - `ExplainabilityEngine`: Generates explanations using attention mechanisms
   - `ExplainabilityVisualizer`: Creates visualizations (dashboards, heatmaps)
   - `BatchExplainer`: Process multiple samples at once

2. **`explain_predictions.py`** - Integration with your training pipeline
   - `explain_best_model()`: Explain a specific model/smell combination
   - `explain_all_models()`: Batch process multiple combinations
   - `explain_single_sample()`: Quick single prediction explanation

3. **`test_explainability.py`** - Test suite
   - Verify automatic metric detection
   - Test single and multiple model explanations
   - Validate the module works correctly

4. **`README.md`** - Complete usage guide
   - Quick start examples
   - API documentation
   - Troubleshooting tips

### Fixed Issue in `EnseSmells.py`
- Fixed typo: `_get_important_postions` → `_get_important_positions`

---

## Key Features

### 🎯 Fully Generalized
- ✅ **Auto-detects metric count** from model structure
- ✅ **Works with ANY embedding dimension** (code2vec: 384, CodeBERT: 768, etc.)
- ✅ **Handles different metric counts** (each smell/embedding may have different metrics)
- ✅ **No hardcoded assumptions** about metric names or counts

### 🔍 Comprehensive Explanations
- **Prediction details**: Probability, class, confidence
- **Branch analysis**: How much semantic vs structural contributed
- **Semantic attention**: Which code tokens were important
- **Structural attention**: Which metrics were important
- **Top contributors**: Ranked lists of important features

### 📊 Multiple Output Formats
- **JSON**: Machine-readable full data
- **Text reports**: Human-readable explanations
- **Visualizations**: Dashboards and attention heatmaps
- **Summary statistics**: Batch processing results

### 🚀 Easy Integration
```python
# After training, just run:
from Explainability.explain_predictions import explain_best_model

explain_best_model(
    model_name='CodeBERT',
    smell_type='LongMethod',
    fold=1,
    max_samples=20
)
```

---

## How It Works

### 1. Attention Extraction
```
EnseSmells Model
├── Semantic Module → attention weights over code tokens
├── Structural Module → attention weights over metrics
└── Fusion Gate → which branch dominated the decision
```

### 2. Explanation Generation
- Extracts attention weights from both modules
- Identifies important positions (attention > threshold)
- Ranks top contributing features
- Calculates branch contributions from fusion gate

### 3. Visualization
- **Dashboard**: 4-panel comprehensive view
  - Prediction gauge
  - Branch contribution pie chart
  - Semantic attention plot
  - Top metrics bar chart

- **Attention plots**: Side-by-side comparison
  - Code token attention distribution
  - Metric attention weights

---

## Usage Examples

### Example 1: Explain One Model
```python
cd Explainability
python explain_predictions.py
```

### Example 2: Explain All Models (Batch)
```python
from explain_predictions import explain_all_models

results = explain_all_models(
    smell_types=['DataClass', 'FeatureEnvy', 'GodClass', 'LongMethod'],
    model_types=['CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing'],
    fold=1,
    max_samples=20
)
```

### Example 3: Test the Module
```python
cd Explainability
python test_explainability.py
```

---

## Output Structure

```
Training_Module/
├── CodeBERT/
│   └── results_longmethod/
│       └── fold_1/
│           └── explanations/              ← NEW!
│               ├── summary.json           ← Statistics
│               ├── sample_1/
│               │   ├── explanation.json   ← Full data
│               │   ├── report.txt         ← Text report
│               │   ├── dashboard.png      ← Visualization
│               │   └── attention.png      ← Attention plots
│               ├── sample_2/
│               ...
```

---

## Generalization Details

### Automatic Metric Detection
```python
class ExplainabilityEngine:
    def _detect_metric_count(self):
        # Auto-detects from model.structural.input_metrics
        # Falls back to inspecting layer dimensions
        # No hardcoded values!
```

### Dynamic Metric Names
```python
# If you don't provide names:
metric_names = [f"Metric_{i+1}" for i in range(n_metrics)]

# If you provide names, they're validated:
if len(metric_names) != n_metrics:
    print(f"Warning: Using generic names")
```

### Flexible Attention Handling
```python
# Handles different tensor shapes:
if len(attention.shape) == 3:    # (batch, 1, seq_len)
    attn = attention[0, 0]
elif len(attention.shape) == 2:  # (batch, seq_len)
    attn = attention[0]
```

---

## What Makes This Different?

### ❌ Old Approach (Hardcoded)
```python
# Assumes exactly 24 metrics
METRIC_NAMES = ['LOC', 'CYCLO', ...]  # Fixed list
# Breaks if different dataset has 30 metrics
```

### ✅ New Approach (Generalized)
```python
# Auto-detects actual metric count
n_metrics = model.structural.input_metrics  # Works with any count
# Generates names dynamically or uses provided ones
```

---

## Integration with Your Training Pipeline

### After Training
```python
# 1. Train models (as you already do)
python train_all_smells.py

# 2. Generate explanations (NEW!)
python explain_predictions.py

# 3. Analyze results
# - Check explanations/ folders
# - Review summary.json files
# - Examine visualizations
```

### Workflow
```
Training → Checkpoints → Explainability → Insights
   ↓           ↓              ↓              ↓
train.py → best_model.pth → explain.py → dashboards
```

---

## Testing

Run the test suite to verify everything works:

```bash
cd "D:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Explainability"
python test_explainability.py
```

Expected output:
```
################################################################################
EXPLAINABILITY MODULE TEST SUITE
################################################################################

================================================================================
TEST 3: Automatic Metric Detection
================================================================================
  CodeBERT-like (metrics=24): Detected 24 metrics ✓
  code2vec-like (metrics=16): Detected 16 metrics ✓
  Custom (metrics=30): Detected 30 metrics ✓

✓ Metric detection test complete!

🎉 All tests passed! Explainability module is ready to use.
```

---

## Next Steps

1. **Test the module**: Run `test_explainability.py`
2. **Generate explanations**: Run `explain_predictions.py` after training
3. **Analyze results**: Check the generated visualizations
4. **Compare models**: Look at which metrics are important for each smell
5. **Validate decisions**: Use explanations to understand model predictions

---

## Benefits for Your Research

1. **Interpretability**: Understand WHY the model made a prediction
2. **Trust**: Validate that the model uses reasonable features
3. **Debugging**: Identify if model focuses on wrong features
4. **Insights**: Discover which metrics matter most for each smell
5. **Comparison**: Compare semantic vs structural contributions across models

---

## Dependencies

Ensure you have:
```bash
pip install torch numpy matplotlib seaborn pandas scikit-learn
```

Already included in your environment based on your training code.

---

## Support

- Check `README.md` for detailed usage guide
- Run `test_explainability.py` to verify setup
- Review example outputs in generated folders
- All code is well-commented for reference

---

**Status**: ✅ Ready to use!

The explainability module is fully implemented, generalized, and integrated with your training pipeline. Just run it after training to generate comprehensive explanations for all your models.
