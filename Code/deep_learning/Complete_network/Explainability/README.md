# Explainability Module - Usage Guide

## Overview
This module provides comprehensive explainability for EnseSmells predictions using attention mechanisms from both semantic (code) and structural (metrics) branches.

**Key Features:**
- ✅ **Fully Generalized**: Automatically adapts to any number of metrics (different for each smell/embedding type)
- ✅ **Auto-Detection**: Detects embedding dimensions and metric counts from the model
- ✅ **Multiple Visualizations**: Dashboards, attention heatmaps, text reports
- ✅ **Batch Processing**: Explain multiple samples at once
- ✅ **Works with ALL**: CodeBERT, code2vec, CuBERT, TokenIndexing × DataClass, FeatureEnvy, GodClass, LongMethod

---

## Quick Start

### 1. Explain a Specific Model

```python
from Explainability.explain_predictions import explain_best_model

# Explain CodeBERT model on LongMethod smell
explanations, summary = explain_best_model(
    model_name='CodeBERT',      # or 'code2vec', 'CuBERT', 'TokenIndexing'
    smell_type='LongMethod',    # or 'DataClass', 'FeatureEnvy', 'GodClass'
    fold=1,                     # which fold to use
    max_samples=20              # how many test samples to explain
)
```

**Output:**
- Creates folder: `Training_Module/CodeBERT/results_longmethod/fold_1/explanations/`
- For each sample:
  - `sample_X/explanation.json` - Full explanation data
  - `sample_X/report.txt` - Human-readable text report
  - `sample_X/dashboard.png` - Comprehensive visualization
  - `sample_X/attention.png` - Attention heatmaps

---

### 2. Explain Multiple Models/Smells

```python
from Explainability.explain_predictions import explain_all_models

# Explain specific combinations
results = explain_all_models(
    smell_types=['LongMethod', 'GodClass'],
    model_types=['CodeBERT', 'code2vec'],
    fold=1,
    max_samples=10
)

# Or explain ALL combinations (16 total)
results = explain_all_models(fold=1, max_samples=15)
```

---

### 3. Explain Single Sample (Custom)

```python
from Explainability.explain_predictions import explain_single_sample
import torch

# Your data
embeddings = torch.randn(1, 512, 768)  # Example CodeBERT embedding
metrics = torch.randn(1, 24)            # Example metrics

explanation = explain_single_sample(
    model_path='path/to/best_model.pth',
    embeddings=embeddings,
    metrics=metrics,
    embedding_dim=768,
    n_metrics=24,
    metric_names=['LOC', 'CYCLO', ...],  # Optional
    code_tokens=['public', 'class', ...]  # Optional
)
```

---

## Understanding the Explanations

### Explanation Structure

```python
{
    'prediction': {
        'probability': 0.85,              # Smell probability (0-1)
        'class': 'Code Smell',            # Predicted class
        'confidence': 0.70                # Confidence (0-1)
    },
    'branch_contributions': {
        'semantic_weight': 0.65,          # How much code patterns contributed
        'structural_weight': 0.35,        # How much metrics contributed
        'dominant_branch': 'Semantic (Code)'
    },
    'semantic_analysis': {
        'attention_weights': [...],       # Attention per token
        'important_positions': [(10, 0.8), ...],  # High attention positions
        'max_attention': 0.95,
        'mean_attention': 0.02,
        'top_5_tokens': [...]             # Most attended tokens
    },
    'structural_analysis': {
        'attention_weights': [...],       # Attention per metric
        'important_metrics': [
            {'index': 0, 'name': 'Metric_1', 'weight': 0.45},
            ...
        ],
        'top_metrics': [...],             # Top contributing metrics
        'metric_values': [...],           # Actual metric values
        'total_metrics': 24               # Total number of metrics
    }
}
```

### Text Report Example

```
================================================================================
CODE SMELL DETECTION EXPLANATION REPORT
================================================================================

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
  → Dominant Branch         : Semantic (Code)

SEMANTIC ANALYSIS (Code Attention)
-----------------------------------
Attention Statistics:
  • Maximum Weight : 0.9521
  • Average Weight : 0.0234
  • Key Positions  : 12 locations highlighted

STRUCTURAL ANALYSIS (Metrics Attention)
----------------------------------------
Total Metrics: 24

Top Contributing Metrics:
  1. Metric_1              : Weight=0.4523, Value=125.340
  2. Metric_3              : Weight=0.3821, Value=45.200
  ...
```

---

## Visualizations Explained

### 1. **Dashboard** (`dashboard.png`)
- **Top Panel**: Smell probability gauge
- **Middle Left**: Branch contribution pie chart
- **Middle Right**: Semantic attention over tokens
- **Bottom**: Top contributing structural metrics

### 2. **Attention Visualization** (`attention.png`)
- **Left**: Semantic attention distribution over code tokens
- **Right**: Structural attention weights for all metrics

---

## Advanced Usage

### Custom Metric Names

If you know your metric names, provide them for better readability:

```python
metric_names = [
    'LOC', 'CYCLO', 'ATFD', 'WMC', 'NOPA', 'NOAM', 'CBO', 'RFC',
    'LCOM', 'NOM', 'NOA', 'DIT', 'NOC', 'FANIN', 'FANOUT', 'NIM',
    'NOPA_RATIO', 'NOAM_RATIO', 'AMW', 'TCC', 'MFA', 'CAM', 'IC', 'CBM'
]

from Explainability.explainability_engine import ExplainabilityEngine, ExplainabilityVisualizer

engine = ExplainabilityEngine(model, device, metric_names=metric_names)
visualizer = ExplainabilityVisualizer(metric_names=metric_names)
```

### Direct API Usage

```python
from Explainability.explainability_engine import (
    ExplainabilityEngine, 
    ExplainabilityVisualizer,
    BatchExplainer
)

# Initialize
engine = ExplainabilityEngine(model, device)
visualizer = ExplainabilityVisualizer()

# Single prediction
explanation = engine.explain_prediction(embeddings, metrics)

# Generate report
report = engine.generate_text_report(explanation)
print(report)

# Create visualizations
visualizer.create_dashboard(explanation, 'output.png')
visualizer.plot_dual_attention(explanation, 'attention.png')

# Save to JSON
engine.save_explanation(explanation, 'explanation.json')
```

---

## Running from Command Line

```bash
# Navigate to Explainability folder
cd "D:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Explainability"

# Run for specific model
python explain_predictions.py

# Edit the __main__ section to customize:
# - model_name
# - smell_type
# - fold
# - max_samples
```

---

## Output Summary

After running, you'll get:

```
Training_Module/
├── CodeBERT/
│   ├── results_longmethod/
│   │   ├── fold_1/
│   │   │   ├── explanations/
│   │   │   │   ├── summary.json          # Overall statistics
│   │   │   │   ├── sample_1/
│   │   │   │   │   ├── explanation.json
│   │   │   │   │   ├── report.txt
│   │   │   │   │   ├── dashboard.png
│   │   │   │   │   └── attention.png
│   │   │   │   ├── sample_2/
│   │   │   │   ...
```

**summary.json** contains:
```json
{
  "total_samples": 20,
  "smell_type": "LongMethod",
  "model_type": "CodeBERT",
  "correct_predictions": 18,
  "accuracy": 0.90,
  "average_confidence": 0.75,
  "average_semantic_contribution": 0.62,
  "average_structural_contribution": 0.38
}
```

---

## Key Advantages

1. **Generalized**: Works with ANY metric count (different datasets have different metrics)
2. **Auto-Detection**: No need to specify dimensions manually
3. **Robust**: Handles different attention tensor shapes automatically
4. **Comprehensive**: Multiple explanation formats (JSON, text, visualizations)
5. **Scalable**: Batch process multiple models/smells efficiently

---

## Troubleshooting

### Issue: "Could not auto-detect metric count"
**Solution**: The model structure might be different. Check your StructuralModule definition.

### Issue: Visualization errors
**Solution**: Ensure matplotlib and seaborn are installed:
```bash
pip install matplotlib seaborn
```

### Issue: Out of memory
**Solution**: Reduce `max_samples` or process in smaller batches.

### Issue: Model checkpoint not found
**Solution**: Ensure you've trained the model first using `train_all_smells.py`

---

## Next Steps

1. Run explanations after training completes
2. Analyze which metrics are most important for each smell type
3. Compare semantic vs structural contributions across models
4. Use explanations to validate model decisions
5. Share visualizations in reports/papers

---

**Questions?** Check the code comments in:
- `explainability_engine.py`
- `explain_predictions.py`
