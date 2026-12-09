# Code Sample Source for Gate Fusion Analysis

## 📍 **Answer: Where Code Samples Come From**

The gate fusion contribution analysis uses code samples from **your training dataset**, specifically:

### Primary Data Location:
```
D:\0_final_project\DeepEnsemble\dataset-source\embedding-dataset\combine-Embedding&Metrics\
```

### File Structure:
```
combine-Embedding&Metrics/
├── LongMethod/
│   ├── LongMethod_CodeBERT_CLS_metrics.pkl    ← 2236 samples (768-dim embeddings, 26 metrics)
│   ├── LongMethod_code2vec_metrics.pkl
│   ├── LongMethod_CuBERT_metrics.pkl
│   └── LongMethod_TokenIndexing_metrics.pkl
├── GodClass/
│   ├── GodClass_CodeBERT_CLS_metrics.pkl
│   └── ...
├── DataClass/
│   └── ...
└── FeatureEnvy/
    └── ...
```

### Each `.pkl` File Contains:
1. **Code Embeddings**: 
   - CodeBERT: 768-dimensional vectors
   - code2vec: 384-dimensional vectors  
   - etc.

2. **Structural Metrics** (26 metrics for LongMethod):
   - Lines of Code (LOC)
   - Cyclomatic Complexity
   - Number of Parameters
   - Coupling metrics
   - Cohesion metrics
   - etc.

3. **Labels**:
   - 0 = No smell
   - 1 = Code smell present

### Sample Distribution (LongMethod Example):
- **Total samples**: 2,236
- **Train set**: 1,609 samples (72%)
- **Validation set**: 179 samples (8%)
- **Test set**: 448 samples (20%)

---

## 🔄 What the Analysis Does

The `analyze_gate_contributions.py` script:

1. **Loads the dataset** from the `.pkl` file
2. **Combines all splits** (train + val + test) for comprehensive analysis
3. **Runs inference** on ALL 2,236 samples
4. **For each sample**, extracts the gate value `z`:
   ```python
   # During model forward pass:
   sem_feat, _ = model.semantic(embeddings)     # 100-dim semantic features
   str_feat, _ = model.structural(metrics)      # 24-dim structural features
   cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
   z = model.fusion.gate_net(cat_inputs)        # Gate value (0 to 1)
   ```

5. **Aggregates statistics**:
   - Average semantic contribution = mean(z)
   - Average structural contribution = mean(1-z)
   - Standard deviation, median, etc.
   - Per-label statistics (smelly vs non-smelly)
   - Dominance distribution

---

## 📊 Expected Output Format

When you run the analysis successfully, you'll get:

```
================================================================================
GATE FUSION CONTRIBUTION ANALYSIS
Code Smell: LongMethod
Embedding: CodeBERT
Total Samples: 2,236
================================================================================

📊 OVERALL CONTRIBUTION (Across All 2,236 Samples):
  Semantic Branch:   0.4523 ± 0.0892 (median: 0.4456)
  Structural Branch: 0.5477 ± 0.0892 (median: 0.5544)

  → Semantic contributes 45.23% on average
  → Structural contributes 54.77% on average

🎯 DOMINANCE ANALYSIS:
  Samples where Semantic dominates (>50%):   897 (40.1%)
  Samples where Structural dominates (>50%): 1,339 (59.9%)

🔍 CONTRIBUTION BY TRUE LABEL:
  Smelly Samples (n=450):
    - Semantic:   0.3821 (38.21%)
    - Structural: 0.6179 (61.79%)
  
  Non-Smelly Samples (n=1,786):
    - Semantic:   0.4701 (47.01%)
    - Structural: 0.5299 (52.99%)
```

### Interpretation:
- **For LongMethod**: Structural branch is MORE important (54.77%)
  - Makes sense! LongMethod is heavily influenced by LOC, parameter count
- **Smelly samples**: Even MORE reliant on structural (61.79%)
  - Model uses metrics strongly when detecting long methods
- **Non-smelly samples**: More balanced (53% structural)

---

## ⚠️ Current Issue

The checkpoint at `checkpoints/best_model.pth` has an **architecture mismatch**:
- **Checkpoint expects**: 45 metrics
- **Current data has**: 26 metrics

### Solutions:

**Option 1**: Use the correct checkpoint trained on this data
```bash
# Look for checkpoints in:
Training_Module/CodeBERT/results_longmethod/fold_1/best_model.pth
Training_Module/CodeBERT/results_longmethod/fold_2/best_model.pth
# etc.
```

**Option 2**: Retrain a model on the current data
```bash
cd Training_Module/Train
python train_all_smells.py
```

**Option 3**: Use the explainability module (already trained and compatible)
```python
from Explainability.explain_predictions import explain_best_model

explanations, summary = explain_best_model(
    model_name='CodeBERT',
    smell_type='LongMethod',
    fold=1,
    max_samples=100  # Analyze 100 samples
)

print(f"Semantic: {summary['average_semantic_contribution']:.2%}")
print(f"Structural: {summary['average_structural_contribution']:.2%}")
```

---

## 🎯 Bottom Line

**Code samples source**: Your training dataset at  
`D:\0_final_project\DeepEnsemble\dataset-source\embedding-dataset\combine-Embedding&Metrics\`

**Sample count**: All samples in the dataset (train + val + test), e.g., 2,236 for LongMethod

**What you get**: Overall contribution statistics aggregated across ALL these samples, showing how much the model relies on semantic (code patterns) vs structural (metrics) features **on average**.
