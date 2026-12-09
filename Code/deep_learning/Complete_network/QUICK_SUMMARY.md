# Gate Fusion Branch Contributions - Quick Summary

## 🎯 What You Asked For

You wanted to know **how much each branch contributes to gate fusion** in your EnseSmells model, **overall across all samples** (not per individual sample).

---

## ✅ Answer: How to Get Overall Contributions

The **gate fusion** in your model calculates a weight `z` for each sample:
- **z** = Semantic branch contribution (0 to 1)
- **1-z** = Structural branch contribution (0 to 1)

### To Get Overall Contribution:

**Average the gate values across all samples in your dataset**

```python
# Pseudocode
overall_semantic_contribution = mean(z_values)
overall_structural_contribution = mean(1 - z_values)
```

---

## 📊 How It Works

### For Each Sample:
```
Input: Code embeddings + Metrics
  ↓
Semantic Branch → 100 features (h_a)
Structural Branch → 24 features (h_b)
  ↓
Gate Network([h_a, h_b]) → z value
  ↓
Final = z × h_a + (1-z) × h_b
```

### Overall (Across Dataset):
```
Average all z values → Overall semantic contribution
Average all (1-z) values → Overall structural contribution
```

---

## 💻 Implementation Options

### Option 1: Using analyze_gate_contributions.py

I've created a script for you: [analyze_gate_contributions.py](analyze_gate_contributions.py)

**What you need to update:**
- Line 205: Set `BASE_DATA_PATH` to your data directory
- Line 208-209: Set `smell_type` and `embedding_type`
- Line 226: Set `checkpoint_path` to your trained model

Then run:
```bash
python analyze_gate_contributions.py
```

### Option 2: Using Explainability Module

Your model already has the `get_explanations()` method:

```python
explanations = model.get_explanations(embeddings, metrics)
semantic_contrib = explanations['semantic_contribution']  # Per sample
structural_contrib = explanations['structural_contribution']  # Per sample

# For overall, aggregate across dataset:
all_semantic = []
all_structural = []

for batch in dataloader:
    exp = model.get_explanations(batch['embedding'], batch['metrics'])
    all_semantic.append(exp['semantic_contribution'])
    all_structural.append(exp['structural_contribution'])

overall_semantic = np.mean(all_semantic)
overall_structural = np.mean(all_structural)
```

### Option 3: Direct Gate Extraction

```python
model.eval()
gate_values = []

with torch.no_grad():
    for batch in dataloader:
        sem_feat, _ = model.semantic(batch['embedding'])
        str_feat, _ = model.structural(batch['metrics'])
        
        cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
        z = model.fusion.gate_net(cat_inputs)
        
        gate_values.extend(z.cpu().numpy().flatten())

# Overall contributions
semantic_overall = np.mean(gate_values)
structural_overall = 1 - semantic_overall

print(f"Semantic Branch:   {semantic_overall:.2%}")
print(f"Structural Branch: {structural_overall:.2%}")
```

---

## 📈 Example Output

When you run the analysis, you'll get results like:

```
================================================================================
GATE FUSION CONTRIBUTION ANALYSIS
Code Smell: longmethod
Embedding: CodeBERT
================================================================================

📊 OVERALL CONTRIBUTION (Across All Samples):
  Semantic Branch:   0.5234 ± 0.0892 (median: 0.5156)
  Structural Branch: 0.4766 ± 0.0892 (median: 0.4844)

  → Semantic contributes 52.34% on average
  → Structural contributes 47.66% on average

🎯 DOMINANCE ANALYSIS:
  Samples where Semantic dominates (>50%):   542 (54.20%)
  Samples where Structural dominates (>50%): 458 (45.80%)

🔍 CONTRIBUTION BY TRUE LABEL:
  Smelly Samples (n=250):
    - Semantic:   0.5678 (56.78%)
    - Structural: 0.4322 (43.22%)
  
  Non-Smelly Samples (n=750):
    - Semantic:   0.5089 (50.89%)
    - Structural: 0.4911 (49.11%)
```

---

## 🎨 Visualization

The analysis also generates a histogram showing the distribution of gate values:

![Gate Distribution](gate_distribution_simulation.png)

This shows:
- How gate values are distributed across samples
- Whether the model tends toward semantic or structural
- The variability in gating decisions

---

## 📝 Important Notes

1. **Dynamic Nature**: The gate is **adaptive** - different samples get different weights

2. **Overall ≠ Fixed**: The "overall contribution" is an **average** across samples, not a fixed weight

3. **Trained Model Required**: Results are only meaningful with a **trained checkpoint** - random weights don't show learned behavior

4. **Smell-Specific**: Contributions may differ by:
   - Smell type (LongMethod vs GodClass)
   - Embedding type (CodeBERT vs code2vec)
   - Data characteristics

5. **Interpretation**: 
   - If semantic is higher → Model relies more on code patterns
   - If structural is higher → Model relies more on metrics
   - If balanced → Both are equally important

---

## 🚀 What To Do Next

1. **Check if you have a trained checkpoint**:
   ```
   checkpoints/best_model.pth  ← Does this exist?
   ```

2. **If YES**: 
   - Use Option 1 (analyze_gate_contributions.py)
   - Or use Option 2/3 with your trained model

3. **If NO**:
   - Train your model first using train_all_smells.py
   - Then run the gate contribution analysis

4. **For Multiple Smells**:
   - Repeat analysis for each smell type
   - Compare contributions across smells
   - Identify patterns (e.g., "LongMethod uses more metrics")

---

## 📚 Resources Created

I've created these files for you:

1. **[analyze_gate_contributions.py](analyze_gate_contributions.py)**
   - Full analysis script with statistics and visualizations

2. **[gate_fusion_guide.py](gate_fusion_guide.py)**
   - Educational guide explaining the mechanism

3. **[GATE_CONTRIBUTIONS_GUIDE.md](GATE_CONTRIBUTIONS_GUIDE.md)**
   - Comprehensive documentation

4. **[quick_gate_analysis.py](quick_gate_analysis.py)**
   - Lightweight analysis of checkpoint weights

---

## 🎯 Bottom Line

**To get overall branch contributions:**

1. Load trained model checkpoint
2. Run inference on your dataset
3. Extract gate value `z` for each sample
4. Calculate:
   - **Overall Semantic = Average(z)**
   - **Overall Structural = Average(1-z)**

**Example result**: "Semantic contributes **52.3%**, Structural contributes **47.7%**"

---

**Need help?** Check the [GATE_CONTRIBUTIONS_GUIDE.md](GATE_CONTRIBUTIONS_GUIDE.md) for detailed explanations!
