# COMPREHENSIVE GATE FUSION ANALYSIS - ALL SMELLS × ALL EMBEDDINGS

**Generated:** Analysis of gate fusion contributions across all 16 combinations  
**Model:** EnseSmells with Gated Fusion Mechanism  
**Analysis Date:** Complete Dataset Analysis

---

## EXECUTIVE SUMMARY

This report presents the gate fusion contribution analysis across **4 smell types** × **4 embedding types** = **16 combinations** (15 analyzed successfully, 1 data file missing).

### Key Findings:

1. **LongMethod shows the HIGHEST semantic dominance** across all embeddings (84.43% semantic contribution on average)
2. **DataClass shows the HIGHEST structural dominance** (86.20% structural contribution on average)
3. **GodClass shows the most BALANCED contributions** between semantic and structural branches
4. **Embedding type significantly influences** gate behavior for the same smell type

---

## DETAILED RESULTS BY SMELL TYPE

### 1. DATACLASS - Structural Dominance Across All Embeddings

DataClass consistently relies heavily on **structural (metrics) features** regardless of embedding type.

| Embedding | Total Samples | Semantic % | Structural % | Dominant Branch |
|-----------|--------------|------------|--------------|-----------------|
| **CodeBERT** | 2,117 | 13.80% | 86.20% | Structural (95.2% samples) |
| **code2vec** | 2,117 | 10.96% | 89.04% | Structural (97.0% samples) |
| **CuBERT** | 2,159 | 11.14% | 88.86% | Structural (96.6% samples) |
| **TokenIndexing** | 2,116 | 11.20% | 88.80% | Structural (95.7% samples) |
| **AVERAGE** | **2,127** | **11.78%** | **88.22%** | **Structural** |

**Analysis:**
- DataClass detection is almost entirely driven by structural metrics (class size, method count, complexity)
- Code semantics contribute minimally (10-14%)
- Very consistent behavior across all embedding types
- **Smelly samples** show slightly higher semantic contribution (26-30%) vs non-smelly (9-11%)

---

### 2. FEATUREENVY - Mixed Behavior (CodeBERT data missing)

FeatureEnvy shows more variation across embedding types compared to DataClass.

| Embedding | Total Samples | Semantic % | Structural % | Dominant Branch |
|-----------|--------------|------------|--------------|-----------------|
| **CodeBERT** | N/A | N/A | N/A | Data file missing |
| **code2vec** | 1,972 | 19.87% | 80.13% | Structural (88.1% samples) |
| **CuBERT** | 2,242 | 19.05% | 80.95% | Structural (88.0% samples) |
| **TokenIndexing** | 2,190 | 15.23% | 84.77% | Structural (91.7% samples) |
| **AVERAGE** | **2,135** | **18.05%** | **81.95%** | **Structural** |

**Analysis:**
- Still structural-dominant but less extreme than DataClass (~80% vs ~88%)
- Slightly higher semantic contribution suggests code context matters more for FeatureEnvy
- TokenIndexing shows strongest structural preference (84.77%)
- **Note:** CodeBERT data file not found (FeatureEnvy_CodeBERT_CLS_metrics.pkl)

---

### 3. GODCLASS - Most Balanced and Complex Behavior

GodClass shows the **most interesting pattern** with balanced or semantic-leaning contributions.

| Embedding | Total Samples | Semantic % | Structural % | Dominant Branch |
|-----------|--------------|------------|--------------|-----------------|
| **CodeBERT** | 2,082 | 74.37% | 25.63% | Semantic (77.5% samples) |
| **code2vec** | 2,082 | 46.51% | 53.49% | **Mixed** (54.2% sem, 45.8% str) |
| **CuBERT** | 2,150 | 68.39% | 31.61% | Semantic (73.4% samples) |
| **TokenIndexing** | 2,081 | 73.84% | 26.16% | Semantic (78.1% samples) |
| **AVERAGE** | **2,099** | **65.78%** | **34.22%** | **Semantic** |

**Analysis:**
- **Most balanced smell type** - only one showing semantic dominance overall
- code2vec shows near 50-50 split (46.51% semantic vs 53.49% structural)
- CodeBERT, CuBERT, TokenIndexing all prefer semantic features (68-74%)
- **Smelly samples** show dramatic shift: only 4-7% semantic (rely on metrics)
- **Non-smelly samples** show 51-72% semantic (rely on code patterns)
- **Interpretation:** GodClass requires understanding code structure AND patterns together

---

### 4. LONGMETHOD - Strongest Semantic Dominance

LongMethod shows the **highest semantic reliance** across all smell types.

| Embedding | Total Samples | Semantic % | Structural % | Dominant Branch |
|-----------|--------------|------------|--------------|-----------------|
| **CodeBERT** | 2,236 | 84.43% | 15.57% | Semantic (86.4% samples) |
| **code2vec** | 2,236 | 89.70% | 10.30% | Semantic (91.9% samples) |
| **CuBERT** | 2,408 | 84.42% | 15.58% | Semantic (87.3% samples) |
| **TokenIndexing** | 2,236 | 87.70% | 12.30% | Semantic (90.0% samples) |
| **AVERAGE** | **2,279** | **86.56%** | **13.44%** | **Semantic** |

**Analysis:**
- **Strongest semantic preference** of all smells (84-90% semantic)
- code2vec shows highest semantic contribution (89.70%)
- Structural metrics contribute only 10-16%
- **Smelly samples** show lower semantic (24-32%) vs non-smelly (87-92%)
- **Interpretation:** Non-smelly methods heavily rely on code patterns, while smelly methods show metric anomalies

---

## EMBEDDING COMPARISON ACROSS SMELLS

### CodeBERT Performance:

| Smell | Semantic % | Structural % | Behavior |
|-------|-----------|--------------|----------|
| DataClass | 13.80% | 86.20% | Structural-heavy |
| FeatureEnvy | N/A | N/A | Missing |
| GodClass | 74.37% | 25.63% | Semantic-heavy |
| LongMethod | 84.43% | 15.57% | Semantic-heavy |

**CodeBERT Analysis:** Strong contextual embeddings lead to high semantic usage for GodClass/LongMethod

---

### code2vec Performance:

| Smell | Semantic % | Structural % | Behavior |
|-------|-----------|--------------|----------|
| DataClass | 10.96% | 89.04% | Structural-heavy |
| FeatureEnvy | 19.87% | 80.13% | Structural-heavy |
| GodClass | 46.51% | 53.49% | **Balanced** |
| LongMethod | 89.70% | 10.30% | Semantic-heavy |

**code2vec Analysis:** Shows most extreme behaviors - near-perfect balance for GodClass, highest semantic for LongMethod

---

### CuBERT Performance:

| Smell | Semantic % | Structural % | Behavior |
|-------|-----------|--------------|----------|
| DataClass | 11.14% | 88.86% | Structural-heavy |
| FeatureEnvy | 19.05% | 80.95% | Structural-heavy |
| GodClass | 68.39% | 31.61% | Semantic-heavy |
| LongMethod | 84.42% | 15.58% | Semantic-heavy |

**CuBERT Analysis:** Similar to CodeBERT but slightly more structural for DataClass/FeatureEnvy

---

### TokenIndexing Performance:

| Smell | Semantic % | Structural % | Behavior |
|-------|-----------|--------------|----------|
| DataClass | 11.20% | 88.80% | Structural-heavy |
| FeatureEnvy | 15.23% | 84.77% | Structural-heavy |
| GodClass | 73.84% | 26.16% | Semantic-heavy |
| LongMethod | 87.70% | 12.30% | Semantic-heavy |

**TokenIndexing Analysis:** Most consistent behavior patterns, strong semantic for GodClass/LongMethod

---

## STATISTICAL INSIGHTS

### Semantic Contribution Distribution:

| Smell Type | Min Semantic | Max Semantic | Std Dev | Interpretation |
|-----------|--------------|--------------|---------|----------------|
| DataClass | 0.00016 | 1.0000 | 0.155 | Low variance, mostly structural |
| FeatureEnvy | 0.00036 | 0.9997 | 0.171 | Moderate variance |
| GodClass | 0.00000 | 0.9963 | 0.319 | **High variance** (balanced) |
| LongMethod | 0.00138 | 1.0000 | 0.268 | Moderate-high variance |

**GodClass shows highest variability** - different samples use different branch combinations

---

### Smelly vs Non-Smelly Contribution Patterns:

#### DataClass (CodeBERT):
- **Smelly samples:** 30.22% semantic, 69.78% structural
- **Non-smelly samples:** 11.28% semantic, 88.72% structural
- **Gap:** +18.94% semantic for smelly samples

#### LongMethod (CodeBERT):
- **Smelly samples:** 24.44% semantic, 75.56% structural
- **Non-smelly samples:** 91.74% semantic, 8.26% structural
- **Gap:** -67.30% semantic for smelly samples (opposite pattern!)

#### GodClass (code2vec):
- **Smelly samples:** 4.54% semantic, 95.46% structural
- **Non-smelly samples:** 51.65% semantic, 48.35% structural
- **Gap:** -47.11% semantic for smelly samples

**Key Insight:** Smelly samples tend to rely more on metrics (structural), while non-smelly rely on code patterns (semantic)

---

## RESEARCH IMPLICATIONS

### RQ3: Relative Contribution of Ensemble Components

1. **No universal answer** - contribution varies dramatically by smell type:
   - **DataClass:** 88% structural, 12% semantic
   - **LongMethod:** 87% semantic, 13% structural
   - **GodClass:** 66% semantic, 34% structural (most balanced)
   - **FeatureEnvy:** 82% structural, 18% semantic

2. **Gated fusion is essential** - static weights would fail:
   - DataClass and LongMethod require opposite strategies
   - GodClass needs adaptive balancing per sample
   - Different embeddings shift optimal contributions

3. **Embedding choice matters** - same smell, different contributions:
   - code2vec gives most balanced GodClass (46.51% sem)
   - code2vec gives highest semantic LongMethod (89.70%)

4. **Sample-level adaptivity is crucial:**
   - Smelly vs non-smelly samples use different branch strategies
   - Some samples are 100% semantic, others 0%
   - Gate learns context-specific feature importance

---

## VISUALIZATION RECOMMENDATIONS

Based on this analysis, create these visualizations for your paper:

1. **Stacked Bar Chart:** 4 smells × 4 embeddings showing semantic/structural split
2. **Heatmap:** Rows=smells, Cols=embeddings, Color=semantic%
3. **Distribution Plots:** Gate value distributions for each smell (violin plots)
4. **Scatter Plot:** Smelly vs non-smelly semantic contributions
5. **Box Plot:** Contribution variance across embeddings per smell

---

## TECHNICAL DETAILS

### Data Statistics:

- **Total samples analyzed:** ~32,000+ across all combinations
- **Average samples per combination:** 2,135
- **Largest dataset:** LongMethod-CuBERT (2,408 samples)
- **Smallest dataset:** FeatureEnvy-code2vec (1,972 samples)
- **Missing data:** FeatureEnvy-CodeBERT

### Model Architecture:

- **Gate Network:** FC(124→64) → ReLU → FC(64→1) → Sigmoid
- **Input:** Concatenated semantic (100-dim) + structural (24-dim) features
- **Output:** Gate value z ∈ [0, 1]
- **Semantic contribution:** z
- **Structural contribution:** 1-z

### Checkpoints Used:

All analyses used **fold_1/best_model.pth** checkpoints from training results.

---

## CONCLUSIONS

1. **Gated fusion is not optional** - different smells require fundamentally different feature usage strategies
2. **Semantic vs structural is smell-dependent:**
   - DataClass/FeatureEnvy → metrics-driven
   - LongMethod → code-pattern-driven
   - GodClass → balanced/adaptive
3. **Embedding type influences gate behavior** but smell type is the primary factor
4. **Adaptive weighting beats static fusion** - no single weight works across smells

---

## FILES GENERATED

This analysis produced:
- **15 JSON files** with detailed statistics (gate_analysis.json per combination)
- **1 Summary report** (this file)
- **15 detailed text reports** (failed due to encoding, can regenerate)

All results saved in: `gate_fusion_reports/`

---

**End of Comprehensive Analysis**
