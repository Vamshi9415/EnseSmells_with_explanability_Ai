# Gate fusion analysis

This report summarizes 15 saved diagnostic runs over the complete prepared datasets. The CodeBERT?Feature Envy gate-analysis JSON is absent. The sample counts are evaluations per embedding and can include the same Java entity in several configurations.

The gate applies weight `z` to projected semantic features and `1 - z` to projected structural features. The means below describe weights inside the model. Establishing how much either branch changes classification performance requires a controlled ablation.

| Smell | Saved configurations | Sample evaluations | Mean semantic weight |
| --- | ---: | ---: | ---: |
| DataClass | 4 | 8,509 | 14.4% |
| FeatureEnvy | 3 | 6,404 | 76.4% |
| GodClass | 4 | 8,395 | 54.2% |
| LongMethod | 4 | 9,116 | 85.1% |

Each configuration receives equal weight in the smell-level mean. Long Method has the highest mean semantic weight, Data Class the lowest, and God Class is closest to an even split. Feature Envy also leans semantic among its three available runs.

## Saved configurations

| Smell | Embedding | Sample evaluations | Mean semantic weight |
| --- | --- | ---: | ---: |
| DataClass | [code2vec](DataClass_code2vec/gate_analysis.json) | 2,117 | 24.3% |
| DataClass | [CodeBERT](DataClass_CodeBERT/gate_analysis.json) | 2,117 | 13.8% |
| DataClass | [CuBERT](DataClass_CuBERT/gate_analysis.json) | 2,159 | 9.9% |
| DataClass | [TokenIndexing](DataClass_TokenIndexing/gate_analysis.json) | 2,116 | 9.5% |
| FeatureEnvy | [code2vec](FeatureEnvy_code2vec/gate_analysis.json) | 1,972 | 82.1% |
| FeatureEnvy | [CuBERT](FeatureEnvy_CuBERT/gate_analysis.json) | 2,242 | 50.2% |
| FeatureEnvy | [TokenIndexing](FeatureEnvy_TokenIndexing/gate_analysis.json) | 2,190 | 97.0% |
| GodClass | [code2vec](GodClass_code2vec/gate_analysis.json) | 2,082 | 46.5% |
| GodClass | [CodeBERT](GodClass_CodeBERT/gate_analysis.json) | 2,082 | 45.1% |
| GodClass | [CuBERT](GodClass_CuBERT/gate_analysis.json) | 2,150 | 77.7% |
| GodClass | [TokenIndexing](GodClass_TokenIndexing/gate_analysis.json) | 2,081 | 47.4% |
| LongMethod | [code2vec](LongMethod_code2vec/gate_analysis.json) | 2,236 | 70.1% |
| LongMethod | [CodeBERT](LongMethod_CodeBERT/gate_analysis.json) | 2,236 | 84.4% |
| LongMethod | [CuBERT](LongMethod_CuBERT/gate_analysis.json) | 2,408 | 90.4% |
| LongMethod | [TokenIndexing](LongMethod_TokenIndexing/gate_analysis.json) | 2,236 | 95.4% |

These diagnostic runs use a different sample pool from the validation-fold gate means in the [verified benchmark](../Training_Module/verified_benchmark/metrics.json).
