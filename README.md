# FuseSmellNet

FuseSmellNet is a PyTorch research implementation for detecting code smells in Java on the MLCQ benchmark. It combines **code embeddings** with **structural software metrics** and learns how much to weight each input for a given prediction. The project evaluates four smells (Long Method, Feature Envy, God Class, and Data Class) using CodeBERT, code2vec, CuBERT, and TokenIndexing.

[Verified evaluation](Code/deep_learning/Complete_network/Training_Module/verified_benchmark/heldout_test_metrics.csv) · [Gate analysis](Code/deep_learning/Complete_network/gate_fusion_reports/COMPREHENSIVE_SUMMARY.md)

## How the model works

1. The **semantic branch** uses attention and an LSTM to process a code representation.
2. The **structural branch** applies attention to software metrics such as size, complexity, coupling, and cohesion.
3. The **fusion gate** assigns a weight `z` to the projected semantic features and `1 − z` to the projected structural features. A classifier uses the combined representation to score whether the target smell is present.

The [model implementation](Code/deep_learning/Complete_network/Ensemble_module/EnseSmells.py) exposes both attention outputs and the per-sample gate with `return_explanations=True`. A gate near 1 gives the semantic branch more weight, and a gate near 0 gives the structural branch more weight. These values describe the model’s internal weighting. See the [explainability guide](Code/deep_learning/Complete_network/Explainability/README.md) for examples.

## Evaluation of saved checkpoints

Each row shows the embedding with the highest mean validation F1 for its smell. The held-out F1 uses the mean predicted probability from the five saved fold checkpoints and the threshold selected on validation data.

| Code smell | Embedding selected on validation | Mean validation F1 | Held-out F1 |
| --- | --- | ---: | ---: |
| Long Method | code2vec | 0.8038 | 0.6972 |
| Feature Envy | TokenIndexing | 0.2756 | 0.2353 |
| God Class | CodeBERT | 0.5179 | 0.4885 |
| Data Class | TokenIndexing | 0.6340 | 0.5833 |

The reevaluation uses the original checkpoints and reconstructed splits. See the [full results](Code/deep_learning/Complete_network/Training_Module/verified_benchmark/metrics.json) and [evaluation notes](RESEARCH_PAPER.md) for the audit and the status of the older summaries.

## Repository layout

| Path | Contents |
| --- | --- |
| [`Code/deep_learning/Complete_network/`](Code/deep_learning/Complete_network/) | Main model, training pipeline, and explainability scripts |
| [`Ensemble_module/`](Code/deep_learning/Complete_network/Ensemble_module/) | FuseSmellNet model, implemented as `EnseSmells`, and fusion tools |
| [`semantic_module/`](Code/deep_learning/Complete_network/semantic_module/) and [`structural_module/`](Code/deep_learning/Complete_network/structural_module/) | Model branches for embeddings and metrics |
| [`Training_Module/`](Code/deep_learning/Complete_network/Training_Module/) | Training scripts, fold checkpoints, histories, and benchmark summaries |
| [`Explainability/`](Code/deep_learning/Complete_network/Explainability/) and [`gate_fusion_reports/`](Code/deep_learning/Complete_network/gate_fusion_reports/) | Prediction explanations and saved gate-analysis reports and plots |
| [`Code/machine_learning/`](Code/machine_learning/) and [`Code/deep_learning/jupyter_notebook/`](Code/deep_learning/jupyter_notebook/) | Machine-learning baselines and exploratory notebooks |
| [`RESEARCH_PAPER.md`](RESEARCH_PAPER.md) | Research notes |

## Regenerate the gate-analysis plots

Run these commands from the repository root in a Python environment. The plot script reads the committed analysis JSON files and writes five PNGs into `gate_fusion_reports/`. The saved reports cover 15 configurations, with no gate-analysis JSON for CodeBERT on Feature Envy.

```sh
python -m pip install numpy matplotlib seaborn
cd Code/deep_learning/Complete_network
python -B visualize_gate_results.py
```

## Run training

The training suite requires prepared MLCQ inputs containing an embedding vector, structural metrics, and a binary label for each example. The prepared inputs are external to this repository. See the [data layout and schema](Code/deep_learning/Complete_network/DATA_SOURCE_EXPLANATION.md) for details.

1. Install PyTorch in a Python environment, along with `numpy`, `pandas`, `scikit-learn`, `matplotlib`, and `seaborn`.
2. Arrange the trusted pickle files by smell, for example `<data-root>/LongMethod/LongMethod_CodeBERT_CLS_metrics.pkl`. The CodeBERT file for Feature Envy is named `FeatureEnvy_CodeBERT_metrics.pkl`.
3. Run [`train_all_smells.py`](Code/deep_learning/Complete_network/Training_Module/Train/train_all_smells.py) from the repository root with your data directory and a fresh output directory.

   ```sh
   python -B Code/deep_learning/Complete_network/Training_Module/Train/train_all_smells.py --data-dir "<prepared-data>" --output-dir "<new-results-dir>"
   ```

The suite reserves 20% of the samples for held-out evaluation. It uses stratified five-fold validation on the other 80% and chooses among probability thresholds of 0.3, 0.4, and 0.5. It saves validation metrics, held-out metrics, fold checkpoints and histories, and gate statistics.
