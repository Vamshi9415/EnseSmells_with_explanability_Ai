# FuseSmellNet

FuseSmellNet is a PyTorch research implementation for detecting code smells in Java on the MLCQ benchmark. It combines **code embeddings** with **structural software metrics** and learns how much to weight each input for a given prediction. The project evaluates four smells (Long Method, Feature Envy, God Class, and Data Class) using CodeBERT, code2vec, CuBERT, and TokenIndexing.

[Manuscript](FuseSmellNet_final.tex) · [Benchmark CSV](Code/deep_learning/Complete_network/Training_Module/final_benchmark_tuned.csv) · [Gate analysis](Code/deep_learning/Complete_network/gate_fusion_reports/COMPREHENSIVE_SUMMARY.md)

## How the model works

1. The **semantic branch** uses attention and an LSTM to process a code representation.
2. The **structural branch** applies attention to software metrics such as size, complexity, coupling, and cohesion.
3. The **fusion gate** assigns a weight `z` to the projected semantic features and `1 − z` to the projected structural features. A classifier uses the combined representation to score whether the target smell is present.

The [model implementation](Code/deep_learning/Complete_network/Ensemble_module/EnseSmells.py) exposes both attention outputs and the per-sample gate with `return_explanations=True`. A gate near 1 gives the semantic branch more weight, and a gate near 0 gives the structural branch more weight. These values describe the model’s internal weighting. See the [explainability guide](Code/deep_learning/Complete_network/Explainability/README.md) for examples.

## Saved benchmark results

These are the highest-F1 rows per smell in the checked-in [tuned benchmark CSV](Code/deep_learning/Complete_network/Training_Module/final_benchmark_tuned.csv). The [manuscript](FuseSmellNet_final.tex) also reports a separate set of headline results, so cite the specific table or artifact you use.

| Code smell | Best input representation | Precision | Recall | F1 | MCC |
| --- | --- | ---: | ---: | ---: | ---: |
| Long Method | code2vec | 0.7780 | 0.8660 | **0.8196** | 0.7907 |
| Feature Envy | TokenIndexing | 0.2942 | 0.6110 | **0.3972** | 0.3350 |
| God Class | CodeBERT | 0.5110 | 0.7300 | **0.6012** | 0.5288 |
| Data Class | CodeBERT | 0.6060 | 0.7790 | **0.6817** | 0.5935 |

The training script evaluates thresholds of 0.3, 0.4, and 0.5 on the validation folds and selects the threshold with the highest mean F1 for each configuration. See the [training script](Code/deep_learning/Complete_network/Training_Module/Train/train_all_smells.py) for the split and scoring logic.

## Repository layout

| Path | Contents |
| --- | --- |
| [`Code/deep_learning/Complete_network/`](Code/deep_learning/Complete_network/) | Main model, training pipeline, and explainability scripts |
| [`Ensemble_module/`](Code/deep_learning/Complete_network/Ensemble_module/) | FuseSmellNet model, implemented as `EnseSmells`, and fusion tools |
| [`semantic_module/`](Code/deep_learning/Complete_network/semantic_module/) and [`structural_module/`](Code/deep_learning/Complete_network/structural_module/) | Model branches for embeddings and metrics |
| [`Training_Module/`](Code/deep_learning/Complete_network/Training_Module/) | Training scripts, fold checkpoints, histories, and benchmark summaries |
| [`Explainability/`](Code/deep_learning/Complete_network/Explainability/) and [`gate_fusion_reports/`](Code/deep_learning/Complete_network/gate_fusion_reports/) | Prediction explanations and saved gate-analysis reports and plots |
| [`Code/machine_learning/`](Code/machine_learning/) and [`Code/deep_learning/jupyter_notebook/`](Code/deep_learning/jupyter_notebook/) | Machine-learning baselines and exploratory notebooks |
| [`FuseSmellNet_final.tex`](FuseSmellNet_final.tex) and [`RESEARCH_PAPER.md`](RESEARCH_PAPER.md) | Manuscript source and research notes |
| [`HMQCv_publishedpaper.pdf`](HMQCv_publishedpaper.pdf) and [`Vamshi_paper/`](Vamshi_paper/) | HMQCv paper and source materials for the separate clustering study |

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
3. Set `base_data_dir` and `base_save_root` in [`train_all_smells.py`](Code/deep_learning/Complete_network/Training_Module/Train/train_all_smells.py). Choose a fresh output directory to keep the saved benchmark artifacts intact.
4. Run the training suite from the repository root.

   ```sh
   python -B Code/deep_learning/Complete_network/Training_Module/Train/train_all_smells.py
   ```

The suite uses stratified five-fold validation on the development split and writes per-fold checkpoints and histories, threshold metrics, and an aggregate benchmark CSV. Gate statistics are exported when available in the saved checkpoints.
