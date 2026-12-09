# FuseSmellNet research notes

FuseSmellNet detects four Java code smells using code representations and structural software metrics. The semantic branch uses a convolutional network, a bidirectional LSTM, and multi-head self-attention. The structural branch attends to software metrics. A learned gate weights the projected outputs before classification.

## Benchmark audit

The repository contains a corrected evaluation of the 80 saved fold checkpoints across all 16 embedding?smell combinations. Reconstructing the original splits reproduced the archived threshold-dependent precision, recall, F1, and MCC for every configuration. The archived AUC differed in four configurations. The [full results](Code/deep_learning/Complete_network/Training_Module/verified_benchmark/metrics.json) record the differences and the SHA-256 digest of each prepared dataset.

The older summary CSVs disagree with the archived per-configuration F1 files in all 16 configurations. They are retained for historical reference. Use the [verified held-out CSV](Code/deep_learning/Complete_network/Training_Module/verified_benchmark/heldout_test_metrics.csv) when citing the corrected evaluation. The reevaluation reused the archived checkpoints, whose selection used the earlier scoring code.

## Evaluation protocol

1. For each prepared dataset, reconstruct the stratified 20% held-out split with seed 42.
2. Reconstruct the five stratified development folds. Score the corresponding saved model on each validation fold.
3. Convert logits to probabilities. Choose the threshold with the highest mean validation F1 from 0.3, 0.4, and 0.5, with ties resolved in ascending threshold order.
4. Average the five models? probabilities for each held-out example. Score the average using the selected threshold.

The split is reconstructed independently for each prepared dataset. Dataset sizes differ in some configurations, so these scores should be read as descriptive results for each configuration. The results do not establish a paired improvement over published methods or isolate the effect of the fusion gate.

## Gate analysis

The published diagnostic reports summarize the mean gate weights across available configurations. Long Method has the highest mean semantic weight, and Data Class has the lowest. CodeBERT on Feature Envy has no saved diagnostic JSON. The verified benchmark also records a separate mean over the five saved validation-fold gate summaries. See the [diagnostic report](Code/deep_learning/Complete_network/gate_fusion_reports/COMPREHENSIVE_SUMMARY.md).

Gate values describe the learned interpolation between branches. Measuring a branch?s effect on detection performance would require comparisons against single-modality or fixed-fusion models under the same splits. The relatively weak Feature Envy results motivate testing richer cross-entity features.

## Reproduce the checkpoint evaluation

Use the prepared MLCQ inputs described in the [data guide](Code/deep_learning/Complete_network/DATA_SOURCE_EXPLANATION.md). Run the following from the repository root.

```sh
python -B Code/deep_learning/Complete_network/Training_Module/Train/reevaluate_checkpoints.py --data-dir "<prepared-data>" --output-dir "<new-results-dir>"
```

For a fresh training run, use the [README instructions](README.md#run-training).
