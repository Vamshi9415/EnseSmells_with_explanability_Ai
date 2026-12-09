"""Verify the archived validation scores and rescore the saved fold models."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import ConcatDataset, DataLoader, Subset

from train_all_smells import (
    EMBEDDINGS,
    SMELL_TYPES,
    THRESHOLDS,
    EnseSmells,
    calculate_metrics,
    evaluate_holdout,
    load_and_prepare_data,
    predict_logits,
    prepared_data_path,
)


def reevaluate(data_path, archive, device):
    train, val, test, embedding_dim, n_metrics = load_and_prepare_data(
        str(data_path), test_size=0.2, val_size=0.1, random_state=42
    )
    development = ConcatDataset([train, val])
    labels = np.concatenate([train.labels, val.labels])
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model = EnseSmells(embedding_dim, n_metrics).to(device)
    archived_metrics = json.loads((archive / "cv_threshold_metrics.json").read_text(encoding="utf-8"))
    probability_metrics = {threshold: [] for threshold in THRESHOLDS}
    replay_metrics = {threshold: [] for threshold in THRESHOLDS}
    checkpoints = []
    gate_stats = []

    for fold, (_, val_indices) in enumerate(folds.split(np.zeros(len(labels)), labels), start=1):
        path = archive / f"fold_{fold}" / "best_model.pth"
        checkpoints.append(path)
        checkpoint = torch.load(path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        if "val_gate_stats" in checkpoint:
            gate_stats.append(checkpoint["val_gate_stats"])

        loader = DataLoader(Subset(development, val_indices), batch_size=32)
        logits, targets = predict_logits(model, loader, device)
        probabilities = logits.double().sigmoid().numpy()
        for threshold in THRESHOLDS:
            probability_metrics[threshold].append(calculate_metrics(probabilities, targets, threshold))
            replay_metrics[threshold].append(
                calculate_metrics(logits.numpy(), targets, threshold)
            )

    archived_auc_differences = {}
    for threshold, rows in replay_metrics.items():
        for metric, original in archived_metrics[str(threshold)].items():
            if metric == "threshold":
                continue
            replayed = np.mean([row[metric] for row in rows])
            if not np.isclose(replayed, original, rtol=0, atol=1e-5):
                if metric == "auc":
                    archived_auc_differences[threshold] = {"archived": original, "replayed": float(replayed)}
                else:
                    raise ValueError(f"{archive.name}: {metric} at {threshold} was {original}, replayed {replayed}")

    averages = {
        threshold: {metric: float(np.mean([row[metric] for row in rows])) for metric in rows[0]}
        for threshold, rows in probability_metrics.items()
    }
    best = max(averages, key=lambda threshold: averages[threshold]["f1"])
    test_loader = DataLoader(test, batch_size=32)
    heldout = evaluate_holdout(model, checkpoints, test_loader, device, best)
    gates = {
        metric: float(np.mean([row[metric] for row in gate_stats]))
        for metric in ("mean", "semantic_dominant_pct", "balanced_pct", "structural_dominant_pct")
    } if len(gate_stats) == len(checkpoints) else None
    return {
        "input_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "archived_auc_differences": archived_auc_differences,
        "validation": averages,
        "heldout": heldout,
        "validation_gate_averages": gates,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    archive_root = Path(__file__).resolve().parents[1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for embedding in EMBEDDINGS:
        for smell in SMELL_TYPES:
            print(f"Reevaluating {embedding} / {smell}", flush=True)
            archive = archive_root / embedding / f"results_{smell.lower()}"
            data = Path(prepared_data_path(args.data_dir, smell, embedding))
            results.append({"embedding": embedding, "smell": smell, **reevaluate(data, archive, device)})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    rows = []
    for result in results:
        test = result["heldout"]
        row = {
            "Embedding": result["embedding"],
            "Smell": result["smell"],
            "Probability_Threshold": test["threshold"],
            "CV_F1": result["validation"][test["threshold"]]["f1"],
            **{metric: test[metric] for metric in ("n_samples", "precision", "recall", "f1", "mcc", "auc")},
        }
        rows.append(row)
    pd.DataFrame(rows).to_csv(args.output_dir / "heldout_test_metrics.csv", index=False)


if __name__ == "__main__":
    main()
