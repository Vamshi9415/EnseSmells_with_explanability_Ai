"""
Generate explanations for trained EnseSmells models
Works with any embedding type and smell type - fully generalized
"""

import os
import sys
import torch
from pathlib import Path
from torch.utils.data import DataLoader

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
complete_network_dir = os.path.dirname(current_dir)
if complete_network_dir not in sys.path:
    sys.path.insert(0, complete_network_dir)

from Ensemble_module.EnseSmells import EnseSmells
from Training_Module.Train.data_loader import load_and_prepare_data
from explainability_engine import ExplainabilityEngine, ExplainabilityVisualizer, BatchExplainer


def explain_best_model(model_name: str, smell_type: str, fold: int = 1, 
                       max_samples: int = 20, metric_names: list = None):
    """
    Load best model from training and generate explanations
    
    Args:
        model_name: e.g., 'CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing'
        smell_type: e.g., 'DataClass', 'FeatureEnvy', 'GodClass', 'LongMethod'
        fold: Which fold to load (default: 1)
        max_samples: Number of test samples to explain (default: 20)
        metric_names: Optional list of metric names (auto-generated if None)
        
    Returns:
        Tuple of (explanations, summary)
    """
    # Paths
    base_dir = Path(r"D:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network")
    model_dir = base_dir / "Training_Module" / model_name / f"results_{smell_type.lower()}" / f"fold_{fold}"
    data_dir = Path(r"D:\0_final_project\DeepEnsemble\dataset-source\embedding-dataset\combine-Embedding&Metrics")
    
    # Construct data path based on model and smell type
    if model_name == 'CodeBERT':
        suffix = '_CodeBERT_metrics.pkl' if smell_type == 'FeatureEnvy' else '_CodeBERT_CLS_metrics.pkl'
    elif model_name == 'code2vec':
        suffix = '_code2vec_metrics.pkl'
    elif model_name == 'CuBERT':
        suffix = '_CuBERT_metrics.pkl'
    else:  # TokenIndexing
        suffix = '_TokenIndexing_metrics.pkl'
    
    data_path = data_dir / smell_type / f"{smell_type}{suffix}"
    
    print(f"\n{'='*80}")
    print(f"EXPLAINABILITY GENERATION")
    print(f"Model: {model_name} | Smell: {smell_type} | Fold: {fold}")
    print(f"{'='*80}\n")
    
    # Check if paths exist
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return None, None
    
    checkpoint_path = model_dir / "best_model.pth"
    if not checkpoint_path.exists():
        print(f"❌ Model checkpoint not found: {checkpoint_path}")
        return None, None
    
    # Load data
    try:
        _, _, test_ds, embedding_dim, n_metrics = load_and_prepare_data(
            str(data_path), test_size=0.2, val_size=0.1, random_state=42
        )
        print(f"✓ Loaded data: embedding_dim={embedding_dim}, n_metrics={n_metrics}")
        print(f"✓ Test dataset size: {len(test_ds)}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None, None
    
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"✓ Using device: {device}")
    
    try:
        model = EnseSmells(embedding_dim=embedding_dim, input_metrics=n_metrics)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        print(f"✓ Model loaded from {checkpoint_path}")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None
    
    # Initialize explainability tools
    engine = ExplainabilityEngine(model, device, metric_names=metric_names)
    visualizer = ExplainabilityVisualizer(metric_names=metric_names)
    batch_explainer = BatchExplainer(engine, visualizer)
    
    # Generate explanations
    output_dir = model_dir / "explanations"
    try:
        explanations, summary = batch_explainer.explain_dataset(
            test_loader, 
            str(output_dir), 
            max_samples=max_samples,
            smell_name=smell_type,
            model_name=model_name
        )
        
        return explanations, summary
        
    except Exception as e:
        print(f"❌ Error generating explanations: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def explain_all_models(smell_types: list = None, model_types: list = None, 
                       fold: int = 1, max_samples: int = 20):
    """
    Generate explanations for multiple model/smell combinations
    
    Args:
        smell_types: List of smell types (default: all 4)
        model_types: List of model types (default: all 4)
        fold: Which fold to use (default: 1)
        max_samples: Samples to explain per combination (default: 20)
    """
    if smell_types is None:
        smell_types = ['DataClass', 'FeatureEnvy', 'GodClass', 'LongMethod']
    
    if model_types is None:
        model_types = ['CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing']
    
    results = {}
    
    print(f"\n{'#'*80}")
    print(f"BATCH EXPLAINABILITY GENERATION")
    print(f"Smells: {smell_types}")
    print(f"Models: {model_types}")
    print(f"Fold: {fold}, Max Samples: {max_samples}")
    print(f"{'#'*80}\n")
    
    for model in model_types:
        for smell in smell_types:
            key = f"{model}_{smell}"
            
            try:
                explanations, summary = explain_best_model(
                    model_name=model,
                    smell_type=smell,
                    fold=fold,
                    max_samples=max_samples
                )
                
                if summary:
                    results[key] = summary
                    print(f"\n✓ Completed: {model} on {smell}")
                    print(f"  Accuracy: {summary['accuracy']:.2%}")
                    print(f"  Semantic: {summary['average_semantic_contribution']:.2%}")
                    print(f"  Structural: {summary['average_structural_contribution']:.2%}")
                else:
                    print(f"\n✗ Failed: {model} on {smell}")
                    
            except Exception as e:
                print(f"\n✗ Error with {model}/{smell}: {e}")
    
    # Save combined results
    import json
    output_file = Path(r"D:\0_final_project\Git_branches\EnseSmells_with_explanability_Ai\Code\deep_learning\Complete_network\Explainability") / "all_explanations_summary.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'#'*80}")
    print(f"✓ BATCH PROCESSING COMPLETE")
    print(f"✓ Combined results saved to: {output_file}")
    print(f"{'#'*80}\n")
    
    return results


def explain_single_sample(model_path: str, embeddings, metrics, 
                          embedding_dim: int, n_metrics: int, 
                          metric_names: list = None, code_tokens: list = None):
    """
    Quick explanation for a single sample
    
    Args:
        model_path: Path to saved model checkpoint
        embeddings: Embedding tensor (1, seq_len, embed_dim) or (1, embed_dim)
        metrics: Metrics tensor (1, n_metrics)
        embedding_dim: Dimension of embeddings
        n_metrics: Number of metrics
        metric_names: Optional metric names
        code_tokens: Optional source code tokens
        
    Returns:
        explanation dictionary
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model = EnseSmells(embedding_dim=embedding_dim, input_metrics=n_metrics)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Generate explanation
    engine = ExplainabilityEngine(model, device, metric_names=metric_names)
    explanation = engine.explain_prediction(embeddings, metrics, code_tokens=code_tokens)
    
    # Print report
    report = engine.generate_text_report(explanation)
    print(report)
    
    # Visualize
    visualizer = ExplainabilityVisualizer(metric_names=metric_names)
    visualizer.create_dashboard(explanation, save_path="explanation_dashboard.png")
    visualizer.plot_dual_attention(explanation, save_path="attention_visualization.png")
    
    return explanation


if __name__ == "__main__":
    # Example 1: Explain a specific model
    explain_best_model(
        model_name='CodeBERT',
        smell_type='LongMethod',
        fold=1,
        max_samples=20
    )
    
    # Example 2: Explain all models (uncomment to run)
    # explain_all_models(
    #     smell_types=['LongMethod', 'GodClass'],
    #     model_types=['CodeBERT', 'code2vec'],
    #     fold=1,
    #     max_samples=10
    # )
    
    # Example 3: Explain ALL combinations (WARNING: Takes time!)
    # explain_all_models(fold=1, max_samples=15)
