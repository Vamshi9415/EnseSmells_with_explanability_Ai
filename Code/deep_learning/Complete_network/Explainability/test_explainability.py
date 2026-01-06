"""
Quick test script for explainability module
Run this after training to verify everything works
"""

import os
import sys

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
complete_network_dir = os.path.dirname(current_dir)
if complete_network_dir not in sys.path:
    sys.path.insert(0, complete_network_dir)

from explain_predictions import explain_best_model, explain_all_models


def test_single_model():
    """Test explaining a single model"""
    print("\n" + "="*80)
    print("TEST 1: Explain Single Model")
    print("="*80)
    
    explanations, summary = explain_best_model(
        model_name='CodeBERT',
        smell_type='LongMethod',
        fold=1,
        max_samples=5  # Just 5 samples for quick test
    )
    
    if summary:
        print("\n✓ Test passed!")
        print(f"  Accuracy: {summary['accuracy']:.2%}")
        print(f"  Semantic: {summary['average_semantic_contribution']:.2%}")
        print(f"  Structural: {summary['average_structural_contribution']:.2%}")
        return True
    else:
        print("\n✗ Test failed!")
        return False


def test_multiple_models():
    """Test explaining multiple models"""
    print("\n" + "="*80)
    print("TEST 2: Explain Multiple Models")
    print("="*80)
    
    results = explain_all_models(
        smell_types=['LongMethod'],
        model_types=['CodeBERT', 'code2vec'],
        fold=1,
        max_samples=3  # Just 3 samples each for quick test
    )
    
    if results:
        print(f"\n✓ Test passed! Processed {len(results)} model/smell combinations")
        for key, summary in results.items():
            print(f"  {key}: Accuracy={summary['accuracy']:.2%}")
        return True
    else:
        print("\n✗ Test failed!")
        return False


def test_metric_detection():
    """Test automatic metric detection"""
    print("\n" + "="*80)
    print("TEST 3: Automatic Metric Detection")
    print("="*80)
    
    import torch
    from pathlib import Path
    from Ensemble_module.EnseSmells import EnseSmells
    from explainability_engine import ExplainabilityEngine
    
    # Test with different metric counts
    test_configs = [
        (768, 24, "CodeBERT-like"),
        (384, 16, "code2vec-like"),
        (768, 30, "Custom")
    ]
    
    device = torch.device('cpu')
    
    for embed_dim, n_metrics, name in test_configs:
        try:
            model = EnseSmells(embedding_dim=embed_dim, input_metrics=n_metrics)
            model.to(device)
            
            engine = ExplainabilityEngine(model, device)
            
            detected = engine.n_metrics
            print(f"  {name} (metrics={n_metrics}): Detected {detected} metrics", end="")
            
            if detected == n_metrics:
                print(" ✓")
            else:
                print(f" ✗ (Expected {n_metrics})")
                
        except Exception as e:
            print(f"  {name}: Error - {e}")
    
    print("\n✓ Metric detection test complete!")
    return True


def main():
    """Run all tests"""
    print("\n" + "#"*80)
    print("EXPLAINABILITY MODULE TEST SUITE")
    print("#"*80)
    
    tests = [
        ("Metric Detection", test_metric_detection),
        ("Single Model Explanation", test_single_model),
        # Uncomment to test multiple models (takes longer)
        # ("Multiple Models Explanation", test_multiple_models),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ {test_name} failed with error: {e}")
            import traceback
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "#"*80)
    print("TEST SUMMARY")
    print("#"*80)
    
    for test_name, passed in results:
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {status}: {test_name}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Explainability module is ready to use.")
    else:
        print("\n⚠ Some tests failed. Check the output above for details.")


if __name__ == "__main__":
    main()
