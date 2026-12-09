"""
Comprehensive Gate Fusion Analysis - All Smells × All Embeddings
Generates detailed reports for each combination showing branch contributions
"""

import os
import sys
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from torch.utils.data import DataLoader, ConcatDataset
import json
from datetime import datetime

# Add Complete_network directory to sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from Ensemble_module.EnseSmells import EnseSmells
from Training_Module.Train.data_loader import load_and_prepare_data


def analyze_gate_contributions(model, dataloader, device):
    """Calculate gate contributions across all samples"""
    model.eval()
    semantic_weights = []
    structural_weights = []
    predictions = []
    true_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            embeddings = batch['embedding'].to(device)
            metrics = batch['metrics'].to(device)
            labels = batch['label'].to(device)
            
            # Get features from both branches
            sem_feat, _ = model.semantic(embeddings)
            str_feat, _ = model.structural(metrics)
            
            # Calculate gate weights
            cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
            gate_weight = model.fusion.gate_net(cat_inputs)  # z values
            
            # Store weights
            semantic_weights.extend(gate_weight.cpu().numpy().flatten())
            structural_weights.extend((1 - gate_weight).cpu().numpy().flatten())
            
            # Also get predictions
            prediction, _, _ = model(embeddings, metrics)
            predictions.extend(torch.sigmoid(prediction).cpu().numpy().flatten())
            true_labels.extend(labels.cpu().numpy().flatten())
    
    # Convert to numpy arrays
    semantic_weights = np.array(semantic_weights)
    structural_weights = np.array(structural_weights)
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    
    # Calculate comprehensive statistics
    results = {
        'total_samples': len(semantic_weights),
        'overall_stats': {
            'semantic_mean': float(semantic_weights.mean()),
            'semantic_std': float(semantic_weights.std()),
            'semantic_median': float(np.median(semantic_weights)),
            'semantic_min': float(semantic_weights.min()),
            'semantic_max': float(semantic_weights.max()),
            'structural_mean': float(structural_weights.mean()),
            'structural_std': float(structural_weights.std()),
            'structural_median': float(np.median(structural_weights)),
            'structural_min': float(structural_weights.min()),
            'structural_max': float(structural_weights.max()),
        },
        'by_true_label': {
            'smelly_samples': {
                'count': int((true_labels == 1).sum()),
                'semantic_mean': float(semantic_weights[true_labels == 1].mean()) if (true_labels == 1).sum() > 0 else 0,
                'semantic_std': float(semantic_weights[true_labels == 1].std()) if (true_labels == 1).sum() > 0 else 0,
                'structural_mean': float(structural_weights[true_labels == 1].mean()) if (true_labels == 1).sum() > 0 else 0,
                'structural_std': float(structural_weights[true_labels == 1].std()) if (true_labels == 1).sum() > 0 else 0,
            },
            'non_smelly_samples': {
                'count': int((true_labels == 0).sum()),
                'semantic_mean': float(semantic_weights[true_labels == 0].mean()) if (true_labels == 0).sum() > 0 else 0,
                'semantic_std': float(semantic_weights[true_labels == 0].std()) if (true_labels == 0).sum() > 0 else 0,
                'structural_mean': float(structural_weights[true_labels == 0].mean()) if (true_labels == 0).sum() > 0 else 0,
                'structural_std': float(structural_weights[true_labels == 0].std()) if (true_labels == 0).sum() > 0 else 0,
            }
        },
        'distribution': {
            'semantic_dominance_count': int((semantic_weights > 0.5).sum()),
            'structural_dominance_count': int((structural_weights > 0.5).sum()),
            'semantic_dominance_pct': float((semantic_weights > 0.5).mean() * 100),
            'structural_dominance_pct': float((structural_weights > 0.5).mean() * 100),
        },
        'percentiles': {
            'semantic_25': float(np.percentile(semantic_weights, 25)),
            'semantic_50': float(np.percentile(semantic_weights, 50)),
            'semantic_75': float(np.percentile(semantic_weights, 75)),
            'structural_25': float(np.percentile(structural_weights, 25)),
            'structural_50': float(np.percentile(structural_weights, 50)),
            'structural_75': float(np.percentile(structural_weights, 75)),
        }
    }
    
    return results, semantic_weights, structural_weights, predictions, true_labels


def generate_detailed_report(smell_type, embedding_type, results, output_file):
    """Generate a detailed text report"""
    
    with open(output_file, 'w') as f:
        f.write("="*100 + "\n")
        f.write(f"GATE FUSION CONTRIBUTION ANALYSIS - DETAILED REPORT\n")
        f.write("="*100 + "\n\n")
        
        f.write(f"Smell Type:      {smell_type}\n")
        f.write(f"Embedding Type:  {embedding_type}\n")
        f.write(f"Total Samples:   {results['total_samples']}\n")
        f.write(f"Analysis Date:   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("\n" + "="*100 + "\n")
        
        # Overall Statistics
        overall = results['overall_stats']
        f.write("\n📊 OVERALL CONTRIBUTION STATISTICS (Across All Samples)\n")
        f.write("-"*100 + "\n\n")
        
        f.write("SEMANTIC BRANCH (Code Embeddings):\n")
        f.write(f"  Mean:        {overall['semantic_mean']:.4f} ({overall['semantic_mean']*100:.2f}%)\n")
        f.write(f"  Std Dev:     {overall['semantic_std']:.4f}\n")
        f.write(f"  Median:      {overall['semantic_median']:.4f}\n")
        f.write(f"  Range:       [{overall['semantic_min']:.4f}, {overall['semantic_max']:.4f}]\n\n")
        
        f.write("STRUCTURAL BRANCH (Code Metrics):\n")
        f.write(f"  Mean:        {overall['structural_mean']:.4f} ({overall['structural_mean']*100:.2f}%)\n")
        f.write(f"  Std Dev:     {overall['structural_std']:.4f}\n")
        f.write(f"  Median:      {overall['structural_median']:.4f}\n")
        f.write(f"  Range:       [{overall['structural_min']:.4f}, {overall['structural_max']:.4f}]\n\n")
        
        # Key Insight
        f.write("KEY INSIGHT:\n")
        if overall['semantic_mean'] > 0.55:
            f.write(f"  → Model STRONGLY favors SEMANTIC features ({overall['semantic_mean']*100:.1f}%)\n")
            f.write(f"  → Code patterns and embeddings are the primary decision factor\n")
        elif overall['structural_mean'] > 0.55:
            f.write(f"  → Model STRONGLY favors STRUCTURAL features ({overall['structural_mean']*100:.1f}%)\n")
            f.write(f"  → Code metrics are the primary decision factor\n")
        else:
            f.write(f"  → Model uses BALANCED fusion between both branches\n")
            f.write(f"  → Both semantic and structural information contribute equally\n")
        
        # Distribution Analysis
        f.write("\n" + "="*100 + "\n")
        f.write("\n🎯 DOMINANCE DISTRIBUTION\n")
        f.write("-"*100 + "\n\n")
        
        dist = results['distribution']
        f.write(f"Samples where SEMANTIC dominates (gate > 0.5):\n")
        f.write(f"  Count:       {dist['semantic_dominance_count']}\n")
        f.write(f"  Percentage:  {dist['semantic_dominance_pct']:.2f}%\n\n")
        
        f.write(f"Samples where STRUCTURAL dominates (gate ≤ 0.5):\n")
        f.write(f"  Count:       {dist['structural_dominance_count']}\n")
        f.write(f"  Percentage:  {dist['structural_dominance_pct']:.2f}%\n\n")
        
        # By Label Analysis
        f.write("="*100 + "\n")
        f.write("\n🔍 CONTRIBUTION BY TRUE LABEL\n")
        f.write("-"*100 + "\n\n")
        
        smelly = results['by_true_label']['smelly_samples']
        non_smelly = results['by_true_label']['non_smelly_samples']
        
        f.write(f"SMELLY SAMPLES (Positive Class, n={smelly['count']}):\n")
        f.write(f"  Semantic:    {smelly['semantic_mean']:.4f} ± {smelly['semantic_std']:.4f} ({smelly['semantic_mean']*100:.2f}%)\n")
        f.write(f"  Structural:  {smelly['structural_mean']:.4f} ± {smelly['structural_std']:.4f} ({smelly['structural_mean']*100:.2f}%)\n")
        if smelly['semantic_mean'] > smelly['structural_mean']:
            f.write(f"  → For detecting smells, model relies MORE on code patterns\n\n")
        else:
            f.write(f"  → For detecting smells, model relies MORE on metrics\n\n")
        
        f.write(f"NON-SMELLY SAMPLES (Negative Class, n={non_smelly['count']}):\n")
        f.write(f"  Semantic:    {non_smelly['semantic_mean']:.4f} ± {non_smelly['semantic_std']:.4f} ({non_smelly['semantic_mean']*100:.2f}%)\n")
        f.write(f"  Structural:  {non_smelly['structural_mean']:.4f} ± {non_smelly['structural_std']:.4f} ({non_smelly['structural_mean']*100:.2f}%)\n")
        if non_smelly['semantic_mean'] > non_smelly['structural_mean']:
            f.write(f"  → For non-smells, model relies MORE on code patterns\n\n")
        else:
            f.write(f"  → For non-smells, model relies MORE on metrics\n\n")
        
        # Percentile Analysis
        f.write("="*100 + "\n")
        f.write("\n📈 PERCENTILE ANALYSIS\n")
        f.write("-"*100 + "\n\n")
        
        pct = results['percentiles']
        f.write("Semantic Contribution Distribution:\n")
        f.write(f"  25th percentile: {pct['semantic_25']:.4f}\n")
        f.write(f"  50th percentile: {pct['semantic_50']:.4f} (median)\n")
        f.write(f"  75th percentile: {pct['semantic_75']:.4f}\n\n")
        
        f.write("Structural Contribution Distribution:\n")
        f.write(f"  25th percentile: {pct['structural_25']:.4f}\n")
        f.write(f"  50th percentile: {pct['structural_50']:.4f} (median)\n")
        f.write(f"  75th percentile: {pct['structural_75']:.4f}\n\n")
        
        # Summary
        f.write("="*100 + "\n")
        f.write("\n✅ SUMMARY\n")
        f.write("-"*100 + "\n\n")
        
        f.write(f"For {smell_type} detection using {embedding_type} embeddings:\n\n")
        
        dominant_branch = "Semantic" if overall['semantic_mean'] > overall['structural_mean'] else "Structural"
        dominant_pct = max(overall['semantic_mean'], overall['structural_mean']) * 100
        
        f.write(f"1. PRIMARY DECISION FACTOR: {dominant_branch} ({dominant_pct:.1f}%)\n")
        f.write(f"2. VARIABILITY: {'High' if overall['semantic_std'] > 0.15 else 'Moderate' if overall['semantic_std'] > 0.08 else 'Low'} ")
        f.write(f"(std = {overall['semantic_std']:.3f})\n")
        f.write(f"3. CONSISTENCY: {'Very consistent' if abs(overall['semantic_mean'] - overall['semantic_median']) < 0.02 else 'Consistent' if abs(overall['semantic_mean'] - overall['semantic_median']) < 0.05 else 'Variable'} ")
        f.write(f"across samples\n")
        
        f.write("\n" + "="*100 + "\n")


def analyze_single_combination(smell_type, embedding_type, base_data_path, output_dir):
    """Analyze one smell-embedding combination"""
    
    print(f"\n{'#'*100}")
    print(f"Analyzing: {smell_type} + {embedding_type}")
    print(f"{'#'*100}")
    
    # Build data path
    suffix_map = {
        'CodeBERT': '_CodeBERT_CLS_metrics.pkl',
        'code2vec': '_code2vec_metrics.pkl',
        'CuBERT': '_CuBERT_metrics.pkl',
        'TokenIndexing': '_TokenIndexing_metrics.pkl'
    }
    
    data_path = os.path.join(base_data_path, smell_type, f"{smell_type}{suffix_map[embedding_type]}")
    
    if not os.path.exists(data_path):
        print(f"⚠️  Data file not found: {data_path}")
        return None
    
    print(f"✓ Data file: {data_path}")
    
    # Check for checkpoint
    checkpoint_path = os.path.join("Training_Module", embedding_type, f"results_{smell_type.lower()}", "fold_1", "best_model.pth")
    
    if not os.path.exists(checkpoint_path):
        print(f"⚠️  Checkpoint not found: {checkpoint_path}")
        print(f"    Skipping this combination...")
        return None
    
    print(f"✓ Checkpoint: {checkpoint_path}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # Load data
        print("Loading dataset...")
        train_dataset, val_dataset, test_dataset, embedding_dim, input_metrics = load_and_prepare_data(
            data_path=data_path,
            test_size=0.2,
            val_size=0.1,
            random_state=42
        )
        
        # Create dataloader with all data
        full_dataset = ConcatDataset([train_dataset, val_dataset, test_dataset])
        dataloader = DataLoader(full_dataset, batch_size=32, shuffle=False)
        
        print(f"✓ Total samples: {len(full_dataset)}")
        
        # Load model
        model = EnseSmells(embedding_dim=embedding_dim, input_metrics=input_metrics)
        model = model.to(device)
        
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print("✓ Model loaded successfully")
        
        # Analyze contributions
        print("Analyzing gate fusion contributions...")
        results, sem_w, str_w, preds, labels = analyze_gate_contributions(model, dataloader, device)
        
        # Save results
        combo_name = f"{smell_type}_{embedding_type}"
        combo_dir = os.path.join(output_dir, combo_name)
        os.makedirs(combo_dir, exist_ok=True)
        
        # Save JSON
        json_file = os.path.join(combo_dir, "gate_analysis.json")
        with open(json_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"✓ Saved JSON: {json_file}")
        
        # Save detailed report
        report_file = os.path.join(combo_dir, "detailed_report.txt")
        generate_detailed_report(smell_type, embedding_type, results, report_file)
        print(f"✓ Saved report: {report_file}")
        
        # Save raw data (for later visualization)
        np.savez(
            os.path.join(combo_dir, "raw_data.npz"),
            semantic_weights=sem_w,
            structural_weights=str_w,
            predictions=preds,
            true_labels=labels
        )
        print(f"✓ Saved raw data")
        
        print(f"✓ Analysis complete for {combo_name}")
        
        return results
        
    except Exception as e:
        print(f"❌ Error analyzing {smell_type} + {embedding_type}: {e}")
        import traceback
        traceback.print_exc()
        return None


def generate_comparison_report(all_results, output_file):
    """Generate comparative report across all combinations"""
    
    with open(output_file, 'w') as f:
        f.write("="*120 + "\n")
        f.write("COMPREHENSIVE GATE FUSION ANALYSIS - ALL COMBINATIONS\n")
        f.write("="*120 + "\n\n")
        
        f.write(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Combinations Analyzed: {len(all_results)}\n\n")
        
        # Create comparison table
        f.write("="*120 + "\n")
        f.write("SEMANTIC vs STRUCTURAL CONTRIBUTION COMPARISON\n")
        f.write("="*120 + "\n\n")
        
        f.write(f"{'Smell Type':<15} {'Embedding':<15} {'Samples':<10} {'Semantic':<12} {'Structural':<12} {'Dominant':<12}\n")
        f.write("-"*120 + "\n")
        
        for key, result in sorted(all_results.items()):
            smell, emb = key.split('_', 1)
            sem = result['overall_stats']['semantic_mean']
            struct = result['overall_stats']['structural_mean']
            samples = result['total_samples']
            dominant = "Semantic" if sem > struct else "Structural"
            
            f.write(f"{smell:<15} {emb:<15} {samples:<10} {sem*100:>6.2f}%     {struct*100:>6.2f}%     {dominant:<12}\n")
        
        # By smell type analysis
        f.write("\n" + "="*120 + "\n")
        f.write("ANALYSIS BY SMELL TYPE\n")
        f.write("="*120 + "\n\n")
        
        smell_types = set(key.split('_')[0] for key in all_results.keys())
        
        for smell in sorted(smell_types):
            f.write(f"\n{smell}:\n")
            f.write("-"*60 + "\n")
            
            smell_results = {k: v for k, v in all_results.items() if k.startswith(smell + '_')}
            
            for key, result in sorted(smell_results.items()):
                emb = key.split('_', 1)[1]
                sem = result['overall_stats']['semantic_mean']
                f.write(f"  {emb:<20} Semantic: {sem*100:>6.2f}%  Structural: {(1-sem)*100:>6.2f}%\n")
            
            # Average for this smell
            avg_sem = np.mean([v['overall_stats']['semantic_mean'] for v in smell_results.values()])
            f.write(f"  {'AVERAGE':<20} Semantic: {avg_sem*100:>6.2f}%  Structural: {(1-avg_sem)*100:>6.2f}%\n")
        
        # By embedding type analysis
        f.write("\n" + "="*120 + "\n")
        f.write("ANALYSIS BY EMBEDDING TYPE\n")
        f.write("="*120 + "\n\n")
        
        embedding_types = ['CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing']
        
        for emb in embedding_types:
            f.write(f"\n{emb}:\n")
            f.write("-"*60 + "\n")
            
            emb_results = {k: v for k, v in all_results.items() if emb in k}
            
            if emb_results:
                for key, result in sorted(emb_results.items()):
                    smell = key.split('_')[0]
                    sem = result['overall_stats']['semantic_mean']
                    f.write(f"  {smell:<20} Semantic: {sem*100:>6.2f}%  Structural: {(1-sem)*100:>6.2f}%\n")
                
                # Average for this embedding
                avg_sem = np.mean([v['overall_stats']['semantic_mean'] for v in emb_results.values()])
                f.write(f"  {'AVERAGE':<20} Semantic: {avg_sem*100:>6.2f}%  Structural: {(1-avg_sem)*100:>6.2f}%\n")
        
        # Key findings
        f.write("\n" + "="*120 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("="*120 + "\n\n")
        
        # Most semantic-heavy combination
        max_sem_key = max(all_results.items(), key=lambda x: x[1]['overall_stats']['semantic_mean'])
        f.write(f"1. Most SEMANTIC-dominant combination:\n")
        f.write(f"   {max_sem_key[0]}: {max_sem_key[1]['overall_stats']['semantic_mean']*100:.2f}% semantic\n\n")
        
        # Most structural-heavy combination
        max_str_key = max(all_results.items(), key=lambda x: x[1]['overall_stats']['structural_mean'])
        f.write(f"2. Most STRUCTURAL-dominant combination:\n")
        f.write(f"   {max_str_key[0]}: {max_str_key[1]['overall_stats']['structural_mean']*100:.2f}% structural\n\n")
        
        # Most balanced
        min_diff_key = min(all_results.items(), key=lambda x: abs(x[1]['overall_stats']['semantic_mean'] - 0.5))
        f.write(f"3. Most BALANCED combination:\n")
        f.write(f"   {min_diff_key[0]}: {min_diff_key[1]['overall_stats']['semantic_mean']*100:.2f}% semantic, ")
        f.write(f"{min_diff_key[1]['overall_stats']['structural_mean']*100:.2f}% structural\n\n")
        
        f.write("="*120 + "\n")


def main():
    """Main analysis function"""
    
    print("\n" + "█"*100)
    print("█" + " "*98 + "█")
    print("█" + " "*20 + "COMPREHENSIVE GATE FUSION ANALYSIS" + " "*44 + "█")
    print("█" + " "*30 + "All Smells × All Embeddings" + " "*41 + "█")
    print("█" + " "*98 + "█")
    print("█"*100 + "\n")
    
    # Configuration
    BASE_DATA_PATH = r"D:\0_final_project\DeepEnsemble\dataset-source\embedding-dataset\combine-Embedding&Metrics"
    OUTPUT_DIR = "gate_fusion_reports"
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Define all combinations
    smell_types = ['DataClass', 'FeatureEnvy', 'GodClass', 'LongMethod']
    embedding_types = ['CodeBERT', 'code2vec', 'CuBERT', 'TokenIndexing']
    
    print(f"Configuration:")
    print(f"  Data Path:    {BASE_DATA_PATH}")
    print(f"  Output Dir:   {OUTPUT_DIR}")
    print(f"  Smell Types:  {smell_types}")
    print(f"  Embeddings:   {embedding_types}")
    print(f"  Total Combos: {len(smell_types) * len(embedding_types)}")
    print()
    
    # Analyze all combinations
    all_results = {}
    successful = 0
    failed = 0
    
    for smell in smell_types:
        for embedding in embedding_types:
            result = analyze_single_combination(smell, embedding, BASE_DATA_PATH, OUTPUT_DIR)
            
            if result is not None:
                all_results[f"{smell}_{embedding}"] = result
                successful += 1
            else:
                failed += 1
            
            print()  # Blank line between combinations
    
    # Generate comparison report
    if all_results:
        print(f"\n{'='*100}")
        print("Generating comprehensive comparison report...")
        print(f"{'='*100}\n")
        
        comparison_file = os.path.join(OUTPUT_DIR, "COMPARISON_REPORT.txt")
        generate_comparison_report(all_results, comparison_file)
        print(f"✓ Comparison report saved: {comparison_file}")
        
        # Save summary JSON
        summary_json = os.path.join(OUTPUT_DIR, "all_results_summary.json")
        with open(summary_json, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f"✓ Summary JSON saved: {summary_json}")
    
    # Final summary
    print(f"\n{'='*100}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*100}\n")
    print(f"Successful analyses: {successful}")
    print(f"Failed analyses:     {failed}")
    print(f"Output directory:    {OUTPUT_DIR}")
    print(f"\n{'='*100}\n")


if __name__ == "__main__":
    main()
