"""
Generalized Explainability Engine for EnseSmells Model
Automatically adapts to different metric counts and embedding dimensions
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import json
from pathlib import Path


class ExplainabilityEngine:
    """Main engine for generating explanations from EnseSmells predictions"""
    
    def __init__(self, model, device, metric_names: Optional[List[str]] = None):
        """
        Args:
            model: Trained EnseSmells model
            device: torch.device
            metric_names: Optional list of metric names. If None, auto-generates generic names
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        # Auto-detect number of metrics from model
        self.n_metrics = self._detect_metric_count()
        
        # Use provided names or generate generic ones
        if metric_names is not None:
            if len(metric_names) != self.n_metrics:
                print(f"Warning: Provided {len(metric_names)} names but model has {self.n_metrics} metrics. Using generic names.")
                self.metric_names = [f"Metric_{i+1}" for i in range(self.n_metrics)]
            else:
                self.metric_names = metric_names
        else:
            self.metric_names = [f"Metric_{i+1}" for i in range(self.n_metrics)]
    
    def _detect_metric_count(self):
        """Auto-detect number of metrics from model structure"""
        try:
            # Method 1: From attention network's first layer
            first_attention_layer = self.model.structural.attention_network[0]
            return first_attention_layer.in_features
        except (AttributeError, IndexError):
            try:
                # Method 2: From fc1 layer
                return self.model.structural.fc1.in_features
            except AttributeError:
                print("Warning: Could not auto-detect metric count. Using default of 24.")
                return 24
    
    def explain_prediction(self, embeddings, metrics, threshold: float = 0.1, 
                          code_tokens: Optional[List[str]] = None) -> Dict:
        """
        Generate comprehensive explanation for a single prediction
        
        Args:
            embeddings: Code embeddings tensor (1, seq_len, embed_dim) or (1, embed_dim)
            metrics: Structural metrics tensor (1, n_metrics)
            threshold: Minimum attention weight to highlight (default: 0.1)
            code_tokens: Optional list of source code tokens
            
        Returns:
            Dictionary with all explanation components
        """
        with torch.no_grad():
            embeddings = embeddings.to(self.device)
            metrics = metrics.to(self.device)
            
            # Ensure metrics match expected count
            if metrics.shape[-1] != self.n_metrics:
                raise ValueError(f"Expected {self.n_metrics} metrics, got {metrics.shape[-1]}")
            
            # Get predictions and attention weights
            prediction, sem_attn, str_attn = self.model(embeddings, metrics)
            
            # Get fusion gate weights
            sem_feat, _ = self.model.semantic(embeddings)
            str_feat, _ = self.model.structural(metrics)
            cat_inputs = torch.cat([sem_feat, str_feat], dim=1)
            gate_weight = self.model.fusion.gate_net(cat_inputs)
            
            # Convert to probabilities
            prob = torch.sigmoid(prediction).item()
            
            # Extract important positions and metrics
            important_positions = self._get_important_positions(sem_attn, threshold)
            important_metrics = self._get_important_metrics(str_attn, threshold)
            
            explanation = {
                'prediction': {
                    'probability': prob,
                    'class': 'Code Smell' if prob > 0.5 else 'Clean Code',
                    'confidence': abs(prob - 0.5) * 2  # 0 to 1 scale
                },
                'branch_contributions': {
                    'semantic_weight': gate_weight.item(),
                    'structural_weight': 1 - gate_weight.item(),
                    'dominant_branch': 'Semantic (Code)' if gate_weight.item() > 0.5 else 'Structural (Metrics)'
                },
                'semantic_analysis': {
                    'attention_weights': sem_attn.cpu().numpy(),
                    'important_positions': important_positions,
                    'max_attention': float(sem_attn.max()),
                    'mean_attention': float(sem_attn.mean()),
                    'top_5_tokens': self._get_top_tokens(sem_attn, code_tokens, top_k=5)
                },
                'structural_analysis': {
                    'attention_weights': str_attn.cpu().numpy(),
                    'important_metrics': important_metrics,
                    'top_metrics': self._get_top_metrics(str_attn, top_k=min(10, self.n_metrics)),
                    'metric_values': metrics.cpu().numpy()[0].tolist(),
                    'total_metrics': self.n_metrics
                }
            }
            
            return explanation
    
    def _get_important_positions(self, attention, threshold):
        """Extract code positions with attention > threshold"""
        # Handle different attention tensor shapes
        if len(attention.shape) == 3:  # (batch, 1, seq_len)
            attn_flat = attention[0, 0]
        elif len(attention.shape) == 2:  # (batch, seq_len)
            attn_flat = attention[0]
        else:
            attn_flat = attention.squeeze()
        
        positions = torch.where(attn_flat > threshold)[0].cpu().tolist()
        weights = attn_flat[positions].cpu().tolist()
        
        return list(zip(positions, weights))
    
    def _get_important_metrics(self, attention, threshold):
        """Extract metrics with attention > threshold"""
        attn_flat = attention[0] if len(attention.shape) > 1 else attention
        indices = torch.where(attn_flat > threshold)[0].cpu().tolist()
        weights = attn_flat[indices].cpu().tolist()
        
        metric_info = []
        for idx, weight in zip(indices, weights):
            metric_info.append({
                'index': idx,
                'name': self.metric_names[idx],
                'weight': weight
            })
        
        return metric_info
    
    def _get_top_tokens(self, attention, code_tokens, top_k=5):
        """Get top-k attended tokens"""
        if code_tokens is None:
            return []
        
        # Flatten attention
        if len(attention.shape) == 3:
            attn_weights = attention[0, 0].cpu().numpy()
        elif len(attention.shape) == 2:
            attn_weights = attention[0].cpu().numpy()
        else:
            attn_weights = attention.squeeze().cpu().numpy()
        
        # Get top k
        top_k = min(top_k, len(attn_weights), len(code_tokens))
        top_indices = np.argsort(attn_weights)[-top_k:][::-1]
        
        top_tokens = []
        for idx in top_indices:
            if idx < len(code_tokens):
                top_tokens.append({
                    'position': int(idx),
                    'token': code_tokens[idx],
                    'weight': float(attn_weights[idx])
                })
        
        return top_tokens
    
    def _get_top_metrics(self, attention, top_k=10):
        """Get top-k important metrics"""
        attn_flat = attention[0] if len(attention.shape) > 1 else attention
        attn_weights = attn_flat.cpu().numpy()
        
        # Ensure we don't request more than available
        top_k = min(top_k, len(attn_weights))
        top_indices = np.argsort(attn_weights)[-top_k:][::-1]
        
        top_metrics = []
        for idx in top_indices:
            top_metrics.append({
                'rank': len(top_metrics) + 1,
                'name': self.metric_names[idx],
                'index': int(idx),
                'weight': float(attn_weights[idx])
            })
        
        return top_metrics
    
    def generate_text_report(self, explanation: Dict) -> str:
        """Generate human-readable text report"""
        pred = explanation['prediction']
        branches = explanation['branch_contributions']
        sem = explanation['semantic_analysis']
        struct = explanation['structural_analysis']
        
        report = f"""
{'='*80}
CODE SMELL DETECTION EXPLANATION REPORT
{'='*80}

PREDICTION SUMMARY
------------------
Detected Class    : {pred['class']}
Probability       : {pred['probability']:.2%}
Confidence Level  : {pred['confidence']:.2%}

MODEL DECISION BREAKDOWN
------------------------
Branch Contributions:
  → Semantic (Code Pattern) : {branches['semantic_weight']:.1%}
  → Structural (Metrics)    : {branches['structural_weight']:.1%}
  → Dominant Branch         : {branches['dominant_branch']}

SEMANTIC ANALYSIS (Code Attention)
-----------------------------------
Attention Statistics:
  • Maximum Weight : {sem['max_attention']:.4f}
  • Average Weight : {sem['mean_attention']:.4f}
  • Key Positions  : {len(sem['important_positions'])} locations highlighted

"""
        
        if sem['top_5_tokens']:
            report += "Top 5 Attended Code Tokens:\n"
            for i, token_info in enumerate(sem['top_5_tokens'], 1):
                report += f"  {i}. Token '{token_info['token']}' at position {token_info['position']}: {token_info['weight']:.4f}\n"
        
        report += f"""
STRUCTURAL ANALYSIS (Metrics Attention)
----------------------------------------
Total Metrics: {struct['total_metrics']}

Top Contributing Metrics:
"""
        for metric in struct['top_metrics']:
            # Show metric value if available
            metric_val = struct['metric_values'][metric['index']]
            report += f"  {metric['rank']}. {metric['name']:<20} : Weight={metric['weight']:.4f}, Value={metric_val:.3f}\n"
        
        report += "\n" + "="*80 + "\n"
        
        return report
    
    def save_explanation(self, explanation: Dict, save_path: str):
        """Save explanation to JSON file"""
        serializable = self._make_serializable(explanation)
        
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w') as f:
            json.dump(serializable, f, indent=2)
    
    def _make_serializable(self, obj):
        """Convert numpy arrays to lists recursively"""
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(item) for item in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        return obj


class ExplainabilityVisualizer:
    """Visualization tools for explainability - adapts to any number of metrics"""
    
    def __init__(self, metric_names: Optional[List[str]] = None):
        """
        Args:
            metric_names: Optional list of metric names. Will be auto-detected if None.
        """
        self.metric_names = metric_names
        plt.style.use('default')
        sns.set_palette("husl")
    
    def plot_dual_attention(self, explanation: Dict, save_path: Optional[str] = None):
        """Create side-by-side attention visualization"""
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Semantic Attention
        sem_attn = explanation['semantic_analysis']['attention_weights']
        if len(sem_attn.shape) == 3:
            sem_attn = sem_attn[0, 0, :]
        elif len(sem_attn.shape) == 2:
            sem_attn = sem_attn[0, :]
        
        # Limit to first 100 tokens for readability
        display_len = min(100, len(sem_attn))
        sem_attn_display = sem_attn[:display_len]
        
        axes[0].plot(sem_attn_display, linewidth=2, color='#2E86AB')
        axes[0].fill_between(range(len(sem_attn_display)), sem_attn_display, alpha=0.3, color='#2E86AB')
        axes[0].set_title('Semantic (Code) Attention Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Token Position', fontsize=12)
        axes[0].set_ylabel('Attention Weight', fontsize=12)
        axes[0].grid(True, alpha=0.3)
        
        # Structural Attention
        str_attn = explanation['structural_analysis']['attention_weights'][0]
        n_metrics = len(str_attn)
        
        # Get metric names (use from explanation or generate)
        if self.metric_names and len(self.metric_names) == n_metrics:
            labels = self.metric_names
        else:
            labels = [f"M{i+1}" for i in range(n_metrics)]
        
        # Color based on attention strength
        colors = plt.cm.RdYlGn_r(str_attn / (str_attn.max() + 1e-8))
        
        axes[1].barh(labels, str_attn, color=colors)
        axes[1].set_title(f'Structural Attention ({n_metrics} Metrics)', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Attention Weight', fontsize=12)
        axes[1].invert_yaxis()
        axes[1].grid(True, axis='x', alpha=0.3)
        
        # Adjust font size if too many metrics
        if n_metrics > 15:
            axes[1].tick_params(axis='y', labelsize=8)
        
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved attention visualization to {save_path}")
        
        plt.close()
        return fig
    
    def create_dashboard(self, explanation: Dict, save_path: Optional[str] = None):
        """Create comprehensive explanation dashboard"""
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        pred = explanation['prediction']
        branches = explanation['branch_contributions']
        sem = explanation['semantic_analysis']
        struct = explanation['structural_analysis']
        
        # 1. Prediction Gauge
        ax1 = fig.add_subplot(gs[0, :])
        prob = pred['probability']
        color = '#E63946' if prob > 0.5 else '#06D6A0'
        ax1.barh(['Smell Probability'], [prob], color=color, height=0.5)
        ax1.set_xlim(0, 1)
        ax1.axvline(0.5, color='gray', linestyle='--', linewidth=2, label='Decision Boundary')
        ax1.set_title(f'Prediction: {pred["class"]} ({prob:.1%} confidence)', 
                     fontsize=16, fontweight='bold', pad=20)
        ax1.legend()
        ax1.set_xlabel('Probability', fontsize=12)
        
        # 2. Branch Contribution Pie Chart
        ax2 = fig.add_subplot(gs[1, 0])
        contributions = [branches['semantic_weight'], branches['structural_weight']]
        colors_pie = ['#A8DADC', '#457B9D']
        wedges, texts, autotexts = ax2.pie(
            contributions, 
            labels=['Semantic\n(Code)', 'Structural\n(Metrics)'],
            autopct='%1.1f%%',
            startangle=90,
            colors=colors_pie,
            textprops={'fontsize': 11, 'fontweight': 'bold'}
        )
        ax2.set_title('Branch Contribution to Decision', fontsize=13, fontweight='bold', pad=15)
        
        # 3. Semantic Attention Distribution
        ax3 = fig.add_subplot(gs[1, 1])
        sem_attn = sem['attention_weights']
        if len(sem_attn.shape) == 3:
            sem_attn = sem_attn[0, 0, :100]  # First 100 tokens
        elif len(sem_attn.shape) == 2:
            sem_attn = sem_attn[0, :100]
        else:
            sem_attn = sem_attn[:100]
        
        ax3.plot(sem_attn, linewidth=2, color='#F1FAEE', marker='o', markersize=3)
        ax3.fill_between(range(len(sem_attn)), sem_attn, alpha=0.4, color='#F1FAEE')
        ax3.set_title(f'Semantic Attention (First {len(sem_attn)} Tokens)', fontsize=13, fontweight='bold')
        ax3.set_xlabel('Token Position', fontsize=11)
        ax3.set_ylabel('Attention Weight', fontsize=11)
        ax3.grid(True, alpha=0.3)
        
        # 4. Top Metrics Bar Chart
        ax4 = fig.add_subplot(gs[2, :])
        top_metrics = struct['top_metrics'][:10]  # Top 10
        names = [m['name'] for m in top_metrics]
        weights = [m['weight'] for m in top_metrics]
        
        bars = ax4.barh(names, weights, color=plt.cm.viridis(np.linspace(0.3, 0.9, len(weights))))
        ax4.set_title(f'Top {len(top_metrics)} Contributing Structural Metrics (of {struct["total_metrics"]} total)', 
                     fontsize=13, fontweight='bold')
        ax4.set_xlabel('Attention Weight', fontsize=11)
        ax4.invert_yaxis()
        ax4.grid(True, axis='x', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            width = bar.get_width()
            ax4.text(width, bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left', va='center', fontsize=9)
        
        plt.suptitle('EnseSmells Model Explainability Dashboard', 
                    fontsize=18, fontweight='bold', y=0.995)
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved dashboard to {save_path}")
        
        plt.close()
        return fig


class BatchExplainer:
    """Explain predictions for batches of data"""
    
    def __init__(self, engine: ExplainabilityEngine, visualizer: ExplainabilityVisualizer):
        self.engine = engine
        self.visualizer = visualizer
    
    def explain_dataset(self, dataloader, output_dir: str, max_samples: int = 10, 
                       smell_name: str = "CodeSmell", model_name: str = "EnseSmells"):
        """
        Generate explanations for multiple samples from a dataset
        
        Args:
            dataloader: PyTorch DataLoader
            output_dir: Directory to save explanations
            max_samples: Maximum number of samples to explain
            smell_name: Name of the smell being detected
            model_name: Name of the model/embedding type
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        explanations = []
        sample_count = 0
        
        print(f"\n{'='*80}")
        print(f"Generating explanations for {smell_name} using {model_name}")
        print(f"Output directory: {output_dir}")
        print(f"Max samples: {max_samples}")
        print(f"{'='*80}\n")
        
        for batch_idx, batch in enumerate(dataloader):
            embeddings = batch['embedding']
            metrics = batch['metrics']
            labels = batch['label']
            
            batch_size = embeddings.shape[0]
            
            for i in range(batch_size):
                if sample_count >= max_samples:
                    break
                
                # Get single sample
                emb = embeddings[i:i+1]
                met = metrics[i:i+1]
                label = labels[i].item()
                
                try:
                    # Generate explanation
                    exp = self.engine.explain_prediction(emb, met)
                    exp['ground_truth'] = 'Code Smell' if label == 1 else 'Clean Code'
                    exp['smell_type'] = smell_name
                    exp['model_type'] = model_name
                    
                    explanations.append(exp)
                    
                    # Save individual explanation
                    sample_dir = output_path / f"sample_{sample_count+1}"
                    sample_dir.mkdir(exist_ok=True)
                    
                    # Save JSON
                    self.engine.save_explanation(exp, str(sample_dir / "explanation.json"))
                    
                    # Save text report
                    report = self.engine.generate_text_report(exp)
                    with open(sample_dir / "report.txt", 'w', encoding='utf-8') as f:
                        f.write(report)
                    
                    # Save visualizations
                    try:
                        self.visualizer.create_dashboard(exp, str(sample_dir / "dashboard.png"))
                        self.visualizer.plot_dual_attention(exp, str(sample_dir / "attention.png"))
                    except Exception as viz_error:
                        print(f"  ⚠ Visualization error for sample {sample_count+1}: {viz_error}")
                    
                    # Check if prediction matches ground truth
                    match = "✓" if exp['prediction']['class'] == exp['ground_truth'] else "✗"
                    
                    print(f"  {match} Sample {sample_count+1}/{max_samples} - "
                          f"GT: {exp['ground_truth']}, "
                          f"Pred: {exp['prediction']['class']} ({exp['prediction']['probability']:.2%})")
                    
                    sample_count += 1
                    
                except Exception as e:
                    print(f"  ✗ Error processing sample {sample_count+1}: {e}")
                    sample_count += 1
            
            if sample_count >= max_samples:
                break
        
        # Save summary
        summary = {
            'total_samples': len(explanations),
            'smell_type': smell_name,
            'model_type': model_name,
            'correct_predictions': sum(1 for e in explanations if e['prediction']['class'] == e['ground_truth']),
            'accuracy': sum(1 for e in explanations if e['prediction']['class'] == e['ground_truth']) / len(explanations) if explanations else 0,
            'average_confidence': np.mean([e['prediction']['confidence'] for e in explanations]) if explanations else 0,
            'average_semantic_contribution': np.mean([e['branch_contributions']['semantic_weight'] for e in explanations]) if explanations else 0,
            'average_structural_contribution': np.mean([e['branch_contributions']['structural_weight'] for e in explanations]) if explanations else 0
        }
        
        with open(output_path / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"\n{'='*80}")
        print(f"✓ Generated {len(explanations)} explanations")
        print(f"✓ Accuracy: {summary['accuracy']:.2%}")
        print(f"✓ Avg Semantic Contribution: {summary['average_semantic_contribution']:.2%}")
        print(f"✓ Avg Structural Contribution: {summary['average_structural_contribution']:.2%}")
        print(f"✓ Results saved to: {output_dir}")
        print(f"{'='*80}\n")
        
        return explanations, summary
