import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple

class ExplainabilityVisualizer:
    """Visualize and interpret attention mechanisms"""
    
    def __init__(self, metric_names: List[str] = None):
        self.metric_names = metric_names or [f"Metric_{i}" for i in range(24)]
    
    def plot_dual_attention(self, semantic_attn, structural_attn, 
                           code_tokens=None, save_path=None):
        """
        Create side-by-side visualization of both attention mechanisms
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Semantic Attention Heatmap
        sns.heatmap(semantic_attn, ax=axes[0], cmap='YlOrRd', 
                   cbar_kws={'label': 'Attention Weight'})
        axes[0].set_title('Semantic (Code) Attention')
        axes[0].set_xlabel('Token Position')
        
        # Structural Attention Bar Chart
        axes[1].barh(self.metric_names, structural_attn[0])
        axes[1].set_title('Structural (Metrics) Attention')
        axes[1].set_xlabel('Attention Weight')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_text_explanation(self, explanations: Dict) -> str:
        """
        Generate natural language explanation
        """
        pred = explanations['prediction']
        sem_contrib = explanations['semantic_contribution']
        str_contrib = explanations['structural_contribution']
        
        smell_status = "has a code smell" if pred > 0.5 else "is clean"
        
        explanation = f"""
=== Code Smell Detection Explanation ===

Prediction: {pred:.2%} - Code {smell_status}

Model Decision Breakdown:
- Semantic (Code Pattern) Weight: {sem_contrib:.2%}
- Structural (Metrics) Weight: {str_contrib:.2%}

Top Contributing Code Regions:
"""
        for pos, weight in explanations['important_code_positions'][:5]:
            explanation += f"  - Token position {pos}: {weight:.3f}\n"
        
        explanation += "\nTop Contributing Metrics:\n"
        for idx, weight in explanations['important_metrics'][:5]:
            metric_name = self.metric_names[idx] if idx < len(self.metric_names) else f"Metric_{idx}"
            explanation += f"  - {metric_name}: {weight:.3f}\n"
        
        return explanation
    
    def create_dashboard(self, explanations: Dict, code_tokens: List[str] = None):
        """
        Comprehensive visualization dashboard
        """
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
        
        # 1. Overall Prediction
        ax1 = fig.add_subplot(gs[0, :])
        prediction = explanations['prediction']
        ax1.barh(['Prediction'], [prediction], color='red' if prediction > 0.5 else 'green')
        ax1.set_xlim(0, 1)
        ax1.set_title(f'Smell Probability: {prediction:.2%}')
        
        # 2. Branch Contributions
        ax2 = fig.add_subplot(gs[1, 0])
        contributions = [
            explanations['semantic_contribution'],
            explanations['structural_contribution']
        ]
        ax2.pie(contributions, labels=['Semantic', 'Structural'], 
               autopct='%1.1f%%', startangle=90)
        ax2.set_title('Branch Contribution')
        
        # 3. Semantic Attention
        ax3 = fig.add_subplot(gs[1, 1])
        sem_attn = explanations['semantic_attention'][0][:50]  # First 50 tokens
        ax3.plot(sem_attn)
        ax3.set_title('Semantic Attention Distribution')
        ax3.set_xlabel('Token Position')
        ax3.set_ylabel('Attention Weight')
        
        # 4. Structural Attention
        ax4 = fig.add_subplot(gs[2, :])
        str_attn = explanations['structural_attention'][0]
        ax4.barh(self.metric_names, str_attn)
        ax4.set_title('Structural Metrics Attention')
        ax4.set_xlabel('Attention Weight')
        
        plt.suptitle('Model Explainability Dashboard', fontsize=16, y=0.995)
        return fig