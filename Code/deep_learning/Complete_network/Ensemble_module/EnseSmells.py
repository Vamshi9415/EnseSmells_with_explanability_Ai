import torch
import torch.nn as nn
import sys
import os
import torch.nn.functional as F
current_dir = os.path.dirname(os.path.abspath(__file__))
complete_network_dir = os.path.dirname(current_dir)
if complete_network_dir not in sys.path:
    sys.path.insert(0, complete_network_dir)

from semantic_module.SemanticModule import SemanticModule
from structural_module.StructuralModule import StructuralModule

class GatedFusion(nn.Module):
    """
    Intelligent fusion of two modalities (Code + Metrics).
    Learns to weigh each branch dynamically per sample.
    
    Returns gate weights for explainability during both training and inference.
    """
    def __init__(self, dim_a, dim_b, hidden_dim):
        super().__init__()
        # Project both inputs to the same hidden dimension
        self.project_a = nn.Linear(dim_a, hidden_dim)
        self.project_b = nn.Linear(dim_b, hidden_dim)
        
        # The Gate Network: Decides 'z' (weight 0 to 1) based on concatenated inputs
        self.gate_net = nn.Sequential(
            nn.Linear(dim_a + dim_b, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        
    def forward(self, a, b, return_gate=False):
        """
        Args:
            a: Semantic features (batch, 100)
            b: Structural features (batch, 24)
            return_gate: If True, return gate weights for explainability
            
        Returns:
            fused: Fused features (batch, hidden_dim)
            gate: Gate weights (batch, 1) - only if return_gate=True
        """
        h_a = F.relu(self.project_a(a)) # shape: (batch, hidden_dim)
        h_b = F.relu(self.project_b(b)) # shape: (batch, hidden_dim)
        
        # Calculate Gate z
        # Concatenate raw inputs to decide weights
        cat_inputs = torch.cat([a, b], dim=1)
        z = self.gate_net(cat_inputs) # shape: (batch, 1)
        
        # Weighted combination: z * A + (1-z) * B
        fused = z * h_a + (1 - z) * h_b
        
        if return_gate:
            return fused, z
        return fused

class EnseSmells(nn.Module):
    '''
    Ensemble Model with Gated Fusion
    '''
    def __init__(self, embedding_dim, input_metrics):
        super().__init__()
        
        # 1. Semantic Branch (Code)
        self.semantic = SemanticModule(
            embedding_dim=embedding_dim,
            output_features=100
        )
        
        # 2. Structural Branch (Metrics)
        self.structural = StructuralModule(
            input_metrics=input_metrics,
            output_features=24,
            attention_dimension=32,
            hidden_layer_dim=64
        )
        
        # 3. Gated Fusion
        # Fuses 100 (Semantic) + 24 (Structural) -> 64 fused features
        self.fusion = GatedFusion(dim_a=100, dim_b=24, hidden_dim=64)
        
        # 4. Final Classifier
        self.classifier = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 1)
            # No Sigmoid here if using BCEWithLogitsLoss
        )
    
    def forward(self, embeddings, metrics, return_explanations=False):
        """
        Forward pass with optional explainability outputs.
        
        Args:
            embeddings: Code embeddings (batch, seq_len, embed_dim)
            metrics: Structural metrics (batch, num_metrics)
            return_explanations: If True, return gate weights for explainability
            
        Returns:
            prediction: Model prediction (batch, 1)
            sem_attn: Semantic attention weights (batch, seq_len)
            str_attn: Structural attention weights (batch, num_metrics)
            gate: Gate weights (batch, 1) - only if return_explanations=True
        """
        # Get features from both branches
        sem_feat, sem_attn = self.semantic(embeddings)
        str_feat, str_attn = self.structural(metrics)
        
        # Intelligent Fusion
        if return_explanations:
            fused_features, gate = self.fusion(sem_feat, str_feat, return_gate=True)
        else:
            fused_features = self.fusion(sem_feat, str_feat, return_gate=False)
        
        # Classification
        prediction = self.classifier(fused_features)
        
        if return_explanations:
            return prediction, sem_attn, str_attn, gate
        return prediction, sem_attn, str_attn
    
    def get_explanations(self, embeddings, metrics, threshold=0.1):
        """
        Generate human-readable explanations from attention weights.
        
        Uses a SINGLE forward pass to ensure explanations are faithful 
        to the actual decision path (no redundant computation).
        
        Args:
            embeddings: Input code embeddings (1, seq_len, embed_dim)
            metrics: Input structural metrics (1, num_metrics)
            threshold: Minimum attention weight to consider important
            
        Returns:
           dict with explanation components
        """
        with torch.no_grad():
            # Single forward pass with explanations enabled
            prediction, sem_attn, str_attn, gate_weight = self.forward(
                embeddings, metrics, return_explanations=True
            )
            
            explanations = {
                'prediction': torch.sigmoid(prediction).item(),
                'semantic_contribution': gate_weight.item(),
                'structural_contribution': 1 - gate_weight.item(),
                'semantic_attention': sem_attn.cpu().numpy(),
                'structural_attention': str_attn.cpu().numpy(),
                'important_code_positions': self._get_important_positions(sem_attn, threshold),
                'important_metrics': self._get_important_metrics(str_attn, threshold)
            }
            
            return explanations
        
        
    def _get_important_positions(self, attention, threshold):
        """
        Extract code positions with attention > threshold.
        
        Handles both batch and single-sample cases safely.
        """
        attention = attention.squeeze(0)  # (seq_len,)
        indices = (attention > threshold).nonzero(as_tuple=True)[0]
        return [(i.item(), attention[i].item()) for i in indices]
    
    def _get_important_metrics(self, attention, threshold):
        """
        Extract metrics with attention > threshold.
        
        Handles both batch and single-sample cases safely.
        """
        attention = attention.squeeze(0)  # (num_metrics,)
        indices = (attention > threshold).nonzero(as_tuple=True)[0]
        return [(i.item(), attention[i].item()) for i in indices]
    
    # ============================================================
    # Training-Time Explainability Utilities
    # ============================================================
    
    def compute_gate_statistics(self, dataloader, device='cuda'):
        """
        Compute gate statistics over entire dataset.
        
        Useful for monitoring during training:
        - Are gates learning meaningful patterns?
        - Is one modality being ignored?
        - Are gates saturating (all 0 or all 1)?
        
        Args:
            dataloader: PyTorch DataLoader
            device: Device to run on
            
        Returns:
            dict with gate statistics
        """
        self.eval()
        gate_values = []
        
        with torch.no_grad():
            for batch in dataloader:
                embeddings = batch['embeddings'].to(device)
                metrics = batch['metrics'].to(device)
                
                _, _, _, gates = self.forward(embeddings, metrics, return_explanations=True)
                gate_values.append(gates.cpu())
        
        gate_values = torch.cat(gate_values, dim=0).squeeze()
        
        return {
            'mean': gate_values.mean().item(),
            'std': gate_values.std().item(),
            'min': gate_values.min().item(),
            'max': gate_values.max().item(),
            'median': gate_values.median().item(),
            'semantic_dominant_pct': (gate_values > 0.6).float().mean().item() * 100,
            'structural_dominant_pct': (gate_values < 0.4).float().mean().item() * 100,
            'balanced_pct': ((gate_values >= 0.4) & (gate_values <= 0.6)).float().mean().item() * 100
        }
    
    def attention_entropy_loss(self, attention_weights, reduction='mean'):
        """
        Regularization loss to encourage sparse attention.
        
        Lower entropy = more focused attention = better interpretability.
        
        Args:
            attention_weights: Attention tensor (batch, seq_len)
            reduction: 'mean', 'sum', or 'none'
            
        Returns:
            entropy: Scalar or tensor depending on reduction
        """
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        entropy = -(attention_weights * torch.log(attention_weights + eps)).sum(dim=1)
        
        if reduction == 'mean':
            return entropy.mean()
        elif reduction == 'sum':
            return entropy.sum()
        else:
            return entropy
    
    def gate_regularization_loss(self, gates, target_sparsity=0.5, reduction='mean'):
        """
        Regularization loss to prevent gate saturation.
        
        Encourages gates to use the full [0, 1] range rather than
        collapsing to always 0 or always 1.
        
        Args:
            gates: Gate values (batch, 1)
            target_sparsity: Target mean gate value (0.5 = balanced)
            reduction: 'mean', 'sum', or 'none'
            
        Returns:
            loss: Scalar or tensor depending on reduction
        """
        # L2 loss from target
        loss = (gates.mean() - target_sparsity) ** 2
        
        # Alternatively, you can use variance penalty to encourage diversity:
        # loss = -gates.var()  # Negative because we want to maximize variance
        
        if reduction == 'mean':
            return loss.mean()
        elif reduction == 'sum':
            return loss.sum()
        else:
            return loss