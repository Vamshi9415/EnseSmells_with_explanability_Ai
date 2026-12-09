"""
Training Loop with Explainability Integration

Demonstrates how to:
1. Monitor gate behavior during training
2. Apply attention regularization for better interpretability
3. Track modality contributions across epochs

This is what makes your system truly "explainable by design" rather than
just "explainable post-hoc".
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from EnseSmells import EnseSmells


def train_with_explainability_monitoring(
    model: EnseSmells,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 50,
    device: str = 'cuda',
    # Explainability settings
    monitor_gates: bool = True,
    use_attention_regularization: bool = False,
    attention_reg_weight: float = 0.01,
    gate_reg_weight: float = 0.001,
):
    """
    Training loop that integrates explainability monitoring.
    
    Args:
        model: EnseSmells model
        train_loader: Training data loader
        val_loader: Validation data loader
        num_epochs: Number of training epochs
        device: Device to train on
        monitor_gates: If True, log gate statistics each epoch
        use_attention_regularization: If True, add attention entropy loss
        attention_reg_weight: Weight for attention regularization
        gate_reg_weight: Weight for gate regularization
    """
    
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.BCEWithLogitsLoss()
    
    # Track explainability metrics over time
    gate_history = []
    
    for epoch in range(num_epochs):
        # =====================
        # Training Phase
        # =====================
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        
        for batch in train_loader:
            embeddings = batch['embeddings'].to(device)
            metrics = batch['metrics'].to(device)
            labels = batch['labels'].to(device).float()
            
            optimizer.zero_grad()
            
            # Forward pass with explanations enabled
            predictions, sem_attn, str_attn, gates = model(
                embeddings, metrics, return_explanations=True
            )
            
            # Primary classification loss
            loss = criterion(predictions.squeeze(), labels)
            
            # Optional: Add attention regularization
            if use_attention_regularization:
                # Encourage sparse attention (better interpretability)
                sem_entropy = model.attention_entropy_loss(sem_attn)
                str_entropy = model.attention_entropy_loss(str_attn)
                
                loss += attention_reg_weight * (sem_entropy + str_entropy)
                
                # Prevent gate saturation (keep gates diverse)
                gate_reg = model.gate_regularization_loss(gates)
                loss += gate_reg_weight * gate_reg
            
            loss.backward()
            optimizer.step()
            
            # Metrics
            train_loss += loss.item()
            preds_binary = (torch.sigmoid(predictions) > 0.5).float()
            train_acc += (preds_binary.squeeze() == labels).float().mean().item()
        
        train_loss /= len(train_loader)
        train_acc /= len(train_loader)
        
        # =====================
        # Validation Phase
        # =====================
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        
        with torch.no_grad():
            for batch in val_loader:
                embeddings = batch['embeddings'].to(device)
                metrics = batch['metrics'].to(device)
                labels = batch['labels'].to(device).float()
                
                predictions, _, _, _ = model(
                    embeddings, metrics, return_explanations=False
                )
                
                loss = criterion(predictions.squeeze(), labels)
                val_loss += loss.item()
                
                preds_binary = (torch.sigmoid(predictions) > 0.5).float()
                val_acc += (preds_binary.squeeze() == labels).float().mean().item()
        
        val_loss /= len(val_loader)
        val_acc /= len(val_loader)
        
        # =====================
        # Explainability Monitoring
        # =====================
        if monitor_gates and epoch % 5 == 0:
            gate_stats = model.compute_gate_statistics(train_loader, device)
            gate_history.append({
                'epoch': epoch,
                **gate_stats
            })
            
            print(f"\n[Epoch {epoch}] Gate Analysis:")
            print(f"  Mean gate value: {gate_stats['mean']:.3f} (0=struct, 1=semantic)")
            print(f"  Semantic-dominant samples: {gate_stats['semantic_dominant_pct']:.1f}%")
            print(f"  Structural-dominant samples: {gate_stats['structural_dominant_pct']:.1f}%")
            print(f"  Balanced samples: {gate_stats['balanced_pct']:.1f}%")
            
            # Alert if gates are saturating (bad for explainability)
            if gate_stats['std'] < 0.1:
                print("  ⚠️  WARNING: Gates have low variance - model may not be learning fusion!")
        
        print(f"Epoch {epoch}/{num_epochs} - "
              f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
    
    return gate_history


def analyze_sample_explanation(model, sample_data, device='cuda'):
    """
    Detailed explanation analysis for a single sample during training.
    
    Use this to debug specific predictions or monitor interpretability quality.
    """
    model.eval()
    
    embeddings = sample_data['embeddings'].unsqueeze(0).to(device)
    metrics = sample_data['metrics'].unsqueeze(0).to(device)
    
    explanations = model.get_explanations(embeddings, metrics, threshold=0.1)
    
    print("\n" + "="*60)
    print("SAMPLE EXPLANATION ANALYSIS")
    print("="*60)
    print(f"Prediction: {explanations['prediction']:.3f}")
    print(f"\nModality Contributions:")
    print(f"  Semantic (code):      {explanations['semantic_contribution']:.1%}")
    print(f"  Structural (metrics): {explanations['structural_contribution']:.1%}")
    
    print(f"\nImportant Code Positions ({len(explanations['important_code_positions'])} total):")
    for pos, weight in explanations['important_code_positions'][:5]:
        print(f"  Position {pos}: {weight:.3f}")
    
    print(f"\nImportant Metrics ({len(explanations['important_metrics'])} total):")
    for idx, weight in explanations['important_metrics']:
        print(f"  Metric {idx}: {weight:.3f}")
    
    return explanations


# ============================================================
# Example Usage
# ============================================================

if __name__ == "__main__":
    # Initialize model
    model = EnseSmells(embedding_dim=128, input_metrics=20)
    
    # Example: Train with explainability monitoring
    # gate_history = train_with_explainability_monitoring(
    #     model=model,
    #     train_loader=train_loader,
    #     val_loader=val_loader,
    #     num_epochs=50,
    #     monitor_gates=True,
    #     use_attention_regularization=True,
    #     attention_reg_weight=0.01
    # )
    
    # Example: Analyze specific sample
    # sample = next(iter(train_loader))
    # explanations = analyze_sample_explanation(model, sample)
    
    pass
