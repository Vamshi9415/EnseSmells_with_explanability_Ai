"""
Training utilities and functions
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict
import os

from .metrics import calculate_metrics


def train_epoch(model: nn.Module, dataloader, criterion, optimizer, device) -> Tuple[float, Dict, Dict]:
    """
    Train for one epoch with gate statistics collection
    
    Args:
        model: Neural network model
        dataloader: Training data loader
        criterion: Loss function
        optimizer: Optimizer
        device: Device to use (cuda/cpu)
        
    Returns:
        Tuple of (average_loss, metrics_dict, gate_stats_dict)
    """
    model.train()
    total_loss = 0
    all_predictions = []
    all_labels = []
    all_gates = []  # Collect gate values for explainability
    
    for batch in dataloader:
        embeddings = batch['embedding'].to(device)
        metrics = batch['metrics'].to(device)
        labels = batch['label'].to(device).unsqueeze(1)
        
        # Forward pass with explainability enabled
        optimizer.zero_grad()
        predictions, semantic_attn, structural_attn, gates = model(embeddings, metrics, return_explanations=True)
        
        # Calculate loss
        loss = criterion(predictions, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        all_predictions.extend(predictions.detach().sigmoid().cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_gates.extend(gates.detach().cpu().numpy())  # Store gate values
    
    avg_loss = total_loss / len(dataloader)
    metrics = calculate_metrics(np.array(all_predictions), np.array(all_labels))
    
    # Compute gate statistics for explainability analysis
    all_gates = np.array(all_gates).squeeze()
    gate_stats = {
        'mean': float(all_gates.mean()),
        'std': float(all_gates.std()),
        'min': float(all_gates.min()),
        'max': float(all_gates.max()),
        'semantic_dominant_pct': float((all_gates > 0.6).mean() * 100),
        'structural_dominant_pct': float((all_gates < 0.4).mean() * 100),
        'balanced_pct': float(((all_gates >= 0.4) & (all_gates <= 0.6)).mean() * 100)
    }
    
    return avg_loss, metrics, gate_stats


def validate(model: nn.Module, dataloader, criterion, device) -> Tuple[float, Dict, Dict]:
    """
    Validate the model with gate statistics collection
    
    Args:
        model: Neural network model
        dataloader: Validation/test data loader
        criterion: Loss function
        device: Device to use (cuda/cpu)
        
    Returns:
        Tuple of (average_loss, metrics_dict, gate_stats_dict)
    """
    model.eval()
    total_loss = 0
    all_predictions = []
    all_labels = []
    all_gates = []  # Collect gate values for explainability
    
    with torch.no_grad():
        for batch in dataloader:
            embeddings = batch['embedding'].to(device)
            metrics = batch['metrics'].to(device)
            labels = batch['label'].to(device).unsqueeze(1)
            
            # Forward pass with explainability enabled
            predictions, semantic_attn, structural_attn, gates = model(embeddings, metrics, return_explanations=True)
            
            # Calculate loss
            loss = criterion(predictions, labels)
            
            total_loss += loss.item()
            all_predictions.extend(predictions.sigmoid().cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_gates.extend(gates.cpu().numpy())  # Store gate values
    
    avg_loss = total_loss / len(dataloader)
    metrics = calculate_metrics(np.array(all_predictions), np.array(all_labels))
    
    # Compute gate statistics for explainability analysis
    all_gates = np.array(all_gates).squeeze()
    gate_stats = {
        'mean': float(all_gates.mean()),
        'std': float(all_gates.std()),
        'min': float(all_gates.min()),
        'max': float(all_gates.max()),
        'semantic_dominant_pct': float((all_gates > 0.6).mean() * 100),
        'structural_dominant_pct': float((all_gates < 0.4).mean() * 100),
        'balanced_pct': float(((all_gates >= 0.4) & (all_gates <= 0.6)).mean() * 100)
    }
    
    return avg_loss, metrics, gate_stats


def train_model(model: nn.Module, train_loader, val_loader, criterion, optimizer, 
                scheduler, device, epochs: int, save_dir: str, 
                early_stopping_patience: int = 10) -> Dict:
    """
    Complete training loop with validation and model checkpointing
    
    Args:
        model: Neural network model
        train_loader: Training data loader
        val_loader: Validation data loader
        criterion: Loss function
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        device: Device to use (cuda/cpu)
        epochs: Number of training epochs
        save_dir: Directory to save checkpoints
        early_stopping_patience: Patience for early stopping
        
    Returns:
        Dictionary containing training history including gate statistics
    """
    best_val_f1 = -1.0
    patience_counter = 0
    history = {
        'train_loss': [], 'train_acc': [], 'train_f1': [], 'train_mcc': [],
        'val_loss': [], 'val_acc': [], 'val_f1': [], 'val_mcc': [],
        'train_gate_stats': [],  # Gate statistics for explainability
        'val_gate_stats': []
    }
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 50)
        
        # Train with gate statistics
        train_loss, train_metrics, train_gate_stats = train_epoch(model, train_loader, criterion, optimizer, device)
        
        # Validate with gate statistics
        val_loss, val_metrics, val_gate_stats = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        if scheduler is not None:
            scheduler.step(val_loss)
        
        # Store history including gate statistics
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_metrics['accuracy'])
        history['train_f1'].append(train_metrics['f1'])
        history['train_mcc'].append(train_metrics['mcc'])
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_metrics['accuracy'])
        history['val_f1'].append(val_metrics['f1'])
        history['val_mcc'].append(val_metrics['mcc'])
        history['train_gate_stats'].append(train_gate_stats)
        history['val_gate_stats'].append(val_gate_stats)
        
        # Print results
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_metrics['accuracy']:.4f} | Train F1: {train_metrics['f1']:.4f} | Train MCC: {train_metrics['mcc']:.4f}")
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_metrics['accuracy']:.4f} | Val F1: {val_metrics['f1']:.4f} | Val MCC: {val_metrics['mcc']:.4f}")
        print(f"Val Precision: {val_metrics['precision']:.4f} | Val Recall: {val_metrics['recall']:.4f} | Val AUC: {val_metrics['auc']:.4f}")
        
        # Print gate statistics every 5 epochs
        if epoch % 5 == 0 or epoch == epochs - 1:
            print(f"\n📊 Gate Analysis (Epoch {epoch+1}):")
            print(f"  Train - Mean: {train_gate_stats['mean']:.3f}, Std: {train_gate_stats['std']:.3f}")
            print(f"          Semantic-dom: {train_gate_stats['semantic_dominant_pct']:.1f}%, "
                  f"Balanced: {train_gate_stats['balanced_pct']:.1f}%, "
                  f"Struct-dom: {train_gate_stats['structural_dominant_pct']:.1f}%")
            print(f"  Val   - Mean: {val_gate_stats['mean']:.3f}, Std: {val_gate_stats['std']:.3f}")
            print(f"          Semantic-dom: {val_gate_stats['semantic_dominant_pct']:.1f}%, "
                  f"Balanced: {val_gate_stats['balanced_pct']:.1f}%, "
                  f"Struct-dom: {val_gate_stats['structural_dominant_pct']:.1f}%")
            
            # Warnings
            if val_gate_stats['std'] < 0.1:
                print("  ⚠️  WARNING: Gate variance very low - fusion may not be learning!")
        
        # Save best model with gate statistics
        if val_metrics['f1'] > best_val_f1:
            best_val_f1 = val_metrics['f1']
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': best_val_f1,
                'val_metrics': val_metrics,
                'val_gate_stats': val_gate_stats,  # Save gate statistics
                'history': history  # Save full history including gate stats
            }
            
            save_path = os.path.join(save_dir, 'best_model.pth')
            torch.save(checkpoint, save_path)
            print(f"[OK] Saved best model with F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{early_stopping_patience}")
            
            if patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
    
    return history


def save_checkpoint(model: nn.Module, optimizer, epoch: int, metrics: Dict, 
                   save_path: str):
    """
    Save model checkpoint
    
    Args:
        model: Neural network model
        optimizer: Optimizer
        epoch: Current epoch
        metrics: Metrics dictionary
        save_path: Path to save checkpoint
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, save_path)
    
    print(f"[OK] Checkpoint saved to {save_path}")
def load_checkpoint(model: nn.Module, checkpoint_path: str, device):
    """
    Load model checkpoint
    
    Args:
        model: Neural network model
        checkpoint_path: Path to checkpoint file
        device: Device to load model to
        
    Returns:
        Loaded model and metrics
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"[OK] Model loaded from {checkpoint_path}")
    print(f"  Epoch: {checkpoint['epoch']}")
    if 'metrics' in checkpoint:
        print(f"  Metrics: {checkpoint['metrics']}")
    return model, checkpoint
