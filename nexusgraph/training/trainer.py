"""
Training Utilities for Graph Neural Networks
=============================================
Provides training and evaluation functions.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Dict, List, Optional, Callable, Tuple
import numpy as np
from collections import defaultdict
import time


class EarlyStopping:
    """
    Early stopping handler.
    
    Stops training when validation loss stops improving.
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as improvement
        mode: 'min' or 'max'
    """
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'min',
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0
    
    def __call__(self, score: float, epoch: int) -> bool:
        """
        Check if training should stop.
        
        Args:
            score: Current validation score
            epoch: Current epoch
            
        Returns:
            True if training should stop
        """
        if self.best_score is None:
            self.best_score = score
            self.best_epoch = epoch
            return False
        
        if self.mode == 'min':
            improved = score < (self.best_score - self.min_delta)
        else:
            improved = score > (self.best_score + self.min_delta)
        
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
        
        return False


class MetricsTracker:
    """Tracks training and validation metrics."""
    
    def __init__(self):
        self.metrics = defaultdict(list)
        self.history = defaultdict(list)
    
    def update(self, **kwargs):
        """Update current metrics."""
        for key, value in kwargs.items():
            self.metrics[key].append(value)
    
    def commit(self, epoch: int):
        """Commit current metrics to history."""
        for key, values in self.metrics.items():
            if len(values) > 0:
                self.history[f'{key}_epoch'].append(epoch)
                self.history[key].append(np.mean(values))
        self.metrics.clear()
    
    def get_history(self, key: str) -> List[float]:
        """Get metric history."""
        return self.history.get(key, [])
    
    def summary(self) -> Dict[str, float]:
        """Get latest metrics."""
        summary = {}
        for key in self.history:
            if len(self.history[key]) > 0:
                summary[key] = self.history[key][-1]
        return summary


class Trainer:
    """
    Generic trainer for GNN models.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        criterion: Loss function
        device: Device to train on
        early_stopping: Optional early stopping handler
        logger: Optional logger
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: Optional[Callable] = None,
        device: Optional[torch.device] = None,
        early_stopping: Optional[EarlyStopping] = None,
        logger: Optional[Callable] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.criterion = criterion or nn.CrossEntropyLoss()
        self.device = device or torch.device('cpu')
        self.early_stopping = early_stopping
        self.logger = logger
        
        self.model.to(self.device)
        self.metrics = MetricsTracker()
    
    def train_epoch(
        self,
        data: Dict[str, Tensor],
        mask: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            data: Input data dictionary
            mask: Optional training mask
            
        Returns:
            Training metrics
        """
        self.model.train()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        x = data['x'].to(self.device)
        edge_index = data['edge_index'].to(self.device)
        y = data['y'].to(self.device)
        
        if mask is not None:
            mask = mask.to(self.device)
            x = x[mask]
            edge_index = edge_index
            y = y[mask]
        
        self.optimizer.zero_grad()
        
        out = self.model(x, edge_index)
        loss = self.criterion(out, y)
        
        loss.backward()
        self.optimizer.step()
        
        total_loss += loss.item() * len(y)
        preds = out.argmax(dim=-1)
        total_correct += (preds == y).sum().item()
        total_samples += len(y)
        
        return {
            'loss': total_loss / total_samples,
            'accuracy': total_correct / total_samples,
        }
    
    @torch.no_grad()
    def evaluate(
        self,
        data: Dict[str, Tensor],
        mask: Optional[Tensor] = None,
    ) -> Dict[str, float]:
        """
        Evaluate model.
        
        Args:
            data: Input data
            mask: Optional evaluation mask
            
        Returns:
            Evaluation metrics
        """
        self.model.eval()
        total_loss = 0
        total_correct = 0
        total_samples = 0
        
        x = data['x'].to(self.device)
        edge_index = data['edge_index'].to(self.device)
        y = data['y'].to(self.device)
        
        if mask is not None:
            mask = mask.to(self.device)
            x = x[mask]
            y = y[mask]
        
        out = self.model(x, edge_index)
        loss = self.criterion(out, y)
        
        total_loss = loss.item() * len(y)
        preds = out.argmax(dim=-1)
        total_correct = (preds == y).sum().item()
        total_samples = len(y)
        
        return {
            'loss': total_loss / total_samples,
            'accuracy': total_correct / total_samples,
        }
    
    def fit(
        self,
        train_data: Dict[str, Tensor],
        val_data: Dict[str, Tensor],
        epochs: int = 100,
        train_mask: Optional[Tensor] = None,
        val_mask: Optional[Tensor] = None,
        log_interval: int = 10,
    ) -> Dict[str, List[float]]:
        """
        Full training loop.
        
        Args:
            train_data: Training data
            val_data: Validation data
            epochs: Number of epochs
            train_mask: Training mask
            val_mask: Validation mask
            log_interval: Logging interval
            
        Returns:
            Training history
        """
        for epoch in range(1, epochs + 1):
            start_time = time.time()
            
            # Train
            train_metrics = self.train_epoch(train_data, train_mask)
            
            # Validate
            val_metrics = self.evaluate(val_data, val_mask)
            
            epoch_time = time.time() - start_time
            
            # Log
            if self.logger and epoch % log_interval == 0:
                msg = (f"Epoch {epoch}/{epochs} | "
                       f"Train Loss: {train_metrics['loss']:.4f}, "
                       f"Train Acc: {train_metrics['accuracy']:.4f} | "
                       f"Val Loss: {val_metrics['loss']:.4f}, "
                       f"Val Acc: {val_metrics['accuracy']:.4f} | "
                       f"Time: {epoch_time:.2f}s")
                self.logger(msg)
            
            # Update metrics
            self.metrics.update(
                train_loss=train_metrics['loss'],
                train_acc=train_metrics['accuracy'],
                val_loss=val_metrics['loss'],
                val_acc=val_metrics['accuracy'],
            )
            self.metrics.commit(epoch)
            
            # Early stopping
            if self.early_stopping:
                if self.early_stopping(val_metrics['loss'], epoch):
                    if self.logger:
                        self.logger(f"Early stopping at epoch {epoch}")
                    break
        
        return self.metrics.history
    
    @torch.no_grad()
    def predict(
        self,
        data: Dict[str, Tensor],
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Make predictions.
        
        Args:
            data: Input data
            mask: Optional prediction mask
            
        Returns:
            Predicted labels
        """
        self.model.eval()
        
        x = data['x'].to(self.device)
        edge_index = data['edge_index'].to(self.device)
        
        out = self.model(x, edge_index)
        return out.argmax(dim=-1)
    
    @torch.no_grad()
    def predict_proba(
        self,
        data: Dict[str, Tensor],
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Get prediction probabilities.
        
        Args:
            data: Input data
            mask: Optional mask
            
        Returns:
            Class probabilities
        """
        self.model.eval()
        
        x = data['x'].to(self.device)
        edge_index = data['edge_index'].to(self.device)
        
        out = self.model(x, edge_index)
        return F.softmax(out, dim=-1)


class LinkPredictionTrainer(Trainer):
    """Trainer for link prediction tasks."""
    
    def train_epoch(
        self,
        positive_edges: Tensor,
        negative_edges: Tensor,
    ) -> Dict[str, float]:
        """Train on edge pairs."""
        self.model.train()
        
        pos_edges = positive_edges.to(self.device)
        neg_edges = negative_edges.to(self.device)
        
        self.optimizer.zero_grad()
        
        # Get embeddings
        z = self.model.encode(self.data['x'].to(self.device), 
                             self.data['edge_index'].to(self.device))
        
        # Positive scores
        pos_score = self.model.decode(z, pos_edges)
        pos_loss = F.binary_cross_entropy(pos_score, torch.ones_like(pos_score))
        
        # Negative scores
        neg_score = self.model.decode(z, neg_edges)
        neg_loss = F.binary_cross_entropy(neg_score, torch.zeros_like(neg_score))
        
        loss = pos_loss + neg_loss
        
        loss.backward()
        self.optimizer.step()
        
        return {'loss': loss.item(), 'pos_score': pos_score.mean().item()}
    
    def set_data(self, data: Dict[str, Tensor]):
        """Set graph data for link prediction."""
        self.data = data


class KnowledgeGraphTrainer:
    """Trainer for knowledge graph embedding models."""
    
    def __init__(
        self,
        model,
        optimizer: torch.optim.Optimizer,
        device: Optional[torch.device] = None,
        margin: float = 1.0,
    ):
        self.model = model
        self.optimizer = optimizer
        self.device = device or torch.device('cpu')
        self.margin = margin
        
        self.model.to(self.device)
    
    def train_epoch(
        self,
        positive_triplets: Tensor,
        negative_triplets: Tensor,
    ) -> Dict[str, float]:
        """Train on triplet pairs."""
        self.model.train()
        
        pos = positive_triplets.to(self.device)
        neg = negative_triplets.to(self.device)
        
        self.optimizer.zero_grad()
        
        loss = self.model.ranking_loss(pos, neg)
        
        loss.backward()
        self.optimizer.step()
        
        return {'loss': loss.item()}
    
    @torch.no_grad()
    def evaluate(
        self,
        head: Tensor,
        relation: Tensor,
        tail: Tensor,
        all_entities: Tensor,
    ) -> Dict[str, float]:
        """Evaluate link prediction."""
        self.model.eval()
        
        head = head.to(self.device)
        relation = relation.to(self.device)
        tail = tail.to(self.device)
        all_entities = all_entities.to(self.device)
        
        # Get embeddings
        h = self.model.entity_embedding(head)
        r = self.model.relation_embedding(relation)
        t = self.model.entity_embedding(tail)
        
        # Rank tails
        scores = torch.zeros(len(all_entities))
        for i, e in enumerate(all_entities):
            e_emb = self.model.entity_embedding(e.unsqueeze(0))
            scores[i] = torch.norm(h + r - e_emb, p=2)
        
        # Compute metrics
        true_tail_rank = (scores < scores[t]).sum().item() + 1
        hits_at_10 = (scores < scores[t]).sum().item() < 10
        
        return {
            'mrr': 1.0 / true_tail_rank,
            'hits@10': float(hits_at_10),
        }


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: Dict[str, float],
    path: str,
):
    """Save training checkpoint."""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
    }, path)


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
) -> Tuple[int, Dict[str, float]]:
    """Load training checkpoint."""
    checkpoint = torch.load(path)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint['epoch'], checkpoint['metrics']
