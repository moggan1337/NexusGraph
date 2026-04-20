"""
Message Passing Neural Network Model
=====================================
Complete MPN model for graph property prediction.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List, Dict, Callable
from nexusgraph.core.layers import MessagePassingLayer, SetTransformerLayer


class MPNNet(nn.Module):
    """
    Message Passing Neural Network for graph-level prediction.
    
    Uses message passing with learnable message and update functions.
    
    Args:
        node_features_dim: Input node feature dimension
        edge_features_dim: Input edge feature dimension (if any)
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of message passing layers
        dropout: Dropout probability
        message_type: Message function type
        update_type: Update function type
        aggregation: Neighbor aggregation method
    """
    
    def __init__(
        self,
        node_features_dim: int,
        hidden_channels: int = 256,
        out_channels: int = 1,
        num_layers: int = 3,
        dropout: float = 0.2,
        message_type: str = "mlp",
        update_type: str = "mlp",
        aggregation: str = "sum",
        edge_features_dim: Optional[int] = None,
    ):
        super().__init__()
        
        self.node_features_dim = node_features_dim
        self.edge_features_dim = edge_features_dim
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        
        # Input embedding
        self.node_embedding = nn.Linear(node_features_dim, hidden_channels)
        
        if edge_features_dim is not None:
            self.edge_embedding = nn.Linear(edge_features_dim, hidden_channels)
        
        # Message passing layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(MessagePassingLayer(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                message_type=message_type,
                update_type=update_type,
                aggregation=aggregation,
                edge_features_dim=hidden_channels if edge_features_dim else None,
                dropout=dropout,
            ))
        
        # Output layers
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_attr: Optional[Tensor] = None,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x node_features_dim)
            edge_index: Edge connectivity (2 x num_edges)
            edge_attr: Edge features (num_edges x edge_features_dim)
            batch: Batch assignment vector for graph-level pooling
            
        Returns:
            Graph-level predictions (batch_size x out_channels)
        """
        # Embed node features
        x = self.node_embedding(x)
        x = F.relu(x)
        x = self.dropout(x)
        
        # Embed edge features if provided
        edge_attr_embedded = None
        if edge_attr is not None and self.edge_embedding is not None:
            edge_attr_embedded = self.edge_embedding(edge_attr)
            edge_attr_embedded = F.relu(edge_attr_embedded)
        
        # Message passing
        for conv in self.convs:
            x = conv(x, edge_index, edge_attr_embedded)
        
        # Graph-level pooling
        if batch is not None:
            out = self._graph_pooling(x, batch)
        else:
            out = x.mean(dim=0, keepdim=True)
        
        # Output prediction
        out = self.mlp(out)
        
        return out
    
    def _graph_pooling(
        self,
        x: Tensor,
        batch: Tensor,
        pooling: str = 'mean',
    ) -> Tensor:
        """
        Pool node features to graph-level representation.
        
        Args:
            x: Node features (num_nodes x hidden)
            batch: Batch assignment (num_nodes,)
            pooling: Pooling method ('mean', 'sum', 'max', 'attention')
        """
        num_graphs = batch.max().item() + 1
        
        if pooling == 'mean':
            out = torch.zeros(num_graphs, x.shape[1], device=x.device)
            for i in range(num_graphs):
                mask = batch == i
                out[i] = x[mask].mean(dim=0)
        
        elif pooling == 'sum':
            out = torch.zeros(num_graphs, x.shape[1], device=x.device)
            for i in range(num_graphs):
                mask = batch == i
                out[i] = x[mask].sum(dim=0)
        
        elif pooling == 'max':
            out = torch.full((num_graphs, x.shape[1]), float('-inf'), device=x.device)
            for i in range(num_graphs):
                mask = batch == i
                out[i] = x[mask].max(dim=0)[0]
            out = torch.where(torch.isinf(out), torch.zeros_like(out), out)
        
        else:
            raise ValueError(f"Unknown pooling: {pooling}")
        
        return out
    
    def __repr__(self) -> str:
        return (f"MPNNet(node_dim={self.node_features_dim}, "
                f"hidden={self.hidden_channels}, layers={self.num_layers})")


class DeepMPN(nn.Module):
    """
    Deep Message Passing Network with residual connections.
    
    Features:
        - Residual connections between layers
        - Batch normalization
        - Deep aggregation
    
    Args:
        node_features_dim: Input node feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of MPN layers
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        node_features_dim: int,
        hidden_channels: int = 256,
        out_channels: int = 1,
        num_layers: int = 6,
        dropout: float = 0.2,
    ):
        super().__init__()
        
        self.node_embedding = nn.Linear(node_features_dim, hidden_channels)
        self.bn_input = nn.BatchNorm1d(hidden_channels)
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        for _ in range(num_layers):
            self.convs.append(MessagePassingLayer(
                in_channels=hidden_channels,
                out_channels=hidden_channels,
                dropout=dropout,
            ))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        self.output = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass with residual connections."""
        x = self.node_embedding(x)
        x = self.bn_input(x)
        x = F.relu(x)
        
        h = x
        
        for conv, bn in zip(self.convs, self.bns):
            h_new = conv(h, edge_index)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = self.dropout(h_new)
            
            # Residual connection
            h = h + h_new
        
        # Pooling
        if batch is not None:
            out = torch.zeros(batch.max().item() + 1, h.shape[1], device=h.device)
            for i in range(batch.max().item() + 1):
                mask = batch == i
                out[i] = h[mask].mean(dim=0)
        else:
            out = h.mean(dim=0, keepdim=True)
        
        return self.output(out)


class SetTransformerMPN(nn.Module):
    """
    Message Passing Network using Set Transformers for aggregation.
    
    Args:
        node_features_dim: Input node feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_heads: Number of attention heads
        num_layers: Number of layers
    """
    
    def __init__(
        self,
        node_features_dim: int,
        hidden_channels: int = 256,
        out_channels: int = 1,
        num_heads: int = 4,
        num_layers: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        
        self.node_embedding = nn.Linear(node_features_dim, hidden_channels)
        
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(SetTransformerLayer(
                channels=hidden_channels,
                num_heads=num_heads,
                dropout=dropout,
            ))
        
        self.output = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_channels, out_channels),
        )
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass using Set Transformer layers."""
        x = self.node_embedding(x)
        
        for conv in self.convs:
            x = conv(x, edge_index, x.shape[0])
        
        if batch is not None:
            out = torch.zeros(batch.max().item() + 1, x.shape[1], device=x.device)
            for i in range(batch.max().item() + 1):
                mask = batch == i
                out[i] = x[mask].mean(dim=0)
        else:
            out = x.mean(dim=0, keepdim=True)
        
        return self.output(out)
