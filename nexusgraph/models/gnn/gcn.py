"""
Graph Convolutional Network Model
=================================
Complete GCN model for node classification and graph-level tasks.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List, Dict, Callable
from nexusgraph.core.layers import GCNConv, ChebConv


class GCN(nn.Module):
    """
    Graph Convolutional Network for node classification.
    
    Architecture:
        Input -> [GCNConv -> Activation -> Dropout] x num_layers -> Output
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension (number of classes)
        num_layers: Number of GCN layers
        dropout: Dropout probability
        activation: Activation function
        batch_norm: Whether to use batch normalization
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        dropout: float = 0.5,
        activation: Optional[Callable] = F.relu,
        batch_norm: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList() if batch_norm else None
        
        # First layer
        self.convs.append(GCNConv(in_channels, hidden_channels, activation=activation))
        if batch_norm:
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_channels, hidden_channels, activation=activation))
            if batch_norm:
                self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        # Output layer
        self.convs.append(GCNConv(hidden_channels, out_channels, activation=None))
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """
        Forward pass.
        
        Args:
            x: Node features (num_nodes x in_channels)
            edge_index: Edge connectivity (2 x num_edges)
            edge_weight: Optional edge weights
            
        Returns:
            Node logits (num_nodes x out_channels)
        """
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight)
            
            if self.bns is not None:
                x = self.bns[i](x)
            
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Final layer without dropout
        x = self.convs[-1](x, edge_index, edge_weight)
        
        return x
    
    def forward_full(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """
        Forward pass returning intermediate representations.
        
        Returns:
            Dictionary with 'logits', 'embeddings', 'last_hidden'
        """
        h = x
        last_hidden = None
        
        for i, conv in enumerate(self.convs[:-1]):
            h = conv(h, edge_index, edge_weight)
            
            if self.bns is not None:
                h = self.bns[i](h)
            
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            last_hidden = h
        
        logits = self.convs[-1](h, edge_index, edge_weight)
        
        return {
            'logits': logits,
            'embeddings': logits,
            'last_hidden': last_hidden,
        }
    
    def predict(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Predict class labels (argmax of logits)."""
        logits = self.forward(x, edge_index)
        return logits.argmax(dim=-1)
    
    def predict_proba(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Predict class probabilities (softmax of logits)."""
        logits = self.forward(x, edge_index)
        return F.softmax(logits, dim=-1)
    
    @classmethod
    def from_pretrained(cls, pretrained_model_path: str) -> 'GCN':
        """Load pretrained model."""
        state_dict = torch.load(pretrained_model_path)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        
        # Initialize with saved config
        config = state_dict.get('config', {})
        model.in_channels = config.get('in_channels', 0)
        model.hidden_channels = config.get('hidden_channels', 0)
        model.out_channels = config.get('out_channels', 0)
        model.num_layers = config.get('num_layers', 2)
        model.dropout = config.get('dropout', 0.5)
        
        model.convs = nn.ModuleList()
        model.bns = nn.ModuleList() if config.get('batch_norm', True) else None
        
        for key in sorted(state_dict.keys()):
            if key.startswith('convs.'):
                layer_idx = int(key.split('.')[1])
                # Reconstruct layers
                pass
        
        model.load_state_dict(state_dict)
        return model
    
    def __repr__(self) -> str:
        return (f"GCN(in_channels={self.in_channels}, "
                f"hidden_channels={self.hidden_channels}, "
                f"out_channels={self.out_channels}, "
                f"num_layers={self.num_layers})")


class DeepGCN(nn.Module):
    """
    Deep Graph Convolutional Network with residual connections and dense connections.
    
    Features:
        - Residual connections
        - Dense connections (all layers contribute to output)
        - Edge normalization
        - DropEdge regularization
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of GCN layers
        dropout: Dropout probability
        use_residual: Whether to use residual connections
        use_dense: Whether to use dense connections
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 6,
        dropout: float = 0.5,
        use_residual: bool = True,
        use_dense: bool = False,
        activation: str = 'relu',
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.use_residual = use_residual
        self.use_dense = use_dense
        
        self.input_conv = GCNConv(in_channels, hidden_channels)
        
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
            self.bns.append(nn.BatchNorm1d(hidden_channels))
        
        self.output_conv = GCNConv(hidden_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == 'relu' else F.elu
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass with residual and dense connections."""
        h = self.input_conv(x, edge_index, edge_weight)
        h = self.activation(h)
        
        # Store all layer outputs for dense connections
        if self.use_dense:
            hs = [h]
        
        # Deep layers
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            h_new = conv(h, edge_index, edge_weight)
            h_new = bn(h_new)
            h_new = self.activation(h_new)
            h_new = self.dropout(h_new)
            
            if self.use_residual:
                h = h + h_new  # Residual connection
            else:
                h = h_new
            
            if self.use_dense:
                hs.append(h)
        
        if self.use_dense:
            # Concatenate all layer outputs
            h = torch.cat(hs, dim=-1)
        
        out = self.output_conv(h, edge_index, edge_weight)
        
        return out
    
    def __repr__(self) -> str:
        return (f"DeepGCN(in={self.in_channels}, hidden={self.hidden_channels}, "
                f"out={self.out_channels}, layers={self.num_layers}, "
                f"residual={self.use_residual}, dense={self.use_dense})")


class JKSNet(nn.Module):
    """
    Jumping Knowledge Network.
    
    Aggregates representations from all layers using:
    - Attention
    - Max-pooling
    - LSTM
    
    Reference: "Deep Graph Infomax" style architecture adapted from JK-Net.
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of GCN layers
        aggregation: Aggregation method ('attention', 'max', 'lstm')
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 6,
        aggregation: str = 'attention',
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.aggregation = aggregation
        
        # Input projection
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        
        # GCN layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GCNConv(hidden_channels, hidden_channels))
        
        # Jumping Knowledge aggregation
        if aggregation == 'attention':
            self.jk_attention = nn.Linear(num_layers, num_layers)
        elif aggregation == 'lstm':
            self.jk_lstm = nn.LSTM(hidden_channels, hidden_channels, batch_first=True)
        
        # Output projection
        self.output_proj = nn.Linear(hidden_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass with jumping knowledge."""
        # Input projection
        x = self.input_proj(x)
        x = F.relu(x)
        
        # Store layer representations
        layer_representations = [x]
        
        for conv in self.convs:
            x = conv(x, edge_index, edge_weight)
            x = F.relu(x)
            x = self.dropout(x)
            layer_representations.append(x)
        
        # Stack representations
        stacked = torch.stack(layer_representations, dim=1)  # (N, num_layers+1, hidden)
        
        # Jumping Knowledge aggregation
        if self.aggregation == 'max':
            aggregated = stacked.max(dim=1)[0]
        elif self.aggregation == 'attention':
            # Attention over layers
            scores = self.jk_attention(stacked.mean(dim=0, keepdim=True))
            weights = F.softmax(scores, dim=-1)
            aggregated = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        elif self.aggregation == 'lstm':
            # LSTM aggregation
            _, (h_n, _) = self.jk_lstm(stacked)
            aggregated = h_n.squeeze(0)
        else:
            aggregated = stacked[-1]
        
        # Output projection
        out = self.output_proj(aggregated)
        
        return out
