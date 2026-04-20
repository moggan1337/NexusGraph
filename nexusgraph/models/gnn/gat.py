"""
Graph Attention Network Model
=============================
Complete GAT model with multi-head attention for node classification.
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, List, Dict, Callable, Tuple
from nexusgraph.core.layers import GATConv, GATv2Conv, SignedAttentionConv


class GAT(nn.Module):
    """
    Graph Attention Network for node classification.
    
    Features:
        - Multi-head attention
        - Configurable number of attention heads
        - Option to concatenate or average heads
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of GAT layers
        heads: Number of attention heads
        concat_heads: Whether to concatenate heads (True) or average (False)
        dropout: Dropout probability
        negative_slope: LeakyReLU negative slope
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 8,
        concat_heads: bool = True,
        dropout: float = 0.5,
        negative_slope: float = 0.2,
        activation: Optional[Callable] = F.elu,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.heads = heads
        self.concat_heads = concat_heads
        self.negative_slope = negative_slope
        
        # Calculate output dimension per layer
        if concat_heads:
            hidden_dim = hidden_channels
        else:
            hidden_dim = hidden_channels // heads
        
        # Build layers
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # First layer
        self.convs.append(GATConv(
            in_channels,
            hidden_dim,
            heads=heads,
            concat_heads=True,
            dropout=dropout,
            negative_slope=negative_slope,
            activation=F.elu,
        ))
        self.bns.append(nn.BatchNorm1d(hidden_channels * heads))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(
                hidden_channels * heads,
                hidden_dim,
                heads=heads,
                concat_heads=True,
                dropout=dropout,
                negative_slope=negative_slope,
                activation=F.elu,
            ))
            self.bns.append(nn.BatchNorm1d(hidden_channels * heads))
        
        # Output layer
        self.convs.append(GATConv(
            hidden_channels * heads,
            out_channels,
            heads=heads,
            concat_heads=concat_heads,
            dropout=dropout,
            negative_slope=negative_slope,
            activation=None,
        ))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> Tensor | Tuple[Tensor, Tensor]:
        """
        Forward pass.
        
        Args:
            x: Node features
            edge_index: Edge connectivity
            edge_weight: Optional edge weights
            return_attention: Whether to return attention weights
            
        Returns:
            Node logits, optionally with attention weights
        """
        attention_weights = []
        
        for i, conv in enumerate(self.convs[:-1]):
            x = conv(x, edge_index, edge_weight)
            
            if not self.concat_heads:
                x = x.view(-1, self.heads, x.shape[-1] // self.heads).mean(dim=1)
            
            x = self.bns[i](x)
            x = self.dropout(x)
        
        # Final layer
        if return_attention:
            x, att = self.convs[-1](x, edge_index, edge_weight, return_attention=True)
            attention_weights.append(att)
        else:
            x = self.convs[-1](x, edge_index, edge_weight)
        
        if return_attention:
            return x, torch.cat(attention_weights, dim=1)
        return x
    
    def predict(self, x: Tensor, edge_index: Tensor) -> Tensor:
        """Predict class labels."""
        logits = self.forward(x, edge_index)
        return logits.argmax(dim=-1)
    
    def __repr__(self) -> str:
        return (f"GAT(in={self.in_channels}, hidden={self.hidden_channels}, "
                f"out={self.out_channels}, layers={self.num_layers}, heads={self.heads})")


class GATv2(nn.Module):
    """
    GATv2: Faster Attention Mechanism.
    
    Uses the improved attention from "How Attentive are Graph Attention Networks?"
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of GATv2 layers
        heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 8,
        dropout: float = 0.5,
        concat_heads: bool = True,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.num_layers = num_layers
        self.heads = heads
        
        # Build layers
        self.convs = nn.ModuleList()
        
        # First layer
        self.convs.append(GATv2Conv(
            in_channels,
            hidden_channels,
            heads=heads,
            concat_heads=True,
            dropout=dropout,
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATv2Conv(
                hidden_channels * heads,
                hidden_channels,
                heads=heads,
                concat_heads=True,
                dropout=dropout,
            ))
        
        # Output layer
        self.convs.append(GATv2Conv(
            hidden_channels * heads,
            out_channels,
            heads=heads,
            concat_heads=concat_heads,
            dropout=dropout,
        ))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Optional[Tensor] = None,
    ) -> Tensor:
        """Forward pass."""
        for conv in self.convs[:-1]:
            x = conv(x, edge_index, edge_weight)
            x = F.elu(x)
            x = self.dropout(x)
        
        x = self.convs[-1](x, edge_index, edge_weight)
        
        return x


class SignedGAT(nn.Module):
    """
    Signed Graph Attention Network for signed graphs.
    
    Separately processes positive and negative edges.
    
    Args:
        in_channels: Input feature dimension
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_layers: Number of layers
        heads: Number of attention heads
        dropout: Dropout probability
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.heads = heads
        
        # Signed attention layers
        self.pos_convs = nn.ModuleList()
        self.neg_convs = nn.ModuleList()
        
        # First layer
        self.pos_convs.append(SignedAttentionConv(
            in_channels, hidden_channels, heads=heads, dropout=dropout
        ))
        self.neg_convs.append(SignedAttentionConv(
            in_channels, hidden_channels, heads=heads, dropout=dropout
        ))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.pos_convs.append(SignedAttentionConv(
                hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout
            ))
            self.neg_convs.append(SignedAttentionConv(
                hidden_channels * heads, hidden_channels, heads=heads, dropout=dropout
            ))
        
        # Output layer
        self.pos_convs.append(SignedAttentionConv(
            hidden_channels * heads, out_channels, heads=heads
        ))
        self.neg_convs.append(SignedAttentionConv(
            hidden_channels * heads, out_channels, heads=heads
        ))
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: Tensor,
        pos_edge_index: Tensor,
        neg_edge_index: Tensor,
    ) -> Tensor:
        """Forward pass with positive and negative edges."""
        for pos_conv, neg_conv in zip(self.pos_convs[:-1], self.neg_convs[:-1]):
            h_pos = pos_conv(x, pos_edge_index, neg_edge_index)
            h_neg = neg_conv(x, pos_edge_index, neg_edge_index)
            
            # Combine positive and negative
            x = torch.cat([h_pos, h_neg], dim=-1)
            x = F.elu(x)
            x = self.dropout(x)
        
        # Final layer
        h_pos = self.pos_convs[-1](x, pos_edge_index, neg_edge_index)
        h_neg = self.neg_convs[-1](x, pos_edge_index, neg_edge_index)
        
        # Combine
        out = h_pos - h_neg
        
        return out


class HeterogeneousGAT(nn.Module):
    """
    Heterogeneous Graph Attention Network.
    
    Processes different node and edge types with type-specific attention.
    
    Args:
        in_channels_dict: Dictionary mapping node types to input dimensions
        hidden_channels: Hidden layer dimension
        out_channels: Output dimension
        num_relations: Number of relation types
        heads: Number of attention heads
    """
    
    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        hidden_channels: int,
        out_channels: int,
        num_relations: int = 1,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.5,
    ):
        super().__init__()
        
        self.in_channels_dict = in_channels_dict
        self.hidden_channels = hidden_channels
        self.node_types = list(in_channels_dict.keys())
        
        # Type-specific input projections
        self.input_projs = nn.ModuleDict()
        for node_type, dim in in_channels_dict.items():
            self.input_projs[node_type] = nn.Linear(dim, hidden_channels)
        
        # Type-specific attention
        self.relation_attentions = nn.ModuleDict()
        for rel_id in range(num_relations):
            self.relation_attentions[str(rel_id)] = nn.Sequential(
                nn.Linear(hidden_channels * 2, hidden_channels),
                nn.LeakyReLU(),
                nn.Linear(hidden_channels, 1),
            )
        
        # Output projection
        self.out_proj = nn.Linear(hidden_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
        self.num_layers = num_layers
    
    def forward(
        self,
        x_dict: Dict[str, Tensor],
        edge_index_dict: Dict[Tuple[str, int, str], Tensor],
    ) -> Dict[str, Tensor]:
        """
        Forward pass for heterogeneous graph.
        
        Args:
            x_dict: Dictionary of node features by type
            edge_index_dict: Dictionary of edge indices by (src_type, rel_id, dst_type)
        """
        # Project inputs
        h_dict = {}
        for node_type, x in x_dict.items():
            if node_type in self.input_projs:
                h_dict[node_type] = F.relu(self.input_projs[node_type](x))
        
        # Message passing
        for _ in range(self.num_layers):
            h_new_dict = {}
            
            for node_type in self.node_types:
                if node_type not in h_dict:
                    continue
                
                h = h_dict[node_type]
                neighbors = []
                
                for edge_key, edge_index in edge_index_dict.items():
                    src_type, rel_id, dst_type = edge_key
                    
                    if dst_type != node_type:
                        continue
                    
                    src_nodes = h_dict.get(src_type, h)
                    
                    # Attention
                    src, dst = edge_index
                    h_src = src_nodes[src]
                    h_dst = h[dst]
                    
                    # Compute attention scores
                    att = self.relation_attentions[str(rel_id)]
                    h_concat = torch.cat([h_src, h_dst], dim=-1)
                    scores = att(h_concat)
                    weights = F.softmax(scores, dim=0)
                    
                    # Weighted aggregation
                    h_agg = (h_src * weights).sum(dim=0, keepdim=True)
                    neighbors.append(h_agg)
                
                if neighbors:
                    h_new = torch.stack(neighbors).mean(dim=0)
                    h_new = F.elu(h_new)
                    h_new = self.dropout(h_new)
                    h_new_dict[node_type] = h_new
                else:
                    h_new_dict[node_type] = h
            
            h_dict = h_new_dict
        
        # Output
        outputs = {}
        for node_type, h in h_dict.items():
            outputs[node_type] = self.out_proj(h)
        
        return outputs
